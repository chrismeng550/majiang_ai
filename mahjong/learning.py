# -*- coding: utf-8 -*-
"""用户纠正与自我学习（纠正记忆 + 样本学习 + 动作标记）。

用户需求：识别认错的牌（例如把北风认成南风）、谁打出的牌、碰/吃/杠等动作，
可以由用户纠正/标记，并且系统要“记住”、以后自动应用并越用越准。

本模块提供三层记忆，全部落在本地 SQLite + 图片样本目录（默认 ``data/learning/``，
可用 ``learning_dir`` 参数或环境变量 ``MAHJONG_LEARNING_DIR`` 覆盖）：

1. **纠正记忆**（表 ``corrections``）
   - ``hand``：某一时间点的整手牌纠正（预测序列 → 正确序列）；
   - ``table`` / ``table_hide``：桌面单张牌纠正（改牌名、改归属玩家）或忽略误检；
   - ``hand_tile`` / ``table`` 带 ``crop_path``：纠正时保存的牌面裁剪样本；
   - ``table_hide`` 带 ``crop_path``：忽略误检时保存的负样本（``mark_non_tile_rows`` 用它自动忽略
     长得像的检测，同一视频阈值 ``NON_TILE_MIN_SCORE``、跨视频 ``NON_TILE_MIN_SCORE_OTHER``）。
   以后打开同一视频的新会话时，识别结果会按时间窗 + 位置匹配自动叠加这些纠正
   （``apply_corrections_to_auto``），所以“纠正一次，下次还记得”。
2. **样本学习**（``TileLearner`` + ``apply_exemplar_overrides``）
   纠正时把认错牌的裁剪图保存到 ``crops/<video_key>/``；后续识别每一帧时，
   用轻量视觉相似度（归一化颜色/灰度描述子，桌面牌尝试 4 个旋转）与样本比对，
   高置信度匹配到已纠正样本时自动覆盖模型结果——不局限在纠正的那一秒，
   相似画面/后续帧里同类牌也会被自动纠正。样本图片也可直接用于以后微调模型。
3. **动作标记**（表 ``marks``）
   用户标记的出牌/吃/碰/明杠/暗杠/补杠/自摸/点炮会按视频保存，新会话自动回放成事件
   （``load_mark_events``），用于“哪家打出的”“碰/吃牌单独标记”并能跨会话保留。

所有函数都可通过 ``learning_dir`` / ``db_path`` 指向测试临时目录，不污染仓库数据。
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import shutil
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

try:  # 与 video.py 一致：OpenCV 延迟/可选导入
    import cv2  # type: ignore
except Exception:  # pragma: no cover - 取决于本机环境
    cv2 = None  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEARNING_DIR = PROJECT_ROOT / "data" / "learning"
DB_NAME = "corrections.db"

# 学习库数据版本：
# - v1：旧版“无条件生效”的记录（同视频时间窗内直接覆盖手牌/桌面牌、忽略记录按位置永久生效），
#   已证明会把错误的旧结论反复套到新画面上，**不再自动应用**，只保留用于查看/清理；
# - v2：新版记录（带来源/版本），仍按严格条件自动应用；
# - 识别结果（recognition_events / hand_snapshots）也是 v2。
LEARNING_VERSION = 2
LEGACY_VERSION = 1

# 样本学习参数（阈值偏保守，避免误覆盖模型结果）
EXEMPLAR_SIZE = 40
EXEMPLAR_MIN_SCORE = 0.88
EXEMPLAR_MARGIN = 0.02

# 负样本（“这不是牌”）外观比对参数。真牌与误检的最高相似度实测 0.57，同类误检之间 0.68~0.97，
# 所以同一视频内 0.75 能自动忽略约 89% 的同类误检、125 个真牌样本零误伤；跨视频更严。
NON_TILE_SIZE = 64                  # 描述子输入边长
NON_TILE_MIN_SCORE = 0.75           # 同一视频：与用户忽略过的东西有多像就自动忽略
NON_TILE_MIN_SCORE_OTHER = 0.85     # 其他视频的忽略记录：更严
NON_TILE_LABEL = "非牌"             # 忽略误检时保存的裁剪图文件名后缀
MOVED_NOTE = "移动后纠正"           # 轨迹被推走/碰撞后记下的纠正：回放时不能按旧 bbox 套用

# 手动框选标注（annotations）：用分类模型的概率特征做相似度匹配（替代已停用的 40×40 模板）
ANNOTATION_CONTEXTS = ("normal", "collision", "tilted", "occluded")
ANNOTATION_CONTEXT_LABELS = {
    "normal": "正常", "collision": "碰撞后", "tilted": "斜牌", "occluded": "被遮挡",
}
ANNOTATION_MIN_SCORE = 0.90         # 同一视频：与“我教过的牌”有多像就按教的牌名显示
ANNOTATION_MIN_SCORE_OTHER = 0.95   # 其他视频的标注：更严
ANNOTATION_MIN_SCORE_NONTILE = NON_TILE_MIN_SCORE
ANNOTATION_MIN_SCORE_NONTILE_OTHER = NON_TILE_MIN_SCORE_OTHER

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS corrections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        video_key TEXT NOT NULL,
        video_name TEXT NOT NULL DEFAULT '',
        t REAL NOT NULL,
        kind TEXT NOT NULL,
        zone TEXT NOT NULL DEFAULT '',
        prev_zone TEXT NOT NULL DEFAULT '',
        bbox TEXT NOT NULL DEFAULT '',
        predicted TEXT NOT NULL DEFAULT '',
        corrected TEXT NOT NULL DEFAULT '',
        crop_path TEXT NOT NULL DEFAULT '',
        note TEXT NOT NULL DEFAULT '',
        version INTEGER NOT NULL DEFAULT 1
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS marks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        video_key TEXT NOT NULL,
        video_name TEXT NOT NULL DEFAULT '',
        t REAL NOT NULL,
        player TEXT NOT NULL,
        action TEXT NOT NULL,
        tile TEXT NOT NULL DEFAULT '',
        tiles TEXT NOT NULL DEFAULT '',
        from_player TEXT NOT NULL DEFAULT '',
        note TEXT NOT NULL DEFAULT '',
        version INTEGER NOT NULL DEFAULT 1
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS recognition_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        video_key TEXT NOT NULL,
        video_name TEXT NOT NULL DEFAULT '',
        t REAL NOT NULL,
        player TEXT NOT NULL DEFAULT '?',
        tile TEXT NOT NULL DEFAULT '',
        action TEXT NOT NULL DEFAULT 'discard',
        source TEXT NOT NULL DEFAULT 'auto',
        confidence REAL NOT NULL DEFAULT 0.0,
        box TEXT NOT NULL DEFAULT '',
        frame_w INTEGER NOT NULL DEFAULT 0,
        frame_h INTEGER NOT NULL DEFAULT 0,
        note TEXT NOT NULL DEFAULT '',
        version INTEGER NOT NULL DEFAULT 2
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS hand_snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        video_key TEXT NOT NULL,
        video_name TEXT NOT NULL DEFAULT '',
        t REAL NOT NULL,
        tiles TEXT NOT NULL DEFAULT '',
        conf REAL NOT NULL DEFAULT 0.0,
        melds TEXT NOT NULL DEFAULT '',
        version INTEGER NOT NULL DEFAULT 2
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS annotations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        video_key TEXT NOT NULL,
        video_name TEXT NOT NULL DEFAULT '',
        t REAL NOT NULL,
        bbox TEXT NOT NULL DEFAULT '',
        tile TEXT NOT NULL DEFAULT '',
        zone TEXT NOT NULL DEFAULT '',
        kind TEXT NOT NULL DEFAULT 'tile',
        crop_path TEXT NOT NULL DEFAULT '',
        context TEXT NOT NULL DEFAULT 'normal',
        note TEXT NOT NULL DEFAULT '',
        version INTEGER NOT NULL DEFAULT 2
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL DEFAULT ''
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_corr_video_t ON corrections(video_key, t)",
    "CREATE INDEX IF NOT EXISTS idx_marks_video_t ON marks(video_key, t)",
    "CREATE INDEX IF NOT EXISTS idx_events_video_t ON recognition_events(video_key, t)",
    "CREATE INDEX IF NOT EXISTS idx_hand_video_t ON hand_snapshots(video_key, t)",
    "CREATE INDEX IF NOT EXISTS idx_annot_video_t ON annotations(video_key, t)",
)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def resolve_dir(learning_dir: Optional[str | Path] = None) -> Path:
    if learning_dir is not None:
        return Path(learning_dir)
    env = os.environ.get("MAHJONG_LEARNING_DIR")
    return Path(env) if env else DEFAULT_LEARNING_DIR


def video_key(video_path: str | Path) -> str:
    """视频的稳定标识（文件名 + 大小；不随修改时间变化，同一视频跨会话一致）。"""
    p = Path(video_path)
    try:
        st = p.stat()
        raw = f"{p.name}|{st.st_size}"
    except OSError:
        raw = p.name
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    init_schema(conn)
    return conn


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    try:
        return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})")}
    except Exception:
        return set()


def init_schema(conn: sqlite3.Connection) -> None:
    """建表 + 旧库迁移：缺 ``version`` 列的旧记录补成 1（= 旧版数据，不再自动应用）。"""
    for stmt in _SCHEMA:
        conn.execute(stmt)
    for table in ("corrections", "marks"):
        if "version" not in _columns(conn, table):
            conn.execute(f"ALTER TABLE {table} ADD COLUMN version INTEGER NOT NULL DEFAULT 1")
    conn.execute(
        "INSERT INTO meta (key, value) VALUES ('schema_version', ?)"
        " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (str(LEARNING_VERSION),),
    )
    conn.commit()


def schema_version(learning_dir: Optional[str | Path] = None) -> int:
    """当前学习库结构版本（旧库迁移后为 2；库不存在返回 0）。"""
    db = resolve_dir(learning_dir) / DB_NAME
    if not db.exists():
        return 0
    try:
        with closing(connect(db)) as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        return int(row["value"]) if row else 0
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# 牌面裁剪 / 描述子
# ---------------------------------------------------------------------------

def _parse_box(value: Any) -> Optional[list[float]]:
    if not value:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except Exception:
            return None
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    try:
        box = [float(v) for v in value[:4]]
    except (TypeError, ValueError):
        return None
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box


def crop_box(frame: Any, box: Any, pad: float = 0.06) -> Any:
    """从画面裁剪牌面（四周扩 ``pad`` 比例），用于保存学习样本或计算相似度。"""
    if frame is None or cv2 is None:
        return None
    b = _parse_box(box)
    if b is None:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = b
    bw, bh = x2 - x1, y2 - y1
    cx1 = max(0, int(round(x1 - bw * pad)))
    cy1 = max(0, int(round(y1 - bh * pad)))
    cx2 = min(w, int(round(x2 + bw * pad)))
    cy2 = min(h, int(round(y2 + bh * pad)))
    if cx2 - cx1 < 4 or cy2 - cy1 < 4:
        return None
    return frame[cy1:cy2, cx1:cx2].copy()


def tile_descriptor(crop: Any, size: int = EXEMPLAR_SIZE) -> Optional[np.ndarray]:
    """把裁剪图转成归一化描述子（通道标准化后的 40×40×3 向量，余弦相似度）。"""
    if crop is None or cv2 is None or getattr(crop, "size", 0) == 0:
        return None
    try:
        img = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    except Exception:
        return None
    arr = img[:, :, ::-1].astype(np.float32) / 255.0  # BGR -> RGB
    arr = arr - arr.mean(axis=(0, 1), keepdims=True)
    arr = arr / (arr.std(axis=(0, 1), keepdims=True) + 1e-3)
    vec = arr.reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    return (vec / norm).astype(np.float32)


def appearance_descriptor(crop: Any, size: int = NON_TILE_SIZE) -> Optional[np.ndarray]:
    """把裁剪图转成“纹理形状”描述子：8×8 格 × 9 个方向的梯度直方图，L2 归一化。

    用来判断“这个东西像不像用户忽略过的误检”。只用梯度方向、不用颜色：牌背的白侧面和真牌
    颜色几乎一样，但真牌中间有刻字、牌背是空白，筹码堆是周期性的格纹，梯度分布完全不同。
    """
    if crop is None or cv2 is None or getattr(crop, "size", 0) == 0:
        return None
    try:
        img = cv2.resize(crop, (int(size), int(size)), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    except Exception:
        return None
    mag = np.hypot(gx, gy)
    ang = np.clip(((np.arctan2(gy, gx) % np.pi) / np.pi * 9).astype(np.int32), 0, 8)
    cell = max(1, int(size) // 8)
    hist = np.zeros((64, 9), dtype=np.float32)
    for r in range(8):
        for c in range(8):
            sl = (slice(r * cell, (r + 1) * cell), slice(c * cell, (c + 1) * cell))
            hist[r * 8 + c] = np.bincount(ang[sl].ravel(), weights=mag[sl].ravel(), minlength=9)
    vec = hist.reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    return (vec / norm).astype(np.float32)


def _save_crop(
    crops_dir: str | Path,
    vkey: str,
    t: float,
    tile: str,
    crop: Any,
) -> str:
    if crop is None or cv2 is None:
        return ""
    try:
        out_dir = Path(crops_dir) / vkey
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_tile = str(tile).replace("/", "_").replace("\\", "_")
        name = f"{int(round(float(t) * 1000)):07d}_{uuid.uuid4().hex[:6]}_{safe_tile}.jpg"
        path = out_dir / name
        ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            return ""
        buf.tofile(str(path))
        return str(path)
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# 记录纠正
# ---------------------------------------------------------------------------

def record_hand_correction(
    video_path: str | Path,
    t: float,
    predicted: Sequence[str],
    corrected: Sequence[str],
    frame: Any = None,
    boxes: Optional[Sequence[Any]] = None,
    learning_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """保存整手牌纠正（以及逐张改错牌的样本裁剪）。返回统计。"""
    p = Path(video_path)
    ldir = resolve_dir(learning_dir)
    db = str(ldir / DB_NAME)
    crops = ldir / "crops"
    pred = [str(x) for x in predicted]
    corr = [str(x) for x in corrected]
    if pred == corr or not corr:
        return {"saved": 0, "samples": 0, "video_key": video_key(p)}
    vkey = video_key(p)
    saved = 0
    samples = 0
    with closing(connect(db)) as conn:
        conn.execute(
            "INSERT INTO corrections (created_at, video_key, video_name, t, kind, zone, prev_zone,"
            " bbox, predicted, corrected, crop_path, note, version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (_now(), vkey, p.name, float(t), "hand", "", "", "",
             " ".join(pred), " ".join(corr), "", "手牌整手纠正", LEARNING_VERSION),
        )
        saved += 1
        if frame is not None and boxes and len(pred) == len(corr):
            for i, (a, b) in enumerate(zip(pred, corr)):
                if a == b or i >= len(boxes):
                    continue
                crop = crop_box(frame, boxes[i])
                crop_path = _save_crop(crops, vkey, t, b, crop)
                if not crop_path:
                    continue
                conn.execute(
                    "INSERT INTO corrections (created_at, video_key, video_name, t, kind, zone,"
                    " prev_zone, bbox, predicted, corrected, crop_path, note, version)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (_now(), vkey, p.name, float(t), "hand_tile", "", "",
                     json.dumps(list(boxes[i]), ensure_ascii=False), a, b, crop_path, "手牌样本",
                     LEARNING_VERSION),
                )
                samples += 1
        conn.commit()
    return {"saved": saved, "samples": samples, "video_key": vkey}


def record_table_correction(
    video_path: str | Path,
    t: float,
    items: Sequence[Mapping[str, Any]],
    frame: Any = None,
    learning_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """保存桌面牌纠正（改牌名 / 改归属 / 忽略误检）。``items`` 每项字段：
    ``box, predicted, prev_zone, tile, zone, delete``。"""
    p = Path(video_path)
    ldir = resolve_dir(learning_dir)
    db = str(ldir / DB_NAME)
    crops = ldir / "crops"
    vkey = video_key(p)
    saved = 0
    samples = 0
    ids: list[int] = []
    with closing(connect(db)) as conn:
        for item in items:
            box = _parse_box(item.get("box"))
            pred = str(item.get("predicted") or "")
            prev_zone = str(item.get("prev_zone") or "")
            zone = str(item.get("zone") or prev_zone)
            delete = bool(item.get("delete"))
            tile = "" if delete else str(item.get("tile") or "")
            moved = bool(item.get("moved"))
            if delete:
                kind, corrected, note = "table_hide", "", "忽略误检"
            else:
                if not tile or (tile == pred and zone == prev_zone):
                    continue
                kind, corrected, note = "table", tile, (MOVED_NOTE if moved else "桌面牌纠正")
            crop_path = ""
            # 改牌名 → 正样本；忽略误检 → 负样本（以后长得像的东西自动忽略）
            if (delete or tile != pred) and frame is not None and box is not None:
                crop = crop_box(frame, box)
                crop_path = _save_crop(crops, vkey, t, tile or NON_TILE_LABEL, crop)
                if crop_path:
                    samples += 1
            cur = conn.execute(
                "INSERT INTO corrections (created_at, video_key, video_name, t, kind, zone, prev_zone,"
                " bbox, predicted, corrected, crop_path, note, version)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (_now(), vkey, p.name, float(t), kind, zone, prev_zone,
                 json.dumps(box, ensure_ascii=False) if box else "", pred, corrected,
                 crop_path, note, LEARNING_VERSION),
            )
            if cur.lastrowid is not None:
                ids.append(int(cur.lastrowid))
            saved += 1
        conn.commit()
    return {"saved": saved, "samples": samples, "video_key": vkey, "ids": ids}


# ---------------------------------------------------------------------------
# 应用纠正记忆（回放）
# ---------------------------------------------------------------------------

def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _match_table_row(
    rows: Sequence[Mapping[str, Any]],
    box: Optional[Sequence[float]],
    tile_hint: str = "",
    zone_hint: str = "",
    used: Optional[set[int]] = None,
) -> Optional[int]:
    used = used or set()
    if box is not None:
        bcx, bcy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        bw = max(1.0, box[2] - box[0])
        bh = max(1.0, box[3] - box[1])
        best_i: Optional[int] = None
        best_score = 0.0
        for i, row in enumerate(rows):
            if i in used:
                continue
            rb = _parse_box(row.get("box"))
            if not rb:
                continue
            iou = _iou(box, rb)
            rcx, rcy = (rb[0] + rb[2]) / 2.0, (rb[1] + rb[3]) / 2.0
            dx = abs(rcx - bcx) / bw
            dy = abs(rcy - bcy) / bh
            if iou >= 0.15 or (dx <= 0.65 and dy <= 0.65):
                score = iou - 0.1 * (dx + dy)
                if score > best_score:
                    best_i, best_score = i, score
        if best_i is not None:
            return best_i
    if tile_hint and box is None:
        for i, row in enumerate(rows):
            if i in used:
                continue
            if str(row.get("tile") or "") == tile_hint and (
                not zone_hint or str(row.get("zone") or "") == zone_hint
            ):
                return i
    return None


def apply_corrections_to_auto(
    video_path: str | Path,
    t: float,
    auto: Mapping[str, Any],
    rules: Optional[Mapping[str, Any]] = None,
    learning_dir: Optional[str | Path] = None,
    hand_window: float = 2.5,
    table_window: float = 6.0,
    include_table: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """把学习库中同一视频的纠正叠加到自动识别结果上（返回新字典，不修改入参）。

    - 手牌：取最近 ``hand_window`` 秒内的整手纠正，替换手牌序列；
    - 桌面牌：取最近 ``table_window`` 秒内的单张纠正，按位置/牌名匹配后改牌名/归属，
      ``table_hide`` 删除误检；**只在当前帧真实检测到对应牌时才应用**，不会凭空补行，
      避免牌桌上已无牌时凭历史纠正复活出“幽灵牌”。
    - ``include_table=False``：桌面牌已由 ``TableMemory`` 轨迹级纠正接管，不再叠加按时间窗的
      桌面纠正（避免“纠正 6 秒后失效/又犯”）；手牌纠正仍按原逻辑生效。
    """
    info = {"hand": False, "table": 0, "applied": 0}
    if not isinstance(auto, Mapping) or not auto:
        return dict(auto or {}), info
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return dict(auto), info
    try:
        out = copy.deepcopy(dict(auto))
    except Exception:
        out = dict(auto)
    try:
        at = float(out.get("t", t) if out.get("t") is not None else t)
    except (TypeError, ValueError):
        at = float(t or 0.0)
    vkey = video_key(video_path)
    max_window = max(hand_window, table_window)
    try:
        with closing(connect(db)) as conn:
            rows = conn.execute(
                "SELECT * FROM corrections WHERE video_key = ? AND kind IN ('hand','table','table_hide')"
                " AND version >= ? AND t BETWEEN ? AND ? ORDER BY id",
                (vkey, LEARNING_VERSION, at - max_window, at + max_window),
            ).fetchall()
    except Exception:
        return out, info
    allowed: Optional[set[str]] = None
    if rules is not None:
        try:
            from .rules import get_tile_spec

            allowed = set(get_tile_spec(rules).tiles)
        except Exception:
            allowed = None

    # 1) 手牌纠正
    hand_cands = [
        r for r in rows
        if r["kind"] == "hand" and abs(float(r["t"]) - at) <= hand_window
    ]
    if hand_cands:
        row = min(hand_cands, key=lambda r: abs(float(r["t"]) - at))
        tiles = [x for x in str(row["corrected"] or "").split() if x]
        if allowed is not None:
            tiles = [x for x in tiles if x in allowed]
        if tiles:
            old_rows = list(out.get("hand") or [])
            new_rows: list[dict[str, Any]] = []
            for i, tile in enumerate(tiles):
                base = dict(old_rows[i]) if i < len(old_rows) else {"conf": 0.0, "box": None}
                base["tile"] = tile
                base["corrected"] = True
                new_rows.append(base)
            out["hand"] = new_rows
            out["hand_tiles"] = tiles
            out["hand_corrected"] = True
            # 纠正后的手牌要带上真实的置信度/锁定时刻，避免 HUD 显示“平均置信度 0.00 / 已锁定 t=0.0s”
            confs = [float(r.get("conf") or 0.0) for r in new_rows]
            avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.0
            corr_t = float(row["t"])
            out["hand_conf"] = avg_conf
            out["hand_locked"] = True
            out["hand_lock_t"] = corr_t
            out["hand_from_t"] = corr_t
            lock = dict(out.get("hand_lock") or {}) if isinstance(out.get("hand_lock"), Mapping) else {}
            lock.update({
                "locked": True, "tiles": list(tiles), "locked_t": corr_t,
                "conf": avg_conf, "corrected": True,
            })
            out["hand_lock"] = lock
            info["hand"] = True

    # 2) 桌面牌纠正（轨迹级纠正由 TableMemory 负责时跳过这一层）
    if not include_table:
        return out, info
    table_rows: list[dict[str, Any]] = [dict(r) for r in (out.get("table") or [])]
    used: set[int] = set()
    table_applied = 0
    for r in rows:
        if r["kind"] not in ("table", "table_hide"):
            continue
        if abs(float(r["t"]) - at) > table_window:
            continue
        cbox = _parse_box(r["bbox"])
        zone = str(r["zone"] or "")
        prev_zone = str(r["prev_zone"] or "")
        corrected = str(r["corrected"] or "")
        predicted = str(r["predicted"] or "")
        idx = _match_table_row(table_rows, cbox, tile_hint=predicted, zone_hint=prev_zone, used=used)
        if r["kind"] == "table_hide":
            if idx is not None:
                table_rows[idx]["_hidden"] = True
                used.add(idx)
                table_applied += 1
            continue
        if idx is not None:
            trow = table_rows[idx]
            changed = False
            if corrected and allowed is not None and corrected not in allowed:
                continue
            if corrected and trow.get("tile") != corrected:
                trow["tile"] = corrected
                changed = True
            if zone and trow.get("zone") != zone:
                trow["zone"] = zone
                changed = True
            if changed:
                trow["corrected"] = True
                # 带上纠正记录 id，供 HUD 对“已纠正”的牌直接撤销（真正删除记录）
                trow["correction_id"] = int(r["id"])
                used.add(idx)
                table_applied += 1
        # 注意：这里刻意不做“当前帧没检测到就凭空补一行”。
        # 补行会在牌桌上已无牌、或画面已切换时凭历史纠正复活出“幽灵牌”，
        # 这正是用户看到的“没人打牌却识别了以前的脏数据”。纠正只作用于当前帧真实检测到的牌。
    if table_applied:
        table_rows = [row for row in table_rows if not row.get("_hidden")]
        by_zone: dict[str, list[str]] = {}
        for row in table_rows:
            by_zone.setdefault(str(row.get("zone") or "我"), []).append(str(row.get("tile") or ""))
        out["table"] = table_rows
        out["table_by_zone"] = by_zone
        info["table"] = table_applied

    info["applied"] = (1 if info["hand"] else 0) + info["table"]
    if info["applied"]:
        out["user_corrections"] = info["applied"]
    return out, info


def lookup_track_fix(
    video_path: str | Path,
    first_t: float,
    first_box: Any,
    learning_dir: Optional[str | Path] = None,
    time_tol: float = 10.0,
    *,
    tile: Optional[str] = None,
    size: Optional[Sequence[float]] = None,
    by: str = "box",
) -> Optional[dict[str, Any]]:
    """查本视频已保存的桌面牌纠正，用于回放/跳转后恢复轨迹级纠正。

    ``by="box"``（默认）：按“首次出现时间 + 位置”匹配。改名/改归属只匹配首次出现前后
    ``time_tol`` 秒内、位置几乎重合的记录；**发生过移动/碰撞后记下的纠正（note=移动后纠正）
    不参与 bbox 匹配**，避免旧 bbox 记录套到移动后的别的牌上。

    ``by="tile"``：按“牌名 + 尺寸 + 首次时间”匹配（用于被推走/碰撞过的轨迹，位置已经变了）。
    ``tile`` 是当前轨迹的牌名，``size`` 是框的 [宽, 高]；尺寸相差太大不算同一张牌。

    “不是牌”（``table_hide``）的结论例外，按位置长期有效、不看时间（``by="box"`` 时）。
    """
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return None
    box = _parse_box(first_box)
    if box is None:
        return None
    vkey = video_key(video_path)
    if str(by) == "tile":
        want = str(tile or "")
        if not want:
            return None
        bw0, bh0 = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
        if size is not None and len(size) >= 2:
            try:
                bw0, bh0 = max(1.0, float(size[0])), max(1.0, float(size[1]))
            except (TypeError, ValueError):
                bw0, bh0 = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
        try:
            with closing(connect(db)) as conn:
                rows = conn.execute(
                    "SELECT id, t, kind, zone, bbox, predicted, corrected FROM corrections"
                    " WHERE video_key = ? AND kind = 'table' AND version >= ?"
                    " AND (corrected = ? OR predicted = ?)"
                    " AND t BETWEEN ? AND ? ORDER BY id DESC",
                    (vkey, LEARNING_VERSION, want, want,
                     float(first_t) - float(time_tol), float(first_t) + float(time_tol)),
                ).fetchall()
        except Exception:
            return None
        best: Optional[sqlite3.Row] = None
        best_d = 1e9
        for r in rows:
            rb = _parse_box(r["bbox"])
            if rb is not None:
                rw, rh = max(1.0, rb[2] - rb[0]), max(1.0, rb[3] - rb[1])
                if abs(rw - bw0) / max(rw, bw0) > 0.6 or abs(rh - bh0) / max(rh, bh0) > 0.6:
                    continue   # 尺寸差太多：不是同一张牌的标注
            d = abs(float(r["t"]) - float(first_t))
            if d < best_d:
                best, best_d = r, d
        if best is None:
            return None
        return {
            "id": int(best["id"]),
            "tile": str(best["corrected"] or ""),
            "zone": str(best["zone"] or ""),
            "hide": False,
        }
    bcx, bcy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    bw, bh = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
    try:
        with closing(connect(db)) as conn:
            rows = conn.execute(
                "SELECT id, t, kind, zone, bbox, corrected, note FROM corrections"
                " WHERE video_key = ? AND kind IN ('table','table_hide') AND version >= ?"
                " AND (t BETWEEN ? AND ? OR kind = 'table_hide')"
                " ORDER BY id DESC",
                (vkey, LEARNING_VERSION, float(first_t) - float(time_tol), float(first_t) + float(time_tol)),
            ).fetchall()
    except Exception:
        return None
    best: Optional[sqlite3.Row] = None
    best_d = 1e9
    for r in rows:
        rb = _parse_box(r["bbox"])
        if rb is None:
            continue
        rcx, rcy = (rb[0] + rb[2]) / 2.0, (rb[1] + rb[3]) / 2.0
        if r["kind"] == "table" and MOVED_NOTE in str(r["note"] or ""):
            continue   # 移动/碰撞后记下的纠正：位置已经变了，不能再按旧 bbox 匹配
        if abs(rcx - bcx) <= 0.6 * bw and abs(rcy - bcy) <= 0.6 * bh and abs(float(r["t"]) - float(first_t)) <= float(time_tol):
            dist = abs(rcx - bcx) / bw + abs(rcy - bcy) / bh + abs(float(r["t"]) - float(first_t)) * 0.01
        elif r["kind"] == "table_hide" and _iou(box, rb) >= 0.5:
            # “不是牌”的结论：只要位置几乎完全重合就一直有效（筹码堆、骰子盘整局都在原地）
            dist = 5.0
        else:
            continue
        if dist < best_d:
            best, best_d = r, dist
    if best is None:
        return None
    return {
        "id": int(best["id"]),
        "tile": str(best["corrected"] or ""),
        "zone": str(best["zone"] or ""),
        "hide": str(best["kind"]) == "table_hide",
    }


# ---------------------------------------------------------------------------
# 样本学习（近邻样本分类器）
# ---------------------------------------------------------------------------

class TileLearner:
    """用用户纠正时保存的牌面裁剪样本，对后续识别结果做相似度复核。"""

    def __init__(
        self,
        learning_dir: Optional[str | Path] = None,
        min_score: Optional[float] = None,
    ) -> None:
        self.learning_dir = resolve_dir(learning_dir)
        self.db_path = self.learning_dir / DB_NAME
        self.crops_dir = self.learning_dir / "crops"
        self.min_score = float(EXEMPLAR_MIN_SCORE if min_score is None else min_score)
        self._lock = threading.Lock()
        self._sig: Optional[tuple[int, int, int]] = None
        self._exemplars: list[dict[str, Any]] = []
        self._non_tile: list[dict[str, Any]] = []   # 用户忽略过的误检外观（负样本）

    def _signature(self) -> tuple[int, int, int]:
        if not self.db_path.exists():
            return (0, 0, 0)
        try:
            with closing(connect(self.db_path)) as conn:
                row = conn.execute(
                    "SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS mx FROM corrections"
                    " WHERE crop_path <> '' AND version >= ?",
                    (LEARNING_VERSION,),
                ).fetchone()
            return (int(row["n"]), int(row["mx"]), int(self.db_path.stat().st_mtime))
        except Exception:
            return (0, 0, 0)

    def _ensure_loaded(self) -> None:
        sig = self._signature()
        with self._lock:
            if sig == self._sig:
                return
        exemplars: list[dict[str, Any]] = []
        non_tile: list[dict[str, Any]] = []
        if sig[0] and cv2 is not None:
            try:
                with closing(connect(self.db_path)) as conn:
                    rows = conn.execute(
                        "SELECT kind, corrected, crop_path, t, video_key FROM corrections"
                        " WHERE crop_path <> '' AND version >= ? ORDER BY id",
                        (LEARNING_VERSION,),
                    ).fetchall()
            except Exception:
                rows = []
            for r in rows:
                if r["kind"] != "table_hide" and not str(r["corrected"]):
                    continue
                path = Path(str(r["crop_path"]))
                if not path.exists():
                    continue
                try:
                    buf = np.fromfile(str(path), dtype=np.uint8)
                    crop = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                except Exception:
                    crop = None
                if crop is None:
                    continue
                if r["kind"] == "table_hide":
                    vec = appearance_descriptor(crop)
                    if vec is not None:
                        non_tile.append({"vec": vec, "t": float(r["t"] or 0.0), "video_key": str(r["video_key"] or "")})
                    continue
                vec = tile_descriptor(crop)
                if vec is None:
                    continue
                scope = "hand" if r["kind"] == "hand_tile" else "table"
                exemplars.append({"label": str(r["corrected"]), "scope": scope, "vec": vec})
        with self._lock:
            self._exemplars = exemplars
            self._non_tile = non_tile
            self._sig = sig

    def count(self, scope: Optional[str] = None) -> int:
        self._ensure_loaded()
        with self._lock:
            if scope == "non_tile":
                return len(self._non_tile)
            if scope is None:
                return len(self._exemplars) + len(self._non_tile)
            return sum(1 for e in self._exemplars if e["scope"] == scope)

    def match_non_tile(
        self,
        crop: Any,
        video_key: Optional[str] = None,
        min_score: Optional[float] = None,
        other_min_score: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """这个检测框像不像用户忽略过的误检（筹码堆、牌背…）。

        返回 ``{"score", "from_t", "same_video"}``；不够像或还没有任何忽略记录时返回 None。
        同一视频的忽略记录按 ``min_score``，其他视频的按更严的 ``other_min_score``。
        """
        self._ensure_loaded()
        with self._lock:
            exemplars = list(self._non_tile)
        if not exemplars:
            return None
        vec = appearance_descriptor(crop)
        if vec is None:
            return None
        best: Optional[dict[str, Any]] = None
        best_score = -1.0
        for e in exemplars:
            score = float(np.dot(vec, e["vec"]))
            if score > best_score:
                best, best_score = e, score
        if best is None:
            return None
        same_video = bool(video_key) and best["video_key"] == str(video_key)
        threshold = float(
            (NON_TILE_MIN_SCORE if min_score is None else min_score) if same_video
            else (NON_TILE_MIN_SCORE_OTHER if other_min_score is None else other_min_score)
        )
        if best_score < threshold:
            return None
        return {"score": round(best_score, 3), "from_t": float(best["t"]), "same_video": same_video}

    def match(
        self,
        crop: Any,
        scope: str,
        allowed: Optional[set[str]] = None,
    ) -> Optional[dict[str, Any]]:
        """返回最相似样本 {label, score, second, margin}；无样本返回 None。"""
        self._ensure_loaded()
        with self._lock:
            exemplars = [e for e in self._exemplars if e["scope"] == scope]
        if not exemplars or crop is None or cv2 is None:
            return None
        variants = [crop]
        if scope == "table":
            variants += [np.rot90(crop, k).copy() for k in (1, 2, 3)]
        best: dict[str, float] = {}
        for variant in variants:
            vec = tile_descriptor(variant)
            if vec is None:
                continue
            for e in exemplars:
                label = str(e["label"])
                if allowed is not None and label not in allowed:
                    continue
                score = float(np.dot(vec, e["vec"]))
                if score > best.get(label, -2.0):
                    best[label] = score
        if not best:
            return None
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        label, score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        return {
            "label": label,
            "score": round(score, 4),
            "second": round(second, 4),
            "margin": round(score - second, 4),
        }

    def maybe_override(
        self,
        crop: Any,
        scope: str,
        predicted: str,
        allowed: Optional[set[str]] = None,
    ) -> tuple[Optional[str], Optional[dict[str, Any]]]:
        m = self.match(crop, scope, allowed=allowed)
        if not m:
            return None, None
        if m["label"] == predicted:
            return None, m
        if m["score"] < self.min_score or m["margin"] < EXEMPLAR_MARGIN:
            return None, m
        return str(m["label"]), m


def apply_exemplar_overrides(
    result: dict[str, Any],
    frame: Any,
    rules: Optional[Mapping[str, Any]] = None,
    learning_dir: Optional[str | Path] = None,
    learner: Optional[TileLearner] = None,
) -> dict[str, Any]:
    """用已学习的牌面样本纠正一帧的识别结果（原地修改并返回 result）。"""
    if not isinstance(result, dict) or frame is None:
        return result
    learner = learner or TileLearner(learning_dir)
    if learner.count() == 0:
        return result
    allowed: Optional[set[str]] = None
    if rules is not None:
        try:
            from .rules import get_tile_spec

            allowed = set(get_tile_spec(rules).tiles)
        except Exception:
            allowed = None
    applied = 0
    hand_rows = result.get("hand") or []
    for row in hand_rows:
        if not isinstance(row, dict) or row.get("learned"):
            continue
        crop = crop_box(frame, row.get("box"))
        if crop is None:
            continue
        new_tile, _ = learner.maybe_override(crop, "hand", str(row.get("tile") or ""), allowed)
        if new_tile:
            row["model_tile"] = str(row.get("tile") or "")
            row["tile"] = new_tile
            row["learned"] = True
            applied += 1
    if applied and hand_rows:
        result["hand_tiles"] = [str(r.get("tile") or "") for r in hand_rows]

    table_rows = result.get("table") or []
    table_applied = 0
    for row in table_rows:
        if not isinstance(row, dict) or row.get("learned"):
            continue
        crop = crop_box(frame, row.get("box"))
        if crop is None:
            continue
        new_tile, _ = learner.maybe_override(crop, "table", str(row.get("tile") or ""), allowed)
        if new_tile:
            row["model_tile"] = str(row.get("tile") or "")
            row["tile"] = new_tile
            row["learned"] = True
            table_applied += 1
    if table_applied:
        by_zone: dict[str, list[str]] = {}
        for row in table_rows:
            if isinstance(row, dict):
                by_zone.setdefault(str(row.get("zone") or "我"), []).append(str(row.get("tile") or ""))
        result["table_by_zone"] = by_zone
        applied += table_applied
    if applied:
        result["learned_applied"] = applied
    return result


def mark_non_tile_rows(
    result: dict[str, Any],
    frame: Any,
    video_path: str | Path,
    learning_dir: Optional[str | Path] = None,
    learner: Optional[TileLearner] = None,
) -> int:
    """把与用户忽略过的误检相似的桌面检测标成 ``non_tile``（原地修改 ``result["table"]`` 的行）。

    这是“忽略一次、以后自动忽略”的第二层：第一层是牌桌记忆让被忽略的轨迹继续吸收同位置的检测，
    这一层管同一视频里其它位置、以及别的视频里长得像的误检。返回标记的行数。
    """
    if not isinstance(result, dict) or frame is None or cv2 is None:
        return 0
    rows = result.get("table") or []
    learner = learner or TileLearner(learning_dir)
    if not rows or learner.count("non_tile") == 0:
        return 0
    vkey = video_key(video_path)
    marked = 0
    for row in rows:
        if not isinstance(row, dict) or row.get("non_tile"):
            continue
        crop = crop_box(frame, row.get("box"))
        if crop is None:
            continue
        match = learner.match_non_tile(crop, vkey)
        if match is None:
            continue
        row["non_tile"] = True
        row["non_tile_score"] = match["score"]
        row["non_tile_from"] = match["from_t"]
        marked += 1
    return marked


# ---------------------------------------------------------------------------
# 动作标记（出牌 / 吃 / 碰 / 杠 / 胡）
# ---------------------------------------------------------------------------

def add_mark(
    video_path: str | Path,
    t: float,
    player: str,
    action: str,
    tile: Optional[str] = None,
    tiles: Optional[Sequence[str]] = None,
    from_player: Optional[str] = None,
    note: str = "",
    learning_dir: Optional[str | Path] = None,
) -> int:
    p = Path(video_path)
    ldir = resolve_dir(learning_dir)
    vkey = video_key(p)
    with closing(connect(str(ldir / DB_NAME))) as conn:
        cur = conn.execute(
            "INSERT INTO marks (created_at, video_key, video_name, t, player, action, tile, tiles,"
            " from_player, note, version) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (_now(), vkey, p.name, float(t), str(player), str(action), str(tile or ""),
             json.dumps([str(x) for x in (tiles or [])], ensure_ascii=False),
             str(from_player or ""), note, LEARNING_VERSION),
        )
        conn.commit()
        return int(cur.lastrowid or 0)


def list_marks(
    video_path: str | Path,
    learning_dir: Optional[str | Path] = None,
) -> list[dict[str, Any]]:
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return []
    vkey = video_key(video_path)
    with closing(connect(db)) as conn:
        rows = conn.execute(
            "SELECT * FROM marks WHERE video_key = ? ORDER BY t, id", (vkey,)
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["version"] = int(item.get("version") or LEGACY_VERSION)
        item["legacy"] = item["version"] < LEARNING_VERSION
        try:
            item["tiles"] = json.loads(item.get("tiles") or "[]")
        except Exception:
            item["tiles"] = []
        out.append(item)
    return out


def delete_mark(
    video_path: str | Path,
    t: float,
    player: str,
    action: str,
    tile: Optional[str] = None,
    learning_dir: Optional[str | Path] = None,
) -> int:
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return 0
    vkey = video_key(video_path)
    with closing(connect(db)) as conn:
        row = conn.execute(
            "SELECT id FROM marks WHERE video_key = ? AND ABS(t - ?) < 0.01 AND player = ?"
            " AND action = ? AND tile = ? ORDER BY id DESC LIMIT 1",
            (vkey, float(t), str(player), str(action), str(tile or "")),
        ).fetchone()
        if row is None:
            return 0
        conn.execute("DELETE FROM marks WHERE id = ?", (row["id"],))
        conn.commit()
        return 1


def load_mark_events(
    video_path: str | Path,
    rules: Mapping[str, Any],
    learning_dir: Optional[str | Path] = None,
) -> list[Any]:
    """把学习库里记住的动作标记转换成 Event，供新会话自动回放。"""
    from .events import Event
    from .rules import validate_event_errors

    events: list[Any] = []
    for m in list_marks(video_path, learning_dir=learning_dir):
        if m.get("legacy"):
            continue   # 旧版记录不再自动回放（旧版本归属/动作可能记错，只保留查看与清理）
        try:
            event = Event(
                timestamp=float(m["t"]),
                player=str(m["player"]),
                action=str(m["action"]),
                tile=str(m["tile"]) or None,
                tiles=[str(x) for x in (m.get("tiles") or [])],
                from_player=str(m.get("from_player") or "") or None,
                source="manual",
                confirmed=True,
                note="学习库记住的用户标记",
            )
        except Exception:
            continue
        try:
            errors = validate_event_errors(event, rules)
        except Exception:
            errors = []
        if errors:
            continue
        events.append(event)
    return events


def learning_summary(
    video_path: str | Path,
    learning_dir: Optional[str | Path] = None,
) -> dict[str, int]:
    """本视频的学习库统计：有效纠正条数、样本数、动作标记数（旧版记录单列，不参与自动应用）。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return {"corrections": 0, "samples": 0, "marks": 0, "legacy_corrections": 0,
                "legacy_marks": 0, "annotations": 0}
    vkey = video_key(video_path)
    with closing(connect(db)) as conn:
        c = conn.execute(
            "SELECT SUM(CASE WHEN kind IN ('hand','table','table_hide') AND version >= ? THEN 1 ELSE 0 END) AS n,"
            " SUM(CASE WHEN crop_path <> '' AND version >= ? THEN 1 ELSE 0 END) AS s,"
            " SUM(CASE WHEN version < ? THEN 1 ELSE 0 END) AS legacy"
            " FROM corrections WHERE video_key = ?",
            (LEARNING_VERSION, LEARNING_VERSION, LEARNING_VERSION, vkey),
        ).fetchone()
        m = conn.execute(
            "SELECT SUM(CASE WHEN version >= ? THEN 1 ELSE 0 END) AS n,"
            " SUM(CASE WHEN version < ? THEN 1 ELSE 0 END) AS legacy"
            " FROM marks WHERE video_key = ?",
            (LEARNING_VERSION, LEARNING_VERSION, vkey),
        ).fetchone()
        try:
            a = conn.execute(
                "SELECT COUNT(*) AS n FROM annotations WHERE video_key = ? AND version >= ?",
                (vkey, LEARNING_VERSION),
            ).fetchone()
            n_annot = int(a["n"] or 0)
        except Exception:
            n_annot = 0
    return {
        "corrections": int(c["n"] or 0),
        "samples": int(c["s"] or 0),
        "marks": int(m["n"] or 0),
        "legacy_corrections": int(c["legacy"] or 0),
        "legacy_marks": int(m["legacy"] or 0),
        "annotations": n_annot,
    }


# ---------------------------------------------------------------------------
# 纠正记录管理（查看 / 单条撤销 / 清空）
# ---------------------------------------------------------------------------

_KIND_LABELS = {
    "hand": "本家手牌（整手）",
    "hand_tile": "本家手牌（单张样本）",
    "table": "桌面牌改名/归属",
    "table_hide": "忽略误检",
}


def list_corrections(
    video_path: str | Path,
    learning_dir: Optional[str | Path] = None,
) -> list[dict[str, Any]]:
    """列出本视频已保存的全部纠正记录（按时间、id 排序），供 HUD 查看/撤销。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return []
    vkey = video_key(video_path)
    with closing(connect(db)) as conn:
        rows = conn.execute(
            "SELECT id, created_at, t, kind, zone, prev_zone, bbox, predicted, corrected, crop_path, note, version"
            " FROM corrections WHERE video_key = ? ORDER BY t, id",
            (vkey,),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["version"] = int(item.get("version") or LEGACY_VERSION)
        item["legacy"] = item["version"] < LEARNING_VERSION
        item["kind_label"] = _KIND_LABELS.get(str(item.get("kind") or ""), str(item.get("kind") or ""))
        if item["legacy"]:
            item["kind_label"] = "（旧版已停用）" + item["kind_label"]
        out.append(item)
    return out


def _delete_crop(crop_path: Any) -> None:
    """删除纠正记录对应的样本裁剪图（仅删除 learning 目录下的文件）。"""
    if not crop_path:
        return
    try:
        path = Path(str(crop_path))
        # 只删学习库 crops 目录下的文件，避免误删任意路径
        if "crops" in path.parts and path.is_file():
            path.unlink()
    except Exception:
        return


def delete_correction(
    correction_id: int,
    learning_dir: Optional[str | Path] = None,
) -> int:
    """按 id 删除单条纠正记录（含样本图），返回删除条数。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return 0
    with closing(connect(db)) as conn:
        row = conn.execute(
            "SELECT crop_path FROM corrections WHERE id = ?", (int(correction_id),)
        ).fetchone()
        if row is None:
            return 0
        _delete_crop(row["crop_path"])
        conn.execute("DELETE FROM corrections WHERE id = ?", (int(correction_id),))
        conn.commit()
        return 1


def clear_corrections(
    video_path: str | Path,
    learning_dir: Optional[str | Path] = None,
    kinds: Optional[Sequence[str]] = None,
) -> int:
    """清空本视频的纠正记录（含样本图）。``kinds`` 指定只清某几类，None 表示全部。

    ``kinds`` 传 ``("table", "table_hide")`` 可只清桌面牌相关纠正，保留手牌。
    """
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return 0
    vkey = video_key(video_path)
    with closing(connect(db)) as conn:
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            sql = f"SELECT id, crop_path FROM corrections WHERE video_key = ? AND kind IN ({placeholders})"
            params: tuple[Any, ...] = (vkey, *[str(k) for k in kinds])
            sql_del = f"DELETE FROM corrections WHERE video_key = ? AND kind IN ({placeholders})"
        else:
            sql = "SELECT id, crop_path FROM corrections WHERE video_key = ?"
            params = (vkey,)
            sql_del = "DELETE FROM corrections WHERE video_key = ?"
        rows = conn.execute(sql, params).fetchall()
        for row in rows:
            _delete_crop(row["crop_path"])
        conn.execute(sql_del, params)
        conn.commit()
        return len(rows)


# ---------------------------------------------------------------------------
# 旧版数据隔离 / 清理（v1 → v2）
# ---------------------------------------------------------------------------

def legacy_summary(
    video_path: Optional[str | Path] = None,
    learning_dir: Optional[str | Path] = None,
) -> dict[str, int]:
    """旧版（v1，不再自动应用）记录数量。``video_path=None`` 统计全部视频。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return {"corrections": 0, "marks": 0}
    vkey = video_key(video_path) if video_path is not None else None
    where = "version < ?" + (" AND video_key = ?" if vkey else "")
    params: tuple[Any, ...] = (LEARNING_VERSION, vkey) if vkey else (LEARNING_VERSION,)
    with closing(connect(db)) as conn:
        c = conn.execute(f"SELECT COUNT(*) AS n FROM corrections WHERE {where}", params).fetchone()
        m = conn.execute(f"SELECT COUNT(*) AS n FROM marks WHERE {where}", params).fetchone()
    return {"corrections": int(c["n"] or 0), "marks": int(m["n"] or 0)}


def purge_legacy(
    video_path: Optional[str | Path] = None,
    learning_dir: Optional[str | Path] = None,
    backup: bool = True,
) -> dict[str, Any]:
    """清理旧版（v1）记录与样本图，清理前默认把整个数据库备份到 ``backups/``。

    ``video_path=None`` 清理所有视频的旧版记录；指定视频只清该视频的旧版记录（新版 v2 记录保留）。
    返回 ``{"backup", "corrections", "marks", "video_key"}``。
    """
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    result: dict[str, Any] = {"backup": "", "corrections": 0, "marks": 0, "video_key": ""}
    if not db.exists():
        return result
    vkey = video_key(video_path) if video_path is not None else None
    result["video_key"] = vkey or ""
    if backup:
        bdir = ldir / "backups"
        bdir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target = bdir / f"corrections_backup_{stamp}.db"
        try:
            shutil.copy2(db, target)
            result["backup"] = str(target)
        except Exception:
            result["backup"] = ""
    with closing(connect(db)) as conn:
        if vkey:
            corr_rows = conn.execute(
                "SELECT id, crop_path FROM corrections WHERE video_key = ? AND version < ?",
                (vkey, LEARNING_VERSION),
            ).fetchall()
            mark_rows = conn.execute(
                "SELECT id FROM marks WHERE video_key = ? AND version < ?",
                (vkey, LEARNING_VERSION),
            ).fetchall()
            conn.execute(
                "DELETE FROM corrections WHERE video_key = ? AND version < ?",
                (vkey, LEARNING_VERSION),
            )
            conn.execute(
                "DELETE FROM marks WHERE video_key = ? AND version < ?",
                (vkey, LEARNING_VERSION),
            )
        else:
            corr_rows = conn.execute(
                "SELECT id, crop_path FROM corrections WHERE version < ?", (LEARNING_VERSION,)
            ).fetchall()
            mark_rows = conn.execute(
                "SELECT id FROM marks WHERE version < ?", (LEARNING_VERSION,)
            ).fetchall()
            conn.execute("DELETE FROM corrections WHERE version < ?", (LEARNING_VERSION,))
            conn.execute("DELETE FROM marks WHERE version < ?", (LEARNING_VERSION,))
        conn.commit()
    for row in corr_rows:
        _delete_crop(row["crop_path"])
    result["corrections"] = len(corr_rows)
    result["marks"] = len(mark_rows)
    return result


# ---------------------------------------------------------------------------
# 识别结果保存与回放（识别一次、以后直接分析，不用每次重新识别）
# ---------------------------------------------------------------------------

_SOURCE_PRIORITY = {
    "user": 60, "mark": 55, "hand": 50, "origin": 45, "turn": 30, "claim": 20, "auto": 10, "": 0,
}


def _source_rank(source: str) -> int:
    return int(_SOURCE_PRIORITY.get(str(source or ""), 15))


def save_recognition_event(
    video_path: str | Path,
    t: float,
    tile: str,
    player: str = "?",
    action: str = "discard",
    source: str = "auto",
    confidence: float = 0.0,
    box: Optional[Sequence[float]] = None,
    frame_size: Optional[Sequence[int]] = None,
    note: str = "",
    learning_dir: Optional[str | Path] = None,
) -> int:
    """保存一条识别成功的牌事件（默认是某家打出的牌；``player="?"`` 表示没看到谁打的）。

    去重规则：同一视频、同一动作、同一张牌、时间相差 ≤0.9 秒视为同一条；新结果的归属/来源
    优先级更高（用户 > 标记 > 手牌 > 手来向 > 轮转 > 猜）时更新旧记录，否则保持原样。
    返回记录 id（0 表示无效未保存）。
    """
    tile = str(tile or "").strip()
    if not tile or tile == "?":
        return 0
    p = Path(video_path)
    ldir = resolve_dir(learning_dir)
    vkey = video_key(p)
    at = float(t)
    player = str(player or "?")
    if player not in ("?", "", "我", "下家", "对家", "上家"):
        player = "?"
    if player == "":
        player = "?"
    box_text = json.dumps([round(float(v), 1) for v in box], ensure_ascii=False) if box else ""
    fw = int(frame_size[0]) if frame_size and len(frame_size) >= 2 else 0
    fh = int(frame_size[1]) if frame_size and len(frame_size) >= 2 else 0
    with closing(connect(str(ldir / DB_NAME))) as conn:
        row = conn.execute(
            "SELECT * FROM recognition_events WHERE video_key = ? AND action = ? AND tile = ?"
            " AND ABS(t - ?) <= 0.9 AND version >= ? ORDER BY ABS(t - ?) LIMIT 1",
            (vkey, str(action), tile, at, LEARNING_VERSION, at),
        ).fetchone()
        if row is not None:
            old_player = str(row["player"] or "?")
            old_source = str(row["source"] or "")
            old_conf = float(row["confidence"] or 0.0)
            new_rank, old_rank = _source_rank(source), _source_rank(old_source)
            new_known = player != "?"
            old_known = old_player != "?"
            better = False
            if new_known and not old_known:
                better = True
            elif new_known == old_known:
                if new_rank > old_rank:
                    better = True
                elif new_rank == old_rank and float(confidence) > old_conf + 0.05:
                    better = True
            if better:
                conn.execute(
                    "UPDATE recognition_events SET player = ?, source = ?, confidence = ?,"
                    " box = CASE WHEN ? <> '' THEN ? ELSE box END,"
                    " frame_w = CASE WHEN ? > 0 THEN ? ELSE frame_w END,"
                    " frame_h = CASE WHEN ? > 0 THEN ? ELSE frame_h END,"
                    " note = CASE WHEN ? <> '' THEN ? ELSE note END WHERE id = ?",
                    (player, str(source), float(confidence), box_text, box_text,
                     fw, fw, fh, fh, str(note or ""), str(note or ""), int(row["id"])),
                )
                conn.commit()
            return int(row["id"])
        cur = conn.execute(
            "INSERT INTO recognition_events (created_at, video_key, video_name, t, player, tile,"
            " action, source, confidence, box, frame_w, frame_h, note, version)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (_now(), vkey, p.name, at, player, tile, str(action), str(source),
             float(confidence), box_text, fw, fh, str(note or ""), LEARNING_VERSION),
        )
        conn.commit()
        return int(cur.lastrowid or 0)


def save_recognition_rows(
    video_path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    frame_size: Optional[Sequence[int]] = None,
    learning_dir: Optional[str | Path] = None,
) -> list[int]:
    """把牌桌记忆里的已确认行批量保存成识别事件。返回新保存/更新的 id 列表。"""
    ids: list[int] = []
    for row in rows or ():
        if not isinstance(row, Mapping):
            continue
        tile = str(row.get("tile") or "")
        if not tile or tile == "?" or row.get("tentative") or row.get("predeal"):
            continue
        if row.get("meld") or row.get("meld_id"):
            continue   # 副露单独记录，不算打出的牌
        if not (row.get("confirmed") or row.get("user")):
            continue
        zone = str(row.get("zone") or "")
        player = zone if (zone in ("我", "下家", "对家", "上家") and not row.get("zone_uncertain")) else "?"
        source = str(row.get("zone_source") or ("user" if row.get("user") else "auto"))
        if player == "?" and row.get("origin_zone") and not row.get("zone_uncertain"):
            player = str(row.get("origin_zone"))
            source = "origin"
        rid = save_recognition_event(
            video_path,
            float(row.get("first_t") if row.get("first_t") is not None else 0.0),
            tile,
            player=player,
            action="discard",
            source=source,
            confidence=float(row.get("conf") or 0.0),
            box=row.get("box"),
            frame_size=frame_size,
            learning_dir=learning_dir,
        )
        if rid:
            ids.append(rid)
    return ids


def list_recognition_events(
    video_path: str | Path,
    t_max: Optional[float] = None,
    t_min: Optional[float] = None,
    learning_dir: Optional[str | Path] = None,
    max_id: Optional[int] = None,
) -> list[dict[str, Any]]:
    """读取本视频已保存的识别事件（按时间排序），供分析直接使用。

    ``max_id`` 给定时只取 id ≤ max_id 的记录（回放只使用开启“已保存结果”时已有的数据，
    之后实时识别新写入的记录不会混进回放）。
    """
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return []
    vkey = video_key(video_path)
    clauses = ["video_key = ?", "version >= ?"]
    params: list[Any] = [vkey, LEARNING_VERSION]
    if t_max is not None:
        clauses.append("t <= ?")
        params.append(float(t_max) + 1e-9)
    if t_min is not None:
        clauses.append("t >= ?")
        params.append(float(t_min))
    if max_id is not None:
        clauses.append("id <= ?")
        params.append(int(max_id))
    sql = (
        "SELECT id, created_at, t, player, tile, action, source, confidence, box, frame_w, frame_h, note"
        " FROM recognition_events WHERE " + " AND ".join(clauses) + " ORDER BY t, id"
    )
    with closing(connect(db)) as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["t"] = round(float(item.get("t") or 0.0), 3)
        item["confidence"] = float(item.get("confidence") or 0.0)
        box = item.get("box")
        try:
            item["box"] = json.loads(box) if isinstance(box, str) and box else None
        except Exception:
            item["box"] = None
        out.append(item)
    return out


def update_recognition_event_player(
    event_id: int,
    player: str,
    source: str = "user",
    learning_dir: Optional[str | Path] = None,
) -> bool:
    """用户给“归属未知（?）”的已保存事件补上是谁打的。返回是否更新成功。"""
    if player not in ("我", "下家", "对家", "上家"):
        return False
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return False
    with closing(connect(db)) as conn:
        cur = conn.execute(
            "UPDATE recognition_events SET player = ?, source = ? WHERE id = ? AND version >= ?",
            (str(player), str(source), int(event_id), LEARNING_VERSION),
        )
        conn.commit()
        return bool(cur.rowcount)


def update_recognition_event(
    event_id: int,
    tile: Optional[str] = None,
    player: Optional[str] = None,
    source: str = "user",
    learning_dir: Optional[str | Path] = None,
) -> bool:
    """用户纠正已保存的识别事件（改牌名 / 改归属）。返回是否更新成功。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return False
    sets: list[str] = []
    params: list[Any] = []
    if tile is not None and str(tile).strip():
        sets.append("tile = ?")
        params.append(str(tile).strip())
    if player is not None and player in ("我", "下家", "对家", "上家", "?"):
        sets.append("player = ?")
        params.append(str(player))
    if not sets:
        return False
    sets.append("source = ?")
    params.append(str(source))
    params.append(int(event_id))
    with closing(connect(db)) as conn:
        cur = conn.execute(
            f"UPDATE recognition_events SET {', '.join(sets)} WHERE id = ? AND version >= ?",
            (*params, LEARNING_VERSION),
        )
        conn.commit()
        return bool(cur.rowcount)


def delete_recognition_events_near(
    video_path: str | Path,
    t: float,
    tile: Optional[str] = None,
    tol: float = 3.0,
    learning_dir: Optional[str | Path] = None,
) -> int:
    """删除时间 ``t`` 附近（±``tol`` 秒）的已保存识别事件；给了 ``tile`` 只删同牌名。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return 0
    vkey = video_key(video_path)
    clauses = ["video_key = ?", "version >= ?", "ABS(t - ?) <= ?"]
    params: list[Any] = [vkey, LEARNING_VERSION, float(t), float(tol)]
    if tile:
        clauses.append("tile = ?")
        params.append(str(tile))
    with closing(connect(db)) as conn:
        cur = conn.execute(
            "DELETE FROM recognition_events WHERE " + " AND ".join(clauses), tuple(params)
        )
        conn.commit()
        return int(cur.rowcount or 0)


def delete_recognition_event(event_id: int, learning_dir: Optional[str | Path] = None) -> int:
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return 0
    with closing(connect(db)) as conn:
        cur = conn.execute("DELETE FROM recognition_events WHERE id = ?", (int(event_id),))
        conn.commit()
        return int(cur.rowcount or 0)


def clear_recognition_events(
    video_path: str | Path,
    learning_dir: Optional[str | Path] = None,
) -> int:
    """清空本视频保存的识别事件（下次需要重新识别）。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return 0
    vkey = video_key(video_path)
    with closing(connect(db)) as conn:
        cur = conn.execute("DELETE FROM recognition_events WHERE video_key = ?", (vkey,))
        conn.commit()
        return int(cur.rowcount or 0)


def save_hand_snapshot(
    video_path: str | Path,
    t: float,
    tiles: Sequence[str],
    conf: float = 0.0,
    melds: Optional[Sequence[Mapping[str, Any]]] = None,
    learning_dir: Optional[str | Path] = None,
    dedupe_window: float = 60.0,
) -> int:
    """保存本家手牌快照（识别到手牌就按秒保存，后续可直接回放）。返回记录 id，重复/空手牌返回 0。

    同一手牌签名（牌 + 副露完全一致）在 ``dedupe_window`` 秒内重复保存会去重（默认 60 秒），
    超过窗口再存一条；手牌变化时立即保存新快照。
    """
    clean = [str(x) for x in (tiles or []) if str(x or "").strip()]
    if not clean:
        return 0
    p = Path(video_path)
    ldir = resolve_dir(learning_dir)
    db = str(ldir / DB_NAME)
    vkey = video_key(p)
    at = float(t)
    melds_text = json.dumps(list(melds or []), ensure_ascii=False)
    with closing(connect(db)) as conn:
        last = conn.execute(
            "SELECT id, t, tiles, melds FROM hand_snapshots WHERE video_key = ? AND version >= ?"
            " ORDER BY t DESC, id DESC LIMIT 1",
            (vkey, LEARNING_VERSION),
        ).fetchone()
        if last is not None and str(last["tiles"]) == " ".join(clean) and str(last["melds"] or "[]") == melds_text:
            gap = at - float(last["t"] or 0.0)
            if dedupe_window <= 0 or gap < float(dedupe_window):
                return 0
        cur = conn.execute(
            "INSERT INTO hand_snapshots (created_at, video_key, video_name, t, tiles, conf, melds, version)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (_now(), vkey, p.name, at, " ".join(clean), float(conf), melds_text, LEARNING_VERSION),
        )
        conn.commit()
        return int(cur.lastrowid or 0)


def latest_hand_snapshot(
    video_path: str | Path,
    t_max: Optional[float] = None,
    max_age: Optional[float] = None,
    learning_dir: Optional[str | Path] = None,
    max_id: Optional[int] = None,
) -> Optional[dict[str, Any]]:
    """取 ``t_max`` 之前最近的一条手牌快照；``max_age`` 限制与 ``t_max`` 的最大时间差，
    ``max_id`` 给定时只取 id ≤ max_id 的记录（回放截止线）。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return None
    vkey = video_key(video_path)
    clauses = ["video_key = ?", "version >= ?"]
    params: list[Any] = [vkey, LEARNING_VERSION]
    if t_max is not None:
        clauses.append("t <= ?")
        params.append(float(t_max) + 1e-9)
    if max_id is not None:
        clauses.append("id <= ?")
        params.append(int(max_id))
    sql = (
        "SELECT id, t, tiles, conf, melds FROM hand_snapshots WHERE " + " AND ".join(clauses)
        + " ORDER BY t DESC, id DESC LIMIT 1"
    )
    with closing(connect(db)) as conn:
        row = conn.execute(sql, tuple(params)).fetchone()
    if row is None:
        return None
    if max_age is not None and t_max is not None and abs(float(t_max) - float(row["t"])) > float(max_age):
        return None
    try:
        melds = json.loads(row["melds"] or "[]")
    except Exception:
        melds = []
    return {
        "id": int(row["id"]), "t": float(row["t"]),
        "tiles": [x for x in str(row["tiles"] or "").split() if x],
        "conf": float(row["conf"] or 0.0), "melds": melds,
    }


def clear_recognition_data(
    video_path: str | Path,
    learning_dir: Optional[str | Path] = None,
) -> dict[str, int]:
    """清空本视频保存的识别事件与手牌快照（用于“重新识别”）。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return {"events": 0, "hand_snapshots": 0}
    vkey = video_key(video_path)
    with closing(connect(db)) as conn:
        e = conn.execute("DELETE FROM recognition_events WHERE video_key = ?", (vkey,))
        h = conn.execute("DELETE FROM hand_snapshots WHERE video_key = ?", (vkey,))
        conn.commit()
    return {"events": int(e.rowcount or 0), "hand_snapshots": int(h.rowcount or 0)}


def recognition_summary(
    video_path: str | Path,
    learning_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """本视频保存的识别数据概况：事件数、归属未知数、手牌快照数、时间范围。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    empty = {"events": 0, "known": 0, "unknown": 0, "hand_snapshots": 0,
             "t_min": None, "t_max": None, "last_event_t": None, "last_hand_t": None}
    if not db.exists():
        return empty
    vkey = video_key(video_path)
    with closing(connect(db)) as conn:
        ev = conn.execute(
            "SELECT COUNT(*) AS n, SUM(CASE WHEN player = '?' OR player = '' THEN 1 ELSE 0 END) AS u,"
            " MIN(t) AS t0, MAX(t) AS t1 FROM recognition_events WHERE video_key = ? AND version >= ?",
            (vkey, LEARNING_VERSION),
        ).fetchone()
        hs = conn.execute(
            "SELECT COUNT(*) AS n, MAX(t) AS t1 FROM hand_snapshots WHERE video_key = ? AND version >= ?",
            (vkey, LEARNING_VERSION),
        ).fetchone()
    n = int(ev["n"] or 0)
    u = int(ev["u"] or 0)
    return {
        "events": n, "known": n - u, "unknown": u,
        "hand_snapshots": int(hs["n"] or 0),
        "t_min": float(ev["t0"]) if ev["t0"] is not None else None,
        "t_max": float(ev["t1"]) if ev["t1"] is not None else None,
        "last_event_t": float(ev["t1"]) if ev["t1"] is not None else None,
        "last_hand_t": float(hs["t1"]) if hs["t1"] is not None else None,
    }


def get_recognition_event(
    event_id: int, learning_dir: Optional[str | Path] = None
) -> Optional[dict[str, Any]]:
    """按 id 取一条已保存的识别事件（供“点框纠正已保存结果”写回时定位记录）。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return None
    try:
        with closing(connect(db)) as conn:
            r = conn.execute(
                "SELECT id, created_at, t, player, tile, action, source, confidence, box, frame_w, frame_h, note"
                " FROM recognition_events WHERE id = ? AND version >= ?",
                (int(event_id), LEARNING_VERSION),
            ).fetchone()
    except Exception:
        return None
    if r is None:
        return None
    item = dict(r)
    item["t"] = round(float(item.get("t") or 0.0), 3)
    item["confidence"] = float(item.get("confidence") or 0.0)
    try:
        item["box"] = json.loads(item["box"]) if isinstance(item.get("box"), str) and item.get("box") else None
    except Exception:
        item["box"] = None
    return item


def saved_max_ids(
    video_path: str | Path, learning_dir: Optional[str | Path] = None
) -> tuple[int, int]:
    """本视频已保存识别数据（事件、手牌快照）的最大 id。

    开启“回放已保存结果”时把它作为截止线：之后实时识别新写入的记录不会反过来把当前时段切成回放。
    """
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return (0, 0)
    vkey = video_key(video_path)
    try:
        with closing(connect(db)) as conn:
            ev = conn.execute(
                "SELECT COALESCE(MAX(id), 0) AS mx FROM recognition_events"
                " WHERE video_key = ? AND version >= ?",
                (vkey, LEARNING_VERSION),
            ).fetchone()
            hs = conn.execute(
                "SELECT COALESCE(MAX(id), 0) AS mx FROM hand_snapshots"
                " WHERE video_key = ? AND version >= ?",
                (vkey, LEARNING_VERSION),
            ).fetchone()
    except Exception:
        return (0, 0)
    return (int(ev["mx"] or 0), int(hs["mx"] or 0))


def saved_near(
    video_path: str | Path,
    t: float,
    tol: float = 5.0,
    learning_dir: Optional[str | Path] = None,
    event_max_id: Optional[int] = None,
    hand_max_id: Optional[int] = None,
) -> dict[str, Any]:
    """当前时间点 ±``tol`` 秒内是否有已保存的识别事件/手牌快照（按时段混合回放的判定依据）。

    - ``any``：±tol 秒内存在保存的记录；
    - ``has_before``：当前时点之前已经有保存的数据。回放是因果的（只用 t 之前的记录），
      附近只有“未来”的记录时不能切成回放，否则当前时点会空白，应继续实时识别。
    """
    empty = {"events": 0, "hand_snapshots": 0, "any": False, "has_before": False}
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return empty
    vkey = video_key(video_path)
    at = float(t)
    window = abs(float(tol))
    try:
        with closing(connect(db)) as conn:
            def _counts(table: str, max_id: Optional[int]) -> tuple[int, int]:
                clauses = ["video_key = ?", "version >= ?"]
                params: list[Any] = [vkey, LEARNING_VERSION]
                if max_id is not None:
                    clauses.append("id <= ?")
                    params.append(int(max_id))
                sql = (
                    "SELECT"
                    " COALESCE(SUM(CASE WHEN ABS(t - ?) <= ? THEN 1 ELSE 0 END), 0) AS near_n,"
                    " COALESCE(SUM(CASE WHEN t <= ? THEN 1 ELSE 0 END), 0) AS before_n"
                    f" FROM {table} WHERE " + " AND ".join(clauses)
                )
                row = conn.execute(sql, (at, window, at + 1e-9, *params)).fetchone()
                return int(row["near_n"] or 0), int(row["before_n"] or 0)

            ev_near, ev_before = _counts("recognition_events", event_max_id)
            hs_near, hs_before = _counts("hand_snapshots", hand_max_id)
    except Exception:
        return empty
    return {
        "events": ev_near,
        "hand_snapshots": hs_near,
        "any": bool(ev_near or hs_near),
        "has_before": bool(ev_before or hs_before),
    }


# ---------------------------------------------------------------------------
# 手动框选标注（annotations）：用户亲手教“这是什么牌 / 这不是牌”
# ---------------------------------------------------------------------------
# 与 corrections 分开：annotations 的语义是“我教的牌/情形”，不做 6 秒时间窗，
# 按“分类模型概率特征”相似度在后续帧复核，只改牌名和“是不是牌”，不改“谁打的”。


def record_annotation(
    video_path: str | Path,
    t: float,
    bbox: Any,
    tile: str = "",
    zone: str = "",
    kind: str = "tile",
    context: str = "normal",
    frame: Any = None,
    learning_dir: Optional[str | Path] = None,
    note: str = "",
) -> dict[str, Any]:
    """保存一条手动框选标注（正样本：牌名；负样本：不是牌），并保存裁剪图。"""
    p = Path(video_path)
    ldir = resolve_dir(learning_dir)
    db = str(ldir / DB_NAME)
    crops = ldir / "crops"
    vkey = video_key(p)
    box = _parse_box(bbox)
    kind = "non_tile" if str(kind) == "non_tile" else "tile"
    tile = "" if kind == "non_tile" else str(tile or "")
    zone = str(zone or "")
    if zone not in ("我", "下家", "对家", "上家"):
        zone = ""
    context = str(context or "normal")
    if context not in ANNOTATION_CONTEXTS:
        context = "normal"
    crop_path = ""
    if frame is not None and box is not None:
        crop = crop_box(frame, box)
        crop_path = _save_crop(crops, vkey, t, tile or NON_TILE_LABEL, crop)
    with closing(connect(db)) as conn:
        cur = conn.execute(
            "INSERT INTO annotations (created_at, video_key, video_name, t, bbox, tile, zone, kind,"
            " crop_path, context, note, version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (_now(), vkey, p.name, float(t),
             json.dumps(box, ensure_ascii=False) if box else "",
             tile, zone, kind, crop_path, context, str(note or ""), LEARNING_VERSION),
        )
        conn.commit()
        ann_id = int(cur.lastrowid) if cur.lastrowid is not None else 0
    return {"id": ann_id, "crop_path": crop_path, "video_key": vkey, "tile": tile,
            "zone": zone, "kind": kind, "context": context}


def list_annotations(
    video_path: str | Path,
    learning_dir: Optional[str | Path] = None,
    *,
    kind: Optional[str] = None,
    context: Optional[str] = None,
) -> list[dict[str, Any]]:
    """列出本视频的手动框选标注（新的在前），供 HUD 展示/逐条撤销。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return []
    vkey = video_key(video_path)
    sql = ("SELECT id, created_at, t, bbox, tile, zone, kind, crop_path, context, note"
           " FROM annotations WHERE video_key = ? AND version >= ?")
    args: list[Any] = [vkey, LEARNING_VERSION]
    if kind:
        sql += " AND kind = ?"
        args.append(str(kind))
    if context:
        sql += " AND context = ?"
        args.append(str(context))
    sql += " ORDER BY t DESC, id DESC"
    try:
        with closing(connect(db)) as conn:
            rows = conn.execute(sql, tuple(args)).fetchall()
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for r in rows:
        out.append({
            "id": int(r["id"]), "t": float(r["t"] or 0.0), "bbox": _parse_box(r["bbox"]),
            "tile": str(r["tile"] or ""), "zone": str(r["zone"] or ""), "kind": str(r["kind"] or "tile"),
            "crop_path": str(r["crop_path"] or ""), "context": str(r["context"] or "normal"),
            "context_label": ANNOTATION_CONTEXT_LABELS.get(str(r["context"] or "normal"), "正常"),
            "note": str(r["note"] or ""), "created_at": str(r["created_at"] or ""),
        })
    return out


def delete_annotation(annotation_id: int, learning_dir: Optional[str | Path] = None) -> bool:
    """撤销一条手动标注（同时删掉它的裁剪图）；不影响其他数据。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return False
    try:
        with closing(connect(db)) as conn:
            row = conn.execute(
                "SELECT id, crop_path FROM annotations WHERE id = ?", (int(annotation_id),)
            ).fetchone()
            if row is None:
                return False
            conn.execute("DELETE FROM annotations WHERE id = ?", (int(annotation_id),))
            conn.commit()
        crop = str(row["crop_path"] or "")
        if crop:
            with contextlib.suppress(Exception):
                Path(crop).unlink(missing_ok=True)
        return True
    except Exception:
        return False


def annotations_count(
    video_path: Optional[str | Path] = None, learning_dir: Optional[str | Path] = None
) -> int:
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return 0
    try:
        with closing(connect(db)) as conn:
            if video_path is None:
                row = conn.execute("SELECT COUNT(*) AS n FROM annotations WHERE version >= ?",
                                   (LEARNING_VERSION,)).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) AS n FROM annotations WHERE video_key = ? AND version >= ?",
                    (video_key(video_path), LEARNING_VERSION),
                ).fetchone()
        return int(row["n"] or 0)
    except Exception:
        return 0


def _default_annotation_embedding(crop: Any) -> Optional[np.ndarray]:
    """没有分类模型时的兜底特征：24×24 颜色布局（去均值归一化）+ 8×8 梯度方向直方图，L2 归一化。"""
    if crop is None or cv2 is None or getattr(crop, "size", 0) == 0:
        return None
    try:
        img = cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA)
        arr = img[:, :, ::-1].astype(np.float32) / 255.0
        arr = arr - arr.mean(axis=(0, 1), keepdims=True)
        arr = arr / (arr.std(axis=(0, 1), keepdims=True) + 1e-3)
        color = arr.reshape(-1)
        color = color / (float(np.linalg.norm(color)) + 1e-6)
        shape = appearance_descriptor(crop)
        if shape is None:
            return color.astype(np.float32)
        vec = np.concatenate([color, shape.astype(np.float32)])
        n = float(np.linalg.norm(vec))
        return (vec / n).astype(np.float32) if n > 0 else None
    except Exception:
        return None


class AnnotationLearner:
    """“我手动框、系统学”：用分类模型概率特征（或兜底特征）比对用户教过的牌/非牌。"""

    def __init__(
        self,
        learning_dir: Optional[str | Path] = None,
        embed_fn: Optional[Callable[[Any], Optional[np.ndarray]]] = None,
        min_score: Optional[float] = None,
        other_min_score: Optional[float] = None,
    ) -> None:
        self.learning_dir = resolve_dir(learning_dir)
        self.db_path = self.learning_dir / DB_NAME
        self.embed_fn = embed_fn
        self.min_score = float(ANNOTATION_MIN_SCORE if min_score is None else min_score)
        self.other_min_score = float(ANNOTATION_MIN_SCORE_OTHER if other_min_score is None else other_min_score)
        self._lock = threading.Lock()
        self._sig: Optional[tuple[int, int, int]] = None
        self._items: list[dict[str, Any]] = []

    def _signature(self) -> tuple[int, int, int]:
        if not self.db_path.exists():
            return (0, 0, 0)
        try:
            with closing(connect(self.db_path)) as conn:
                row = conn.execute(
                    "SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS mx FROM annotations WHERE version >= ?",
                    (LEARNING_VERSION,),
                ).fetchone()
            return (int(row["n"]), int(row["mx"]), int(self.db_path.stat().st_mtime))
        except Exception:
            return (0, 0, 0)

    def _vector(self, crop: Any) -> Optional[np.ndarray]:
        if crop is None:
            return None
        if self.embed_fn is not None:
            try:
                vec = self.embed_fn(crop)
            except Exception:
                vec = None
            if vec is not None:
                v = np.asarray(vec, dtype=np.float32).reshape(-1)
                n = float(np.linalg.norm(v))
                if n > 1e-6:
                    return v / n
        return _default_annotation_embedding(crop)

    def _ensure_loaded(self) -> None:
        sig = self._signature()
        with self._lock:
            if sig == self._sig:
                return
        items: list[dict[str, Any]] = []
        if sig[0] and cv2 is not None:
            try:
                with closing(connect(self.db_path)) as conn:
                    rows = conn.execute(
                        "SELECT id, video_key, t, bbox, tile, zone, kind, crop_path, context"
                        " FROM annotations WHERE version >= ? ORDER BY id",
                        (LEARNING_VERSION,),
                    ).fetchall()
            except Exception:
                rows = []
            for r in rows:
                path = Path(str(r["crop_path"] or ""))
                if not path.exists():
                    continue
                try:
                    buf = np.fromfile(str(path), dtype=np.uint8)
                    crop = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                except Exception:
                    crop = None
                if crop is None:
                    continue
                kind = str(r["kind"] or "tile")
                vec = appearance_descriptor(crop) if kind == "non_tile" else self._vector(crop)
                if vec is None:
                    continue
                items.append({
                    "id": int(r["id"]), "video_key": str(r["video_key"] or ""), "t": float(r["t"] or 0.0),
                    "bbox": _parse_box(r["bbox"]), "label": str(r["tile"] or ""), "zone": str(r["zone"] or ""),
                    "kind": kind, "context": str(r["context"] or "normal"), "vec": vec,
                })
        with self._lock:
            self._items = items
            self._sig = sig

    def count(self, kind: Optional[str] = None) -> int:
        self._ensure_loaded()
        with self._lock:
            if kind is None:
                return len(self._items)
            return sum(1 for e in self._items if e["kind"] == kind)

    def near_annotation(self, box: Any, video_key: Optional[str] = None, dist: float = 1.5) -> bool:
        """框附近（≤dist 张牌）有没有本视频教过的标注位置（决定要不要做样本复核）。"""
        self._ensure_loaded()
        b = _parse_box(box)
        if b is None:
            return False
        with self._lock:
            items = list(self._items)
        for e in items:
            if video_key and e["video_key"] and e["video_key"] != video_key:
                continue
            eb = e.get("bbox")
            if eb is None:
                continue
            if _tile_distance(b, eb) <= dist:
                return True
        return False

    def match(
        self,
        crop: Any,
        video_key: Optional[str] = None,
        *,
        kind: str = "tile",
        allowed: Optional[set[str]] = None,
        context: Optional[str] = None,
        min_score: Optional[float] = None,
        other_min_score: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """返回最相似的一条标注 ``{id, label, score, context, same_video, kind}``；不够像返回 None。"""
        self._ensure_loaded()
        with self._lock:
            items = [e for e in self._items if e["kind"] == kind]
        if not items or crop is None or cv2 is None:
            return None
        if kind == "non_tile":
            vec = appearance_descriptor(crop)
            base_same = ANNOTATION_MIN_SCORE_NONTILE if min_score is None else float(min_score)
            base_other = ANNOTATION_MIN_SCORE_NONTILE_OTHER if other_min_score is None else float(other_min_score)
        else:
            vec = self._vector(crop)
            base_same = self.min_score if min_score is None else float(min_score)
            base_other = self.other_min_score if other_min_score is None else float(other_min_score)
        if vec is None:
            return None
        best: Optional[dict[str, Any]] = None
        best_score = -2.0
        for e in items:
            if kind == "tile":
                label = str(e["label"] or "")
                if not label or (allowed is not None and label not in allowed):
                    continue
            score = float(np.dot(vec, e["vec"]))
            if context and e["context"] == context:
                score += 0.02   # 同情形（碰撞后/斜牌/被遮挡）的样本优先一点
            if score > best_score:
                best, best_score = e, score
        if best is None:
            return None
        same_video = bool(video_key) and best["video_key"] == str(video_key)
        threshold = base_same if same_video else base_other
        if best_score < threshold:
            return None
        return {
            "id": best["id"], "label": best["label"], "score": round(best_score, 4),
            "context": best["context"], "same_video": same_video, "kind": kind,
        }


def _tile_distance(a: Sequence[float], b: Sequence[float]) -> float:
    acx, acy = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    bcx, bcy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    aw, ah = max(1.0, a[2] - a[0]), max(1.0, a[3] - a[1])
    bw, bh = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
    return max(abs(acx - bcx) / max(aw, bw), abs(acy - bcy) / max(ah, bh))


def apply_annotation_overrides(
    result: dict[str, Any],
    frame: Any,
    video_path: str | Path,
    rules: Optional[Mapping[str, Any]] = None,
    learning_dir: Optional[str | Path] = None,
    learner: Optional[AnnotationLearner] = None,
    embed_fn: Optional[Callable[[Any], Optional[np.ndarray]]] = None,
    min_conf: float = 0.55,
    boxes: Optional[Sequence[Sequence[float]]] = None,
    collision_boxes: Optional[Sequence[Sequence[float]]] = None,
) -> int:
    """用“我教过的牌”复核一帧的桌面牌行（原地修改 ``result["table"]``），返回改写的行数。

    只复核需要看的行：置信度低、碰撞区/待确认、或者位置就在教过的样本附近；命中就改牌名并注明
    ``learned_source="annotation"``（HUD 显示“按你教过的样本”）。样本只改牌名和“是不是牌”，
    不改“谁打的”。``boxes`` 给定时只复核这些框；``collision_boxes`` 给出碰撞区里轨迹的框，
    这些行优先用“碰撞后”样本复核。
    """
    if not isinstance(result, dict) or frame is None:
        return 0
    rows = result.get("table") or []
    if not rows:
        return 0
    learner = learner or AnnotationLearner(learning_dir, embed_fn=embed_fn)
    if learner.count() == 0:
        return 0
    allowed: Optional[set[str]] = None
    if rules is not None:
        with contextlib.suppress(Exception):
            from .rules import get_tile_spec

            allowed = set(get_tile_spec(rules).tiles)
    vkey = video_key(video_path)
    changed = 0
    box_filter: Optional[list[list[float]]] = None
    if boxes:
        box_filter = [b for b in (_parse_box(x) for x in boxes) if b is not None]
    coll_boxes: list[list[float]] = []
    if collision_boxes:
        coll_boxes = [b for b in (_parse_box(x) for x in collision_boxes) if b is not None]

    def _in_filter(box: Any) -> bool:
        if box_filter is None:
            return True
        b = _parse_box(box)
        if b is None:
            return False
        return any(_tile_distance(b, f) <= 0.6 for f in box_filter)

    def _in_collision(box: Any) -> bool:
        b = _parse_box(box)
        if b is None:
            return False
        return any(_tile_distance(b, f) <= 0.6 for f in coll_boxes)

    for row in rows:
        if not isinstance(row, Mapping) or row.get("learned"):
            continue
        box = row.get("box")
        if not _in_filter(box):
            continue
        collision = bool(row.get("collision") or row.get("zone_uncertain") or _in_collision(box))
        low_conf = float(row.get("conf") or 0.0) < min_conf
        near = learner.near_annotation(box, vkey)
        if not (collision or low_conf or near):
            continue
        crop = crop_box(frame, box)
        if crop is None:
            continue
        context = "collision" if collision else None
        # 先看是不是教过的“不是牌”
        nt = learner.match(crop, vkey, kind="non_tile")
        if nt is not None:
            row["non_tile"] = True
            row["non_tile_score"] = nt["score"]
            row["non_tile_from"] = nt["id"]
            row["learned"] = True
            row["learned_source"] = "annotation"
            row["learned_note"] = "按你教过的样本（不是牌）"
            changed += 1
            continue
        m = learner.match(crop, vkey, kind="tile", allowed=allowed, context=context)
        if m is None:
            continue
        new_tile = str(m["label"] or "")
        if not new_tile or new_tile == str(row.get("tile") or ""):
            continue
        row["model_tile"] = str(row.get("tile") or "")
        row["tile"] = new_tile
        row["learned"] = True
        row["learned_source"] = "annotation"
        row["learned_note"] = "按你教过的样本"
        changed += 1
    if changed:
        result["learned_applied"] = int(result.get("learned_applied") or 0) + changed
        result["learned_annotation"] = int(result.get("learned_annotation") or 0) + changed
    return changed
