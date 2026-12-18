# -*- coding: utf-8 -*-
"""用户纠正与自我学习（纠正记忆 + 样本学习 + 动作标记）。

用户需求：识别认错的牌（例如把北风认成南风）、谁打出的牌、碰/吃/杠等动作，
可以由用户纠正/标记，并且系统要“记住”、以后自动应用并越用越准。

本模块提供三层记忆，全部落在本地 SQLite + 图片样本目录（默认 ``data/learning/``，
可用 ``learning_dir`` 参数或环境变量 ``MAHJONG_LEARNING_DIR`` 覆盖）：

1. **纠正记忆**（表 ``corrections``）
   - ``hand``：某一时间点的整手牌纠正（预测序列 → 正确序列）；
   - ``table`` / ``table_hide``：桌面单张牌纠正（改牌名、改归属玩家）或忽略误检；
   - ``hand_tile`` / ``table`` 带 ``crop_path``：纠正时保存的牌面裁剪样本。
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

import copy
import hashlib
import json
import os
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

try:  # 与 video.py 一致：OpenCV 延迟/可选导入
    import cv2  # type: ignore
except Exception:  # pragma: no cover - 取决于本机环境
    cv2 = None  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEARNING_DIR = PROJECT_ROOT / "data" / "learning"
DB_NAME = "corrections.db"

# 样本学习参数（阈值偏保守，避免误覆盖模型结果）
EXEMPLAR_SIZE = 40
EXEMPLAR_MIN_SCORE = 0.88
EXEMPLAR_MARGIN = 0.02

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
        note TEXT NOT NULL DEFAULT ''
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
        note TEXT NOT NULL DEFAULT ''
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_corr_video_t ON corrections(video_key, t)",
    "CREATE INDEX IF NOT EXISTS idx_marks_video_t ON marks(video_key, t)",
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


def init_schema(conn: sqlite3.Connection) -> None:
    for stmt in _SCHEMA:
        conn.execute(stmt)
    conn.commit()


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
            " bbox, predicted, corrected, crop_path, note) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (_now(), vkey, p.name, float(t), "hand", "", "", "",
             " ".join(pred), " ".join(corr), "", "手牌整手纠正"),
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
                    " prev_zone, bbox, predicted, corrected, crop_path, note)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (_now(), vkey, p.name, float(t), "hand_tile", "", "",
                     json.dumps(list(boxes[i]), ensure_ascii=False), a, b, crop_path, "手牌样本"),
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
            if delete:
                kind, corrected, note = "table_hide", "", "忽略误检"
            else:
                if not tile or (tile == pred and zone == prev_zone):
                    continue
                kind, corrected, note = "table", tile, "桌面牌纠正"
            crop_path = ""
            if not delete and tile != pred and frame is not None and box is not None:
                crop = crop_box(frame, box)
                crop_path = _save_crop(crops, vkey, t, tile, crop)
                if crop_path:
                    samples += 1
            cur = conn.execute(
                "INSERT INTO corrections (created_at, video_key, video_name, t, kind, zone, prev_zone,"
                " bbox, predicted, corrected, crop_path, note) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (_now(), vkey, p.name, float(t), kind, zone, prev_zone,
                 json.dumps(box, ensure_ascii=False) if box else "", pred, corrected,
                 crop_path, note),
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
                " AND t BETWEEN ? AND ? ORDER BY id",
                (vkey, at - max_window, at + max_window),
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
) -> Optional[dict[str, Any]]:
    """按“首次出现时间 + 位置”查本视频已保存的桌面牌纠正，用于回放/跳转后恢复轨迹级纠正。

    只匹配首次出现前后 ``time_tol`` 秒内、位置几乎重合的记录：纠正记录的 ``t`` 是用户点击的
    时间，通常紧跟在牌出现之后；放宽到几十秒会把上一局/另一张牌的纠正误套到新牌上。
    """
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return None
    box = _parse_box(first_box)
    if box is None:
        return None
    vkey = video_key(video_path)
    bcx, bcy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    bw, bh = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
    try:
        with closing(connect(db)) as conn:
            rows = conn.execute(
                "SELECT id, t, kind, zone, bbox, corrected FROM corrections"
                " WHERE video_key = ? AND kind IN ('table','table_hide') AND t BETWEEN ? AND ?"
                " ORDER BY id DESC",
                (vkey, float(first_t) - float(time_tol), float(first_t) + float(time_tol)),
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
        if abs(rcx - bcx) <= 0.6 * bw and abs(rcy - bcy) <= 0.6 * bh:
            dist = abs(rcx - bcx) / bw + abs(rcy - bcy) / bh + abs(float(r["t"]) - float(first_t)) * 0.01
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

    def _signature(self) -> tuple[int, int, int]:
        if not self.db_path.exists():
            return (0, 0, 0)
        try:
            with closing(connect(self.db_path)) as conn:
                row = conn.execute(
                    "SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS mx FROM corrections"
                    " WHERE crop_path <> '' AND corrected <> ''"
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
        if sig[0] and cv2 is not None:
            try:
                with closing(connect(self.db_path)) as conn:
                    rows = conn.execute(
                        "SELECT kind, corrected, crop_path FROM corrections"
                        " WHERE crop_path <> '' AND corrected <> '' ORDER BY id"
                    ).fetchall()
            except Exception:
                rows = []
            for r in rows:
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
                vec = tile_descriptor(crop)
                if vec is None:
                    continue
                scope = "hand" if r["kind"] == "hand_tile" else "table"
                exemplars.append({"label": str(r["corrected"]), "scope": scope, "vec": vec})
        with self._lock:
            self._exemplars = exemplars
            self._sig = sig

    def count(self, scope: Optional[str] = None) -> int:
        self._ensure_loaded()
        with self._lock:
            if scope is None:
                return len(self._exemplars)
            return sum(1 for e in self._exemplars if e["scope"] == scope)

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
            " from_player, note) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (_now(), vkey, p.name, float(t), str(player), str(action), str(tile or ""),
             json.dumps([str(x) for x in (tiles or [])], ensure_ascii=False),
             str(from_player or ""), note),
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
    """本视频的学习库统计：纠正条数、样本数、动作标记数。"""
    ldir = resolve_dir(learning_dir)
    db = ldir / DB_NAME
    if not db.exists():
        return {"corrections": 0, "samples": 0, "marks": 0}
    vkey = video_key(video_path)
    with closing(connect(db)) as conn:
        c = conn.execute(
            "SELECT SUM(CASE WHEN kind IN ('hand','table','table_hide') THEN 1 ELSE 0 END) AS n,"
            " SUM(CASE WHEN crop_path <> '' THEN 1 ELSE 0 END) AS s"
            " FROM corrections WHERE video_key = ?",
            (vkey,),
        ).fetchone()
        m = conn.execute("SELECT COUNT(*) AS n FROM marks WHERE video_key = ?", (vkey,)).fetchone()
    return {
        "corrections": int(c["n"] or 0),
        "samples": int(c["s"] or 0),
        "marks": int(m["n"] or 0),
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
            "SELECT id, created_at, t, kind, zone, prev_zone, bbox, predicted, corrected, crop_path, note"
            " FROM corrections WHERE video_key = ? ORDER BY t, id",
            (vkey,),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["kind_label"] = _KIND_LABELS.get(str(item.get("kind") or ""), str(item.get("kind") or ""))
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
        pass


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
