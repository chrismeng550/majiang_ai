"""学习库核心：常量、SQLite schema/连接、几何与牌面裁剪/描述子工具。

由 ``mahjong/learning.py`` 纯等价拆分而来；只依赖标准库与 numpy/cv2。
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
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

def _tile_distance(a: Sequence[float], b: Sequence[float]) -> float:
    acx, acy = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    bcx, bcy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    aw, ah = max(1.0, a[2] - a[0]), max(1.0, a[3] - a[1])
    bw, bh = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
    return max(abs(acx - bcx) / max(aw, bw), abs(acy - bcy) / max(ah, bh))
