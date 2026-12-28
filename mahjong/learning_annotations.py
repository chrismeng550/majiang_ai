"""手动框选标注入库/查询与 ``AnnotationLearner`` / 标注覆盖。

由 ``mahjong/learning.py`` 纯等价拆分而来；仅依赖 ``learning_core``。
"""
from __future__ import annotations

import contextlib
import json
import threading
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence
import numpy as np
try:  # 与 video.py 一致：OpenCV 延迟/可选导入
    import cv2  # type: ignore
except Exception:  # pragma: no cover - 取决于本机环境
    cv2 = None  # type: ignore

from .learning_core import (
    DB_NAME,
    LEARNING_VERSION,
    ANNOTATION_CONTEXTS,
    ANNOTATION_CONTEXT_LABELS,
    ANNOTATION_MIN_SCORE,
    ANNOTATION_MIN_SCORE_OTHER,
    ANNOTATION_MIN_SCORE_NONTILE,
    ANNOTATION_MIN_SCORE_NONTILE_OTHER,
    NON_TILE_LABEL,
    _now,
    _parse_box,
    _save_crop,
    _tile_distance,
    resolve_dir,
    video_key,
    connect,
    crop_box,
    appearance_descriptor,
)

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
