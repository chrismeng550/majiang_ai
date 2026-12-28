"""用户纠错入库/回放、样本覆盖与 ``TileLearner``。

由 ``mahjong/learning.py`` 纯等价拆分而来；仅依赖 ``learning_core``。
"""
from __future__ import annotations

import copy
import json
import shutil
import sqlite3
import threading
from contextlib import closing
from datetime import datetime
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
    LEGACY_VERSION,
    MOVED_NOTE,
    NON_TILE_LABEL,
    NON_TILE_MIN_SCORE,
    NON_TILE_MIN_SCORE_OTHER,
    EXEMPLAR_MIN_SCORE,
    EXEMPLAR_MARGIN,
    EXEMPLAR_SIZE,
    _now,
    _parse_box,
    _save_crop,
    _delete_crop,
    resolve_dir,
    video_key,
    connect,
    crop_box,
    tile_descriptor,
    appearance_descriptor,
)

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
