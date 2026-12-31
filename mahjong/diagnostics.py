# -*- coding: utf-8 -*-
"""识别诊断模式：逐帧记录“原始检测 → 分类 Top3 → 追踪关联 → 归属 → 牌局事件”的中间结果。

设计约束（对应 v1.5 诊断模式专项）：

- **旁路记录**：只读取引擎/牌桌记忆已经算出来的结果，不参与任何判定，不改识别/追踪/事件结果；
- **独立目录**：JSONL 写到 ``<learning_dir>/diagnostics/``，不写 ``corrections.db``、不碰用户学习数据；
- **只在开启时运行**：会话没开诊断时识别线程不调用本模块，正常 HUD 的推理与播放不受影响；
- **可定位**：每个目标给出 15 个字段（det_id / track_id / bbox / quad / class_top3 / class_conf /
  motion_state / association_candidates / association_score / owner / owner_source / owner_conf /
  event_id / event_status），帧级记录状态变化（新轨迹 / 身份转移 / 碰撞 / 遮挡 / 重出现 / 事件绑定）
  以及“为什么没生成事件”。
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Iterable, Mapping, Optional, Sequence

DIAG_VERSION = 1
DIAG_SUBDIR = "diagnostics"
MAX_FRAMES_KEEP = 240

# 与 table_memory.ZONES 保持一致（这里独立定义避免循环导入）
PLAYERS = ("我", "下家", "对家", "上家")

# 归属来源 → 诊断里给用户看的“归属依据”
OWNER_SOURCE_LABELS = {
    "turn": "轮转推断",
    "hand": "手部轨迹（本家手牌少一张）",
    "origin": "手部轨迹",
    "user": "人工确认",
    "mark": "人工确认（快速记牌）",
    "claim": "吃碰后轮转推断",
    "det": "画面区域猜测",
    "collision": "碰撞隔离",
    "pending_association": "身份待确认",
    "origin_ambiguous": "多手同时动作",
    "origin_conflict": "手来向与轮转冲突（待确认）",
    "hand_conflict": "手牌证据与轮转冲突（待确认）",
    "event": "牌局事件继承",
    "auto": "自动",
}

# 运动状态 → HUD 样式（稳定/移动/遮挡/待确认/已确认/碰撞）
MOTION_STATES = (
    "stable", "confirmed", "moving", "occluded", "reappeared", "collision",
    "pending_association", "unknown", "removed",
)


def resolve_diag_dir(learning_dir: Optional[str | Path] = None) -> Path:
    """诊断目录：``<learning_dir>/diagnostics``（与学习库同根、独立子目录）。"""
    from .learning import resolve_dir

    return resolve_dir(learning_dir) / DIAG_SUBDIR


def _safe_name(text: Any, limit: int = 40, default: str = "video") -> str:
    raw = str(text or "").strip()
    if not raw:
        return default
    out = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in raw)
    return (out[:limit] or default)


def diag_log_path(
    learning_dir: Optional[str | Path] = None,
    video_path: Any = "",
    session_id: Any = "",
) -> Path:
    """给一个会话分配独立的 JSONL 诊断日志路径（同一会话多次开启会带新时间戳，不覆盖旧日志）。"""
    base = resolve_diag_dir(learning_dir)
    stem = _safe_name(Path(str(video_path or "")).stem if video_path else "", 40, "video")
    sid = _safe_name(session_id, 20, "sess")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return base / f"{stem}_{sid}_{stamp}.jsonl"


def _round_box(box: Any) -> Optional[list[float]]:
    if not box:
        return None
    try:
        vals = [round(float(v), 1) for v in list(box)[:4]]
    except (TypeError, ValueError):
        return None
    if len(vals) < 4 or vals[2] <= vals[0] or vals[3] <= vals[1]:
        return None
    return vals


def owner_confidence(row: Mapping[str, Any]) -> float:
    """归属置信度 0~1（诊断展示用，不参与判定）。"""
    src = str(row.get("zone_source") or "")
    if row.get("user_fixed") or row.get("user") or src in ("user", "mark"):
        return 1.0
    zone = str(row.get("zone") or "")
    if (
        row.get("owner_unknown") or row.get("zone_uncertain") or zone not in PLAYERS
    ):
        return 0.0
    explicit = row.get("zone_conf")
    if explicit is not None:
        try:
            return round(max(0.0, min(1.0, float(explicit))), 3)
        except (TypeError, ValueError):
            pass
    if src == "hand":
        return 0.9
    if src == "origin":
        try:
            return round(max(0.0, min(1.0, float(row.get("origin_conf") or 0.0))), 3)
        except (TypeError, ValueError):
            return 0.0
    if src == "turn":
        return 0.55 if row.get("zone_uncertain") else 0.85
    if src == "claim":
        return 0.45
    if src == "det":
        return 0.3
    if src == "collision":
        return 0.2
    if src == "pending_association":
        return 0.1
    return 0.4


def owner_source_label(row: Mapping[str, Any]) -> str:
    """归属依据（中文说明）。"""
    src = str(row.get("zone_source") or "")
    if row.get("owner_unknown") or row.get("zone_uncertain") or str(row.get("zone") or "") not in PLAYERS:
        if src in ("collision", "pending_association", "origin_ambiguous"):
            return OWNER_SOURCE_LABELS.get(src, "未知")
        if not src or src == "det":
            return "未知"
    return OWNER_SOURCE_LABELS.get(src, "未知" if not src else src)


def event_status_of(row: Mapping[str, Any]) -> str:
    """牌局事件状态：candidate（候选）/ pending（待确认）/ confirmed（已确认）/ revoked（已撤销）。"""
    if row.get("retracted"):
        return "revoked"
    eid = row.get("event_id")
    if eid:
        ez = str(row.get("event_zone") or "")
        if ez in PLAYERS and not row.get("zone_uncertain"):
            return "confirmed"
        return "pending"
    if row.get("tentative") or not row.get("confirmed"):
        return "candidate"
    if row.get("collision") or row.get("pending_association"):
        return "candidate"
    if not (row.get("locked") or row.get("user")):
        return "candidate"
    if row.get("zone_uncertain") or row.get("owner_unknown"):
        return "pending"
    return "pending"


def _motion_state(row: Mapping[str, Any]) -> str:
    state = str(row.get("track_state") or "")
    if state:
        return state
    if row.get("hidden") or row.get("removed"):
        return "removed"
    if row.get("pending_association"):
        return "pending_association"
    if row.get("collision"):
        return "collision"
    if row.get("moving"):
        return "moving"
    if row.get("occluded") or row.get("state") == "occluded":
        return "occluded"
    if row.get("reappeared"):
        return "reappeared"
    if row.get("settled"):
        return "stable"
    if row.get("confirmed"):
        return "confirmed"
    return "unknown"


def _top3(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = row.get("class_top3") or row.get("cls_top3") or []
    out: list[dict[str, Any]] = []
    for item in list(raw)[:3]:
        if isinstance(item, Mapping):
            tile = str(item.get("tile") or "")
            try:
                p = float(item.get("p", item.get("share", 0.0)) or 0.0)
            except (TypeError, ValueError):
                p = 0.0
            if tile:
                out.append({"tile": tile, "p": round(max(0.0, min(1.0, p)), 3)})
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append({"tile": str(item[0]), "p": round(float(item[1]), 3)})
    if out:
        return out
    # 没有分类概率时退回证据票数份额（来源标 votes，HUD 里注明）
    for item in list(row.get("candidates") or [])[:3]:
        if isinstance(item, Mapping) and item.get("tile"):
            out.append({
                "tile": str(item["tile"]),
                "p": round(float(item.get("share") or 0.0), 3),
                "from": "votes",
            })
    return out


def target_from_row(row: Mapping[str, Any], *, det_id: Any = None) -> dict[str, Any]:
    """把牌桌记忆的一行（或回放行）规范成诊断目标（15 个字段 + 辅助字段）。"""
    owner_raw = str(row.get("zone") or "")
    owner_unknown = bool(
        row.get("owner_unknown") or row.get("zone_uncertain") or owner_raw not in PLAYERS
    )
    owner = "unknown" if owner_unknown else owner_raw
    box = _round_box(row.get("box"))
    tid = row.get("track_id")
    try:
        tid_int = int(tid) if tid is not None and not isinstance(tid, str) else None
    except (TypeError, ValueError):
        tid_int = None
    if tid_int is None and isinstance(tid, str) and tid.isdigit():
        tid_int = int(tid)
    det = row.get("det_id") if det_id is None else det_id
    try:
        det_int = int(det) if det is not None else None
    except (TypeError, ValueError):
        det_int = None
    top3 = _top3(row)
    cls_conf = row.get("class_conf")
    if cls_conf is None:
        cls_conf = row.get("cls_conf")
    if cls_conf is None:
        cls_conf = row.get("conf")
    try:
        cls_conf = round(float(cls_conf or 0.0), 3)
    except (TypeError, ValueError):
        cls_conf = 0.0
    assoc_score = row.get("association_score")
    if assoc_score is None:
        assoc_score = row.get("assoc_score")
    try:
        assoc_score = round(float(assoc_score), 3) if assoc_score is not None else None
    except (TypeError, ValueError):
        assoc_score = None
    return {
        # ---- 15 个诊断字段 ----
        "det_id": det_int,
        "track_id": tid_int if tid_int is not None else tid,
        "bbox": box,
        "quad": row.get("quad") or None,
        "class_top3": top3,
        "class_conf": cls_conf,
        "motion_state": _motion_state(row),
        "association_candidates": [int(x) for x in (row.get("assoc_candidates") or []) if str(x).lstrip("-").isdigit()],
        "association_score": assoc_score,
        "owner": owner,
        "owner_source": owner_source_label(row),
        "owner_conf": owner_confidence(row),
        "event_id": row.get("event_id"),
        "event_status": event_status_of(row),
        # ---- 辅助字段（调试面板展开用）----
        "owner_source_raw": str(row.get("zone_source") or ""),
        "owner_zone_uncertain": bool(row.get("zone_uncertain")),
        "tile": str(row.get("tile") or "?"),
        "label_source": str(row.get("source") or row.get("label_source") or ""),
        "locked": bool(row.get("locked")),
        "confirmed": bool(row.get("confirmed")),
        "settled": bool(row.get("settled")),
        "collision": bool(row.get("collision")),
        "moving": bool(row.get("moving")),
        "occluded": bool(row.get("occluded")),
        "reappeared": bool(row.get("reappeared")),
        "pending_association": bool(row.get("pending_association")),
        "moved": bool(row.get("moved")),
        "user_fixed": bool(row.get("user") or row.get("user_fixed")),
        "hits": int(row.get("hits") or 0),
        "misses": int(row.get("misses") or 0),
        "first_t": row.get("first_t"),
        "seq": row.get("seq"),
        "det_conf": round(float(row.get("det_conf") or 0.0), 3),
        "det_tile": str(row.get("det_tile") or ""),
        "origin_zone": str(row.get("origin_zone") or ""),
        "origin_conf": round(float(row.get("origin_conf") or 0.0), 3),
        # DD R20（2026-12-31，已批准顺手做）：origin 观测补采——纯导出，不参与任何判定
        "origin_side": str(row.get("origin_side") or ""),
        "origin_ambiguous": bool(row.get("origin_ambiguous")),
        "origin_samples": int(row.get("origin_samples") or 0),
        "origin_votes": [dict(x) for x in (row.get("origin_votes") or []) if isinstance(x, Mapping)],
        "reid_candidates": list(row.get("reid_candidates") or []),
        "predeal": bool(row.get("predeal")),
        "meld": bool(row.get("meld")),
        "claimed": bool(row.get("claimed")),
        "event_tile": str(row.get("event_tile") or ""),
        "event_zone": str(row.get("event_zone") or ""),
        "event_frozen": bool(row.get("event_frozen")),
    }


def normalize_det(d: Mapping[str, Any]) -> dict[str, Any]:
    """原始检测（一帧里检测器给出的每个框，含被过滤掉的）。"""
    box = _round_box(d.get("box") or d.get("bbox"))
    top3 = _top3(d)
    try:
        conf = round(float(d.get("conf") if d.get("conf") is not None else d.get("det_conf") or 0.0), 3)
    except (TypeError, ValueError):
        conf = 0.0
    out = {
        "det_id": d.get("det_id"),
        "bbox": box,
        "tile": str(d.get("tile") or d.get("det_tile") or ""),
        "conf": conf,
        "status": str(d.get("status") or "kept"),
        "reject_reason": str(d.get("reject_reason") or ""),
        "track_id": d.get("track_id"),
        "class_top3": top3,
    }
    if d.get("class_conf") is not None:
        try:
            out["class_conf"] = round(float(d["class_conf"]), 3)
        except (TypeError, ValueError):
            pass
    return out


def _center(box: Sequence[float]) -> tuple[float, float]:
    return (float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0


def _diff_transitions(
    t: float, prev: Mapping[Any, Mapping[str, Any]], cur: Mapping[Any, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """比较上一帧与这一帧的目标，给出状态变化（新轨迹/移动/遮挡/重出现/碰撞/归属变化/事件绑定…）。"""
    out: list[dict[str, Any]] = []
    for tid, c in cur.items():
        p = prev.get(tid)
        if p is None:
            out.append({
                "type": "new_track", "t": round(float(t), 3), "track_id": tid,
                "det_id": c.get("det_id"), "tile": c.get("tile"),
                "motion_state": c.get("motion_state"), "bbox": c.get("bbox"),
                "class_top3": c.get("class_top3"),
            })
            continue
        pm, cm = p.get("motion_state"), c.get("motion_state")
        if pm != cm:
            if cm == "occluded":
                out.append({"type": "occluded", "t": round(float(t), 3), "track_id": tid, "from": pm})
            elif pm == "occluded" or (c.get("reappeared") and not p.get("reappeared")):
                out.append({
                    "type": "reappeared", "t": round(float(t), 3), "track_id": tid,
                    "from": pm, "to": cm, "bbox": c.get("bbox"),
                })
            elif cm == "moving":
                out.append({
                    "type": "moving", "t": round(float(t), 3), "track_id": tid,
                    "from": pm, "bbox": c.get("bbox"), "prev_bbox": p.get("bbox"),
                })
            elif cm == "stable":
                out.append({"type": "settled", "t": round(float(t), 3), "track_id": tid, "from": pm})
            else:
                out.append({"type": "state_change", "t": round(float(t), 3), "track_id": tid, "from": pm, "to": cm})
        if c.get("collision") and not p.get("collision"):
            out.append({"type": "collision", "t": round(float(t), 3), "track_id": tid, "bbox": c.get("bbox")})
        if c.get("pending_association") and not p.get("pending_association"):
            out.append({
                "type": "pending_association", "t": round(float(t), 3), "track_id": tid,
                "candidates": c.get("association_candidates"),
            })
        if c.get("moved") and not p.get("moved"):
            out.append({
                "type": "moved", "t": round(float(t), 3), "track_id": tid,
                "prev_bbox": p.get("bbox"), "bbox": c.get("bbox"),
            })
        elif p.get("bbox") and c.get("bbox"):
            try:
                pcx, pcy = _center(p["bbox"])
                ccx, ccy = _center(c["bbox"])
                w = max(1.0, float(p["bbox"][2]) - float(p["bbox"][0]))
                if abs(ccx - pcx) / w > 0.7 or abs(ccy - pcy) / w > 0.7:
                    out.append({
                        "type": "jump", "t": round(float(t), 3), "track_id": tid,
                        "prev_bbox": p.get("bbox"), "bbox": c.get("bbox"),
                        "dist_tiles": round(((ccx - pcx) ** 2 + (ccy - pcy) ** 2) ** 0.5 / w, 2),
                    })
            except (TypeError, ValueError, IndexError):
                pass
        if p.get("owner") != c.get("owner"):
            out.append({
                "type": "owner_changed", "t": round(float(t), 3), "track_id": tid,
                "from": p.get("owner"), "to": c.get("owner"),
                "owner_source": c.get("owner_source"), "owner_conf": c.get("owner_conf"),
            })
        if p.get("tile") != c.get("tile"):
            out.append({
                "type": "tile_changed", "t": round(float(t), 3), "track_id": tid,
                "from": p.get("tile"), "to": c.get("tile"),
                "top3": c.get("class_top3"), "class_conf": c.get("class_conf"),
            })
        if c.get("event_id") and c.get("event_id") != p.get("event_id"):
            out.append({
                "type": "event_bound", "t": round(float(t), 3), "track_id": tid,
                "event_id": c.get("event_id"), "tile": c.get("tile"),
                "owner": c.get("owner"), "event_status": c.get("event_status"),
            })
        if p.get("det_id") is not None and c.get("det_id") is not None and p.get("det_id") != c.get("det_id"):
            out.append({
                "type": "det_reassigned", "t": round(float(t), 3), "track_id": tid,
                "from_det": p.get("det_id"), "to_det": c.get("det_id"),
            })
    for tid, p in prev.items():
        if tid not in cur:
            out.append({
                "type": "removed_track", "t": round(float(t), 3), "track_id": tid,
                "tile": p.get("tile"), "motion_state": p.get("motion_state"),
                "event_id": p.get("event_id"), "event_status": p.get("event_status"),
            })
    return out


class DiagnosticsRecorder:
    """把逐帧诊断结果写到 JSONL，并在内存里保留最近若干帧供 HUD/接口查询。"""

    def __init__(
        self,
        path: str | Path,
        *,
        video_name: str = "",
        session_id: str = "",
        max_frames: int = MAX_FRAMES_KEEP,
        append: bool = False,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._mode = "a" if append else "a"   # 总是追加：同一文件不覆盖旧记录
        self._fh = open(self.path, self._mode, encoding="utf-8")
        self._lock = threading.Lock()
        self.video_name = str(video_name or "")
        self.session_id = str(session_id or "")
        self.frames: Deque[dict[str, Any]] = deque(maxlen=max(1, int(max_frames)))
        self.frame_no = 0
        self.written = 0
        self.started_at = time.time()
        self._prev: dict[Any, dict[str, Any]] = {}
        self._prev_t: Optional[float] = None
        self.closed = False

    # ------------------------------------------------------------------ 写入
    def log_frame(
        self,
        t: float,
        frame_w: int,
        frame_h: int,
        targets: Sequence[Mapping[str, Any]],
        *,
        raw_dets: Sequence[Mapping[str, Any]] = (),
        turn: Optional[Mapping[str, Any]] = None,
        events: Optional[Mapping[str, Any]] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """记录一帧：目标列表 + 原始检测 + 状态变化 + 事件层结果。返回写入的记录。"""
        norm_targets = [
            target_from_row(x) if ("bbox" not in x or "motion_state" not in x) else dict(x)
            for x in (targets or ())
            if isinstance(x, Mapping)
        ]
        # 给原始检测补上匹配到的 track_id（按 det_id 对应）
        det_to_track = {
            x.get("det_id"): x.get("track_id") for x in norm_targets if x.get("det_id") is not None
        }
        dets = []
        for d in raw_dets or ():
            if not isinstance(d, Mapping):
                continue
            nd = normalize_det(d)
            if nd["det_id"] is not None and nd["track_id"] is None:
                nd["track_id"] = det_to_track.get(nd["det_id"])
            dets.append(nd)
        cur = {
            x["track_id"]: x for x in norm_targets if x.get("track_id") is not None
        }
        transitions = _diff_transitions(float(t), self._prev, cur)
        self._prev = cur
        self._prev_t = float(t)
        with self._lock:
            self.frame_no += 1
            record: dict[str, Any] = {
                "v": DIAG_VERSION,
                "frame": self.frame_no,
                "t": round(float(t), 3),
                "ts": round(time.time(), 3),
                "frame_w": int(frame_w or 0),
                "frame_h": int(frame_h or 0),
                "video": self.video_name,
                "session": self.session_id,
                "targets": norm_targets,
                "raw_dets": dets,
                "transitions": transitions,
                "turn": dict(turn or {}),
                "events": dict(events or {}),
            }
            if extra:
                record["extra"] = dict(extra)
            self.frames.append(record)
            try:
                self._fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                self._fh.flush()
                self.written += 1
            except Exception:
                pass
        return record

    # ------------------------------------------------------------------ 查询
    def recent(self, n: int = 1) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self.frames)
        if n <= 0:
            return []
        return items[-n:]

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": not self.closed,
                "path": str(self.path),
                "frames": self.frame_no,
                "written": self.written,
                "started_at": round(self.started_at, 3),
                "video": self.video_name,
                "session": self.session_id,
                "last_t": self._prev_t,
            }

    def close(self) -> None:
        with self._lock:
            if self.closed:
                return
            self.closed = True
            try:
                self._fh.close()
            except Exception:
                pass


def load_jsonl(path: str | Path, limit: Optional[int] = None) -> list[dict[str, Any]]:
    """读回诊断 JSONL（报告/脚本用）。坏行跳过。"""
    out: list[dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        return out
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
            if limit is not None and len(out) >= limit:
                break
    return out
