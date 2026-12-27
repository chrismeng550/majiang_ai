# -*- coding: utf-8 -*-
"""mahjong 运行时解耦（RT_arch 步骤三）：live_server 的无共享状态常量与纯函数层。

本模块只做“搬家”：以下符号原样来自 mahjong/live_server.py（函数体逐字未改），
mahjong/live_server.py 通过 ``from .live_helpers import ...`` 显式 re-export，
保证 ``from mahjong.live_server import <任一符号>`` 的既有路径、名称、参数、返回值零变化。

包含：
- 常量：KEYFRAME_ROI、HAND_V2_MIN_CONF、HAND_V2_BAND_Y_FRAC、HAND_V2_BAND_CY_TOL、
  HAND_V2_BAND_H_RANGE、HAND_V2_BAND_W_RANGE；
- 纯函数：_compute_fast、_desk_small_gray、_desk_diff、_parse_box_safe、_q_float、
  _filter_hand_band_history、_drop_stale_occluded_history、_hand_band_ref、_filter_hand_rows。

不包含（后续步骤单独处理）：LiveSessionRecord、HandEvidenceTracker、_auto_worker、HTTP 路由。
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

try:  # 与 video.py / live_server.py 一致：OpenCV 延迟/可选导入
    import cv2  # type: ignore
except Exception:  # pragma: no cover - 取决于本机环境
    cv2 = None  # type: ignore



KEYFRAME_ROI = (0.27, 0.20, 0.80, 0.58)   # 与 TABLE_ROI 一致：桌面牌区域


def _compute_fast(chase: int, last_t_seen, last_bucket, run_t: float, _afl: float, bucket_fix: bool) -> bool:
    """fast 判定纯函数。bucket_fix=False 与原逻辑逐字节一致（含 last_bucket 整秒桶那一路）；
    True 时去掉 last_bucket 路，只保留 chase 与真实间隔 last_t_seen。"""
    base = (chase > 0) or (last_t_seen is not None and (run_t - last_t_seen) >= _afl)
    if bucket_fix:
        return base
    return base or (last_bucket is not None and (run_t - float(last_bucket)) >= _afl)


def _desk_small_gray(frame: Any) -> Any:
    """桌面 ROI 缩略灰度（关键帧门控用，<2ms）。cv2 不可用/帧无效返回 None。"""
    if cv2 is None or frame is None or getattr(frame, "size", 0) == 0:
        return None
    try:
        h, w = frame.shape[:2]
        x1 = max(0, int(KEYFRAME_ROI[0] * w))
        y1 = max(0, int(KEYFRAME_ROI[1] * h))
        x2 = min(w, int(KEYFRAME_ROI[2] * w))
        y2 = min(h, int(KEYFRAME_ROI[3] * h))
        if x2 <= x1 or y2 <= y1:
            return None
        roi = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        return cv2.resize(gray, (240, 110), interpolation=cv2.INTER_AREA)
    except Exception:
        return None


def _desk_diff(prev: Any, cur: Any) -> Optional[float]:
    """两帧桌面 ROI 缩略灰度的平均绝对差（0..255）；无法比较返回 None。"""
    if prev is None or cur is None or getattr(prev, "shape", None) != getattr(cur, "shape", None):
        return None
    try:
        return float(cv2.mean(cv2.absdiff(prev, cur))[0])
    except Exception:
        return None


def _parse_box_safe(value: Any) -> Optional[list[float]]:
    """把前端传来的 bbox 解析成 [x1,y1,x2,y2]；无效返回 None。"""
    if not value or not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    try:
        box = [float(v) for v in value[:4]]
    except (TypeError, ValueError):
        return None
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box


def _q_float(qs: dict[str, list[str]], key: str, default: float) -> float:
    values = qs.get(key)
    if not values:
        return float(default)
    try:
        value = float(values[0])
    except (TypeError, ValueError):
        return float(default)
    if value != value or value in (float("inf"), float("-inf")):
        return float(default)
    return value


HAND_V2_MIN_CONF = 0.40          # 手牌行最低置信度（低于该值视为噪声行）
HAND_V2_BAND_Y_FRAC = 0.55       # 手牌横带：框中心 y 必须低于画面高度的该比例
HAND_V2_BAND_CY_TOL = 0.85       # 框中心 y 相对手牌横带基准的最大偏离（×中位牌高；手牌斜放/抬牌时中心可偏 ~0.8 牌高）
HAND_V2_BAND_H_RANGE = (0.55, 1.80)   # 牌高相对中位牌高的允许范围
HAND_V2_BAND_W_RANGE = (0.50, 1.90)   # 牌宽相对中位牌宽的允许范围


def _filter_hand_band_history(
    history: Sequence[Any], hand_boxes: Sequence[Any], frame_w: float, frame_h: float,
) -> list[dict]:
    """R8-P13（B5 验证四口径 0 损伤）：从“未归属/记牌历史”里滤掉落在本家手牌带的轨迹。

    手牌带里的轨迹（例如中心 y/h>=0.64 或与当前手牌框重合）不是“打出去的牌”，曾被锁成 `5筒`
    混进未归属栏（B5 溯源 tid8：中心 cy/h=0.651 手牌带轨迹被锁 5筒 后泄露进历史）。
    只做展示/记牌层过滤，不改 `TableMemory` 内部轨迹状态。
    """
    from .early_lock_v5 import apply_early_lock_v5

    hist = [dict(r) for r in (history or ()) if hasattr(r, "get")]
    out = apply_early_lock_v5(
        {
            "t": 0.0, "history": hist, "hand_boxes": [b for b in (hand_boxes or ()) if b],
            "frame_w": float(frame_w or 1920.0), "frame_h": float(frame_h or 1080.0),
        },
        mode="hand_only",
    )
    return [dict(r) for r in (out.get("history") or [])]


def _drop_stale_occluded_history(hist_rows, tracks, max_misses: int = 8) -> list[dict]:
    """R8-P14：去掉长期 OCCLUDED（连续漏检 > max_misses 帧）的历史残留，避免僵尸/被拿走未标记的假条目
    长期挂在“未归属”里并占用牌池扣除。确定性离线三缓存验证：稠密召回 0.8561 不变、精确率 0.424→0.647；
    稀疏召回 0.649→0.657、精确率 0.356→0.500；280–320 召回 0.814 不变、精确率 0.476→0.569。"""
    stale = {
        getattr(t, "track_id", None) for t in (tracks or ())
        if getattr(t, "state", "") == "occluded" and int(getattr(t, "misses", 0) or 0) > max_misses
    }
    if not stale:
        return list(hist_rows or ())
    return [r for r in (hist_rows or ()) if r.get("track_id") not in stale]


def _hand_band_ref(rows: Sequence[Any]) -> Optional[dict[str, float]]:
    """从手牌行估计横带基准（中位中心 y / 牌高 / 牌宽）。"""
    cys, hs, ws = [], [], []
    for r in rows or ():
        b = r.get("box") if isinstance(r, dict) else None
        if not b or len(b) < 4:
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in b[:4])
        except (TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        cys.append((y1 + y2) / 2.0)
        hs.append(y2 - y1)
        ws.append(x2 - x1)
    if not cys:
        return None

    def _med(vals: list[float]) -> float:
        v = sorted(vals)
        n = len(v)
        return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])

    return {"cy": _med(cys), "h": max(1.0, _med(hs)), "w": max(1.0, _med(ws))}


def _filter_hand_rows(
    rows: Sequence[Any], ref: Optional[dict[str, float]] = None,
    frame_h: Optional[float] = None,
) -> tuple[list[dict[str, Any]], int, Optional[dict[str, float]]]:
    """手牌行横带过滤：返回 (保留行, 丢弃数, 更新后的横带基准)。

    - 去掉无框/无牌名/低置信行；
    - 去掉不在手牌横带（画面下方）的行、以及中心 y/牌宽/牌高偏离基准过多的行；
    - 同位置重叠框只保留置信度最高的一行；
    - 牌名优先用单帧原始值 ``tile_raw``（TileVoter 改写前）：新出现的牌会落在旧牌
      原来的位置上，多数票会把新牌压回旧牌名约 1.1s，反而拖慢换牌识别；跨帧一致性
      交给证据层的整手集合确认（连续观测/持续时长）来保证。
    """
    valid: list[dict[str, Any]] = []
    dropped = 0
    for r in rows or ():
        if not isinstance(r, dict):
            dropped += 1
            continue
        b = r.get("box")
        tile = str(r.get("tile_raw") or r.get("tile") or "").strip()
        if not b or len(b) < 4 or not tile or tile == "?":
            dropped += 1
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in b[:4])
            conf = float(r.get("conf") or 0.0)
        except (TypeError, ValueError):
            dropped += 1
            continue
        if x2 <= x1 or y2 <= y1 or conf < HAND_V2_MIN_CONF:
            dropped += 1
            continue
        if frame_h and frame_h > 0 and ((y1 + y2) / 2.0) < HAND_V2_BAND_Y_FRAC * float(frame_h):
            dropped += 1
            continue
        valid.append({**r, "tile": tile, "conf": conf, "box": [x1, y1, x2, y2]})
    cur_ref = _hand_band_ref(valid) or ref
    if cur_ref is None:
        return valid, dropped, None
    # 行数太少（<3）且与上一帧基准偏离很大时，说明本帧基本全是噪声：宁可全部丢弃
    if len(valid) < 3 and ref is not None:
        cur_ref = ref
    kept: list[dict[str, Any]] = []
    for r in valid:
        x1, y1, x2, y2 = r["box"]
        cy = (y1 + y2) / 2.0
        bh, bw = y2 - y1, x2 - x1
        if abs(cy - cur_ref["cy"]) > HAND_V2_BAND_CY_TOL * cur_ref["h"]:
            dropped += 1
            continue
        if not (HAND_V2_BAND_H_RANGE[0] <= bh / cur_ref["h"] <= HAND_V2_BAND_H_RANGE[1]):
            dropped += 1
            continue
        if not (HAND_V2_BAND_W_RANGE[0] <= bw / cur_ref["w"] <= HAND_V2_BAND_W_RANGE[1]):
            dropped += 1
            continue
        kept.append(r)
    # 重叠框去重（同一张牌两个框）：保留置信度高的
    kept.sort(key=lambda r: -float(r.get("conf") or 0.0))
    out: list[dict[str, Any]] = []
    for r in kept:
        b = r["box"]
        dup = False
        for q in out:
            qb = q["box"]
            ix1, iy1 = max(b[0], qb[0]), max(b[1], qb[1])
            ix2, iy2 = min(b[2], qb[2]), min(b[3], qb[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0:
                continue
            a = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
            c = max(1e-6, (qb[2] - qb[0]) * (qb[3] - qb[1]))
            if inter / max(1e-6, a + c - inter) >= 0.5:
                dup = True
                break
        if dup:
            dropped += 1
            continue
        out.append(r)
    # Step 5B-R4（R8-P2 修正）：跨牌框剔除——手牌并排立着，正常相邻牌框横向只轻微重叠
    # （实拍相邻 IoU 约 0.06~0.18，牌宽/中位牌宽约 0.9~1.27），所以不能只凭“两侧 IoU>=0.10”
    # 判定（旧阈值把从第 8 张起连续 4~5 张正常手牌整段误删，实拍 13 张只认出 8~10 张）。
    # 真正的跨牌伪框是横跨两张牌：宽度明显大于单张牌（≥1.25×中位牌宽），且同时压住左右邻居
    # （两侧 IoU 都 ≥0.12）。实拍：白板+7筒 跨框 → 0.993“发财”，之后 4 帧全对也救不回锁定手牌。
    if len(out) >= 3:
        out.sort(key=lambda r: r["box"][0])

        def _iou(p: Sequence[float], q: Sequence[float]) -> float:
            ix1, iy1 = max(p[0], q[0]), max(p[1], q[1])
            ix2, iy2 = min(p[2], q[2]), min(p[3], q[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0:
                return 0.0
            a = max(1e-6, (p[2] - p[0]) * (p[3] - p[1]))
            c = max(1e-6, (q[2] - q[0]) * (q[3] - q[1]))
            return inter / (a + c - inter)

        straddle: set[int] = set()
        ref_w = max(1.0, float(cur_ref.get("w") or 1.0))
        for i in range(1, len(out) - 1):
            b = out[i]["box"]
            if (b[2] - b[0]) < 1.25 * ref_w:
                continue
            if _iou(b, out[i - 1]["box"]) >= 0.12 and _iou(b, out[i + 1]["box"]) >= 0.12:
                straddle.add(i)
        if straddle:
            out = [r for i, r in enumerate(out) if i not in straddle]
            dropped += len(straddle)
    return out, dropped, cur_ref


def pick_hand_history_best(history: Sequence[Mapping[str, Any]], res_t: Any,
                           window_s: float = 6.0) -> Optional[Mapping[str, Any]]:
    """从 auto_history 选当前时点之前（因果）最近 window_s 秒内手牌最完整的一帧。

    只允许使用 ``h["t"] <= res_t + 0.05`` 的历史帧：往回拖进度条后 auto_history 可能残留
    “未来”帧（例如手牌已经摊牌的 42s 帧），旧实现只比 abs(t 差)<=6s 会把未来手牌提前套到
    未摊牌的当前帧上（用户反馈“手牌没亮就提前识别出手牌”）。没有符合条件的帧返回 None。
    """
    try:
        rt = float(res_t)
    except (TypeError, ValueError):
        return None
    best: Optional[Mapping[str, Any]] = None
    for h in history or ():
        if not isinstance(h, Mapping):
            continue
        try:
            ht = float(h.get("t", -99.0))
        except (TypeError, ValueError):
            continue
        if ht > rt + 0.05 or (rt - ht) > float(window_s):
            continue
        if best is None or (len(h.get("hand_tiles") or []), float(h.get("hand_conf") or 0.0)) > (
            len(best.get("hand_tiles") or []), float(best.get("hand_conf") or 0.0)
        ):
            best = h
    return best
