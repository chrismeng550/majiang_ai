# -*- coding: utf-8 -*-
"""P3 候选策略：锁定轨迹「防跳牌/防换绑」与关联位置完整性（2026-12-28）。

设计依据（任务 A 实测插桩，见 P3_attribution.json）：
- 已锁定轨迹 ``tr.box`` 的大位移几乎全部来自身份转移/重绑通道，而非主关联本身：
  dense 0.3 中 ``pair_transfers`` 平均位移 167px、``rebind_occluded`` 92px、``pend`` 66px，
  而 ``prim`` 平均仅 4.45px（p50 0.9px）；step 0.9/1.2 同样如此。
- 主关联 ``_match_score`` 用 ``gate=0.45``（牌框宽 ~114px → 横向单步容差 ~51px），
  与相邻牌中心距同量级，锁定轨迹一旦原位漏检，邻牌检测可被贪心绑到旧锁名轨迹上。
- 因此本策略只在**指定 ``memory`` 实例**上做两类改动，绝不动类方法、绝不改锁后牌名：
  1. 锁定轨迹（``tr.label is not None``）走更紧的几何门 ``locked_gate``（非锁定轨迹逐字节走原方法）；
  2. 收紧身份转移/遮挡重绑/``_gone`` 复活的距离参数（``transfer_dist`` / ``jump_guard_dist`` /
     ``rebind_dist`` / ``revive_gone_move_dist``），阻止锁名轨迹跨邻牌跳位；
  3. 包裹外层已有的 ``_apply_copies_rule``（兼容 ``apply_strict_lock_policy`` 的 v1 包装），
     恢复 ``self.fixes`` 与 ``tr.conflict`` 快照，消除 ">4 张自动纠正 X→Y" note 泄漏。
  4. 可选的 ``_observe`` 高置信 ``cls_tile`` 冲突否决（默认关，需按 misses 语义处理，见 config）。

协调者集成硬契约：
- 模块顶层 ``RECOMMENDED_CONFIG: dict``（可 JSON 序列化纯字面量）；
- ``apply_p3_lock_anchor_policy(memory, *, enabled=False, config=None) -> dict``：
  enabled=False 严格空操作（不包装任何方法、不改任何属性），enabled=True 仅在传入实例安装。
- 安装时机：协调者在 ``apply_strict_lock_policy(memory)`` 之后调用。

铁律：import 零副作用；无未来帧/无历史预写；锁后 ``tr.label`` 永不改写。
"""
from __future__ import annotations

import types
from typing import Any, Mapping, Optional

# 离线网格选出的最简推荐参数（见 P3_grid_results.json；默认保持关，由协调者显式启用）
RECOMMENDED_CONFIG: dict = {
    "locked_gate": 0.45,               # 主关联锁定门（0.45=生产默认，不放宽）
    "orig_fallback_gate": 0.45,        # 预留：仅 orig_boxes 回退路径的锁定门（未启用）
    "reject_diff_det_conf": 0.0,       # >0 时：_match_score 层对锁定轨迹+高置信异牌 det_tile 否决绑定（走原生 misses）
    "reject_diff_det_gate": 0.45,      # 否决仅当位移 > 该门（张牌），避免误伤正常同牌跟随
    "guard_transfer_diff_det_conf": 0.65,  # 主推：转移前把「高置信异牌 det」从 free 排除，防锁名轨迹跳位焊死旧名
    "transfer_dist": 4.0,
    "jump_guard_dist": 1.6,
    "rebind_dist": 1.0,
    "revive_gone_move_dist": 1.8,
    "clean_copies_fixes": True,        # 修确定性 bug：_apply_copies_rule 的 fixes note 不外泄
    "block_conflict_observe": False,
    "observe_conflict_min_cls_conf": 0.80,
    "observe_conflict_max_shift_tile": 0.60,
}

# 所有可覆盖参数白名单（纯数值/布尔）
_CONFIG_KEYS = set(RECOMMENDED_CONFIG.keys())


def cls_contradicts_label(
    row: Mapping[str, Any],
    locked_label: str,
    *,
    min_cls_conf: float = 0.80,
    trust_fast1: bool = False,
) -> bool:
    """纯函数：行内是否有可信分类证据与锁定牌名冲突。

    - 只认 ``cls_tile`` + ``cls_conf``，**绝不把 ``det_tile`` 当高置信否决依据**（det Top1 仅 63.5%）；
    - ``cls_source == 'cls_fast1'`` 是单方向投票、弱于四方向 ``cls_vote``，默认不算可信证据；
      显式 ``trust_fast1=True`` 才纳入（供单独 A/B）。
    """
    if not locked_label or locked_label == "?":
        return False
    if row.get("cls_skipped"):
        return False
    src = str(row.get("cls_source") or "")
    if src == "cls_fast1" and not trust_fast1:
        return False
    cls_tile = str(row.get("cls_tile") or "")
    if not cls_tile or cls_tile == locked_label:
        return False
    try:
        cc = float(row.get("cls_conf") if row.get("cls_conf") is not None else -1.0)
    except (TypeError, ValueError):
        return False
    return cc >= float(min_cls_conf)


def locked_match_gate_score(
    box: Mapping[str, Any],
    ref: Mapping[str, Any],
    tr: Any,
    *,
    base_gate: float,
    locked_gate: float,
    size_ratio: float,
    live_tracking: bool,
    settle_tol: float,
    assoc_min_vel: float,
) -> Optional[float]:
    """纯函数：``tm_labels.TableMemoryLabelsMixin._match_score`` 的等价公式，仅把锁定轨迹的 gate 换成 ``locked_gate``。

    与 ``tm_labels.py:22-90`` 逐行一致（含 size_ratio、dx/dy 切比雪夫门、IoU-dist、live_tracking 尺寸/速度加分），
    只把 ``if dx > self.gate * mw or dy > self.gate * mh`` 的 ``self.gate`` 换为参数 ``gate``。
    非锁定轨迹调用方直接走原方法，保证逐字节不变。
    """
    import math

    ax1, ay1, ax2, ay2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bx1, by1, bx2, by2 = float(ref[0]), float(ref[1]), float(ref[2]), float(ref[3])
    aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
    bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
    ratio = (aw * ah) / (bw * bh)
    if ratio > size_ratio or ratio < 1.0 / size_ratio:
        return None
    dx = abs((ax1 + ax2) * 0.5 - (bx1 + bx2) * 0.5)
    dy = abs((ay1 + ay2) * 0.5 - (by1 + by2) * 0.5)
    mw = aw if aw >= bw else bw
    mh = ah if ah >= bh else bh
    gate = locked_gate if (tr is not None and getattr(tr, "label", None) is not None) else base_gate
    if dx > gate * mw or dy > gate * mh:
        return None
    dist = dx / mw
    dyn = dy / mh
    if dyn > dist:
        dist = dyn
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw > 0.0 and ih > 0.0:
        inter = iw * ih
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        iou = inter / union if union > 0.0 else 0.0
    else:
        iou = 0.0
    score = iou - dist
    if live_tracking:
        bw0, bh0 = ax2 - ax1, ay2 - ay1
        rw, rh = bx2 - bx1, by2 - by1
        if min(bw0, bh0, rw, rh) > 0.0:
            score += 0.30 * (min(bw0, rw) / max(bw0, rw)) * (min(bh0, rh) / max(bh0, rh))
        if tr is not None and dist > settle_tol:
            vx, vy = tr.vel
            speed = math.hypot(vx, vy)
            if speed >= assoc_min_vel:
                ref_w = max(1.0, rw)
                ddx = ((ax1 + ax2) * 0.5 - (bx1 + bx2) * 0.5) / ref_w
                ddy = ((ay1 + ay2) * 0.5 - (by1 + by2) * 0.5) / ref_w
                norm = math.hypot(ddx, ddy)
                if norm > 1e-6:
                    cos = (ddx * vx + ddy * vy) / (norm * speed)
                    score += 0.25 * max(0.0, cos)
    return score


def apply_p3_lock_anchor_policy(
    memory: Any,
    *,
    enabled: bool = False,
    config: Optional[Mapping[str, Any]] = None,
) -> dict:
    """在指定 ``memory`` 实例上安装 P3 锁名轨迹防跳牌策略（默认 enabled=False 严格空操作）。

    :return: 实际生效的配置 dict（enabled=False 时返回 ``{}``）。
    """
    if not enabled:
        return {}
    if memory is None:
        return {}
    cfg = dict(RECOMMENDED_CONFIG)
    if config:
        for k, v in config.items():
            if k not in _CONFIG_KEYS:
                raise ValueError(f"P3 unknown config key: {k!r}")
            cfg[k] = v

    # 1) 参数族：直接调实例公开属性（不动类定义）
    for attr, key in (
        ("transfer_dist", "transfer_dist"),
        ("jump_guard_dist", "jump_guard_dist"),
        ("rebind_dist", "rebind_dist"),
        ("revive_gone_move_dist", "revive_gone_move_dist"),
    ):
        setattr(memory, attr, float(cfg[key]))

    locked_gate = float(cfg["locked_gate"])
    reject_conf = float(cfg["reject_diff_det_conf"])
    reject_gate = float(cfg["reject_diff_det_gate"])
    need_match_wrap = locked_gate > 0.0 or reject_conf > 0.0

    # 2) 单一 update 包装：按帧收集 det_tile/det_conf（供 _match_score 否决）与已锁牌名集合（供转移层守卫）。
    #    绝不手动改 misses/hits、绝不把 det_tile 当确认依据（不改名）。
    guard_conf = float(cfg["guard_transfer_diff_det_conf"])
    state = {"det_tiles": {}, "locked_labels": set()}
    if reject_conf > 0.0 or guard_conf > 0.0:
        orig_update = memory.update

        def _w_update(self, t, rows, **kw):
            state["det_tiles"].clear()
            for r in rows or ():
                b = r.get("box")
                if not b or len(b) < 4:
                    continue
                key = (round(float(b[0]), 1), round(float(b[1]), 1),
                       round(float(b[2]), 1), round(float(b[3]), 1))
                state["det_tiles"][key] = (str(r.get("det_tile") or ""), float(r.get("det_conf") or 0.0))
            state["locked_labels"] = {
                str(tr.label) for tr in getattr(self, "_tracks", {}).values()
                if getattr(tr, "label", None) is not None and tr.live and not tr.hidden
            }
            return orig_update(t, rows, **kw)

        memory.update = types.MethodType(_w_update, memory)

    # 2b) 转移层守卫：在 _pair_transfers / _rebind_occluded / _revive_gone 调用前，把
    #     「高置信异牌 det（与所有已锁牌名都不同）」检测从局部 free 列表排除，
    #     使其走 _new_track 建正确牌名的新轨迹，而不是被锁名轨迹跳位继承旧名。
    if guard_conf > 0.0:
        def _filter_free(self, free, dets):
            if not free or not state["locked_labels"]:
                return free
            keep = []
            for i in free:
                b = dets[i]["box"]
                dt, dc = state["det_tiles"].get(
                    (round(float(b[0]), 1), round(float(b[1]), 1),
                     round(float(b[2]), 1), round(float(b[3]), 1)), ("", 0.0))
                if dt and dc >= guard_conf and dt not in state["locked_labels"]:
                    continue
                keep.append(i)
            return keep

        orig_transfers = memory._pair_transfers
        orig_rebind = memory._rebind_occluded
        orig_revive = memory._revive_gone

        def _w_transfers(self, t, dets, free, tracks, prim, pend):
            return orig_transfers(t, dets, _filter_free(self, free, dets), tracks, prim, pend)

        def _w_rebind(self, t, dets, free, tracks, prim, pend, ambiguous_dets):
            return orig_rebind(t, dets, _filter_free(self, free, dets), tracks, prim, pend, ambiguous_dets)

        def _w_revive(self, t, dets, free, tracks, prim, pend, ambiguous_dets):
            return orig_revive(t, dets, _filter_free(self, free, dets), tracks, prim, pend, ambiguous_dets)

        memory._pair_transfers = types.MethodType(_w_transfers, memory)
        memory._rebind_occluded = types.MethodType(_w_rebind, memory)
        memory._revive_gone = types.MethodType(_w_revive, memory)

    if need_match_wrap:
        orig_match = memory._match_score

        def _w_match(self, box, ref, tr=None):
            lbl = getattr(tr, "label", None) if tr is not None else None
            if lbl is None:
                return orig_match(box, ref, tr)
            if reject_conf > 0.0:
                key = (round(float(box[0]), 1), round(float(box[1]), 1),
                       round(float(box[2]), 1), round(float(box[3]), 1))
                det_tile, det_conf = state["det_tiles"].get(key, ("", 0.0))
                if det_tile and det_tile != lbl and det_conf >= reject_conf:
                    from mahjong.tm_geometry import tile_distance
                    if tile_distance(box, ref) > reject_gate:
                        return None
            if locked_gate < 0.45:
                old = self.gate
                self.gate = locked_gate
                try:
                    return orig_match(box, ref, tr)
                finally:
                    self.gate = old
            return orig_match(box, ref, tr)

        memory._match_score = types.MethodType(_w_match, memory)

    # 3) 包裹外层 _apply_copies_rule（兼容 apply_strict_lock_policy 的 v1 包装），只清理 fixes note 泄漏。
    #    注意：绝不恢复 tr.conflict —— apply_fp_filter 依赖 conflict 标记隐藏错名矛盾行，恢复它会放回 FP。
    if cfg["clean_copies_fixes"]:
        orig_copies = memory._apply_copies_rule

        def _w_copies(self, t, hand_tiles=None):
            all_tr = list(getattr(self, "_tracks", {}).values()) + list(getattr(self, "_gone", []))
            saved = [(tr, tr.label, tr.label_source) for tr in all_tr]
            fixes_n = len(getattr(self, "fixes", ()) or ())
            out = orig_copies(t, hand_tiles)
            for tr, lbl, src in saved:
                if tr.label != lbl or tr.label_source != src:
                    tr.label = lbl
                    tr.label_source = src
            if hasattr(self, "fixes") and isinstance(self.fixes, list):
                del self.fixes[fixes_n:]
            return out

        memory._apply_copies_rule = types.MethodType(_w_copies, memory)

    # 4) 可选的 _observe 冲突否决（默认关，仅为留档机制，不纳入推荐）
    if cfg["block_conflict_observe"]:
        orig_observe = memory._observe
        min_cc = float(cfg["observe_conflict_min_cls_conf"])
        max_shift = float(cfg["observe_conflict_max_shift_tile"])

        def _w_observe(self, tr, d, t):
            lbl = getattr(tr, "label", None)
            if lbl is not None and getattr(tr, "user_fixed", False) is False:
                if cls_contradicts_label(d, str(lbl), min_cls_conf=min_cc, trust_fast1=False):
                    from mahjong.tm_geometry import tile_distance
                    pre = list(tr.box)
                    if tile_distance(pre, d["box"]) > max_shift:
                        tr.misses = int(getattr(tr, "misses", 0) or 0) + 1
                        tr.shift_t = float(t)
                        return None
            return orig_observe(tr, d, t)

        memory._observe = types.MethodType(_w_observe, memory)

    return dict(cfg)
