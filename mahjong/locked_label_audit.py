# -*- coding: utf-8 -*-
"""锁定轨迹位移解绑（displaced-lock release）——默认关纯实例级包装，import 零副作用。

为什么有效（2026-12-28 纯 pkl 多相位 + 模拟调度实证）：
- 严格锁 v1 下锁名那一刻牌名准确率已很高（稠密 95%），但锁后轨迹框因 pair_transfers / rebind_occluded /
  orig_boxes 回退等原因物理位移（如 150–300px）到另一张牌位置，而 `tr.label` 焊死不动，形成大量位置错名。
- 原位「早期锁错 + 后续高置信 cls 证据」的候选在开发缓存上实测为 0，因此「给原位锁错补 cls 刷新」不是有效杠杆。
- 本模块**绝不修改任何已锁轨迹的 `tr.label`**（严守严格锁 v1 不改名铁律）：当一条已锁轨迹的当前 `tr.box`
  中心在相机运动补偿后连续 `streak_required` 帧偏离其锚点超过 `release_px`，说明该轨迹的身份绑定已经换到了
  别的物理位置——将其从 `memory._tracks` 中移除（退役旧身份绑定），不再让旧牌名污染新位置；新位置随后作为
  全新轨迹建立并拿到四方向 `cls` 复核后重新锁名。
- 保护名单永不释放：用户纠正/冻结/事件冻结/标记/已认领出牌/副露/已撤回轨迹；未提供有效 `motion` 帧不计数；
  `memory._reset` 或时间回跳时同步清空锚点与计数，防止跨时段/回拖串锚点。
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional


def release_config_from_mapping(cfg: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    out = {"release_px": 45.0, "streak_required": 2, "only_nonfast": True}
    if cfg:
        for k in out:
            if k in cfg and cfg[k] is not None:
                try:
                    out[k] = float(cfg[k]) if k == "release_px" else max(1, int(float(cfg[k])))
                except (TypeError, ValueError):
                    pass
    out["release_px"] = float(out["release_px"])
    out["streak_required"] = max(1, int(out["streak_required"]))
    out["only_nonfast"] = bool(out["only_nonfast"])
    return out


def cpu_river_fast_rel_preset_env(release_px: float = 60.0, streak: int = 3) -> dict[str, str]:
    """在 `cpu_river_preset_env()` 基础上叠加经验证的温和位移解绑（默认参数 60px/连续3非fast帧）。

    由工作台预设下拉框 `cpu_river_fast_rel` 与一键脚本 `--preset cpu_river_fast_rel` 显式选用；
    会话级 `flag_overrides` 隔离生效，不改变 `cpu_river_preset_env()` 原默认。
    """
    from .river_live_preset import cpu_river_preset_env

    ov = dict(cpu_river_preset_env())
    ov["MAHJONG_STRICT_LOCK_V2"] = "0"
    ov["MAHJONG_RELEASE_DRIFTED_LOCK"] = "1"
    ov["MAHJONG_RELEASE_DRIFT_PX"] = str(release_px)
    ov["MAHJONG_RELEASE_DRIFT_STREAK"] = str(streak)
    # 主线 r11（2026-12-29）真机四臂 ABBA：R12 陈旧错名行释放+接手 dP +18.30 / dR +18.15 / dTop1 +22.48pp，
    # churn 三项全降（removed 43→34、renamed 11→9、顺序逆数 19→11），牌名翻转 tid 仅 1。
    # 真机证据见 outputs/handoff_1229/MAIN/ab_r12_1x_summary.json。出现闪烁可显式设 0 回退。
    ov["MAHJONG_ML_R12_RELEASE"] = "1"
    return ov


def _is_protected(tr: Any) -> bool:
    return bool(
        getattr(tr, "user_fixed", False)
        or getattr(tr, "claimed", False)
        or getattr(tr, "meld_id", None) is not None
        or getattr(tr, "event_frozen", False)
        or getattr(tr, "mark_key", None) is not None
        or getattr(tr, "retracted", False)
    )


def _center(box: list[float]) -> tuple[float, float]:
    return (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5


def install_displaced_track_release(
    memory: Any,
    *,
    enabled: bool = False,
    config: Optional[Mapping[str, Any]] = None,
    release_to_gone: bool = False,
) -> dict:
    """在单个 `TableMemory` 实例上安装位移解绑包装（不改类定义、不改 `tr.label`、幂等）。

    必须在 `apply_strict_lock_policy(memory)` 之后或任意时点调用：包装器包住的是当时的 `memory.update`，
    不改变 `update` 的参数与返回结构。
    """
    stats = {"enabled": bool(enabled), "installed": False, "released_total": 0, "released_events": []}
    if not enabled:
        return stats
    if getattr(memory, "_displaced_release_installed", False):
        return memory._displaced_release_stats

    from .tm_geometry import warp_box
    from .capabilities import env_flag_truthy

    cfg = release_config_from_mapping(config)
    px = float(cfg["release_px"])
    need = int(cfg["streak_required"])
    only_nonfast = bool(cfg["only_nonfast"])
    # 死牌身份修复 P0：解绑转 _gone（默认关，env MAHJONG_RELEASE_TO_GONE=1 开启；显式参数优先）。
    # 开启后被解绑的轨迹保留 label/seq/first_t 进 _gone，可由 _revive_gone 接回，历史条目不消失。
    to_gone = bool(release_to_gone) or env_flag_truthy("MAHJONG_RELEASE_TO_GONE", default=False)
    stats["release_to_gone"] = bool(to_gone)
    anchors: dict[int, dict] = {}

    def _clear_anchors(*_a, **_kw):
        anchors.clear()

    # 实例级包装 _reset：任何内部重置（时间跳变/跨段）同步清空锚点，防止 track_id 复用串锚点
    orig_reset = getattr(memory, "_reset", None)
    if callable(orig_reset):
        def wrapped_reset(*a, **kw):
            anchors.clear()
            return orig_reset(*a, **kw)
        memory._reset = wrapped_reset

    orig_update = memory.update
    last_seen_t: list[Optional[float]] = [None]

    def wrapped_update(t, rows=None, motion=None, *a, **kw):
        t_now = float(t)
        prev_t = last_seen_t[0]
        last_seen_t[0] = t_now
        if prev_t is not None and t_now < prev_t - 0.5:
            anchors.clear()

        is_fast = bool(kw.get("fast", False)) if "fast" in kw else False
        out = orig_update(t, rows, motion=motion, *a, **kw)

        # 若刚发生了内部 reset（例如时间大跳 memory.reset_gap），_reset 已清空 anchors；此处按剩余轨迹继续累计
        live_ids = set(memory._tracks.keys())
        for tid in list(anchors.keys()):
            if tid not in live_ids:
                anchors.pop(tid, None)

        to_release: list[int] = []
        release_anchors: dict[int, list[float]] = {}   # tid -> 运动补偿后的锚点框（解绑转 _gone 时复位用）
        count_this_frame = (not only_nonfast) or (not is_fast)
        for tid, tr in list(memory._tracks.items()):
            if tr.label is None or getattr(tr, "removed", False):
                anchors.pop(tid, None)
                continue
            st = anchors.get(tid)
            if st is None:
                anchors[tid] = {"box": list(tr.box), "streak": 0}
                continue
            b = list(st["box"])
            if motion is not None:
                wb = warp_box(b, motion)
                if wb is not None and len(wb) == 4:
                    b = [float(v) for v in wb]
            else:
                # 无有效 motion 时不累加也不清零、锚点保持不变，避免镜头移动未补偿时误释放或刷新锚点
                continue
            # 记住本帧运动补偿后的锚点：释放转 _gone 时把退役轨迹复位到锚点，
            # 否则 _revive_gone 用漂移位 box 作参考，原位重现会因距离超窗接不住（事实 B）。
            st["comp_box"] = list(b)
            release_anchors[tid] = list(b)

            ax, ay = _center(b)
            cx, cy = _center(tr.box)
            d = math.hypot(cx - ax, cy - ay)
            if count_this_frame and d > px and not _is_protected(tr):
                st["streak"] += 1
            elif d <= px or _is_protected(tr):
                st["streak"] = 0
                st["box"] = list(tr.box)

            if st["streak"] >= need:
                to_release.append(tid)

        for tid in to_release:
            tr = memory._tracks.get(tid)
            lbl = getattr(tr, "label", None) if tr is not None else None
            if memory._tracks.pop(tid, None) is not None:
                stats["released_total"] += 1
                if to_gone and tr is not None:
                    # 死牌身份修复 P0：解绑转 _gone 保留 label/seq/first_t（与正常离场转移语义一致：
                    # 只置 removed，不改 last_t/misses，不设 retracted——与 ML R12 的不可复活退役区分）。
                    tr.removed = True
                    # 事实 B：把退役轨迹复位到运动补偿后的锚点（box/vel/settled），
                    # 否则 _revive_gone 用漂移位 box 作参考，原位重现会因距离超窗接不住。
                    anchor_box = release_anchors.get(tid) or (
                        (anchors.get(tid) or {}).get("comp_box") if tid in anchors else None
                    )
                    if anchor_box:
                        try:
                            tr.box = list(anchor_box)
                        except Exception:
                            pass
                    tr.vel = (0.0, 0.0)
                    tr.settled = False
                    tr.settled_box = None
                    try:
                        memory._gone.append(tr)
                    except Exception:
                        pass
                if len(stats["released_events"]) < 500:
                    stats["released_events"].append({"t": round(t_now, 3), "track_id": int(tid), "label": lbl})
            anchors.pop(tid, None)
        return out

    memory.update = wrapped_update
    memory._displaced_release_anchors = anchors
    stats.update({"installed": True, "config": cfg})
    memory._displaced_release_stats = stats
    return stats
