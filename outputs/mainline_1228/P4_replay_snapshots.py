# -*- coding: utf-8 -*-
"""P4 上游快照回放器：一条输入序列只回放一次上游 TableMemory，逐帧落盘只读快照
（history_rows 行、轨迹轻量快照、副露记录、motion、碗框），供任意下游视图配置离线复用。

上游口径（与任务书 §C 固定一致）：
- `replay_official.prod_table_memory()` + `apply_strict_lock_policy(mem)`（生产 prod_v1 锁策略）+ `recheck_n=0`；
- 分类策略 `prod_fast_exact`（fast 帧 known 内行只剩 det，todo_fast 行用 fast1_proxy='cls' 乐观上界）；
- `white_guard=True`（`withhold_ghost_white_rows` 在 mem.update 前，与生产一致）；
- `mem.update(..., fast=is_fast, hand_tiles=hand or None)`（生产 live_server.py:1106 同款）。
绝不读取 cache_dyn_280_320.pkl（load 硬拒绝）；不加载 ONNX、不解码视频、单进程串行。
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Sequence

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
for _p in (str(HERE), str(ROOT / "outputs" / "pkg_live"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import P1_replay_lib as P1  # noqa: E402
import replay_official as R  # noqa: E402
from mahjong.river_ledger import apply_strict_lock_policy  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402

FORBIDDEN = ("280_320",)


def guard_cache_name(name: str) -> str:
    if any(k in str(name) for k in FORBIDDEN):
        raise RuntimeError("HOLDOUT_FORBIDDEN")
    return name


_TRACK_ATTRS = (
    "track_id", "seq", "label", "label_source", "box", "settled_box", "misses", "state", "hits",
    "user_fixed", "mark_key", "event_frozen", "claimed", "claimed_by", "meld_id", "hidden",
    "retracted", "confirmed", "pending_association", "removed", "moving", "collision", "moving",
    "settled", "votes", "zone", "zone_source", "zone_uncertain", "origin_conf", "origin_zone",
    "det_zone", "last_t", "share", "cls_conf",
)


def track_snapshot(tr: Any) -> SimpleNamespace:
    kw = {}
    for a in dict.fromkeys(_TRACK_ATTRS):   # 去重保序
        kw[a] = getattr(tr, a, None)
    return SimpleNamespace(**kw)


def run_upstream_snapshots(
    items: Sequence[dict],
    *,
    policy: str = "prod_fast_exact",
    fast1_proxy: str = "cls",
    dt_fast: float = 1.2,
    use_item_fast_flag: bool = False,
    recheck_n: int = 0,
    white_guard: bool = True,
    mem_update_fast: bool = True,     # 生产 worker 恒传 fast=fast（live_server.py:1106），这里按帧 fast 标志传
) -> list[dict[str, Any]]:
    """返回逐帧快照列表：{t, motion, hr, tracks, melds, bowl_box, fast}。"""
    mem = P1.make_table_memory("prod")
    apply_strict_lock_policy(mem)
    bowls = P1.bowl_map_from_dense(items)
    snaps: list[dict[str, Any]] = []
    prev_t: Optional[float] = None
    for it in items:
        t = float(it["t"])
        motion = it.get("motion")
        hand = it.get("hand")
        dt = None if prev_t is None else (t - prev_t)
        if use_item_fast_flag:
            is_fast = bool(it.get("_fast_flag", False))
        elif policy in ("fast_mix", "prod_fast_exact") and dt_fast is not None:
            is_fast = bool(dt is not None and dt > dt_fast)
        else:
            is_fast = False
        known = mem.locked_boxes(motion) if is_fast else mem.locked_boxes(motion, exclude_ids=[])
        rows_in, _pm = P1.apply_cls_policy(
            it.get("rows") or [], known, policy,
            is_fast=is_fast, dt_fast=dt_fast, dt=dt, fast1_proxy=fast1_proxy,
        )
        if white_guard:
            from mahjong.vision_gates import withhold_ghost_white_rows
            rows_in = [dict(r) for r in rows_in]
            withhold_ghost_white_rows(rows_in)
        mem.update(t, rows_in, motion=motion, fast=(mem_update_fast and is_fast),
                   hand_tiles=hand or None, hand_discard=None)
        prev_t = t
        hr = [dict(r) for r in mem.history_rows()]
        tracks = [track_snapshot(tr) for tr in list(mem._tracks.values()) + list(mem._gone)]
        melds = [dict(m) for m in (getattr(mem, "melds", []) or [])]
        snaps.append({
            "t": t, "motion": motion, "hr": hr, "tracks": tracks, "melds": melds,
            "bowl_box": bowls.get(str(round(t, 4))), "fast": is_fast,
        })
    return snaps


def meld_zone_lookup_default(box: Any) -> str:
    try:
        return str(meld_zone_of_box(box, 1920, 1080) or "")
    except Exception:
        return ""


def banner_new_proxy(u_frames: Sequence[tuple[float, Sequence[dict]]]) -> int:
    """前端 everSeen 新播报代理：首轮出现不计，之后未出现过的 track_id 计一次（real_1x_abba 同算法）。"""
    ever: set[int] = set()
    banner = 0
    first = True
    for _t, rows in u_frames:
        ids = set()
        for r in rows:
            v = r.get("track_id")
            if v is not None:
                try:
                    ids.add(int(v))
                except (TypeError, ValueError):
                    pass
        if first:
            ever |= ids
            first = False
            continue
        add = ids - ever
        banner += len(add)
        ever |= ids
    return banner


def slot_order_violations(u_frames: Sequence[tuple[float, Sequence[dict]]]) -> int:
    """共同存活槽位的 slot_id 相对顺序违规帧数（不恒为 0 的独立校验，与 L.eval_frames 的
    order_inversions 按位置匹配口径互补）。"""
    viol = 0
    prev = None
    for _t, rows in u_frames:
        cur = {int(r["slot_id"]): i for i, r in enumerate(rows) if r.get("slot_id") is not None}
        if prev is not None:
            common = [k for k in cur if k in prev]
            a = [prev[k] for k in common]
            b = [cur[k] for k in common]
            if a != sorted(a) and b != sorted(b):
                pass
            if [x for x, _ in sorted(zip(common, a), key=lambda kv: kv[1])] != \
               [x for x, _ in sorted(zip(common, b), key=lambda kv: kv[1])]:
                viol += 1
        prev = cur
    return viol


def over4_stats(u_frames: Sequence[tuple[float, Sequence[dict]]]) -> tuple[int, int]:
    over4 = 0
    max_c = 0
    for _t, rows in u_frames:
        cnt: dict[str, int] = {}
        for r in rows:
            tn = str(r.get("tile") or "")
            cnt[tn] = cnt.get(tn, 0) + 1
        mc = max(cnt.values()) if cnt else 0
        max_c = max(max_c, mc)
        if mc > 4:
            over4 += 1
    return over4, max_c
