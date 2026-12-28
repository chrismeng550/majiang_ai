# -*- coding: utf-8 -*-
"""2026-12-28 主线离线官方回放基线器：严格复刻当前生产默认链（不加载 ONNX、不跑 1x）。

生产链（`live_server.py` 1179–1211 + `_apply_river_tail_view` 593–623）：
  rows_in（可选 pre-gate，模拟 analyze_frame 内 tile_gate）→ memory.update
  → history_rows → _drop_stale_occluded_history(max_misses=8)
  → filter_dead_history_rows(hide_occluded=True) → _filter_hand_band_history
  → apply_fp_filter → _exclude_meldzone_ledger_rows → BowlViewGate.filter_rows
  → RiverHistoryStabilizer.update（副本上限=4）
  → 视图 unowned 过滤（排除 meld/predeal/claimed/?/未确认 tentative）
"""
from __future__ import annotations

import collections
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "outputs" / "pkg_live"
HERE1227 = ROOT / "outputs" / "proposal_eval_1227"
HERE = Path(__file__).resolve().parent
for p in (str(ROOT), str(LIVE), str(HERE1227)):
    if p not in sys.path:
        sys.path.insert(0, p)

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.glasses import load_ruleset_config  # noqa: E402
from mahjong.live_correct import _exclude_meldzone_ledger_rows  # noqa: E402
from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
from mahjong.river_ledger import BowlViewGate, RiverHistoryStabilizer, apply_strict_lock_policy  # noqa: E402
from mahjong.rules import get_tile_spec  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402

BOWL_PRE = json.loads((HERE1227 / "bowl_boxes_precomputed.json").read_text(encoding="utf-8"))


def copies_map() -> dict[str, int]:
    rules = load_ruleset_config("hainan_mahjong")
    return {str(k): int(v) for k, v in (get_tile_spec(rules).copies or {}).items()}


def dense_items() -> list[dict]:
    return pickle.loads((LIVE / "cache_dyn_40_100_s3.pkl").read_bytes())


def resample_items(items: list[dict], step: float = 0.9) -> list[dict]:
    """按目标步长抽样并累乘 motion（与 replay_baseline.load_items 的稀疏构造一致）。"""
    out, acc, next_t = [], None, items[0]["t"]
    for it in items:
        if it["t"] < next_t - 1e-6:
            M = it.get("motion")
            if M is not None:
                acc = np.asarray(M, dtype=np.float64) if acc is None else np.asarray(M, dtype=np.float64) @ acc
            continue
        M = it.get("motion")
        M_use = (np.asarray(M, dtype=np.float64) @ acc) if (acc is not None and M is not None) else (
            np.asarray(M, dtype=np.float64) if M is not None else acc)
        it2 = dict(it)
        it2["motion"] = M_use
        out.append(it2)
        acc = None
        next_t = it["t"] + step
    return out


def holdout_items() -> list[dict]:
    return pickle.loads((LIVE / "cache_dyn_280_320.pkl").read_bytes())


def unowned_of(h: list[dict]) -> list[dict]:
    return [r for r in h if not r.get("meld") and not r.get("predeal") and not r.get("claimed")
            and str(r.get("tile") or "") not in ("", "?")
            and not (r.get("tentative") and not r.get("confirmed"))]


def prod_table_memory():
    """按 `_ensure_table_memory`（mahjong/live_sync.py）逐参构造生产同款 TableMemory（归属关闭、无记忆库查找）。"""
    from mahjong import live_server as LS

    spec0 = get_tile_spec(load_ruleset_config("hainan_mahjong"))
    copies = {str(tile): int(spec0.copies.get(tile, 4)) for tile in spec0.tiles}
    live_tracking = LS._live_tracking_enabled()
    live_recovery = LS._live_turn_recovery_enabled()
    _rh = LS.env_release_hits(default=3)
    return LS.TableMemory(
        copies, turn_order=("我", "下家", "对家", "上家"), start_player="我", memory_lookup=None,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080), lock_min_hits=2, fast_weight=0.25,
        allow_stable_refresh=True, quality_weighting=True, live_turn_recovery=live_recovery,
        turn_recover_streak=2, occlude_after=4 if live_tracking else 2,
        live_meld_turn=live_tracking and LS.env_flag_live("MAHJONG_LIVE_MELD_TURN"),
        live_ambiguity_pass=live_tracking and LS.env_flag_live("MAHJONG_LIVE_AMBIGUITY_PASS"),
        live_flag_release_hits=(_rh if _rh is not None else 3) if live_tracking else 0,
        origin_strong_conf=0.80 if live_tracking else 0.72,
        origin_weak_mode=live_tracking and LS.env_flag_live("MAHJONG_ORIGIN_WEAK_MODE"),
        live_recovery_require_anchor=live_tracking and LS.env_flag_live("MAHJONG_LIVE_RECOVERY_REQUIRE_ANCHOR"),
        live_rotation_counting=live_tracking and LS.env_flag_live("MAHJONG_LIVE_ROTATION_COUNTING"),
        live_tracking=live_tracking, assoc_margin=0.20 if live_tracking else 0.40,
        row_box_mode="current" if LS._row_box_current() else "settled",
        refresh_moved=LS._refresh_moved_enabled(), strong_refresh=LS._strong_refresh_enabled(),
        ownership=False, handover_dist=0.9, gaze_guard=True,
    )


def run_replay(
    items: list[dict],
    cache_name: str,
    *,
    gate_fn=None,                 # 输入行门（在 memory.update 前），模拟 analyze_frame 内的 tile_gate
    mode: str = "prod_v1",        # prod_v1(当前生产默认) | prod_no_strict(生产构造但不严格锁) | v2
    strict_lock: bool | None = None,   # 兼容旧调用；None 时按 mode 决定
    recheck_n: int = 0,
    v2_kw: dict | None = None,
    use_bowl: bool = True,
    use_stab: bool = True,
    st_kw: dict | None = None,
    extra_bowl_gate: bool | None = None,
):
    from mahjong.river_ledger import apply_strict_lock_policy_v2

    mem = prod_table_memory()
    eff_strict = strict_lock if strict_lock is not None else (mode == "prod_v1")
    if mode == "v2":
        apply_strict_lock_policy_v2(mem, **(v2_kw or {}))
    elif eff_strict:
        apply_strict_lock_policy(mem)

    bvg = BowlViewGate() if (use_bowl or extra_bowl_gate) else None
    stab = RiverHistoryStabilizer(**(st_kw or {})) if use_stab else None
    bowls = BOWL_PRE.get(cache_name, {})
    cm = copies_map()

    u_frames, all_frames, seq = [], [], []
    over4, max_c, ord_viol = 0, 0, 0
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        if gate_fn is not None:
            rows = list(gate_fn(rows, t) or [])
        if mode == "v2":
            ids = mem.v2_pick_immature_recheck_ids(t)
            known = mem.locked_boxes(motion, exclude_ids=ids)
        elif recheck_n > 0:
            ids = mem.pick_recheck_ids(t, recheck_n)
            known = mem.locked_boxes(motion, exclude_ids=ids)
        else:
            ids = []
            known = mem.locked_boxes(motion)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)

        hr = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
        h = filter_dead_history_rows(h, hide_occluded=True)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        h = apply_fp_filter(h, now_t=t, tracks=all_tr)
        h = _exclude_meldzone_ledger_rows(h, 1920, 1080)

        bowl_box = bowls.get(str(round(t, 4)))
        excl = None
        if bvg is not None:
            h = bvg.filter_rows(h, bowl_box)
            excl = bvg.exclude_circle(bowl_box)
        if stab is not None:
            h = stab.update(h, t, motion=motion, copies=cm, tracks=all_tr, exclude_circle=excl)
        u = unowned_of(h)

        cnt = collections.Counter(str(r["tile"]) for r in u)
        mc = max(cnt.values()) if cnt else 0
        max_c = max(max_c, mc)
        if mc > 4:
            over4 += 1
        if len(u) > 1:
            ss = [int(r.get("slot_id", r.get("seq", 0))) for r in u]
            if ss != sorted(ss):
                ord_viol += 1
        u_frames.append((t, u))
        all_frames.append((t, h))
        seq.append((t, [(r.get("track_id"), str(r.get("tile"))) for r in u], u))
    return {"u_frames": u_frames, "all_frames": all_frames, "seq": seq,
            "over4": over4, "max_tile": max_c, "ord_viol": ord_viol}


def summarize(res: dict, seg=(40, 100)) -> dict:
    from eval_stable_river import stability_metrics

    r = L.eval_frames(res["u_frames"], seg)
    st = stability_metrics(res["seq"])
    ch = r["churn"]
    return {"P": r["precision"], "R": r["recall"], "Top1": r["top1"], "pos_R": r["pos_recall"],
            "snaps": r["snap_times"], "correct": r["correct"], "pred_rows": r["pred_rows"], "gt_rows": r["gt_rows"],
            "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]],
            "over4": res["over4"], "max_tile": res["max_tile"], "ord_viol": res["ord_viol"],
            "lblChg": st["label_changes"], "newTot": st["new_items_total"], "reentry": st["reentry"]}


if __name__ == "__main__":
    items = dense_items()
    for label, kw in (
        ("旧口径基线 off(关锁名/碗/稳, recheck4)", dict(strict_lock=False, recheck_n=4, use_bowl=False, use_stab=False)),
        ("当前生产(严格锁名, recheck0, 碗, 稳)", dict(strict_lock=True, recheck_n=0, use_bowl=True, use_stab=True)),
        ("当前生产(严格锁名, recheck0, 碗, 关稳)", dict(strict_lock=True, recheck_n=0, use_bowl=True, use_stab=False)),
        ("当前生产(严格锁名, recheck0, 关碗, 关稳)", dict(strict_lock=True, recheck_n=0, use_bowl=False, use_stab=False)),
    ):
        res = run_replay(items, "cache_dyn_40_100_s3.pkl", **kw)
        print(label)
        for seg in ((40, 100), (64, 99)):
            print("   seg", seg, json.dumps(summarize(res, seg), ensure_ascii=False), flush=True)
