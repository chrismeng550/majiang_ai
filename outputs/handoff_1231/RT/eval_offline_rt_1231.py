# -*- coding: utf-8 -*-
"""RT 第八轮离线门禁：检测调度去重（MAHJONG_RT_DETECT_SCHED）A/B。

口径（缺一不可）：严格锁 apply_strict_lock_policy + 白门（MAHJONG_WHITE_FIX=1 且
每帧 _white_fixture_reject）+ PROD 全链视图。臂：base=cpu_river_fast_rel 预设
（位移解绑 60/3 + R12）vs cand=+SCHED。缓存只准 dense/sparse，HOLDOUT 守卫。
每帧平均检测调用数用纯函数 plan_detect_calls / avg_calls_for_trace（dedup 前后）度量：
缓存帧为非 fast 帧口径（fast=False、skip_hand=False、roi=None），D-FINE 手牌候选
估算为 0（缓存 rows 为桌面行），故 yolo 恒计 1 次——两侧一致，只看 D-FINE 家族差。
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for p in (str(ROOT), str(ROOT / "outputs" / "pkg_live"), str(ROOT / "outputs" / "handoff_1226"),
          str(ROOT / "outputs" / "mainline_1228")):
    if p not in sys.path:
        sys.path.insert(0, p)

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import COORD_paired_eval as CE  # noqa: E402
from safe_lock import safe_lock  # noqa: E402
from mahjong.locked_label_audit import install_displaced_track_release  # noqa: E402
from mahjong.ml_r12_stale_release_cand import install_ml_r12_release  # noqa: E402
from mahjong.river_ledger import apply_strict_lock_policy  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.live_server import (  # noqa: E402
    _drop_stale_occluded_history, _filter_hand_band_history, _exclude_meldzone_ledger_rows,
)
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known, _white_fixture_reject  # noqa: E402
from mahjong.rt_detect_sched_cand import (  # noqa: E402
    FrameState, avg_calls_for_trace, dfine_hand_candidate_count,
)

PKG = ROOT / "outputs" / "pkg_live"
OUT = ROOT / "outputs" / "handoff_1231" / "RT"
CACHES = {"dense": "cache_dyn_40_100_s3.pkl", "sparse": "cache_dyn_40_100.pkl"}
SEG = (40.0, 100.0)
ARMS = ["base", "cand"]


def replay(cache_name, arm):
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    items = pickle.loads((PKG / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    apply_strict_lock_policy(mem)
    install_displaced_track_release(
        mem, enabled=True,
        config={"release_px": 60.0, "streak_required": 3, "only_nonfast": True})
    install_ml_r12_release(mem, enabled=True, config={})
    raw_frames, prod_frames = [], []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        rows, _ = _white_fixture_reject(rows)     # 白门（强制开）
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        h1 = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        hd = filter_dead_history_rows(h1, hide_occluded=True)
        hb = _filter_hand_band_history(hd, [], 1920, 1080)
        fp = apply_fp_filter(hb, now_t=t, tracks=all_tr)
        mz = _exclude_meldzone_ledger_rows(fp, 1920, 1080)

        def pack(rs):
            return L.filter_output_rows([
                {"tile": str(r.get("tile") or ""), "box": list(r["box"])}
                for r in rs if not r.get("meld") and not r.get("claimed") and not r.get("predeal")])
        raw_frames.append((t, pack(h1)))
        prod_frames.append((t, pack(mz)))
    # 每帧平均检测调用数（纯函数口径，非 fast 帧；两侧一致的 yolo 估算只影响绝对值不影响差）
    states = [FrameState(fast=False, skip_hand=False, debug=False, table_detect_mode="default",
                         roi=None, meld_roi_enabled=True, detector_loaded=True,
                         roi_frame_index=i,
                         dfine_hand_candidates=dfine_hand_candidate_count(it.get("rows") or [], 1080.0, 1920.0))
              for i, it in enumerate(items)]
    calls = avg_calls_for_trace(states, dedup=(arm == "cand"))
    return {"raw": raw_frames, "prod": prod_frames, "calls": calls,
            "released_total": mem._displaced_release_stats.get("released_total", 0),
            "r12_released_total": (getattr(mem, "_ml_r12_stats", None) or {}).get("released_total", 0)}


def mets(frames_v):
    m = L.eval_frames(frames_v, SEG)
    ch = m["churn"]
    return {"P": m["precision"], "R": m["recall"], "Top1": m["top1"], "correct": m["correct"],
            "gt": m["gt_rows"], "pred": m["pred_rows"],
            "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]]}


def main():
    os.environ["MAHJONG_WHITE_FIX"] = "1"
    os.environ["MAHJONG_ML_R8_STALE_REPLACE"] = "0"
    os.environ["MAHJONG_RECHECK_CONFLICT"] = "0"
    os.environ["MAHJONG_RT_DETECT_SCHED"] = "0"
    result = {"caches": {}}
    with safe_lock("RT_1231_offline", 3600):
        print("[safe_lock] acquired", flush=True)
        for name, cache in CACHES.items():
            runs = {}
            for arm in ARMS:
                r = replay(cache, arm)
                rec = {"raw_40_100": mets(r["raw"]), "prod_40_100": mets(r["prod"]),
                       "calls": r["calls"], "released_total": r["released_total"],
                       "_raw": r["raw"], "_prod": r["prod"]}
                if arm != ARMS[0]:
                    rec["paired_vs_base_raw"] = CE.compare_arms(runs[ARMS[0]]["_raw"], r["raw"], seg=SEG)["paired"]
                    rec["paired_vs_base_prod"] = CE.compare_arms(runs[ARMS[0]]["_prod"], r["prod"], seg=SEG)["paired"]
                runs[arm] = rec
                print(f"[{name}/{arm}] RAW P={rec['raw_40_100']['P']} R={rec['raw_40_100']['R']} "
                      f"T1={rec['raw_40_100']['Top1']} churn={rec['raw_40_100']['churn']} | "
                      f"PROD P={rec['prod_40_100']['P']} R={rec['prod_40_100']['R']} "
                      f"T1={rec['prod_40_100']['Top1']} churn={rec['prod_40_100']['churn']} | "
                      f"avg_calls={r['calls']['avg_calls_per_frame']} frames={r['calls']['frames']}",
                      flush=True)
            for arm in runs:
                runs[arm].pop("_raw", None)
                runs[arm].pop("_prod", None)
            result["caches"][name] = runs
    (OUT / "rt_1231_offline_ab.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved rt_1231_offline_ab.json", flush=True)


if __name__ == "__main__":
    main()
