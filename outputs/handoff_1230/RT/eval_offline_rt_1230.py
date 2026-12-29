# -*- coding: utf-8 -*-
"""RT 任务二离线 A/B（2026-12-30）：方向判别版 DEAD_TILE_REBIND vs 生产现状基线。

- 基线臂 = 生产现状：cpu_river_fast_rel 预设 + MAHJONG_ML_R12_RELEASE=1（make_memory 参数
  与 1229 ML 脚手架对齐；位移解绑安装 release_px=60/streak=3；R12 默认配置）。
- 候选臂 = 基线 + MAHJONG_DEAD_TILE_REBIND=1（TableMemory(dead_tile_rebind=True)）。
- 红线：只读稠密 cache_dyn_40_100_s3.pkl + 稀疏 cache_dyn_40_100.pkl；HOLDOUT 守卫；
  MAHJONG_WHITE_FIX=1 且每帧调 _white_fixture_reject（主线已证实三方基线差 4pp 全因漏了这个门）；
  评测输入经 pick_recheck_ids/locked_boxes/_strip_cls 还原为生产 _observe 实际行。
- 完整生产视图：history_rows → _drop_stale_occluded_history(8) → filter_dead_history_rows
  → _filter_hand_band_history → apply_fp_filter → _exclude_meldzone_ledger_rows；
  同时报 RAW（h1）与 PROD 两套 P/R/Top1/churn + paired raw_gt/dedup_gt m45。
- 门禁：PROD 稠密 dP 与 dTop1 都 ≥ 0 且 dR 不明显掉（> -1pp）。
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
from pathlib import Path

ROOT = Path("D:/ai/majiang_ai")
OUT = ROOT / "outputs/handoff_1230/RT"
for p in (str(ROOT), str(ROOT / "outputs/pkg_live"), str(ROOT / "outputs/handoff_1226"),
          str(ROOT / "outputs/handoff_1226/ML_r8"), str(ROOT / "outputs/mainline_1228")):
    sys.path.insert(0, p)

HOLDOUT = "280_320"
import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import COORD_paired_eval as CE  # noqa: E402
from safe_lock import safe_lock  # noqa: E402
from mahjong.locked_label_audit import install_displaced_track_release  # noqa: E402
from mahjong.ml_r12_stale_release_cand import install_ml_r12_release  # noqa: E402
from mahjong.live_server import (  # noqa: E402
    _drop_stale_occluded_history, _filter_hand_band_history, _exclude_meldzone_ledger_rows,
)
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known, _white_fix_enabled, _white_fixture_reject  # noqa: E402

CACHES = {"dense": "cache_dyn_40_100_s3.pkl", "sparse": "cache_dyn_40_100.pkl"}
ARMS = ["base_r12", "cand_dr_r12"]


def replay(cache_name, arm):
    path = ROOT / "outputs/pkg_live" / cache_name
    assert HOLDOUT not in cache_name, "HOLDOUT_FORBIDDEN"
    items = pickle.loads(path.read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
        dead_tile_rebind=(arm == "cand_dr_r12"),
    )
    rel_stats = install_displaced_track_release(
        mem, enabled=True,
        config={"release_px": 60.0, "streak_required": 3, "only_nonfast": True})
    r12_stats = install_ml_r12_release(mem, enabled=True, config={})
    raw_frames, prod_frames = [], []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        assert _white_fix_enabled(), "MAHJONG_WHITE_FIX must be 1"
        rows, _rej = _white_fixture_reject(rows)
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
                for r in rs if not r.get("meld") and not r.get("claimed") and not r.get("predeal")
            ])
        raw_frames.append((t, pack(h1)))
        prod_frames.append((t, pack(mz)))
    return {"raw": raw_frames, "prod": prod_frames,
            "released_total": (rel_stats or {}).get("released_total", 0),
            "r12_released_total": (r12_stats or {}).get("released_total", 0),
            "revivals": len(mem.revivals)}


def mets(frames_v, seg=(40, 100)):
    m = L.eval_frames(frames_v, seg)
    ch = m["churn"]
    return {"P": m["precision"], "R": m["recall"], "Top1": m["top1"], "correct": m["correct"],
            "gt": m["gt_rows"], "pred": m["pred_rows"],
            "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]]}


def main():
    os.environ["MAHJONG_WHITE_FIX"] = "1"
    os.environ["MAHJONG_ML_R8_STALE_REPLACE"] = "0"
    os.environ["MAHJONG_RECHECK_CONFLICT"] = "0"
    os.environ["MAHJONG_DEAD_TILE_REBIND"] = "0"
    os.environ["MAHJONG_RELEASE_TO_GONE"] = "0"
    result = {"white_fix": _white_fix_enabled(), "caches": {}}
    with safe_lock("RT_1230_offline", 3600):
        print("[safe_lock] acquired", flush=True)
        for name, cache in CACHES.items():
            runs = {}
            for arm in ARMS:
                r = replay(cache, arm)
                mr, mp = mets(r["raw"]), mets(r["prod"])
                rec = {"raw_40_100": mr, "prod_40_100": mp,
                       "released_total": r["released_total"],
                       "r12_released_total": r["r12_released_total"],
                       "revivals": r["revivals"], "_raw": r["raw"], "_prod": r["prod"]}
                if arm != ARMS[0]:
                    ca_raw = CE.compare_arms(runs[ARMS[0]]["_raw"], r["raw"], seg=(40, 100))
                    ca_prod = CE.compare_arms(runs[ARMS[0]]["_prod"], r["prod"], seg=(40, 100))
                    rec["paired_vs_base_raw"] = ca_raw["paired"]
                    rec["paired_vs_base_prod"] = ca_prod["paired"]
                    rec["paired_n_common"] = ca_raw["n_common_snaps"]
                runs[arm] = rec
                print(f"[{name}/{arm}] RAW P={mr['P']} R={mr['R']} T1={mr['Top1']} churn={mr['churn']} | "
                      f"PROD P={mp['P']} R={mp['R']} T1={mp['Top1']} churn={mp['churn']} "
                      f"rel={r['released_total']} r12={r['r12_released_total']} rev={r['revivals']}",
                      flush=True)
            for arm in runs:
                runs[arm].pop("_raw", None)
                runs[arm].pop("_prod", None)
            result["caches"][name] = runs
    (OUT / "rt_1230_offline_ab.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved rt_1230_offline_ab.json", flush=True)


if __name__ == "__main__":
    main()
