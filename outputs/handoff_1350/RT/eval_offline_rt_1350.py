# -*- coding: utf-8 -*-
"""RT 第十二轮离线门禁：MAHJONG_OCCLUDED_KEEP（双冻结 occluded 行视图保留）A/B。

口径（缺一不可，与第九轮同款）：严格锁 apply_strict_lock_policy + 白门（MAHJONG_WHITE_FIX=1
且每帧 _white_fixture_reject）+ PROD 全链视图（_drop_stale_occluded_history →
filter_dead_history_rows → hand_band → fp_filter → exclude_meldzone）。
臂：base = cpu_river_fast_rel 预设口径（位移解绑 60/3 + R12）vs cand = +OCCLUDED_KEEP。
缓存只准 dense/sparse（禁读留出段 280_320）。
门禁（配对均值）：PROD P 不许降；churn order_inversions/removed_events 不许升；
另报 occluded_kept 行数（cand 臂视图出口保留的双冻结行总数）。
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
from mahjong.dead_ledger import filter_dead_history_rows, filter_dead_history_rows_keep  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.live_server import (  # noqa: E402
    _drop_stale_occluded_history, _filter_hand_band_history, _exclude_meldzone_ledger_rows,
)
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known, _white_fixture_reject  # noqa: E402

PKG = ROOT / "outputs" / "pkg_live"
OUT = ROOT / "outputs" / "handoff_1350" / "RT"
CACHES = {"dense": "cache_dyn_40_100_s3.pkl", "sparse": "cache_dyn_40_100.pkl"}
SEG = (40.0, 100.0)
ARMS = ["base", "cand"]


def replay(cache_name: str, arm: str):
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
    keep = (arm == "cand")
    raw_frames, prod_frames = [], []
    kept_n = hidden_n = 0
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
        # 阶段③ 核心差异：cand 臂走 filter_dead_history_rows_keep（双冻结保留新函数）
        if keep:
            hd = filter_dead_history_rows_keep(h1, hide_occluded=True)
            kept_n += sum(1 for r in hd if r.get("occluded_kept"))
            hidden_n += sum(1 for r in h1 if isinstance(r, dict)
                            and str(r.get("track_state") or "") == "occluded"
                            and r.get("track_id") not in {x.get("track_id") for x in hd})
        else:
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
    return {"raw": raw_frames, "prod": prod_frames,
            "occluded_kept_rows": kept_n, "occluded_still_hidden": hidden_n}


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
    os.environ["MAHJONG_OCCLUDED_KEEP"] = "0"
    result: dict = {"caches": {}, "occluded_kept_rows": {}, "occluded_still_hidden": {}}
    with safe_lock("RT_1350_offline", 3600):
        print("[safe_lock] acquired", flush=True)
        for name, cache in CACHES.items():
            runs = {}
            for arm in ARMS:
                r = replay(cache, arm)
                rec = {"raw_40_100": mets(r["raw"]), "prod_40_100": mets(r["prod"]),
                       "occluded_kept_rows": r["occluded_kept_rows"],
                       "occluded_still_hidden": r["occluded_still_hidden"],
                       "_raw": r["raw"], "_prod": r["prod"]}
                if arm != ARMS[0]:
                    rec["paired_vs_base_raw"] = CE.compare_arms(runs[ARMS[0]]["_raw"], r["raw"], seg=SEG)["paired"]
                    rec["paired_vs_base_prod"] = CE.compare_arms(runs[ARMS[0]]["_prod"], r["prod"], seg=SEG)["paired"]
                runs[arm] = rec
                print(f"[{name}/{arm}] RAW P={rec['raw_40_100']['P']} R={rec['raw_40_100']['R']} "
                      f"T1={rec['raw_40_100']['Top1']} churn={rec['raw_40_100']['churn']} | "
                      f"PROD P={rec['prod_40_100']['P']} R={rec['prod_40_100']['R']} "
                      f"T1={rec['prod_40_100']['Top1']} churn={rec['prod_40_100']['churn']} "
                      f"kept={r['occluded_kept_rows']} still_hidden={r['occluded_still_hidden']}",
                      flush=True)
            for arm in runs:
                runs[arm].pop("_raw", None)
                runs[arm].pop("_prod", None)
            result["caches"][name] = runs
            result["occluded_kept_rows"][name] = runs["cand"]["occluded_kept_rows"]
            result["occluded_still_hidden"][name] = runs["cand"]["occluded_still_hidden"]

    # 门禁判定（配对 PROD 均值）：P 不降；order_inv/removed 不升
    gate = {}
    for name in CACHES:
        cand = result["caches"][name]["cand"]["paired_vs_base_prod"]["dedup_gt"]["m45"]["delta"]
        rawp = result["caches"][name]["cand"]["paired_vs_base_prod"]["raw_gt"]["m45"]["delta"]
        gate[name] = {
            "dedup_dP_pp": cand["dP_pp"], "dedup_dR_pp": cand["dR_pp"], "dedup_dTop1_pp": cand["dTop1_pp"],
            "raw_dP_pp": rawp["dP_pp"], "raw_dR_pp": rawp["dR_pp"],
        }
        for key, idx, label in (("order_inv", 2, "dedup"), ("removed", 0, "dedup")):
            pass
    # churn 配对差直接由两端 churn 相减（eval_frames 全量口径）
    for name in CACHES:
        b = result["caches"][name]["base"]["prod_40_100"]["churn"]
        c = result["caches"][name]["cand"]["prod_40_100"]["churn"]
        gate[name]["d_removed"] = c[0] - b[0]
        gate[name]["d_renamed"] = c[1] - b[1]
        gate[name]["d_order_inv"] = c[2] - b[2]
        gate[name]["pass"] = bool(
            gate[name]["dedup_dP_pp"] >= 0.0 and gate[name]["d_order_inv"] <= 0
            and gate[name]["d_removed"] <= 0)
    gate["overall_pass"] = all(gate[n]["pass"] for n in CACHES)
    result["gate"] = gate
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "occluded_keep_ab.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("=== GATE ===", json.dumps(gate, ensure_ascii=False), flush=True)
    print("saved occluded_keep_ab.json", flush=True)


if __name__ == "__main__":
    main()
