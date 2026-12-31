# -*- coding: utf-8 -*-
"""RT 1610 轮：复核预算离线扫描（MAHJONG_LOCK_RECHECK 生产语义的 budget 扫描）。

口径照 1390/1510（全链视图 + eval_frames/compare_arms）。A/B 变量=budget：
  budget=0 现状（pick_recheck_ids 短路，known 无豁免）；
  budget∈{1,2,4} 每帧挑 budget 条已锁定轨迹复核（框从 known 排除 → 该行获得分类复核资格）。
每格记：known 命中率、P/R/Top1 配对 delta、d_order_inv/d_removed、错名吞并专项
（1510 口径：复核行被 known 吞且 det_tile≠锁定牌名——本扫描的复核行=被排除的行，
吞并=「复核行意外仍被 known 命中」不存在，故专项改记：新增复核行中 det_tile≠锁定牌名
的比例，即"预算挖到的疑似错名"命中率，预算的设计目标）、帧均复核行数与预估 ms。
门禁（任务书②）：三缓存 dP≥−0.5pp、dR≥0、d_order_inv≤0；收益线帧均复核增量≤4 行。
禁读 cache_dyn_280_320.pkl（assert）。
产出 outputs/handoff_1610/RT/recheck_budget_scan.json。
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

os.environ.setdefault("MAHJONG_WHITE_FIX", "1")
os.environ.setdefault("MAHJONG_ML_R8_STALE_REPLACE", "0")
os.environ.setdefault("MAHJONG_RECHECK_CONFLICT", "0")
os.environ.setdefault("MAHJONG_BLIND_FRAME_GUARD", "0")
os.environ.setdefault("MAHJONG_KNOWN_SUPPLY_WIDE", "0")

import eval_dynamic_ab as E  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402
import COORD_paired_eval as CE  # noqa: E402
from mahjong.tm_geometry import box_iou  # noqa: E402
from mahjong.vision_auto import _box_in_known, _white_fixture_reject  # noqa: E402
from mahjong.river_ledger import apply_strict_lock_policy  # noqa: E402
from mahjong.ml_r12_stale_release_cand import install_ml_r12_release  # noqa: E402
from mahjong.locked_label_audit import install_displaced_track_release  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.live_server import (  # noqa: E402
    _drop_stale_occluded_history, _filter_hand_band_history, _exclude_meldzone_ledger_rows,
)
from mahjong.table_regions import meld_zone_of_box  # noqa: E402

OUT = ROOT / "outputs" / "handoff_1610" / "RT"
CACHES = {
    "dense_40_100_s3": (ROOT / "outputs/pkg_live/cache_dyn_40_100_s3.pkl", (40.0, 100.0)),
    "dense_100_145": (ROOT / "outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl", (100.0, 145.0)),
    "sparse_40_100": (ROOT / "outputs/pkg_live/cache_dyn_40_100.pkl", (40.0, 100.0)),
}
BUDGETS = (0, 1, 2, 4)
MS_PER_RECHECK_ROW = 10.7   # 1380/1500 轮实测单行四方向 cls 复核成本


def replay(cache_path: Path, seg, budget: int):
    items = pickle.loads(cache_path.read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    apply_strict_lock_policy(mem)
    install_displaced_track_release(mem, enabled=True,
                                    config={"release_px": 60.0, "streak_required": 3, "only_nonfast": True})
    install_ml_r12_release(mem, enabled=True, config={})
    prod_frames = []
    hit_n = rows_n = recheck_n = 0
    recheck_mismatch = 0     # 复核行中 det_tile≠锁定牌名（预算的设计目标：挖疑似错名）
    recheck_detail = []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        rows, _ = _white_fixture_reject(rows)
        ids = mem.pick_recheck_ids(t, budget)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = []
        id_set = set(ids)
        for r in rows:
            rows_n += 1
            if _box_in_known(r["box"], known):
                hit_n += 1
                rows_in.append(E._strip_cls(r))
            else:
                # 复核资格行：是否属于本帧被排除的轨迹（=复核行）及其牌名关系
                rows_in.append(dict(r))
        # 复核行统计：被排除轨迹与检测行的匹配
        for tr_id in ids:
            tr = mem._tracks.get(tr_id)
            if tr is None:
                continue
            for r in rows:
                if box_iou(tr.box, r["box"]) >= 0.30:
                    recheck_n += 1
                    det_tile = str(r.get("det_tile") or r.get("tile") or "")
                    label = str(tr.label or "")
                    wrong = bool(label and det_tile != label)
                    if wrong:
                        recheck_mismatch += 1
                        if len(recheck_detail) < 100:
                            recheck_detail.append({"t": round(t, 2), "det_tile": det_tile,
                                                   "locked_label": label})
                    break
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        h1 = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        hd = filter_dead_history_rows(h1, hide_occluded=True)
        hb = _filter_hand_band_history(hd, [], 1920, 1080)
        fp = apply_fp_filter(hb, now_t=t, tracks=all_tr)
        mz = _exclude_meldzone_ledger_rows(fp, 1920, 1080)
        pack = [{"tile": str(r.get("tile") or ""), "box": list(r["box"])}
                for r in mz if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
        prod_frames.append((t, L.filter_output_rows(pack)))
    n_frames = len(prod_frames)
    return prod_frames, {
        "hit_rate": hit_n / rows_n if rows_n else 0.0,
        "recheck_rows_per_frame": recheck_n / n_frames if n_frames else 0.0,
        "recheck_mismatch": recheck_mismatch,
        "recheck_detail": recheck_detail,
        "est_extra_ms_per_frame": (recheck_n / n_frames) * MS_PER_RECHECK_ROW if n_frames else 0.0,
    }


def main() -> None:
    for name, (p, _) in CACHES.items():
        assert "280_320" not in p.name, f"HOLDOUT_FORBIDDEN: {name}"
    result = {"budgets": list(BUDGETS), "caches": {}, "gate": {}}
    for name, (path, seg) in CACHES.items():
        base_frames, sb = replay(path, seg, 0)
        mb = L.eval_frames(base_frames, seg)
        result["caches"][name] = {}
        for budget in BUDGETS:
            if budget == 0:
                fc, sc = base_frames, sb
            else:
                fc, sc = replay(path, seg, budget)
            mc = L.eval_frames(fc, seg)
            paired = CE.compare_arms(base_frames, fc, seg=seg)["paired"]
            d1 = paired["dedup_gt"]["m45"]["delta"]
            churn_b, churn_c = mb["churn"], mc["churn"]
            d_recheck = sc["recheck_rows_per_frame"] - sb["recheck_rows_per_frame"]
            cell = {
                "budget": budget,
                "P": mc["precision"], "R": mc["recall"], "Top1": mc["top1"],
                "dedup_dP_pp": d1["dP_pp"], "dedup_dR_pp": d1["dR_pp"], "dedup_dTop1_pp": d1["dTop1_pp"],
                "d_removed": churn_c["removed_events"] - churn_b["removed_events"],
                "d_renamed": churn_c["renamed_at_pos_events"] - churn_b["renamed_at_pos_events"],
                "d_order_inv": churn_c["order_inversions"] - churn_b["order_inversions"],
                "hit_rate": round(sc["hit_rate"], 4),
                "d_hit_rate_pp": round((sc["hit_rate"] - sb["hit_rate"]) * 100, 2),
                "recheck_rows_per_frame": round(sc["recheck_rows_per_frame"], 3),
                "d_recheck_rows_per_frame": round(d_recheck, 3),
                "recheck_mismatch": sc["recheck_mismatch"],
                "est_extra_ms_per_frame": round(sc["est_extra_ms_per_frame"], 1),
                "recheck_detail_top": sc["recheck_detail"][:12],
            }
            # 通过线（任务书②）
            cell["pass"] = bool(cell["dedup_dP_pp"] >= -0.5 and cell["dedup_dR_pp"] >= 0.0
                                and cell["d_order_inv"] <= 0)
            # 收益线：帧均复核增量 ≤4 行
            cell["feasible_ms"] = bool(d_recheck <= 4.0)
            result["caches"][name][str(budget)] = cell
            print(f"[{name}] budget={budget} dP={cell['dedup_dP_pp']} dR={cell['dedup_dR_pp']} "
                  f"dInv={cell['d_order_inv']} dRem={cell['d_removed']} hit={cell['hit_rate']:.3f} "
                  f"recheck/f={cell['recheck_rows_per_frame']:.2f}(+{cell['d_recheck_rows_per_frame']:.2f}) "
                  f"mismatch={cell['recheck_mismatch']} ~{cell['est_extra_ms_per_frame']}ms "
                  f"pass={cell['pass']}", flush=True)
        g = {str(b): result["caches"][name][str(b)]["pass"] for b in BUDGETS if b > 0}
        result["gate"][name] = g
    result["gate"]["budget_pass_summary"] = {
        str(b): all(result["caches"][n][str(b)]["pass"] for n in CACHES)
        for b in BUDGETS if b > 0
    }
    result["gate"]["budget_feasible_summary"] = {
        str(b): all(result["caches"][n][str(b)]["feasible_ms"] for n in CACHES)
        for b in BUDGETS if b > 0
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "recheck_budget_scan.json").write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                                  encoding="utf-8")
    print("=== budget pass summary:", result["gate"]["budget_pass_summary"], flush=True)
    print("=== budget feasible summary:", result["gate"]["budget_feasible_summary"], flush=True)
    print("saved recheck_budget_scan.json", flush=True)


if __name__ == "__main__":
    main()
