# -*- coding: utf-8 -*-
"""RT 第十六轮 C1 门禁①：离线双口径 A/B（MAHJONG_REFINE_SKIP_HIGHCONF）。

口径：与 1360 轮同款——make_memory + 白门 + 位移解绑 60/3 + R12 + PROD 全链视图。
臂：base（不开 C1）vs cand（thr 读 MAHJONG_REFINE_SKIP_CONF，默认 0.90）。
缓存：稠密 40_100_s3 + 100_145（proposal_eval_1227）+ 稀疏 40_100；断言不得引用 280_320 留出段。
门禁：dedup_gt.m45 配对 delta P/R/Top1 >= 0；churn removed/renamed/order_inv 不升（顺序不劣化）。
产出 outputs/handoff_1390/RT/offline_ab.json。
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

import eval_dynamic_ab as E  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402
import COORD_paired_eval as CE  # noqa: E402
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

OUT = ROOT / "outputs" / "handoff_1390" / "RT"
CACHES = {
    "dense_40_100_s3": (ROOT / "outputs/pkg_live/cache_dyn_40_100_s3.pkl", (40.0, 100.0)),
    "dense_100_145": (ROOT / "outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl", (100.0, 145.0)),
    "sparse_40_100": (ROOT / "outputs/pkg_live/cache_dyn_40_100.pkl", (40.0, 100.0)),
}
THR = float(os.environ.get("MAHJONG_REFINE_SKIP_CONF", "0.90") or 0.90)
WIND_EXEMPT = os.environ.get("MAHJONG_REFINE_SKIP_WIND_EXEMPT", "1") not in ("0", "false", "off", "no", "")
WIND_TILES = {"东风", "南风", "西风", "北风", "红中", "发财", "白板"}


def _should_skip(r: dict) -> bool:
    dc = float(r.get("det_conf") if r.get("det_conf") is not None else r.get("conf") or 0.0)
    if dc < THR:
        return False
    if WIND_EXEMPT and str(r.get("det_tile") or r.get("tile") or "") in WIND_TILES:
        return False
    return True


def replay(cache_path: Path, seg, thr_enabled: bool):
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
    n_skip = 0
    prod_frames = []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        rows, _ = _white_fixture_reject(rows)
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = []
        for r in rows:
            if _box_in_known(r["box"], known):
                rows_in.append(E._strip_cls(r))
            elif thr_enabled and _should_skip(r):
                r2 = E._strip_cls(r)
                r2.pop("cls_skipped", None)
                r2["highconf_skipped"] = True
                rows_in.append(r2)
                n_skip += 1
            else:
                rows_in.append(dict(r))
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
    return prod_frames, n_skip


def main() -> None:
    for name, (p, _) in CACHES.items():
        assert "280_320" not in p.name, f"HOLDOUT_FORBIDDEN: {name}"
    result = {"thr": THR, "wind_exempt": WIND_EXEMPT, "caches": {}, "gate": {}}
    for name, (path, seg) in CACHES.items():
        fb, _ = replay(path, seg, False)
        fc, n_skip = replay(path, seg, True)
        mb = L.eval_frames(fb, seg)
        mc = L.eval_frames(fc, seg)
        paired = CE.compare_arms(fb, fc, seg=seg)["paired"]
        d1 = paired["dedup_gt"]["m45"]["delta"]
        d2 = paired["raw_gt"]["m45"]["delta"]
        churn_b = mb["churn"]
        churn_c = mc["churn"]
        gate = {
            "dedup_dP_pp": d1["dP_pp"], "dedup_dR_pp": d1["dR_pp"], "dedup_dTop1_pp": d1["dTop1_pp"],
            "raw_dP_pp": d2["dP_pp"], "raw_dR_pp": d2["dR_pp"],
            "d_removed": churn_c["removed_events"] - churn_b["removed_events"],
            "d_renamed": churn_c["renamed_at_pos_events"] - churn_b["renamed_at_pos_events"],
            "d_order_inv": churn_c["order_inversions"] - churn_b["order_inversions"],
            "n_highconf_skipped": n_skip,
        }
        gate["pass"] = bool(
            gate["dedup_dP_pp"] >= 0.0 and gate["dedup_dR_pp"] >= 0.0 and gate["dedup_dTop1_pp"] >= 0.0
            and gate["raw_dP_pp"] >= 0.0 and gate["raw_dR_pp"] >= 0.0
            and gate["d_order_inv"] <= 0 and gate["d_removed"] <= 0)
        result["caches"][name] = {
            "base": {"P": mb["precision"], "R": mb["recall"], "Top1": mb["top1"],
                     "churn": [churn_b["removed_events"], churn_b["renamed_at_pos_events"], churn_b["order_inversions"]]},
            "cand": {"P": mc["precision"], "R": mc["recall"], "Top1": mc["top1"],
                     "churn": [churn_c["removed_events"], churn_c["renamed_at_pos_events"], churn_c["order_inversions"]]},
            "paired_dedup_m45": d1, "paired_raw_m45": d2,
            "gate": gate,
        }
        result["gate"][name] = gate
        print(f"[{name}] base P={mb['precision']} T1={mb['top1']} | cand P={mc['precision']} T1={mc['top1']} "
              f"| skip={n_skip} | gate={gate['pass']} dP={d1['dP_pp']} dR={d1['dR_pp']} dT1={d1['dTop1_pp']}", flush=True)
    result["gate"]["overall_pass"] = all(result["gate"][n]["pass"] for n in CACHES)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "offline_ab.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("=== GATE overall_pass:", result["gate"]["overall_pass"], flush=True)
    print("saved offline_ab.json", flush=True)


if __name__ == "__main__":
    main()
