# -*- coding: utf-8 -*-
"""主线裁决：白门（MAHJONG_WHITE_FIX）开/关 × ML R12 开/关 —— 四格矩阵。

动机：三方脚本基线不一致（ML/RT 的 replay 应用 _white_fixture_reject，DD 没有），
导致稠密 PROD 基线 0.8595/0.7859 vs 0.8631/0.8287 无法互比，R12 的 dR 方向甚至相反
（ML: +2.1pp；DD: −2.9pp）。本脚本在**同一份代码、同一缓存、同一视图链**下只切换白门，
把 R12 的真实增益钉下来。

口径：完整生产视图（history_rows -> _drop_stale_occluded_history(8) -> filter_dead_history_rows
-> _filter_hand_band_history -> apply_fp_filter -> _exclude_meldzone_ledger_rows）
与 RAW 视图（drop_stale8）同时报。红线：不读 280_320 留出；零 ONNX/视频/1x。
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs/pkg_live"))

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
from mahjong.live_server import (  # noqa: E402
    _drop_stale_occluded_history,
    _filter_hand_band_history,
    _exclude_meldzone_ledger_rows,
)
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known, _white_fix_enabled, _white_fixture_reject  # noqa: E402
from mahjong.ml_r12_stale_release_cand import install_ml_r12_release  # noqa: E402

PKG = ROOT / "outputs/pkg_live"
OUT = ROOT / "outputs/handoff_1229/MAIN"
CACHES = {"dense": "cache_dyn_40_100_s3.pkl", "sparse": "cache_dyn_40_100.pkl"}
SEG = (40, 100)


def replay(cache_name: str, *, white: bool, r12: bool):
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    items = pickle.loads((PKG / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    stats = None
    if r12:
        stats = install_ml_r12_release(mem, enabled=True)
    raw_frames, prod_frames = [], []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        if white:
            rows, _ = _white_fixture_reject(list(rows))
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        h1 = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        mz = _exclude_meldzone_ledger_rows(
            apply_fp_filter(_filter_hand_band_history(
                filter_dead_history_rows(h1, hide_occluded=True), [], 1920, 1080),
                now_t=t, tracks=all_tr), 1920, 1080)

        def pack(rs):
            return L.filter_output_rows([
                {"tile": str(r.get("tile") or ""), "box": list(r["box"])}
                for r in rs if not r.get("meld") and not r.get("claimed") and not r.get("predeal")])
        raw_frames.append((t, pack(h1)))
        prod_frames.append((t, pack(mz)))
    return raw_frames, prod_frames, stats


def mets(frames_v):
    m = L.eval_frames(frames_v, SEG)
    ch = m["churn"]
    return {"P": round(m["precision"], 4), "R": round(m["recall"], 4), "Top1": round(m["top1"], 4),
            "correct": m["correct"], "gt": m["gt_rows"], "pred": m["pred_rows"],
            "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]]}


def main():
    os.environ["MAHJONG_ML_R8_STALE_REPLACE"] = "0"
    os.environ["MAHJONG_RECHECK_CONFLICT"] = "0"
    os.environ["MAHJONG_DEAD_TILE_REBIND"] = "0"
    os.environ["MAHJONG_RELEASE_TO_GONE"] = "0"
    result = {"seg": SEG, "caches": {}}
    for name, cache in CACHES.items():
        cells = {}
        for white in (True, False):
            os.environ["MAHJONG_WHITE_FIX"] = "1" if white else "0"
            assert _white_fix_enabled() == white
            for r12 in (False, True):
                raw, prod, stats = replay(cache, white=white, r12=r12)
                cells[f"white{int(white)}_r12{int(r12)}"] = {
                    "RAW": mets(raw), "PROD": mets(prod),
                    "released": (stats or {}).get("released_total", 0),
                }
        base = cells["white1_r120"]
        for k, c in cells.items():
            for view in ("RAW", "PROD"):
                b, v = base[view], c[view]
                c[view]["dP_pp_vs_white1_off"] = round((v["P"] - b["P"]) * 100, 2)
                c[view]["dR_pp_vs_white1_off"] = round((v["R"] - b["R"]) * 100, 2)
                c[view]["dT1_pp_vs_white1_off"] = round((v["Top1"] - b["Top1"]) * 100, 2)
        result["caches"][name] = cells
        print(f"=== {name}")
        for k in sorted(cells):
            c = cells[k]
            print(f"  {k}: PROD P={c['PROD']['P']:.4f} R={c['PROD']['R']:.4f} T1={c['PROD']['Top1']:.4f} "
                  f"churn={c['PROD']['churn']} rel={c['released']} | "
                  f"dR={c['PROD']['dR_pp_vs_white1_off']:+.2f}pp")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "wfix_matrix.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT / "wfix_matrix.json")


if __name__ == "__main__":
    main()
