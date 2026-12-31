# -*- coding: utf-8 -*-
"""RT 1510 轮 K1 保守档门禁①：离线双口径 A/B（MAHJONG_KNOWN_SUPPLY_WIDE）。

口径照 1390（eval_offline_rt_1390.py 同款全链视图 + eval_frames/compare_arms），
差异：A/B 臂只差本开关（replay 内按 env 现场控制 locked_boxes max_miss）。
专项统计（任务书要求）：
  ① known 命中率变化（每臂行均命中率 = _box_in_known 命中行 / 桌面检测行）；
  ② 错名锁死专项：放宽后新增 known 框导致"新牌被吞掉复核"的次数——
     统计每帧「cand 臂命中但 base 臂未命中」的行（=新增吞并），其中
     det_tile != 轨迹锁定牌名 的为高危吞并（西风→南风类事故特征）；
  ③ churn/order_inv 不恶化；④ P/R/Top1 配对 delta。
门禁：P 不降超 0.5pp（dP_pp >= -0.5）、order_inv 不增；余项照 1390 口径参考。
缓存：稠密 40_100_s3 + 100_145 + 稀疏 40_100；断言禁读 280_320。
产出 outputs/handoff_1510/RT/offline_ab.json。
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

OUT = ROOT / "outputs" / "handoff_1510" / "RT"
CACHES = {
    "dense_40_100_s3": (ROOT / "outputs/pkg_live/cache_dyn_40_100_s3.pkl", (40.0, 100.0)),
    "dense_100_145": (ROOT / "outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl", (100.0, 145.0)),
    "sparse_40_100": (ROOT / "outputs/pkg_live/cache_dyn_40_100.pkl", (40.0, 100.0)),
}


def replay(cache_path: Path, seg, supply_wide: bool):
    """supply_wide 控制 MAHJONG_KNOWN_SUPPLY_WIDE（replay 内现场设 env）。"""
    env_key = "MAHJONG_KNOWN_SUPPLY_WIDE"
    old = os.environ.get(env_key)
    os.environ[env_key] = "1" if supply_wide else "0"
    try:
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
        hit_n = 0
        rows_n = 0
        extra_swallow = 0        # cand 命中但 base 未命中——需在第二遍对照；单遍时记"命中明细"
        swallow_detail = []      # (t, det_tile, row_idx)
        for it in items:
            t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
            rows, _ = _white_fixture_reject(rows)
            ids = mem.pick_recheck_ids(t, 4)
            known = mem.locked_boxes(motion, exclude_ids=ids)
            rows_in = []
            for i, r in enumerate(rows):
                rows_n += 1
                if _box_in_known(r["box"], known):
                    hit_n += 1
                    rows_in.append(E._strip_cls(r))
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
        hit_rate = hit_n / rows_n if rows_n else 0.0
        return prod_frames, {"hit_rate": hit_rate, "hit_n": hit_n, "rows_n": rows_n}
    finally:
        if old is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = old


def replay_swallow(cache_path: Path, seg):
    """错名吞并专项：双臂同帧对照 known 命中差异，找「cand 命中但 base 未命中」的行
    （=放宽新增吞并），其中 det_tile 与该位置轨迹锁定牌名不一致的记高危。
    实现：两遍 replay，第二遍（cand 臂）逐帧同时跑 base 臂的 known 对照。
    """
    items = pickle.loads(cache_path.read_bytes())
    mem_b = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080))
    mem_c = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080))
    for m in (mem_b, mem_c):
        apply_strict_lock_policy(m)
        install_displaced_track_release(m, enabled=True,
                                        config={"release_px": 60.0, "streak_required": 3, "only_nonfast": True})
        install_ml_r12_release(m, enabled=True, config={})
    swallows = []      # {"t","det_tile","label_matched"} 新增吞并明细
    n_extra = 0
    n_extra_wrong = 0
    env_key = "MAHJONG_KNOWN_SUPPLY_WIDE"
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        rows, _ = _white_fixture_reject(rows)
        known_b = mem_b.locked_boxes(motion, exclude_ids=mem_b.pick_recheck_ids(t, 4))
        os.environ[env_key] = "1"
        known_c = mem_c.locked_boxes(motion, exclude_ids=mem_c.pick_recheck_ids(t, 4))
        os.environ[env_key] = "0"
        rows_in_b, rows_in_c = [], []
        for r in rows:
            hit_b = _box_in_known(r["box"], known_b)
            hit_c = _box_in_known(r["box"], known_c)
            rows_in_b.append(E._strip_cls(r) if hit_b else dict(r))
            rows_in_c.append(E._strip_cls(r) if hit_c else dict(r))
            if hit_c and not hit_b:
                n_extra += 1
                # 该位置轨迹的锁定牌名：在 mem_c._tracks 里找 box 匹配的轨迹
                label_matched = None
                for tr in mem_c._tracks.values():
                    from mahjong.tm_geometry import box_iou
                    if tr.label is not None and box_iou(tr.box, r["box"]) >= 0.30:
                        label_matched = str(tr.label)
                        break
                det_tile = str(r.get("det_tile") or r.get("tile") or "")
                wrong = label_matched is not None and det_tile != label_matched
                if wrong:
                    n_extra_wrong += 1
                swallows.append({"t": round(t, 2), "det_tile": det_tile,
                                 "locked_label": label_matched, "wrong_label_swallow": wrong})
        mem_b.update(t, rows_in_b, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        mem_c.update(t, rows_in_c, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
    return {"n_extra_swallow": n_extra, "n_wrong_label_swallow": n_extra_wrong,
            "detail": swallows[:200]}


def main() -> None:
    for name, (p, _) in CACHES.items():
        assert "280_320" not in p.name, f"HOLDOUT_FORBIDDEN: {name}"
    result = {"caches": {}, "gate": {}, "swallow": {}}
    for name, (path, seg) in CACHES.items():
        fb, sb = replay(path, seg, False)
        fc, sc = replay(path, seg, True)
        mb = L.eval_frames(fb, seg)
        mc = L.eval_frames(fc, seg)
        paired = CE.compare_arms(fb, fc, seg=seg)["paired"]
        d1 = paired["dedup_gt"]["m45"]["delta"]
        d2 = paired["raw_gt"]["m45"]["delta"]
        churn_b, churn_c = mb["churn"], mc["churn"]
        gate = {
            "dedup_dP_pp": d1["dP_pp"], "dedup_dR_pp": d1["dR_pp"], "dedup_dTop1_pp": d1["dTop1_pp"],
            "raw_dP_pp": d2["dP_pp"], "raw_dR_pp": d2["dR_pp"],
            "d_removed": churn_c["removed_events"] - churn_b["removed_events"],
            "d_renamed": churn_c["renamed_at_pos_events"] - churn_b["renamed_at_pos_events"],
            "d_order_inv": churn_c["order_inversions"] - churn_b["order_inversions"],
            "hit_rate_base": round(sb["hit_rate"], 4), "hit_rate_cand": round(sc["hit_rate"], 4),
            "d_hit_rate_pp": round((sc["hit_rate"] - sb["hit_rate"]) * 100, 2),
            "rows_n": sc["rows_n"],
        }
        # 门禁：P 不降超 0.5pp（dedup+raw 双口径）、order_inv 不增
        gate["pass"] = bool(
            gate["dedup_dP_pp"] >= -0.5 and gate["raw_dP_pp"] >= -0.5 and gate["d_order_inv"] <= 0)
        sw = replay_swallow(path, seg)
        result["swallow"][name] = sw
        result["caches"][name] = {
            "base": {"P": mb["precision"], "R": mb["recall"], "Top1": mb["top1"],
                     "churn": [churn_b["removed_events"], churn_b["renamed_at_pos_events"],
                               churn_b["order_inversions"]], "hit_rate": sb["hit_rate"]},
            "cand": {"P": mc["precision"], "R": mc["recall"], "Top1": mc["top1"],
                     "churn": [churn_c["removed_events"], churn_c["renamed_at_pos_events"],
                               churn_c["order_inversions"]], "hit_rate": sc["hit_rate"]},
            "paired_dedup_m45": d1, "paired_raw_m45": d2,
            "gate": gate,
        }
        result["gate"][name] = gate
        print(f"[{name}] base P={mb['precision']} T1={mb['top1']} hit={sb['hit_rate']:.3f} "
              f"| cand P={mc['precision']} T1={mc['top1']} hit={sc['hit_rate']:.3f} "
              f"| dP={d1['dP_pp']} dR={d1['dR_pp']} dInv={gate['d_order_inv']} "
              f"| swallow={sw['n_extra_swallow']}(wrong={sw['n_wrong_label_swallow']}) "
              f"| gate={gate['pass']}", flush=True)
    result["gate"]["overall_pass"] = all(result["gate"][n]["pass"] for n in CACHES)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "offline_ab.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("=== GATE overall_pass:", result["gate"]["overall_pass"], flush=True)
    print("saved offline_ab.json", flush=True)


if __name__ == "__main__":
    main()
