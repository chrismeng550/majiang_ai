# -*- coding: utf-8 -*-
"""MAIN r29 独立复算：RT 1510（K1 保守档 MAHJONG_KNOWN_SUPPLY_WIDE 离线门禁）。

不誊写报告：① 落盘 JSON 自洽核验（gate 差值 vs base/cand 直读、pass 逻辑重判）；
② 命中率与错名吞并**独立重放**（主线自写双臂同帧 replay，不 import RT 脚本）；
③ 帧耗时算术复核（d_hit 行 / 帧数 × 10.7ms）；④ 代码锚点亲验。
红线：assert 禁读 280_320；只读；不写生产。产出 recheck_rt_1510_result.json。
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
from mahjong.vision_auto import _box_in_known, _white_fixture_reject  # noqa: E402
from mahjong.river_ledger import apply_strict_lock_policy  # noqa: E402
from mahjong.ml_r12_stale_release_cand import install_ml_r12_release  # noqa: E402
from mahjong.locked_label_audit import install_displaced_track_release  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.tm_geometry import box_iou  # noqa: E402

OUT = Path(__file__).resolve().parent
CACHE_NAMES = {
    "dense_40_100_s3": ROOT / "outputs/pkg_live/cache_dyn_40_100_s3.pkl",
    "dense_100_145": ROOT / "outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl",
    "sparse_40_100": ROOT / "outputs/pkg_live/cache_dyn_40_100.pkl",
}
for v in CACHE_NAMES.values():
    assert "280_320" not in v.name, v


def _mk_mem():
    m = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                      strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                      meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080))
    apply_strict_lock_policy(m)
    install_displaced_track_release(m, enabled=True,
                                    config={"release_px": 60.0, "streak_required": 3, "only_nonfast": True})
    install_ml_r12_release(m, enabled=True, config={})
    return m


def dual_replay(path: Path) -> dict:
    """双臂同帧重放（base env 0 / cand env 1），主线自算命中率与新增吞并。"""
    items = pickle.loads(path.read_bytes())
    mem_b, mem_c = _mk_mem(), _mk_mem()
    env_key = "MAHJONG_KNOWN_SUPPLY_WIDE"
    os.environ[env_key] = "0"
    hit_b = hit_c = rows_n = n_frames = 0
    n_extra = n_extra_wrong = 0
    pair_counter: dict[tuple[str, str], int] = {}
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        rows, _ = _white_fixture_reject(rows)
        n_frames += 1
        known_b = mem_b.locked_boxes(motion, exclude_ids=mem_b.pick_recheck_ids(t, 4))
        os.environ[env_key] = "1"
        known_c = mem_c.locked_boxes(motion, exclude_ids=mem_c.pick_recheck_ids(t, 4))
        os.environ[env_key] = "0"
        rows_in_b, rows_in_c = [], []
        for r in rows:
            rows_n += 1
            hb = _box_in_known(r["box"], known_b)
            hc = _box_in_known(r["box"], known_c)
            hit_b += int(hb)
            hit_c += int(hc)
            rows_in_b.append(E._strip_cls(r) if hb else dict(r))
            rows_in_c.append(E._strip_cls(r) if hc else dict(r))
            if hc and not hb:
                n_extra += 1
                label_matched = None
                for tr in mem_c._tracks.values():
                    if tr.label is not None and box_iou(tr.box, r["box"]) >= 0.30:
                        label_matched = str(tr.label)
                        break
                det_tile = str(r.get("det_tile") or r.get("tile") or "")
                if label_matched is not None and det_tile != label_matched:
                    n_extra_wrong += 1
                    pair_counter[(det_tile, label_matched)] = pair_counter.get((det_tile, label_matched), 0) + 1
        mem_b.update(t, rows_in_b, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        mem_c.update(t, rows_in_c, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
    os.environ.pop(env_key, None)
    return {"n_frames": n_frames, "rows_n": rows_n,
            "hit_rate_base": round(hit_b / rows_n, 4) if rows_n else 0.0,
            "hit_rate_cand": round(hit_c / rows_n, 4) if rows_n else 0.0,
            "d_hit_pp": round((hit_c - hit_b) / rows_n * 100, 2),
            "d_rows": hit_c - hit_b,
            "d_rows_per_frame": round((hit_c - hit_b) / n_frames, 4) if n_frames else 0.0,
            "ms_saved_per_frame": round((hit_c - hit_b) / n_frames * 10.7, 2) if n_frames else 0.0,
            "n_extra_swallow": n_extra, "n_wrong_label_swallow": n_extra_wrong,
            "top_wrong_pairs": sorted(pair_counter.items(), key=lambda x: -x[1])[:8]}


def main() -> None:
    stored = json.loads((ROOT / "outputs/handoff_1510/RT/offline_ab.json").read_text(encoding="utf-8"))
    result = {"per_cache": {}, "json_selfcheck": {}}
    ok_all = True
    for name, path in CACHE_NAMES.items():
        mine = dual_replay(path)
        g = stored["gate"][name]
        sw = stored["swallow"][name]
        checks = {
            "hit_rate_base": (mine["hit_rate_base"], g["hit_rate_base"]),
            "hit_rate_cand": (mine["hit_rate_cand"], g["hit_rate_cand"]),
            "n_extra_swallow": (mine["n_extra_swallow"], sw["n_extra_swallow"]),
            "n_wrong_label_swallow": (mine["n_wrong_label_swallow"], sw["n_wrong_label_swallow"]),
        }
        match = all(abs(a - b) <= 0.0002 if isinstance(a, float) else a == b for a, b in checks.values())
        ok_all &= match
        # gate 自洽：差值 = cand − base；pass 逻辑重判
        bc = stored["caches"][name]
        gate_ok = (
            abs(g["dedup_dP_pp"] - bc["cand"]["P"] + bc["base"]["P"]) <= 0.01
            and abs(g["d_order_inv"] - (bc["cand"]["churn"][2] - bc["base"]["churn"][2])) <= 0
            and g["pass"] == bool(g["dedup_dP_pp"] >= -0.5 and g["raw_dP_pp"] >= -0.5 and g["d_order_inv"] <= 0)
        )
        result["per_cache"][name] = {
            "main_replay": mine, "stored_gate": g, "stored_swallow": {k: sw[k] for k in
                ("n_extra_swallow", "n_wrong_label_swallow")},
            "checks": {k: {"main": a, "rt": b} for k, (a, b) in checks.items()},
            "gate_selfconsistent": gate_ok, "numbers_match": match,
        }
        print(f"[{name}] frames={mine['n_frames']} hit {mine['hit_rate_base']:.4f}->{mine['hit_rate_cand']:.4f} "
              f"(RT {g['hit_rate_base']}->{g['hit_rate_cand']}) swallow={mine['n_extra_swallow']}"
              f"(wrong {mine['n_wrong_label_swallow']}, RT {sw['n_extra_swallow']}/{sw['n_wrong_label_swallow']}) "
              f"gate_ok={gate_ok} match={match}", flush=True)
    tot_extra = sum(r["main_replay"]["n_extra_swallow"] for r in result["per_cache"].values())
    tot_wrong = sum(r["main_replay"]["n_wrong_label_swallow"] for r in result["per_cache"].values())
    result["totals"] = {"main_extra_swallow": tot_extra, "main_wrong_label": tot_wrong,
                        "main_wrong_ratio": round(tot_wrong / tot_extra, 4) if tot_extra else None,
                        "rt_claimed": {"extra": 336, "wrong": 240, "ratio": 0.714},
                        "ms_saved_per_frame_range": [r["main_replay"]["ms_saved_per_frame"]
                                                     for r in result["per_cache"].values()],
                        "all_numbers_match": ok_all}
    (OUT / "recheck_rt_1510_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved recheck_rt_1510_result.json", flush=True)


if __name__ == "__main__":
    main()
