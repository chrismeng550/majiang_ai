# -*- coding: utf-8 -*-
"""主线 r23 独立复算（RT 第十六轮，交接 1390）。

原则：不誊写 report.md 的数字，全部从**已落盘产物**重算，逐项比对。
覆盖：
  A. 任务①口径：从 outputs/handoff_1380/RT/frame_budget.json 重算 1261/883/378/443/65 与帧分类。
  B. 门禁①离线双口径：自己重放三缓存（thr=0.85 / 0.80 / 0.90 三阈值 + base），重算配对 delta 与 churn，
     与 report 声称的 "0.85 全 0.00pp" 和落盘 offline_ab.json（thr=0.8, overall_pass=false）比对。
  C. 门禁②ABBA：从 abba_pass_00..03.json 用 COORD_paired_eval 重算 4 对 delta 与均值±sd。
  D. 门禁④帧耗时：从 frame_budget_off.json / frame_budget_on.json 重算均值表与送复核行数。
  E. 门禁红线：新开关默认 0、flags.py 只新增 3 行且其他默认值逐字未变、过滤链顺序未变、
     refine_gates 关闭时逐字节等价、未写 data/learning/corrections.db（mtime 核验）、
     未引用 280_320 留出段、无 git 写痕迹（reflog 时间线核验）。
产物：outputs/handoff_1390/MAIN/recheck_rt_1390_result.json（只写 MAIN，不碰 RT 目录）。
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RT = ROOT / "outputs" / "handoff_1390" / "RT"
MAIN = ROOT / "outputs" / "handoff_1390" / "MAIN"
for p in (str(ROOT), str(ROOT / "outputs" / "pkg_live"), str(ROOT / "outputs" / "handoff_1226"),
          str(ROOT / "outputs" / "mainline_1228")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("MAHJONG_WHITE_FIX", "1")
os.environ.setdefault("MAHJONG_ML_R8_STALE_REPLACE", "0")
os.environ.setdefault("MAHJONG_RECHECK_CONFLICT", "0")
os.environ.setdefault("MAHJONG_BLIND_FRAME_GUARD", "0")

CACHES = {
    "dense_40_100_s3": (ROOT / "outputs/pkg_live/cache_dyn_40_100_s3.pkl", (40.0, 100.0)),
    "dense_100_145": (ROOT / "outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl", (100.0, 145.0)),
    "sparse_40_100": (ROOT / "outputs/pkg_live/cache_dyn_40_100.pkl", (40.0, 100.0)),
}
WIND_TILES = {"东风", "南风", "西风", "北风", "红中", "发财", "白板"}
report: dict = {}


# ---------------------------------------------------------------- A. 口径复算
def recheck_count_probe() -> dict:
    frames = json.loads((ROOT / "outputs/handoff_1380/RT/frame_budget.json").read_text(encoding="utf-8"))["frames"]
    s_all = s_hit = s_rin = s_skip = 0
    n_refine = n_eq = n_recur = 0
    recur_extra_per_frame = []
    for f in frames:
        a, h, rin, rs = (f.get("refine_all_rows", 0), f.get("refine_known_hit", 0),
                         f.get("refine_rows_in", 0), f.get("refine_rows_skipped", 0))
        s_all += a; s_hit += h; s_rin += rin; s_skip += rs
        if a:
            n_refine += 1
            extra = rin - (a - h)
            if extra == 0:
                n_eq += 1
            else:
                n_recur += 1
                recur_extra_per_frame.append(extra)
    landed = json.loads((RT / "count_probe_result.json").read_text(encoding="utf-8"))
    claim = {
        "n_frames": len(frames), "sum_all": s_all, "sum_hit": s_hit, "sum_todo": s_all - s_hit,
        "sum_rows_in": s_rin, "sum_skipped": s_skip, "sum_recur_extra": s_rin - (s_all - s_hit),
        "n_with_refine": n_refine, "n_eq_no_recur": n_eq, "n_recur": n_recur,
        "recur_extras": sorted(recur_extra_per_frame),
        "single_row_cost_ms": round(47.3 * 95 / (s_all - s_hit), 2) if (s_all - s_hit) else None,
    }
    return {
        "recomputed": claim,
        "landed": {k: landed.get("totals", {}).get(k) for k in
                   ("sum_all", "sum_hit", "sum_rows_in", "sum_skipped", "sum_recur_extra")},
        "landed_frames": landed.get("frame_equation", {}),
        "report_claim": {"sum_all": 1261, "sum_hit": 883, "sum_todo": 378, "sum_rows_in": 443,
                         "sum_recur_extra": 65, "n_with_refine": 99, "n_eq": 88, "n_recur": 11,
                         "recur_extras": [3, 4, 9, 3, 6, 4, 9, 7, 6, 11, 8], "row_cost_ms": 11.9},
    }


# ---------------------------------------------------------------- B. 离线双口径重放
def _replay(path: Path, seg, thr: float | None):
    import eval_dynamic_ab as E
    import dead_ledger_eval_lib as L
    from mahjong.vision_auto import _box_in_known, _white_fixture_reject
    from mahjong.river_ledger import apply_strict_lock_policy
    from mahjong.ml_r12_stale_release_cand import install_ml_r12_release
    from mahjong.locked_label_audit import install_displaced_track_release
    from mahjong.dead_ledger import filter_dead_history_rows
    from mahjong.fp_filter_cand import apply_fp_filter
    from mahjong.live_server import (_drop_stale_occluded_history, _filter_hand_band_history,
                                     _exclude_meldzone_ledger_rows)
    from mahjong.table_regions import meld_zone_of_box

    items = pickle.loads(path.read_bytes())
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
    prod = []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        rows, _ = _white_fixture_reject(rows)
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = []
        for r in rows:
            if _box_in_known(r["box"], known):
                rows_in.append(E._strip_cls(r))
                continue
            dc = float(r.get("det_conf") if r.get("det_conf") is not None else r.get("conf") or 0.0)
            lab = str(r.get("det_tile") or r.get("tile") or "")
            if thr is not None and dc >= thr and lab not in WIND_TILES:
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
        prod.append((t, L.filter_output_rows(pack)))
    return prod, n_skip


def recheck_offline() -> dict:
    import COORD_paired_eval as CE
    import dead_ledger_eval_lib as L
    out = {}
    for name, (path, seg) in CACHES.items():
        assert "280_320" not in path.name
        base, _ = _replay(path, seg, None)
        mb = L.eval_frames(base, seg)
        arms = {}
        for thr in (0.90, 0.85, 0.80):
            cand, n_skip = _replay(path, seg, thr)
            mc = L.eval_frames(cand, seg)
            d = CE.compare_arms(base, cand, seg=seg)["paired"]["dedup_gt"]["m45"]["delta"]
            dr = CE.compare_arms(base, cand, seg=seg)["paired"]["raw_gt"]["m45"]["delta"]
            cb, cc = mb["churn"], mc["churn"]
            arms[str(thr)] = {
                "dP_pp": d["dP_pp"], "dR_pp": d["dR_pp"], "dTop1_pp": d["dTop1_pp"],
                "raw_dP_pp": dr["dP_pp"], "raw_dR_pp": dr["dR_pp"],
                "d_removed": cc["removed_events"] - cb["removed_events"],
                "d_renamed": cc["renamed_at_pos_events"] - cb["renamed_at_pos_events"],
                "d_order_inv": cc["order_inversions"] - cb["order_inversions"],
                "n_skip": n_skip,
                "pass": bool(d["dP_pp"] >= 0 and d["dR_pp"] >= 0 and d["dTop1_pp"] >= 0
                             and dr["dP_pp"] >= 0 and dr["dR_pp"] >= 0
                             and (cc["order_inversions"] - cb["order_inversions"]) <= 0
                             and (cc["removed_events"] - cb["removed_events"]) <= 0),
            }
        out[name] = {"base": {"P": mb["precision"], "R": mb["recall"], "Top1": mb["top1"],
                              "churn": [mb["churn"]["removed_events"], mb["churn"]["renamed_at_pos_events"],
                                        mb["churn"]["order_inversions"]]},
                     "arms": arms}
    return out


# ---------------------------------------------------------------- C. ABBA 复算
def recheck_abba() -> dict:
    sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))
    import COORD_paired_eval as CE
    seq = ["base", "c1", "base", "c1"]
    payloads = {"base": [], "c1": []}
    for i, mode in enumerate(seq):
        p = RT / f"abba_pass_{i:02d}_{mode}.json"
        payloads[mode].append(json.loads(p.read_text(encoding="utf-8")))
    pairs = []
    for pb in payloads["base"]:
        for pc in payloads["c1"]:
            comp = CE.compare_arms(pb["frames"], pc["frames"], seg=(60.0, 100.0))
            d = comp["paired"]["dedup_gt"]["m45"]["delta"]
            pairs.append({"dP": d["dP_pp"], "dR": d["dR_pp"], "dT1": d["dTop1_pp"],
                          "n_common": comp["n_common_snaps"]})
    def agg(key):
        vals = [p[key] for p in pairs]
        mean = sum(vals) / len(vals)
        sd = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
        return {"mean": round(mean, 3), "sd": round(sd, 3)}
    # 同臂噪声底（base vs base、c1 vs c1）
    intra = {}
    comp = CE.compare_arms(payloads["base"][0]["frames"], payloads["base"][1]["frames"], seg=(60.0, 100.0))
    intra["base_vs_base_dP"] = comp["paired"]["dedup_gt"]["m45"]["delta"]["dP_pp"]
    comp = CE.compare_arms(payloads["c1"][0]["frames"], payloads["c1"][1]["frames"], seg=(60.0, 100.0))
    intra["c1_vs_c1_dP"] = comp["paired"]["dedup_gt"]["m45"]["delta"]["dP_pp"]
    landed = json.loads((RT / "abba_summary.json").read_text(encoding="utf-8"))
    return {"recomputed_pairs": pairs, "recomputed_agg": {k: agg(k) for k in ("dP", "dR", "dT1")},
            "intra_arm_noise": intra,
            "landed_pairs": landed["pairs"], "landed_agg": landed["paired_agg"],
            "landed_cls": {"base": landed["n_cls_mean_base"], "c1": landed["n_cls_mean_c1"]},
            "gate_strict_per_pair": all(p["dP"] >= 0 and p["dR"] >= 0 and p["dT1"] >= 0 for p in pairs)}


# ---------------------------------------------------------------- D. 帧耗时复算
def recheck_frame_budget() -> dict:
    def means(p: Path) -> dict:
        frames = json.loads(p.read_text(encoding="utf-8"))["frames"]
        def mean(k):
            vals = [f[k] for f in frames if f.get(k) is not None]
            return round(sum(vals) / max(1, len(vals)), 2)
        tot = lambda k: sum(f.get(k, 0) or 0 for f in frames)
        return {"n": len(frames), "frame_total": mean("frame_total_ms"), "detect": mean("detect_ms"),
                "cls": mean("cls_ms"), "cls_table_refine": mean("cls_ms__table_refine"),
                "motion": mean("motion_ms"), "decode": mean("decode_ms"),
                "rows_in": tot("refine_rows_in"), "all_rows": tot("refine_all_rows"),
                "known_hit": tot("refine_known_hit")}
    off, on = means(RT / "frame_budget_off.json"), means(RT / "frame_budget_on.json")
    landed = json.loads((RT / "frame_budget_cmp.json").read_text(encoding="utf-8"))
    return {"recomputed_off": off, "recomputed_on": on,
            "delta_frame_total": round(on["frame_total"] - off["frame_total"], 2),
            "delta_rows_in": on["rows_in"] - off["rows_in"],
            "landed": landed,
            "note": "report 门禁④表称 off 送复核 388 / on 428；本处按 refine_rows_in 总和与 (all-known_hit) 两口径分别核"}


# ---------------------------------------------------------------- E. 红线核验
def recheck_gates() -> dict:
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout
    out: dict = {}
    # E1 新开关默认值
    from mahjong.flags import FLAG_DEFAULTS
    out["flag_defaults"] = {k: FLAG_DEFAULTS.get(k) for k in
                            ("MAHJONG_REFINE_SKIP_HIGHCONF", "MAHJONG_REFINE_SKIP_CONF",
                             "MAHJONG_REFINE_SKIP_WIND_EXEMPT")}
    # E2 flags.py diff 只新增 3 行、无其他默认值变化
    d = git("diff", "--numstat", "mahjong/flags.py").split()
    diff = git("diff", "mahjong/flags.py")
    removed_defaults = [l for l in diff.splitlines()
                        if l.startswith("-") and not l.startswith("---") and '"' in l]
    out["flags_numstat"] = {"added": d[0], "removed": d[1]} if d else {}
    out["flags_removed_lines"] = removed_defaults
    # E3 其余 mahjong/tests 改动清单
    st = [l for l in git("status", "--porcelain").splitlines() if l.strip()]
    out["status"] = st
    out["tracked_modified"] = [l for l in st if l.startswith(" M")]
    # E4 vision_classify / 其他候选模块未被删改
    out["vision_classify_changed"] = any("vision_classify" in l for l in st)
    # E5 corrections.db mtime
    db = ROOT / "data" / "learning" / "corrections.db"
    out["corrections_db_mtime"] = __import__("datetime").datetime.fromtimestamp(db.stat().st_mtime).isoformat()
    # E6 refine_gates 关闭时逐字节等价
    import mahjong.refine_gates as RG
    for k in ("MAHJONG_REFINE_SKIP_HIGHCONF", "MAHJONG_REFINE_SKIP_CONF", "MAHJONG_REFINE_SKIP_WIND_EXEMPT"):
        os.environ.pop(k, None)
    rows = [{"tile": "5万", "det_tile": "5万", "conf": 0.95, "det_conf": 0.95},
            {"tile": "西风", "det_tile": "西风", "conf": 0.99, "det_conf": 0.99}]
    todo, skipped = RG.filter_highconf_rows(rows)
    out["default_off_identity"] = {"todo_is_same_object": todo is rows, "skipped_empty": skipped == []}
    out["default_threshold"] = RG.refine_skip_conf()
    # E7 脚本内 280_320 断言存在
    src = (RT / "eval_offline_rt_1390.py").read_text(encoding="utf-8") + \
          (RT / "abba_cpu_1x.py").read_text(encoding="utf-8")
    out["holdout_assert_present"] = "280_320" in src
    # E8 git reflog：模型运行时段（20:53–22:25）无 commit/reset/checkout 痕迹
    rl = git("reflog", "-8", "--date=iso")
    out["reflog"] = [l.strip() for l in rl.splitlines()]
    return out


def main() -> None:
    report["A_count_probe"] = recheck_count_probe()
    report["B_offline_ab"] = recheck_offline()
    report["C_abba"] = recheck_abba()
    report["D_frame_budget"] = recheck_frame_budget()
    report["E_gates"] = recheck_gates()
    MAIN.mkdir(parents=True, exist_ok=True)
    (MAIN / "recheck_rt_1390_result.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: (v if k != "B_offline_ab" else {n: a["arms"] for n, a in v.items()})
                      for k, v in report.items()}, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()
