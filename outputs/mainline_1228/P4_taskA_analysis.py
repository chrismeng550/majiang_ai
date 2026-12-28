# -*- coding: utf-8 -*-
"""P4 任务 A：①假副露解剖（逐轨迹可信性 + GT 邻近判定 + 视图去向）②fp_filter 单环消融。
纯 pkl 快照回放，零 ONNX/零视频/零 1x；不读留出缓存；单进程串行。
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import P1_replay_lib as P1  # noqa: E402
import P4_replay_snapshots as PS  # noqa: E402
import P4_view_policy as VP  # noqa: E402
import replay_official as R  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402
import COORD_paired_eval as CE  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402

OUT = HERE / "P4_taskA_results.json"


def nearest_gt(box, glist):
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    best, bd = None, 1e9
    for g in glist:
        d = math.hypot(cx - float(g["cx"]), cy - float(g["cy"]))
        if d < bd:
            bd, best = d, g
    return best, bd


def gt_at(t, gt_snaps):
    if not gt_snaps:
        return None
    tg = min(gt_snaps.keys(), key=lambda k: abs(k - t))
    return gt_snaps[tg] if abs(tg - t) <= L.TOL_S else None


def part1_meld_anatomy(results):
    gt_snaps = {t: g for t, g in L.gt_snapshots().items() if 40 - L.TOL_S <= t <= 100 + L.TOL_S}
    anatomy = {}
    cases = []
    for tag, items in (
        ("dense0.3", P1.load_cache(P1.DENSE_NAME)),
        ("step0.9", P1.resample_with_phase(P1.load_cache(P1.DENSE_NAME), 0.9, 0.0)),
        ("step1.2", P1.resample_with_phase(P1.load_cache(P1.DENSE_NAME), 1.2, 0.0)),
    ):
        snaps = PS.run_upstream_snapshots(items)
        seen_tids = set()
        stats = Counter()
        per_case = {}
        for sn in snaps:
            t = sn["t"]
            glist = gt_at(t, gt_snaps) or []
            hr_ids = set()
            for r in sn["hr"]:
                v = r.get("track_id")
                if v is not None:
                    hr_ids.add(int(v))
            melds_by_id = {}
            for m in sn["melds"]:
                try:
                    melds_by_id[int(m.get("id"))] = m
                except (TypeError, ValueError):
                    pass
            for tr in sn["tracks"]:
                tid = int(getattr(tr, "track_id", -1) or -1)
                claimed = bool(getattr(tr, "claimed", False))
                mid = getattr(tr, "meld_id", None)
                if not claimed and mid is None:
                    continue
                key = (tag, tid)
                first = key not in per_case
                trusted, reason = VP.is_trusted_meld(
                    tr, melds_by_id, now_t=t,
                    kwargs=VP.RECOMMENDED_CONFIG["trusted_meld_kwargs"],
                    meld_zone_lookup=PS.meld_zone_lookup_default,
                )
                g, gd = (nearest_gt(getattr(tr, "box", [0, 0, 1, 1]), glist) if glist else (None, 9999.0))
                zone = PS.meld_zone_lookup_default(getattr(tr, "box", None))
                stats["meld_track_frames"] += 1
                if trusted:
                    stats["trusted_frames"] += 1
                else:
                    stats["untrusted_frames"] += 1
                if first:
                    stats["meld_tracks"] += 1
                    stats["untrusted_tracks" if not trusted else "trusted_tracks"] += 1
                    if not trusted and g is not None and gd <= 45.0:
                        stats["untrusted_near_gt_tracks"] += 1
                    if trusted and (zone or True) and (g is None or gd > 60.0):
                        stats["trusted_reasonable_tracks"] += 1
                if tid not in hr_ids:
                    stats["excluded_from_history_rows_frames"] += 1
                    if first:
                        stats["excluded_tracks"] += 1
                if first and len(cases) < 40 and not trusted:
                    cases.append({
                        "input": tag, "t": round(t, 3), "track_id": tid,
                        "meld_id": mid, "claimed": claimed,
                        "label": getattr(tr, "label", None),
                        "box": [round(float(x), 1) for x in (getattr(tr, "box", None) or [])],
                        "meld_source": (melds_by_id.get(int(mid), {}) or {}).get("source") if mid is not None else None,
                        "meld_uncertain": (melds_by_id.get(int(mid), {}) or {}).get("uncertain") if mid is not None else None,
                        "meld_zone_of_box": zone,
                        "trust_reason": reason,
                        "near_gt_tile": (str(g["tile"]) if g is not None else None),
                        "near_gt_dist": (round(gd, 1) if g is not None else None),
                        "in_history_rows": tid in hr_ids,
                    })
                per_case[key] = True
        anatomy[tag] = {
            "stats": dict(stats),
            "melds_final": [{"id": m.get("id"), "action": m.get("action"), "player": m.get("player"),
                             "tile": m.get("tile"), "tiles": m.get("tiles"), "source": m.get("source"),
                             "uncertain": m.get("uncertain"), "t": m.get("t"),
                             "track_ids": m.get("track_ids")} for m in snaps[-1]["melds"]],
        }
    # 去重后保 6+ 条案例
    uniq_cases = []
    seen = set()
    for c in cases:
        k = (c["input"], c["track_id"])
        if k in seen:
            continue
        seen.add(k)
        uniq_cases.append(c)
    anatomy["cases_untrusted"] = uniq_cases[:14]
    results["taskA1_meld_anatomy"] = anatomy
    print("A1 假副露解剖:", json.dumps({k: v["stats"] for k, v in anatomy.items() if k != "cases_untrusted"}, ensure_ascii=False))
    for c in uniq_cases[:6]:
        print("  case:", json.dumps(c, ensure_ascii=False))


BASE_CFG = {"stab_enabled": True, "v4_enabled": False, "reinstate_untrusted_meld": False}


def part2_fp_ablation(results):
    inputs = []
    d = P1.load_cache(P1.DENSE_NAME)
    inputs.append(("dense0.3", d))
    inputs.append(("step0.9", P1.resample_with_phase(d, 0.9, 0.0)))
    inputs.append(("step1.2", P1.resample_with_phase(d, 1.2, 0.0)))
    inputs.append(("native_sparse", P1.load_cache(P1.SPARSE_NAME)))

    knobs = {
        "fp_hide_unstable_off": {"fp_overrides": {"hide_unstable": False}},
        "fp_low_conf_always": {"fp_overrides": {"low_conf_scope": "always"}},
        "fp_low_conf_not_stable": {"fp_overrides": {"low_conf_scope": "not_stable"}},
        "fp_hide_conflict_off": {"fp_overrides": {"hide_conflict_mismatch": False}},
        "fp_dedup25": {"fp_overrides": {"dedup_px": 25.0}},
        "fp_dedup20": {"fp_overrides": {"dedup_px": 20.0}},
        "fp_dedup_priority_default": {"fp_overrides": {"dedup_priority": "default"}},
        "fp_max_misses_visible3": {"fp_overrides": {"max_misses_visible": 3}},
        "fp_max_misses_visible2": {"fp_overrides": {"max_misses_visible": 2}},
        "fp_max_unseen_s2": {"fp_overrides": {"max_unseen_s": 2.0}},
        "fp_max_unseen_s3": {"fp_overrides": {"max_unseen_s": 3.0}},
        "drop_stale_4": {"drop_stale_kwargs": {"max_misses": 4}},
        "drop_stale_2": {"drop_stale_kwargs": {"max_misses": 2}},
        "dead_ledger_view_off": {"dead_ledger_view": False},
    }

    out = {}
    for tag, items in inputs:
        snaps = PS.run_upstream_snapshots(items, policy="prod_fast_exact" if tag != "dense0.3" else "full")
        # 基线臂
        arms = {"baseline": BASE_CFG}
        arms.update(knobs)
        res_arms = {}
        gt_map = CE.load_gt_snapshots()
        base_frames = None
        base_official = None
        for arm, cfg in arms.items():
            stab = VP.make_stabilizer(v4_enabled=bool(cfg.get("v4_enabled", False)),
                                      v4_kwargs=cfg.get("v4_kwargs"))
            state = {"stab": stab, "reincluded": 0}
            u_frames, all_frames = [], []
            for sn in snaps:
                out_rows = VP.compute_view_from_snapshot(
                    sn["hr"], sn["tracks"], sn["melds"], t=sn["t"], motion=sn["motion"],
                    hand_boxes=[], bowl_box=sn["bowl_box"],
                    bowl_gate=BOWL_GATE[0], cfg=cfg, state=state,
                    meld_zone_lookup=PS.meld_zone_lookup_default,
                )
                all_frames.append((sn["t"], out_rows))
                u_frames.append((sn["t"], R.unowned_of(out_rows)))
            official = L.eval_frames(u_frames, (40, 100))
            res_arms[arm] = {"frames": u_frames, "official": {
                "P": official["precision"], "R": official["recall"], "Top1": official["top1"],
                "pos_R": official["pos_recall"], "snaps": official["snap_times"],
                "churn": [official["churn"]["removed_events"], official["churn"]["renamed_at_pos_events"],
                          official["churn"]["order_inversions"]],
            }, "over4_max": PS.over4_stats(u_frames), "stab_created": getattr(stab, "created_count", None)}
            if arm == "baseline":
                base_frames = u_frames
                base_official = res_arms[arm]["official"]
        row = {"baseline": base_official, "knobs": {}}
        for arm, v in res_arms.items():
            if arm == "baseline":
                continue
            cmp = CE.compare_arms(base_frames, v["frames"], gt_map=gt_map, seg=(40, 100))
            ded = cmp["paired"]["dedup_gt"]["m45"]["delta"]
            raw = cmp["paired"]["raw_gt"]["m45"]["delta"]
            row["knobs"][arm] = {
                "official": v["official"], "over4_max": v["over4_max"],
                "paired_dedup_m45": ded, "paired_raw_m45": raw,
            }
        out[tag] = row
        print(f"[{tag}] baseline={json.dumps(base_official)}")
        for arm, v in row["knobs"].items():
            print(f"   {arm:30s} dP={v['paired_dedup_m45']['dP_pp']:+.2f} dR={v['paired_dedup_m45']['dR_pp']:+.2f} "
                  f"dTop1={v['paired_dedup_m45']['dTop1_pp']:+.2f} churn={v['official']['churn']}")
    results["taskA2_fp_ablation"] = out


BOWL_GATE = None

if __name__ == "__main__":
    from mahjong.river_ledger import BowlViewGate
    BOWL_GATE = [BowlViewGate()]
    results = {}
    part1_meld_anatomy(results)
    part2_fp_ablation(results)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)
