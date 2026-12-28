# -*- coding: utf-8 -*-
"""P4 收尾消融：在「关稳定器」强基线链上，单独验证 fp_filter 总开关 / dedup20 / 假副露回补 的贡献。"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import P1_replay_lib as P1  # noqa: E402
import P4_replay_snapshots as PS  # noqa: E402
import P4_view_policy as VP  # noqa: E402
import replay_official as R  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402
import COORD_paired_eval as CE  # noqa: E402

OUT = HERE / "P4_nostab_ablation.json"

ARMS = {
    "base_nostab": {"stab_enabled": False},
    "nostab_fp_off": {"stab_enabled": False, "fp_overrides": {"hide_unstable": False}},
    "nostab_dedup20": {"stab_enabled": False, "fp_overrides": {"dedup_px": 20.0}},
    "nostab_reinstate": {"stab_enabled": False, "reinstate_untrusted_meld": True},
    "nostab_fp_off_dedup20": {"stab_enabled": False,
                              "fp_overrides": {"hide_unstable": False, "dedup_px": 20.0}},
}


def main():
    gt_map = CE.load_gt_snapshots()
    d = P1.load_cache(P1.DENSE_NAME)
    inputs = [
        ("dense0.3", d, (40, 100), "full"),
        ("step0.9_ph0.0", P1.resample_with_phase(d, 0.9, 0.0), (40, 100), "prod_fast_exact"),
        ("step1.2_ph0.0", P1.resample_with_phase(d, 1.2, 0.0), (40, 100), "prod_fast_exact"),
        ("native_sparse", P1.load_cache(P1.SPARSE_NAME), (40, 100), "prod_fast_exact"),
    ]
    out = {}
    for tag, items, seg, policy in inputs:
        snaps = PS.run_upstream_snapshots(items, policy=policy)
        arm_res = {}
        for arm, cfg in ARMS.items():
            state = {"stab": None, "reincluded": 0}
            u_frames = []
            for sn in snaps:
                rows = VP.compute_view_from_snapshot(
                    sn["hr"], sn["tracks"], sn["melds"], t=sn["t"], motion=sn["motion"],
                    hand_boxes=[], bowl_box=sn["bowl_box"], bowl_gate=BOWL_GATE[0],
                    cfg=cfg, state=state, meld_zone_lookup=PS.meld_zone_lookup_default,
                )
                u_frames.append((sn["t"], R.unowned_of(rows)))
            official = L.eval_frames(u_frames, seg)
            arm_res[arm] = {"frames": u_frames, "metrics": {
                "P": official["precision"], "R": official["recall"], "Top1": official["top1"],
                "pos_R": official["pos_recall"],
                "churn": [official["churn"]["removed_events"], official["churn"]["renamed_at_pos_events"],
                          official["churn"]["order_inversions"]],
                "over4_max": PS.over4_stats(u_frames), "reincluded": state["reincluded"],
            }}
        cmps = {}
        for arm in ("nostab_fp_off", "nostab_dedup20", "nostab_reinstate", "nostab_fp_off_dedup20"):
            cmps[f"{arm} - base_nostab"] = CE.compare_arms(
                arm_res["base_nostab"]["frames"], arm_res[arm]["frames"], gt_map=gt_map, seg=seg)
        out[tag] = {"metrics": {a: v["metrics"] for a, v in arm_res.items()}, "compare": cmps}
        print(f"[{tag}]")
        for arm, m in out[tag]["metrics"].items():
            print("  {:24s} P={:.4f} R={:.4f} Top1={:.4f} churn={} reincl={}".format(
                arm, m["P"], m["R"], m["Top1"], m["churn"], m["reincluded"]))
        for k, cmp in cmps.items():
            dd = cmp["paired"]["dedup_gt"]["m45"]["delta"]
            print("  {:34s} dedup dP={:+.2f} dR={:+.2f} dTop1={:+.2f} (common={})".format(
                k, dd["dP_pp"], dd["dR_pp"], dd["dTop1_pp"], cmp["n_common_snaps"]))
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)


BOWL_GATE = None

if __name__ == "__main__":
    from mahjong.river_ledger import BowlViewGate
    BOWL_GATE = [BowlViewGate()]
    main()
