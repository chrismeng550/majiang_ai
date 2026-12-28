# -*- coding: utf-8 -*-
"""P4 对拍校验：快照式下游链基线臂 vs P1_replay_lib.run_p1_replay（同上游口径）逐位一致性。"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import P1_replay_lib as P1  # noqa: E402
import P4_replay_snapshots as PS  # noqa: E402
import P4_view_policy as VP  # noqa: E402
import replay_official as R  # noqa: E402


def main():
    items = P1.load_cache(P1.DENSE_NAME)
    ref = P1.run_p1_replay(items, policy="full", recheck_n=0, white_guard=True,
                           use_bowl=True, use_stab=True, mem_update_fast=False)
    snaps = PS.run_upstream_snapshots(items, policy="full", use_item_fast_flag=False)

    stab = VP.make_stabilizer(v4_enabled=False)
    state = {"stab": stab, "reincluded": 0}
    u_frames, all_frames = [], []
    for sn in snaps:
        out = VP.compute_view_from_snapshot(
            sn["hr"], sn["tracks"], sn["melds"], t=sn["t"], motion=sn["motion"],
            hand_boxes=[], bowl_box=sn["bowl_box"], bowl_gate=BOWL_GATE[0],
            cfg={"stab_enabled": True, "v4_enabled": False}, state=state,
            meld_zone_lookup=PS.meld_zone_lookup_default,
        )
        all_frames.append((sn["t"], out))
        u_frames.append((sn["t"], R.unowned_of(out)))

    ref_u = [(float(t), rows) for t, rows in ref["u_frames"]]
    n_diff = 0
    first_diff = None
    for (ta, ra), (tb, rb) in zip(ref_u, u_frames):
        if abs(ta - tb) > 1e-9 or len(ra) != len(rb):
            n_diff += 1
            first_diff = first_diff or (ta, tb, len(ra), len(rb))
            continue
        for x, y in zip(ra, rb):
            keys = set(x) | set(y)
            for k in keys:
                if str(x.get(k)) != str(y.get(k)):
                    n_diff += 1
                    if first_diff is None:
                        first_diff = (ta, k, x.get(k), y.get(k))
                    break
            if n_diff > 5:
                break
        if n_diff > 5:
            break
    print("u_frames diff rows:", n_diff, "first_diff:", first_diff)
    (HERE / "P4_parity_check.json").write_text(json.dumps({
        "n_frames_cmp": len(ref_u), "n_diff_rows": n_diff, "first_diff": first_diff,
    }, ensure_ascii=False), encoding="utf-8")
    print("wrote P4_parity_check.json", "OK" if n_diff == 0 else "MISMATCH!")


BOWL_GATE = None

if __name__ == "__main__":
    from mahjong.river_ledger import BowlViewGate
    BOWL_GATE = [BowlViewGate()]
    main()
