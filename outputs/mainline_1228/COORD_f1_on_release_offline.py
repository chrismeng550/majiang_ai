# -*- coding: utf-8 -*-
"""纯离线复核：F1 闪烁候选叠在已过关的「位移解绑(60px/3帧)」基线上能否过门。"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE), str(ROOT / "outputs" / "pkg_live")):
    if p not in sys.path:
        sys.path.insert(0, p)

import P1_replay_lib as P1
import F1_replay as FR
import F1_metrics as FM
import F1_run_gates as FG
import COORD_paired_eval as CE
from mahjong.locked_label_audit import install_displaced_track_release

def hook(mem):
    install_displaced_track_release(mem, enabled=True, config={"release_px": 60.0, "streak_required": 3})

def main():
    import inspect
    print("release sig:", inspect.signature(install_displaced_track_release), flush=True)
    gt_map = CE.load_gt_snapshots()
    all_seqs = FG.build_inputs()
    keep = {"dense0.3", "native_sparse", "step0.9_ph0.0", "step0.9_ph0.3", "step0.9_ph0.6",
            "step1.2_ph0.0", "step1.2_ph0.3", "step1.2_ph0.6"} | {f"worker_seed{i}" for i in range(8)}
    ARMS = {"rel_base": None, "rel_A1": FG.A1, "rel_A2": FG.A2, "rel_A1A2": FG.ARMS["A1A2"]}
    flick, pairw = {}, {}
    for sx in all_seqs:
        tag = sx[0]
        if tag not in keep:
            continue
        if len(sx) == 6:
            tag, items, seg, policy, is_worker, trace = sx
        else:
            tag, items, seg, policy, is_worker = sx
            trace = None
        kw = dict(policy=policy, use_item_fast_flag=is_worker, mem_update_fast=True,
                  hand_skip_on_fast=is_worker,
                  det_mode="live_like" if is_worker else "all",
                  wide_proxy="union_in_wroi", use_stab=False, strict_lock=True,
                  white_guard=True, recheck_n=0, policy_hook=hook)
        arm_u, arm_m = {}, {}
        for arm, fcfg in ARMS.items():
            res = FR.run_f1_replay(items, collect_stages=False, flicker_cfg=fcfg, **kw)
            u = FG.eval_worker_obs(res, trace) if is_worker else res["u_frames"]
            arm_u[arm] = u
            arm_m[arm] = FM.flicker_metrics(u, seg)
        flick[tag] = arm_m
        pairw[tag] = {}
        for arm in ("rel_A1", "rel_A2", "rel_A1A2"):
            cmp = CE.compare_arms(arm_u["rel_base"], arm_u[arm], gt_map=gt_map, seg=seg)
            pairw[tag][arm] = cmp["paired"]["dedup_gt"]["m45"]["delta"]
        b = arm_m["rel_base"]
        print(f"[{tag}] rel_base boxRe={b['box_reentries']} rem={b['removed_events']} P={b['P']:.3f} R={b['R']:.3f} Top1={b['Top1']:.3f}", flush=True)
        for arm in ("rel_A1", "rel_A2", "rel_A1A2"):
            m = arm_m[arm]; d = pairw[tag][arm]
            print(f"  {arm:10s} boxRe={m['box_reentries']} rem={m['removed_events']} inv={m['order_inversions']} | dP={d['dP_pp']:+.2f} dR={d['dR_pp']:+.2f} dTop1={d['dTop1_pp']:+.2f}", flush=True)

    def agg(tags, arm):
        bs = [flick[t]["rel_base"] for t in tags]
        cs = [flick[t][arm] for t in tags]
        out = {}
        for k in ("box_reentries", "removed_events", "order_inversions"):
            bb = float(np.mean([x[k] for x in bs])); cc = float(np.mean([x[k] for x in cs]))
            out[k] = {"base": round(bb, 2), "cand": round(cc, 2), "red_pct": round(100*(bb-cc)/max(1e-9, bb), 1)}
        for k in ("dP_pp", "dR_pp", "dTop1_pp"):
            vals = [pairw[t][arm][k] for t in tags]
            out[k] = round(float(np.mean(vals)), 2)
        return out

    wtags = [f"worker_seed{i}" for i in range(8)]
    ptags = [f"step{st}_ph{ph}" for st in (0.9, 1.2) for ph in (0.0, 0.3, 0.6)]
    gates = {}
    for arm in ("rel_A1", "rel_A2", "rel_A1A2"):
        gates[arm] = {"worker8": agg(wtags, arm), "lowfps6": agg(ptags, arm), "dense": agg(["dense0.3"], arm), "sparse": agg(["native_sparse"], arm)}
    out = {"gates": gates, "flick": flick, "pairwise": pairw}
    (HERE / "COORD_f1_on_release_offline.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== GATES SUMMARY ===")
    print(json.dumps(gates, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
