# -*- coding: utf-8 -*-
"""F1 任务 1：基线链与闪烁量化（B0 stab_off 强基线 + B1 模拟 cpu_river_fast ×8 种子）+ 对拍校验。"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import P1_replay_lib as P1  # noqa: E402
import F1_replay as FR  # noqa: E402
import F1_metrics as FM  # noqa: E402

OUT = HERE / "F1_baselines.json"
B0_KW = dict(strict_lock=True, use_stab=False, use_bowl=True, white_guard=True, recheck_n=0,
             policy="known_strip")
B1_KW = dict(strict_lock=True, use_stab=False, use_bowl=True, white_guard=True, recheck_n=0,
             policy="prod_fast_exact", use_item_fast_flag=True, mem_update_fast=True,
             hand_skip_on_fast=True, det_mode="live_like", wide_proxy="union_in_wroi")


def service_fn(k, rng, fast):
    return max(0.25, rng.gauss(0.62 if fast else 0.90, 0.11))


def main():
    d = P1.load_cache(P1.DENSE_NAME)
    s = P1.load_cache(P1.SPARSE_NAME)
    out = {}

    # 0) 对拍：我的回放器基线臂 vs P1.run_p1_replay（dense）
    ref = P1.run_p1_replay(d, **B0_KW)
    mine = FR.run_f1_replay(d, collect_stages=False, **B0_KW)
    diffs = 0
    for (ta, ra), (tb, rb) in zip(ref["u_frames"], mine["u_frames"]):
        if abs(ta - tb) > 1e-9 or len(ra) != len(rb):
            diffs += 1
            continue
        for x, y in zip(ra, rb):
            if str(x.get("tile")) != str(y.get("tile")) or \
               [round(float(v), 1) for v in x.get("box") or []] != [round(float(v), 1) for v in y.get("box") or []]:
                diffs += 1
                break
    out["parity_dense_diff_rows"] = diffs
    print("parity dense diff:", diffs)

    # 1) B0 基线（稠密/原生稀疏）
    for tag, items, seg in (("dense0.3", d, (40, 100)), ("native_sparse", s, (40, 100))):
        m = FM.flicker_metrics(mine["u_frames"] if tag == "dense0.3" else
                               FR.run_f1_replay(items, collect_stages=False, **B0_KW)["u_frames"], seg)
        out[f"B0_{tag}"] = m
        print(f"B0 {tag}: churn_keys={m['churn_keys']} removed={m['removed_events']} renamed={m['renamed_at_pos_events']} "
              f"inv={m['order_inversions']} boxRe={m['box_reentries']} perm={m['box_permanent_gone']} "
              f"tidRe={m['tid_reentries']} P={m['P']} R={m['R']} Top1={m['Top1']}")

    # 2) B0 低帧率多相位（0.9/1.2 各 3 相位）
    for step, phases in ((0.9, (0.0, 0.3, 0.6)), (1.2, (0.0, 0.3, 0.6, 0.9))[:3]):
        for ph in phases:
            items = P1.resample_with_phase(d, step, ph)
            m = FM.flicker_metrics(FR.run_f1_replay(items, collect_stages=False, **B0_KW)["u_frames"], (40, 100))
            out[f"B0_step{step}_ph{ph}"] = m
            print(f"B0 step{step} ph{ph}: removed={m['removed_events']} boxRe={m['box_reentries']} "
                  f"P={m['P']} R={m['R']} Top1={m['Top1']}")

    # 3) B1 模拟 cpu_river_fast ×8 种子
    for seed in range(8):
        tr = P1.simulate_worker_trace(60.0, 100.0, service_fn, poll_gap=0.38, poll_overhead=0.012,
                                      loop_overhead_s=0.0, bucket_fix=True, seed=seed)
        frames = tr["all_worker_frames"]
        items = P1.select_items_for_trace(d, [f["run_t"] for f in frames])
        for it, w in zip(items, frames):
            it["_fast_flag"] = bool(w["fast"])
            it["_run_t"] = round(float(w["run_t"]), 3)
        res = FR.run_f1_replay(items, collect_stages=False, **B1_KW)
        # ABBA 口径：每个 poll_wall_time 取最新已完成的 worker 帧输出
        done = [(w["wall_done"], i) for i, w in enumerate(frames)]
        u_obs = []
        seen_t = set()
        for pt in tr["poll_wall_times"]:
            best_i = None
            for wd, i in done:
                if wd <= pt + 1e-9:
                    best_i = i
                else:
                    break
            if best_i is None:
                continue
            t_u, rows = res["u_frames"][best_i]
            key = round(float(t_u), 3)
            if key in seen_t:
                continue
            seen_t.add(key)
            u_obs.append((float(t_u), rows))
        u_obs.sort(key=lambda x: x[0])
        m = FM.flicker_metrics(u_obs, (60, 100))
        out[f"B1_seed{seed}"] = {**m, "n_obs": len(u_obs), "lag_mean": tr["lag_req_minus_res_mean"]}
        print(f"B1 seed{seed}: n_obs={len(u_obs)} removed={m['removed_events']} boxRe={m['box_reentries']} "
              f"perm={m['box_permanent_gone']} tidRe={m['tid_reentries']} P={m['P']} R={m['R']} Top1={m['Top1']}")

    # churn 键名确认（任务书要求打印一次）
    out["churn_keys_confirmed"] = out["B0_dense0.3"]["churn_keys"]
    print("churn keys:", out["churn_keys_confirmed"])
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
