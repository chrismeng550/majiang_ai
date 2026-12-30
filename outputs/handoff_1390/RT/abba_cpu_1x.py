# -*- coding: utf-8 -*-
"""RT 十六轮 C1 门禁②：CPU 1x 配对 ABBA（真机链路，独立子进程，临时 learning_dir）。

复用 outputs/mainline_1228/COORD_cpu_1x_ab.py 的父进程/子进程机制：
- 父进程独占 outputs/pkg_live/_cpu_slot/MAIN.lock（启动前槽位必须为空）；
- 每 pass 独立子进程 + tempfile learning_dir/games_dir（严禁写 data/learning/corrections.db）；
- 序列：base,c1,base,c1（ABBA，每臂 2 个 pass ≥ 配对数 2；两臂 4 pass 交叉配对数 = 2×2=4 ≥ 3）；
- cand 臂 env：MAHJONG_REFINE_SKIP_HIGHCONF=1（阈值默认 0.90）；
- 预设：cpu_river_fast_rel（历轮 CPU 基线口径），证伪开关显式置 0；
- 禁读留出段：本脚本与子进程均不引用 cache_dyn_280_320.pkl。
产出 outputs/handoff_1390/RT/abba_summary.json 与 pass 落盘。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "outputs" / "handoff_1390" / "RT"
MAINLINE = ROOT / "outputs" / "mainline_1228"
CHILD = ROOT / ".venv" / "Scripts" / "python.exe"
AB = MAINLINE / "COORD_cpu_1x_ab.py"

START, END = 60.0, 100.0
SEQ = ["base", "c1", "base", "c1"]


def main() -> None:
    # 映射到主脚本的 BUILTIN_PRESETS：base 走 baseline；c1 传 env
    HERE.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT))
    env_extra_base = [
        "MAHJONG_REFINE_SKIP_HIGHCONF=0",
        "MAHJONG_STRICT_LOCK_V2=0", "MAHJONG_SURGICAL_REFRESH=0", "MAHJONG_CLEAN_COPIES_FIXES=0",
        "MAHJONG_RT_DETECT_SCHED=0", "MAHJONG_DEAD_TILE_REBIND=0", "MAHJONG_RELEASE_TO_GONE=0",
        "MAHJONG_REID_POOL_HYGIENE=0", "MAHJONG_MISS_DECAY=0", "MAHJONG_RIVER_DISPLAY_HOLD=0",
        "MAHJONG_DEAD_SLOT_LEDGER=0", "MAHJONG_OCCLUDED_KEEP=0", "MAHJONG_BLIND_FRAME_GUARD=0",
    ]
    env_extra_c1 = [
        "MAHJONG_REFINE_SKIP_HIGHCONF=1",
    ] + env_extra_base[1:]

    runs = []
    for idx, mode in enumerate(SEQ):
        out_pass = HERE / f"abba_pass_{idx:02d}_{mode}.json"
        # 直接复用主 AB 脚本：mode=baseline 的内置预设 + RT 预设环境 + c1 开关
        args = [str(CHILD), "-X", "utf8", str(AB), "--child",
                "--mode", "baseline", "--out", str(out_pass),
                "--start", str(START), "--end", str(END)]
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["MAHJONG_AB_VIDEO"] = "麻将素材1.mp4"
        from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env  # noqa: E402
        for k, v in cpu_river_fast_rel_preset_env().items():
            env[k] = str(v)
        for kv in (env_extra_c1 if mode == "c1" else env_extra_base):
            k, _, v = kv.partition("=")
            env[k] = v
        t0 = time.time()
        r = subprocess.run(args, cwd=str(ROOT), env=env, timeout=600)
        if r.returncode != 0:
            raise SystemExit(f"pass {idx} ({mode}) rc={r.returncode}")
        print(f"pass {idx} ({mode}) done in {time.time()-t0:.1f}s", flush=True)
        runs.append((mode, out_pass))

    # 汇总配对：base 每趟 vs c1 每趟 交叉 2×2=4 对
    sys.path.insert(0, str(MAINLINE))
    import COORD_paired_eval as CE  # noqa: E402

    payloads = {m: [] for m in dict.fromkeys(SEQ)}
    for mode, path in runs:
        payloads[mode].append(json.loads(path.read_text(encoding="utf-8")))

    pairs = []
    for pb in payloads["base"]:
        for pc in payloads["c1"]:
            comp = CE.compare_arms(pb["frames"], pc["frames"], seg=(START, END))
            d = comp["paired"]["dedup_gt"]["m45"]["delta"]
            dr = comp["paired"]["raw_gt"]["m45"]["delta"]
            pairs.append({
                "dedup_dP_pp": d["dP_pp"], "dedup_dR_pp": d["dR_pp"], "dedup_dTop1_pp": d["dTop1_pp"],
                "raw_dP_pp": dr["dP_pp"], "raw_dR_pp": dr["dR_pp"], "raw_dTop1_pp": dr["dTop1_pp"],
                "n_common_snaps": comp["n_common_snaps"],
            })

    def agg(key):
        vals = [p[key] for p in pairs]
        mean = sum(vals) / len(vals)
        sd = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5 if len(vals) > 1 else 0.0
        return {"mean": round(mean, 3), "sd": round(sd, 3)}

    summaries = {
        "base": [p["summary"] for p in payloads["base"]],
        "c1": [p["summary"] for p in payloads["c1"]],
    }
    result = {
        "seq": SEQ, "seg": [START, END], "n_pairs": len(pairs),
        "pairs": pairs,
        "paired_agg": {k: agg(k) for k in pairs[0] if k != "n_common_snaps"},
        "n_cls_mean_base": [s.get("n_cls_mean_matched") for s in summaries["base"]],
        "n_cls_mean_c1": [s.get("n_cls_mean_matched") for s in summaries["c1"]],
        "P_R_Top1_base": [{k: s[k] for k in ("P", "R", "Top1", "n_raw_frames", "lag_mean")} for s in summaries["base"]],
        "P_R_Top1_c1": [{k: s[k] for k in ("P", "R", "Top1", "n_raw_frames", "lag_mean")} for s in summaries["c1"]],
        "pass_summaries": summaries,
    }
    gate = bool(
        all(p["dedup_dP_pp"] >= 0.0 and p["dedup_dR_pp"] >= 0.0 and p["dedup_dTop1_pp"] >= 0.0 for p in pairs)
        and len(pairs) >= 3
    )
    result["gate_pass"] = gate
    (HERE / "abba_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("=== ABBA GATE:", gate, "n_pairs:", len(pairs), flush=True)
    print(json.dumps(result["paired_agg"], ensure_ascii=False, indent=1), flush=True)
    print("saved abba_summary.json", flush=True)


if __name__ == "__main__":
    main()
