# -*- coding: utf-8 -*-
"""主线 W4：真机 CPU 1x 四臂 ABBA —— R12 与 dead_tile_rebind 的真机裁决。

臂（全部叠加当前默认预设 cpu_river_fast_rel，使唯一变量就是我们新接的开关）：
  rel        : 生产默认预设（cpu_river_fast_rel）
  rel_dr     : + MAHJONG_DEAD_TILE_REBIND=1                 （RT 推荐的单开）
  rel_r12    : + MAHJONG_ML_R12_RELEASE=1                   （ML R12 交付配置，reid 族开）
  rel_r12_nr : + R12 + MAHJONG_ML_R12_REID_EVIDENCE=0       （DD R13 方向 2：关掉 reid 单族解锁）

纪律：
- 全程独占 outputs/pkg_live/_cpu_slot/MAIN.lock；启动前槽位目录必须为空；收工只删自己的锁。
- 每臂独立子进程、独立临时学习库（不污染用户 data/learning）；复用 COORD_cpu_1x_ab 的 --child。
- 每臂跑 2 次，顺序 rel,rel_dr,rel_r12,rel_r12_nr,rel_r12_nr,rel_r12,rel_dr,rel（ABBA 回折）。
- Windows：不用 os._exit；子进程由 subprocess.run 管理，超时用 timeout 回收。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

HERE = ROOT / "outputs" / "handoff_1229" / "MAIN"
COORD = ROOT / "outputs" / "mainline_1228" / "COORD_cpu_1x_ab.py"
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "MAIN.lock"
CHILD_PY = ROOT / ".venv" / "Scripts" / "python.exe"

START, END = 60.0, 100.0
VIDEO = "麻将素材1.mp4"

ARMS = {
    "rel": {},
    "rel_dr": {"MAHJONG_DEAD_TILE_REBIND": "1"},
    "rel_r12": {"MAHJONG_ML_R12_RELEASE": "1"},
    "rel_r12_nr": {"MAHJONG_ML_R12_RELEASE": "1", "MAHJONG_ML_R12_REID_EVIDENCE": "0"},
}
SEQ = ["rel", "rel_dr", "rel_r12", "rel_r12_nr", "rel_r12_nr", "rel_r12", "rel_dr", "rel"]


def main() -> None:
    from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env

    base_preset = {k: str(v) for k, v in cpu_river_fast_rel_preset_env().items()}
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    existing = [p.name for p in SLOT_DIR.iterdir()]
    if existing:
        raise SystemExit(f"CPU slot not empty, refusing to start: {existing}")
    out_dir = HERE / "ab_r12_1x"
    out_dir.mkdir(parents=True, exist_ok=True)
    LOCK_PATH.write_text(
        f"MAIN_ab_r12_1x\nseq={SEQ}\nstart={time.strftime('%Y-%m-%dT%H:%M:%S')}\n", encoding="utf-8")
    passes: dict[str, list[dict]] = {m: [] for m in ARMS}
    rc_nonzero: list[str] = []
    try:
        for idx, mode in enumerate(SEQ):
            LOCK_PATH.write_text(
                f"MAIN_ab_r12_1x\npass={idx}/{len(SEQ)} mode={mode}\n"
                f"updated={time.strftime('%Y-%m-%dT%H:%M:%S')}\n", encoding="utf-8")
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            env["MAHJONG_AB_VIDEO"] = VIDEO
            env.update(base_preset)
            env.update(ARMS[mode])
            # 显式关掉其它默认关候选，避免继承
            for k in ("MAHJONG_STRICT_LOCK_V2", "MAHJONG_SURGICAL_REFRESH", "MAHJONG_CLEAN_COPIES_FIXES"):
                env.setdefault(k, "0")
            env.setdefault("MAHJONG_DEAD_TILE_REBIND", "0")
            env.setdefault("MAHJONG_RELEASE_TO_GONE", "0")
            env.setdefault("MAHJONG_ML_R12_RELEASE", "0")
            env.setdefault("MAHJONG_ML_R12_REID_EVIDENCE", "1")
            ppath = out_dir / f"pass_{idx:02d}_{mode}.json"
            t0 = time.time()
            r = subprocess.run(
                [str(CHILD_PY), "-X", "utf8", str(COORD), "--child", "--mode", mode,
                 "--out", str(ppath), "--start", str(START), "--end", str(END)],
                cwd=str(ROOT), env=env, timeout=480)
            if r.returncode != 0:
                rc_nonzero.append(f"pass{idx}:{mode}:rc={r.returncode}")
                continue
            passes[mode].append(json.loads(ppath.read_text(encoding="utf-8")))
            print(f"Pass {idx} ({mode}) done in {time.time()-t0:.1f}s", flush=True)

        sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))
        import COORD_paired_eval as CE

        agg = {}
        for m, plist in passes.items():
            if not plist:
                continue
            keys = ("P", "R", "Top1", "pos_R", "pred_rows", "correct", "snaps",
                    "n_raw_frames", "lag_mean", "order_violation_polls", "over4_polls",
                    "river_unique_ids", "river_label_flip_tids")
            agg[m] = {k: round(sum(p["summary"][k] for p in plist) / len(plist), 4) for k in keys}
            agg[m]["churn_mean"] = [round(sum(p["summary"]["churn"][i] for p in plist) / len(plist), 2)
                                    for i in range(3)]
            agg[m]["auto_error"] = [p["summary"]["auto_error_end"][-120:] for p in plist]

        pairwise = {}
        order = [m for m in ARMS if passes.get(m)]
        for ia, a in enumerate(order):
            for b in order[ia + 1:]:
                diffs, nct = [], []
                for pa in passes[a]:
                    for pb in passes[b]:
                        comp = CE.compare_arms(pa["frames"], pb["frames"], seg=(START, END))
                        d = comp["paired"]["dedup_gt"]["m45"]["delta"]
                        rw = comp["paired"]["raw_gt"]["m45"]["delta"]
                        diffs.append({
                            "dedup_dP_pp": d["dP_pp"], "dedup_dR_pp": d["dR_pp"], "dedup_dTop1_pp": d["dTop1_pp"],
                            "raw_dP_pp": rw["dP_pp"], "raw_dR_pp": rw["dR_pp"], "raw_dTop1_pp": rw["dTop1_pp"],
                            "n_common": comp["n_common_snaps"],
                        })
                        nct.append(comp["n_common_snaps"])
                if diffs:
                    pairwise[f"{b} - {a}"] = {
                        "n_pairs": len(diffs),
                        "common_snaps_mean": round(sum(nct) / len(nct), 1),
                        **{k: round(sum(x[k] for x in diffs) / len(diffs), 3)
                           for k in diffs[0] if k != "n_common"},
                    }

        result = {"tag": "MAIN_r10_ab_r12_1x", "seg": [START, END], "seq": SEQ,
                  "base_preset": base_preset, "arms_env": ARMS,
                  "agg_mean_per_mode": agg, "pairwise_paired_delta": pairwise,
                  "rc_nonzero": rc_nonzero,
                  "pass_summaries": {m: [p["summary"] for p in plist] for m, plist in passes.items()}}
        (HERE / "ab_r12_1x_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("=== SUMMARY ===", flush=True)
        for m in order:
            print(m, json.dumps(agg[m], ensure_ascii=False))
        print("--- pairwise ---")
        for k, v in pairwise.items():
            print(k, json.dumps(v, ensure_ascii=False))
    finally:
        if LOCK_PATH.exists():
            txt = LOCK_PATH.read_text(encoding="utf-8", errors="ignore")
            if txt.startswith("MAIN_ab_r12_1x"):
                LOCK_PATH.unlink()


if __name__ == "__main__":
    main()
