# -*- coding: utf-8 -*-
"""主线 r12 真机：R14 reid 票池时间卫生 三臂验证（生产现状 rel_r12 vs +票池卫生）。

DD R14 严格锁口径离线稠密 PROD +8.35/+10.61/+9.66、稀疏 +0.68/+0.96/+1.27（零改名）——
本轮首次离线与真机同口径（离线也 apply_strict_lock_policy），必须在真机确认。
臂（均叠加默认预设 cpu_river_fast_rel，其已含 MAHJONG_ML_R12_RELEASE=1）：
  rel_r12      : 生产现状基线
  rel_r12_r14  : + MAHJONG_REID_POOL_HYGIENE=1, REID_WINDOW_S=5, REID_JUMP_CLEAR=0
GT 快照只有 60–100s 段密集（~35 个）→ 增加趟数压制同臂方差：warmup + 每臂 3 趟交替。
纪律：独占 _cpu_slot/MAIN.lock；每臂独立子进程 + 临时学习库；子进程 subprocess.run + timeout（无 os._exit）；
首趟为 warmup 单列；结论以配对为准。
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
HERE = Path(__file__).resolve().parent
COORD = ROOT / "outputs" / "mainline_1228" / "COORD_cpu_1x_ab.py"
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "MAIN.lock"
CHILD_PY = ROOT / ".venv" / "Scripts" / "python.exe"

START, END = 60.0, 100.0
VIDEO = "麻将素材1.mp4"
ARMS = {
    "rel_r12": {},
    "rel_r12_r14": {"MAHJONG_REID_POOL_HYGIENE": "1", "MAHJONG_REID_WINDOW_S": "5",
                    "MAHJONG_REID_JUMP_CLEAR": "0"},
}
# warmup 首趟 + 每臂 3 趟交替（回折）
SEQ = ["rel_r12", "rel_r12_r14", "rel_r12", "rel_r12_r14", "rel_r12", "rel_r12_r14"]


def main() -> None:
    from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env
    base_preset = {k: str(v) for k, v in cpu_river_fast_rel_preset_env().items()}
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    existing = [p.name for p in SLOT_DIR.iterdir()]
    if existing:
        raise SystemExit(f"CPU slot not empty, refusing to start: {existing}")
    out_dir = HERE / "ab_r14_1x"
    out_dir.mkdir(parents=True, exist_ok=True)
    LOCK_PATH.write_text(f"MAIN_ab_r14_1x\nseq={SEQ}\nstart={time.strftime('%Y-%m-%dT%H:%M:%S')}\n", encoding="utf-8")
    passes: dict[str, list[dict]] = {m: [] for m in ARMS}
    try:
        for idx, mode in enumerate(SEQ):
            LOCK_PATH.write_text(
                f"MAIN_ab_r14_1x\npass={idx}/{len(SEQ)} mode={mode}\n"
                f"updated={time.strftime('%Y-%m-%dT%H:%M:%S')}\n", encoding="utf-8")
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            env["MAHJONG_AB_VIDEO"] = VIDEO
            env.update(base_preset)
            env.update(ARMS[mode])
            for k in ("MAHJONG_STRICT_LOCK_V2", "MAHJONG_SURGICAL_REFRESH", "MAHJONG_CLEAN_COPIES_FIXES",
                      "MAHJONG_DEAD_TILE_REBIND", "MAHJONG_RELEASE_TO_GONE"):
                env.setdefault(k, "0")
            env.setdefault("MAHJONG_REID_POOL_HYGIENE", "0")
            env.setdefault("MAHJONG_ML_R12_REID_EVIDENCE", "1")
            ppath = out_dir / f"pass_{idx:02d}_{mode}.json"
            t0 = time.time()
            r = subprocess.run(
                [str(CHILD_PY), "-X", "utf8", str(COORD), "--child", "--mode", mode,
                 "--out", str(ppath), "--start", str(START), "--end", str(END)],
                cwd=str(ROOT), env=env, timeout=480)
            print(f"Pass {idx} ({mode}) rc={r.returncode} in {time.time()-t0:.1f}s", flush=True)
            if r.returncode == 0 and ppath.exists():
                passes[mode].append(json.loads(ppath.read_text(encoding="utf-8")))
        # 聚合：剔除 warmup 趟（idx0），每臂剩余 3 趟；配对 cand - base，并报同臂趟间方差
        sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))
        import COORD_paired_eval as CE
        CHURN_KEYS = ("removed_events", "renamed_at_pos_events", "order_inversions")
        agg = {}
        for m, plist in passes.items():
            clean = plist[1:] if (m == SEQ[0] and len(plist) > 1) else plist  # 只剔 warmup
            agg[m] = {k: round(sum(p["summary"][k] for p in clean) / max(1, len(clean)), 4)
                      for k in ("P", "R", "Top1", "pos_R", "lag_mean", "river_label_flip_tids")}
            agg[m]["churn_mean"] = {c: round(sum(p["summary"]["churn"][c] for p in clean) / max(1, len(clean)), 2)
                                    for c in CHURN_KEYS}
            agg[m]["per_pass"] = [{k: p["summary"][k] for k in ("P", "R", "Top1", "lag_mean", "n_raw_frames")}
                                  | {"churn": {c: p["summary"]["churn"][c] for c in CHURN_KEYS}} for p in plist]
        # 配对：每个 cand 趟 vs 每个 base 趟，取均值 + 标准差；同臂趟间标准差
        base_passes = passes["rel_r12"][1:] if len(passes["rel_r12"]) > 1 else passes["rel_r12"]
        cand_passes = passes["rel_r12_r14"]
        pdiff = {"dP": [], "dR": [], "dT1": []}
        for pb in base_passes:
            for pc in cand_passes:
                cmp = CE.compare_arms(pb["frames"], pc["frames"], seg=(START, END))
                d = cmp["paired"]["dedup_gt"]["m45"]["delta"]
                pdiff["dP"].append(d["dP_pp"]); pdiff["dR"].append(d["dR_pp"]); pdiff["dT1"].append(d["dTop1_pp"])
        def ms(a):
            m = sum(a) / len(a)
            s = (sum((x - m) ** 2 for x in a) / len(a)) ** 0.5
            return {"mean_pp": round(m, 3), "sd_pp": round(s, 3), "n": len(a)}
        pairwise = {f"{k} (cand - base)" : ms(v) for k, v in pdiff.items()}
        # 同臂方差（base 两两、cand 两两）
        def within(plist):
            ds = []
            for i in range(len(plist)):
                for j in range(i + 1, len(plist)):
                    cmp = CE.compare_arms(plist[i]["frames"], plist[j]["frames"], seg=(START, END))
                    ds.append(cmp["paired"]["dedup_gt"]["m45"]["delta"]["dP_pp"])
            return ms(ds) if ds else {}
        result = {"tag": "MAIN_r12_ab_r14_1x", "seg": [START, END], "seq": SEQ,
                  "base_preset": base_preset, "arms_env": ARMS,
                  "agg_mean_per_mode": agg,
                  "pairwise_cand_minus_base": pairwise,
                  "within_arm_dP_sd": {"base": within(base_passes), "cand": within(cand_passes)}}
        (HERE / "ab_r14_1x_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("=== agg ===")
        for m in ARMS:
            print(m, json.dumps(agg[m], ensure_ascii=False))
        print("=== pairwise cand - base ===")
        for k, v in pairwise.items():
            print(k, json.dumps(v, ensure_ascii=False))
        print("=== within-arm dP sd ===", json.dumps(result["within_arm_dP_sd"], ensure_ascii=False))
    finally:
        if LOCK_PATH.exists():
            txt = LOCK_PATH.read_text(encoding="utf-8", errors="ignore")
            if txt.startswith("MAIN_ab_r14_1x"):
                LOCK_PATH.unlink()


if __name__ == "__main__":
    main()
