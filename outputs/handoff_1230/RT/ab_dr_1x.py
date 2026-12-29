# -*- coding: utf-8 -*-
"""RT 任务三：真机 CPU 1x 四趟 ABBA —— 方向判别版 DEAD_TILE_REBIND 在生产预设+R12 之上的复验。

臂（全部叠加当前默认预设 cpu_river_fast_rel（含 R12=1），唯一变量是 DEAD_TILE_REBIND）：
  rel_r12     : 生产现状（预设 + R12）
  rel_r12_dr  : + MAHJONG_DEAD_TILE_REBIND=1（方向判别版）
顺序 rel_r12, rel_r12_dr, rel_r12_dr, rel_r12（首趟为预热轮，报告时单列/剔除）。

纪律：独占 outputs/pkg_live/_cpu_slot/RT.lock（JSON pid+时间戳，2 小时过期）；
启动前槽位目录必须无任何未过期锁；每臂独立子进程 + 独立临时学习库（复用 COORD --child）；
subprocess.run + timeout 回收（不用 os._exit，防 ONNX CRT 僵尸进程）；收工只删自己的锁。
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

HERE = ROOT / "outputs" / "handoff_1230" / "RT"
COORD = ROOT / "outputs" / "mainline_1228" / "COORD_cpu_1x_ab.py"
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "RT.lock"
CHILD_PY = ROOT / ".venv" / "Scripts" / "python.exe"

START, END = 60.0, 100.0
VIDEO = "麻将素材1.mp4"

ARMS = {
    "rel_r12": {"MAHJONG_ML_R12_RELEASE": "1"},
    "rel_r12_dr": {"MAHJONG_ML_R12_RELEASE": "1", "MAHJONG_DEAD_TILE_REBIND": "1"},
}
SEQ = ["rel_r12", "rel_r12_dr", "rel_r12_dr", "rel_r12"]
LOCK_TTL_S = 2 * 3600


def _lock_fresh(path: Path) -> bool:
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
        return time.time() - float(meta.get("ts", 0)) < LOCK_TTL_S
    except Exception:
        return True  # 读不出内容也视为占用，宁可拒绝启动


def main() -> None:
    from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env

    base_preset = {k: str(v) for k, v in cpu_river_fast_rel_preset_env().items()}
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    existing = [p.name for p in SLOT_DIR.iterdir() if p.is_file() and _lock_fresh(p)]
    if existing:
        raise SystemExit(f"CPU slot has unexpired lock(s), refusing to start: {existing}")
    out_dir = HERE / "ab_dr_1x"
    out_dir.mkdir(parents=True, exist_ok=True)
    LOCK_PATH.write_text(json.dumps({
        "owner": "RT_ab_dr_1x", "pid": os.getpid(), "ts": time.time(),
        "seq": SEQ, "start": START, "end": END, "video": VIDEO,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    passes: dict[str, list[dict]] = {m: [] for m in ARMS}
    rc_nonzero: list[str] = []
    try:
        for idx, mode in enumerate(SEQ):
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            env["MAHJONG_AB_VIDEO"] = VIDEO
            env.update(base_preset)
            env.update(ARMS[mode])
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
            _ck = ("removed_events", "renamed_at_pos_events", "order_inversions")
            agg[m]["churn_mean"] = [round(sum(p["summary"]["churn"][k] for p in plist) / len(plist), 2)
                                    for k in _ck]

        pairwise = {}
        # 干净回折轮配对：剔除首趟预热（idx=0 rel_r12），只配 idx=1,2,3 之间的对比
        warmup_dropped = SEQ[0]
        clean = {m: [] for m in ARMS}
        for idx, mode in enumerate(SEQ):
            if idx == 0:
                continue
            if passes[mode]:
                clean[mode].append(passes[mode].pop(0))
        for a, b in (("rel_r12", "rel_r12_dr"),):
            diffs, nct = [], []
            for pa in clean[a]:
                for pb in clean[b]:
                    comp = CE.compare_arms(pa["frames"], pb["frames"], seg=(START, END))
                    d = comp["paired"]["dedup_gt"]["m45"]["delta"]
                    rw = comp["paired"]["raw_gt"]["m45"]["delta"]
                    diffs.append({
                        "dedup_dP_pp": d["dP_pp"], "dedup_dR_pp": d["dR_pp"],
                        "dedup_dTop1_pp": d["dTop1_pp"],
                        "raw_dP_pp": rw["dP_pp"], "raw_dR_pp": rw["dR_pp"],
                        "raw_dTop1_pp": rw["dTop1_pp"],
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
        result = {"tag": "RT_1230_ab_dr_1x", "seg": [START, END], "seq": SEQ,
                  "warmup_dropped": warmup_dropped,
                  "base_preset": base_preset, "arms_env": ARMS,
                  "agg_mean_per_mode": agg, "pairwise_paired_delta": pairwise,
                  "rc_nonzero": rc_nonzero,
                  "pass_summaries": {m: [p["summary"] for p in plist] for m, plist in passes.items()}}
        (HERE / "ab_dr_1x_summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("=== SUMMARY ===", flush=True)
        for m in ARMS:
            if m in agg:
                print(m, json.dumps(agg[m], ensure_ascii=False))
        print("--- pairwise (clean rounds, warmup dropped) ---")
        for k, v in pairwise.items():
            print(k, json.dumps(v, ensure_ascii=False))
    finally:
        if LOCK_PATH.exists():
            try:
                meta = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
                if meta.get("owner") == "RT_ab_dr_1x":
                    LOCK_PATH.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    main()
