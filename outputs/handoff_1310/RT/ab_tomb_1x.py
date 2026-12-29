# -*- coding: utf-8 -*-
"""RT 第十轮 ③：纯显示墓碑真机 2 臂 4 趟验证（blink 门禁）。

臂（全部叠加当前默认预设 cpu_river_fast_rel（含 R12=1），唯一变量是墓碑）：
  rel_r12        : 生产现状
  rel_r12_tomb   : + MAHJONG_DISPLAY_TOMBSTONE=1（ttl=3.0s, gap=0.45s）
顺序：warmup rel_r12，然后 4 趟交替 rel_r12_tomb, rel_r12, rel_r12_tomb, rel_r12。
门禁：blink 数（tid 消失 ≥0.45s 又出现，从 pass JSON 算）配对均值下降；
P/R/Top1 只作参考。聚合先读已落盘 JSON 再算，churn 按键名取。
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ab_stab_1x import count_blinks  # noqa: E402

HERE = ROOT / "outputs" / "handoff_1310" / "RT"
COORD = ROOT / "outputs" / "mainline_1228" / "COORD_cpu_1x_ab.py"
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "RT.lock"
CHILD_PY = ROOT / ".venv" / "Scripts" / "python.exe"

START, END = 60.0, 100.0
VIDEO = "麻将素材1.mp4"
LOCK_TTL_S = 2 * 3600

ARMS = {
    "rel_r12": {"MAHJONG_ML_R12_RELEASE": "1"},
    "rel_r12_tomb": {"MAHJONG_ML_R12_RELEASE": "1", "MAHJONG_DISPLAY_TOMBSTONE": "1"},
}
SEQ = ["rel_r12", "rel_r12_tomb", "rel_r12", "rel_r12_tomb", "rel_r12"]


def _lock_fresh(path: Path) -> bool:
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
        return time.time() - float(meta.get("ts", 0)) < LOCK_TTL_S
    except Exception:
        return True


def _mean_sd(vals):
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) if len(vals) > 1 else 0.0
    return round(m, 4), round(sd, 4)


def main() -> None:
    from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env

    base_preset = {k: str(v) for k, v in cpu_river_fast_rel_preset_env().items()}
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    existing = [p.name for p in SLOT_DIR.iterdir() if p.is_file() and _lock_fresh(p)]
    if existing:
        raise SystemExit(f"CPU slot has unexpired lock(s), refusing to start: {existing}")
    out_dir = HERE / "ab_tomb_1x"
    out_dir.mkdir(parents=True, exist_ok=True)
    LOCK_PATH.write_text(json.dumps({
        "owner": "RT_ab_tomb_1x", "pid": os.getpid(), "ts": time.time(),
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
            for k in ("MAHJONG_STRICT_LOCK_V2", "MAHJONG_SURGICAL_REFRESH",
                      "MAHJONG_CLEAN_COPIES_FIXES", "MAHJONG_RT_DETECT_SCHED",
                      "MAHJONG_DEAD_TILE_REBIND", "MAHJONG_RELEASE_TO_GONE",
                      "MAHJONG_REID_POOL_HYGIENE", "MAHJONG_MISS_DECAY",
                      "MAHJONG_RIVER_DISPLAY_HOLD", "MAHJONG_DEAD_SLOT_LEDGER",
                      "MAHJONG_DISPLAY_TOMBSTONE"):
                env.setdefault(k, "0")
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

        clean = {m: list(v) for m, v in passes.items()}
        if clean.get("rel_r12"):
            clean["rel_r12"] = clean["rel_r12"][1:]
        agg = {}
        blink_by_pass = {}
        for m, plist in clean.items():
            if not plist:
                continue
            agg[m] = {}
            for k in ("P", "R", "Top1", "pos_R", "pred_rows", "correct", "snaps",
                      "n_raw_frames", "lag_mean", "order_violation_polls", "over4_polls",
                      "river_unique_ids", "river_label_flip_tids", "banner_new"):
                agg[m][k] = _mean_sd([p["summary"][k] for p in plist])
            agg[m]["churn_mean_sd"] = {
                ck: _mean_sd([p["summary"]["churn"][ck] for p in plist])
                for ck in ("removed_events", "renamed_at_pos_events", "order_inversions",
                           "transitions", "removed_per_100_transitions")
            }
            blink_by_pass[m] = [count_blinks(p["frames"])["blinks"] for p in plist]
            agg[m]["blinks"] = _mean_sd(blink_by_pass[m])
        # blink 门禁：逐对配对（tomb 趟 vs base 趟）blink 差值
        blink_pairs = []
        for pt in clean.get("rel_r12_tomb", []):
            for pb in clean.get("rel_r12", []):
                blink_pairs.append({
                    "d_blinks": count_blinks(pt["frames"])["blinks"]
                                - count_blinks(pb["frames"])["blinks"],
                    "d_removed": pt["summary"]["churn"]["removed_events"]
                                 - pb["summary"]["churn"]["removed_events"],
                })
        blink_gate = {
            "n_pairs": len(blink_pairs),
            "mean": {k: round(sum(x[k] for x in blink_pairs) / max(1, len(blink_pairs)), 3)
                     for k in ("d_blinks", "d_removed")} if blink_pairs else {},
            "sd": {k: round((sum((x[k] - sum(y[k] for y in blink_pairs) / len(blink_pairs)) ** 2
                                 for x in blink_pairs) / len(blink_pairs)) ** 0.5, 3)
                   for k in ("d_blinks", "d_removed")} if blink_pairs else {},
            "all_pairs": blink_pairs,
        }
        result = {"tag": "RT_1310_ab_tomb_1x", "seg": [START, END], "seq": SEQ,
                  "warmup_dropped": SEQ[0], "blink_gap_s": 0.45,
                  "base_preset": base_preset, "arms_env": ARMS,
                  "agg_mean_sd": agg, "blink_by_pass": blink_by_pass,
                  "blink_gate": blink_gate,
                  "rc_nonzero": rc_nonzero,
                  "pass_summaries": {m: [p["summary"] for p in plist] for m, plist in passes.items()}}
        (HERE / "ab_tomb_1x_summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("=== SUMMARY ===", flush=True)
        for m in ARMS:
            if m in agg:
                print(m, json.dumps(agg[m], ensure_ascii=False))
        print("--- blink gate ---")
        print(json.dumps({k: v for k, v in blink_gate.items() if k != "all_pairs"}, ensure_ascii=False))
    finally:
        if LOCK_PATH.exists():
            try:
                meta = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
                if meta.get("owner") == "RT_ab_tomb_1x":
                    LOCK_PATH.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    main()
