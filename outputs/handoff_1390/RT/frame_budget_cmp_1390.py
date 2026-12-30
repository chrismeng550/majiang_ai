# -*- coding: utf-8 -*-
"""RT 十六轮门禁④：C1 开关前后的帧耗时复测（同 frame_budget_1x 口径，100 帧）。

两臂：
  off（base）: MAHJONG_REFINE_SKIP_HIGHCONF=0
  on（cand） : MAHJONG_REFINE_SKIP_HIGHCONF=1（阈值默认 0.85，字牌豁免开）
同 cpu_river_fast_rel 预设、同 60–100s 段、同 0.38s 推进节拍；独占 MAIN.lock 错峰；
临时 learning_dir；产出 frame_budget_off.json / frame_budget_on.json / frame_budget_cmp.json。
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
CHILD = ROOT / ".venv" / "Scripts" / "python.exe"
SELF = HERE / "frame_budget_1x.py"   # 上轮复用脚本（输出目录已指向 handoff_1390）


def run_arm(tag: str, c1_on: bool) -> Path:
    sys.path.insert(0, str(ROOT))
    out = HERE / f"frame_budget_{tag}.json.tmp"
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["MAHJONG_AB_VIDEO"] = "麻将素材1.mp4"
    from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env  # noqa: E402
    for k, v in cpu_river_fast_rel_preset_env().items():
        env[k] = str(v)
    for k in ("MAHJONG_STRICT_LOCK_V2", "MAHJONG_SURGICAL_REFRESH", "MAHJONG_CLEAN_COPIES_FIXES",
              "MAHJONG_RT_DETECT_SCHED", "MAHJONG_DEAD_TILE_REBIND", "MAHJONG_RELEASE_TO_GONE",
              "MAHJONG_REID_POOL_HYGIENE", "MAHJONG_MISS_DECAY", "MAHJONG_RIVER_DISPLAY_HOLD",
              "MAHJONG_DEAD_SLOT_LEDGER", "MAHJONG_OCCLUDED_KEEP", "MAHJONG_BLIND_FRAME_GUARD"):
        env.setdefault(k, "0")
    env.setdefault("MAHJONG_ML_R12_RELEASE", "0")
    env.setdefault("MAHJONG_ML_R12_REID_EVIDENCE", "1")
    env["MAHJONG_REFINE_SKIP_HIGHCONF"] = "1" if c1_on else "0"
    r = subprocess.run(
        [str(CHILD), "-X", "utf8", str(SELF), "--child",
         "--out-budget", str(out), "--out-pass", str(HERE / f"telemetry_pass_{tag}.json"),
         "--start", "60.0", "--end", "100.0"],
        cwd=str(ROOT), env=env, timeout=900)
    if r.returncode != 0:
        raise SystemExit(f"arm {tag} rc={r.returncode}")
    return out


def summarize(path: Path) -> dict:
    frames = json.loads(path.read_text(encoding="utf-8"))["frames"]
    n = len(frames)
    def mean(key):
        vals = [f[key] for f in frames if f.get(key) is not None]
        return round(sum(vals) / max(1, len(vals)), 2)
    s = {
        "n_frames": n,
        "frame_total_ms": mean("frame_total_ms"),
        "detect_ms": mean("detect_ms"),
        "cls_ms": mean("cls_ms"),
        "cls_ms__table_refine": mean("cls_ms__table_refine"),
        "cls_ms__stage1_analyze": mean("cls_ms__stage1_analyze"),
        "motion_ms": mean("motion_ms"),
        "decode_ms": mean("decode_ms"),
        "refine_rows_in_total": sum(f.get("refine_rows_in", 0) for f in frames),
        "refine_all_rows_total": sum(f.get("refine_all_rows", 0) for f in frames),
    }
    s["detect_pct"] = round(s["detect_ms"] / s["frame_total_ms"] * 100, 1)
    s["cls_pct"] = round(s["cls_ms"] / s["frame_total_ms"] * 100, 1)
    return s


def main() -> None:
    SLOT = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
    SLOT.mkdir(parents=True, exist_ok=True)
    if any(SLOT.iterdir()):
        raise SystemExit(f"cpu slot busy: {[p.name for p in SLOT.iterdir()]}")
    lock = SLOT / "MAIN.lock"
    lock.write_text(json.dumps({"owner": "RT_1390_budget_cmp", "ts": time.time()}, ensure_ascii=False), encoding="utf-8")
    try:
        off_p = run_arm("off", False)
        on_p = run_arm("on", True)
        off_p.rename(HERE / "frame_budget_off.json")
        on_p.rename(HERE / "frame_budget_on.json")
        cmp = {"off": summarize(HERE / "frame_budget_off.json"), "on": summarize(HERE / "frame_budget_on.json")}
        cmp["deltas"] = {
            "frame_total_ms": round(cmp["on"]["frame_total_ms"] - cmp["off"]["frame_total_ms"], 2),
            "cls_ms": round(cmp["on"]["cls_ms"] - cmp["off"]["cls_ms"], 2),
            "cls_ms__table_refine": round(cmp["on"]["cls_ms__table_refine"] - cmp["off"]["cls_ms__table_refine"], 2),
        }
        cmp["mean_declines"] = cmp["on"]["frame_total_ms"] < cmp["off"]["frame_total_ms"]
        (HERE / "frame_budget_cmp.json").write_text(json.dumps(cmp, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(cmp, ensure_ascii=False, indent=1), flush=True)
        print("saved frame_budget_cmp.json", flush=True)
    finally:
        if lock.exists():
            try:
                meta = json.loads(lock.read_text(encoding="utf-8"))
                if meta.get("owner") == "RT_1390_budget_cmp":
                    lock.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    main()
