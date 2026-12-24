# -*- coding: utf-8 -*-
"""实时吞吐 1x A/B 扫描（串行子进程，避免互相抢 CPU），汇总 updates/s、滞后、识别正确率/召回/top1、账本指标。

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/sweep_rt_throughput.py --t0 55 --dur 35
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import sys
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
PY = ROOT / ".venv" / "Scripts" / "python.exe"

CONFIGS = [
    ("A_当前默认", ""),
    ("B_ROIgap1.6", "MAHJONG_FAST_ROI_GAP=1.6"),
    ("C_ROIgap2.6", "MAHJONG_FAST_ROI_GAP=2.6"),
    ("D_ROIgap1.6_noDense", "MAHJONG_FAST_ROI_GAP=1.6,MAHJONG_PLAY_DENSE=0"),
    ("E_noDense", "MAHJONG_PLAY_DENSE=0"),
    ("F_ROIgap2.6_noDense", "MAHJONG_FAST_ROI_GAP=2.6,MAHJONG_PLAY_DENSE=0"),
    ("G_ROIgap999_noDense", "MAHJONG_FAST_ROI_GAP=999,MAHJONG_PLAY_DENSE=0"),
]


def run(name, env, t0, dur, out):
    cmd = [str(PY), "-X", "utf8", str(LIVE / "rt_eval_0_90.py"),
           "--t0", str(t0), "--dur", str(dur), "--out", str(out)]
    if env:
        cmd += ["--env", env]
    e = os.environ.copy()
    e["PYTHONIOENCODING"] = "utf-8"
    # 子进程写完 JSON 后可能卡在 ONNX 退出阶段：轮询产物文件，出现后再等几秒就强制回收，
    # 避免整轮扫描被卡住（实测该hang发生在结果已落盘之后，不影响数据有效性）。
    p = subprocess.Popen(cmd, cwd=str(ROOT), env=e, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    deadline = time.time() + 60 + dur * 3 + 180
    got = False
    while time.time() < deadline:
        if out.exists() and out.stat().st_size > 200:
            got = True
            break
        if p.poll() is not None:
            break
        time.sleep(2.0)
    time.sleep(3.0)
    if p.poll() is None:
        p.kill()
        try:
            p.wait(timeout=10)
        except Exception:
            pass
    if not got and not out.exists():
        print(f"[{name}] FAILED (no output)", flush=True)
        return None
    try:
        return json.loads(out.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[{name}] parse failed {exc}", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t0", type=float, default=55.0)
    ap.add_argument("--dur", type=float, default=35.0)
    args = ap.parse_args()
    results = {}
    for name, env in CONFIGS:
        tag = name.split("_")[0]
        out = LIVE / f"rt_sweep_{tag}.json"
        if out.exists():
            out.unlink()
        d = run(name, env, args.t0, args.dur, out)
        if not d:
            continue
        results[name] = {"env": env, "updates_per_s": d.get("snaps_per_s"), "fast_ratio": d.get("fast_ratio"),
                         "lag_mean": d.get("lag_mean"), "lag_p90": d.get("lag_p90"), "lag_max": d.get("lag_max"),
                         "n_snaps": d.get("n_snaps"), "rows": d.get("rows_river_pos"),
                         "ledger": d.get("ledger_pos"), "ledger_name": d.get("ledger_name"), "hand": d.get("hand_name")}
        rp = results[name]["rows"] or {}
        lg = results[name]["ledger"] or {}
        print(f"[{name:22s}] upd/s={results[name]['updates_per_s']} fast={results[name]['fast_ratio']} "
              f"lag={results[name]['lag_mean']}/{results[name]['lag_p90']} "
              f"| rows A={rp.get('all_correct')} R={rp.get('recall')} T={rp.get('top1')} "
              f"| ledgP={lg.get('precision')} R={lg.get('recall')} T={lg.get('top1')} | gt={rp.get('gt')}", flush=True)
    (LIVE / "rt_sweep_throughput.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote rt_sweep_throughput.json")


if __name__ == "__main__":
    main()
