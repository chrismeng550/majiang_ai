# -*- coding: utf-8 -*-
"""主模型：MAHJONG_FP_FILTER_VIEW 接入后真实 1x 交叉 A/B（DEAD_LEDGER_VIEW 均保持默认 1）。"""
from __future__ import annotations

import json
import os
import subprocess as SP
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
sys.path.insert(0, str(LIVE))
import main_rt_deadledger_ab as M  # noqa: E402


def main():
    plan = [
        ("FP0a", "0", 55.0, 25.0),
        ("FP1a", "1", 55.0, 25.0),
        ("FP1b", "1", 55.0, 25.0),
        ("FP0b", "0", 55.0, 25.0),
        ("FP1_95", "1", 95.0, 15.0),
        ("FP0_95", "0", 95.0, 15.0),
    ]
    for tag, val, t0, dur in plan:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["MAHJONG_FP_FILTER_VIEW"] = val
        env["MAHJONG_DEAD_LEDGER_VIEW"] = "1"
        out_file = M.OUT / f"rt_{tag}.json"
        out_file.unlink(missing_ok=True)
        code = (
            "import sys; sys.path.insert(0, r'" + str(LIVE) + "');"
            "import main_rt_deadledger_ab as M; M.run_once("
            + repr(tag) + ",1," + str(t0) + "," + str(dur) + ")"
        )
        t_start = time.time()
        proc = SP.Popen([sys.executable, "-X", "utf8", "-c", code], env=env,
                        stdout=SP.PIPE, stderr=SP.STDOUT)
        try:
            deadline = time.time() + 150.0
            while time.time() < deadline:
                if out_file.exists() and out_file.stat().st_size > 100:
                    time.sleep(0.3)
                    break
                if proc.poll() is not None:
                    break
                time.sleep(0.3)
        finally:
            proc.kill()
            proc.wait(timeout=10)
        print(f"{tag} FP_FILTER_VIEW={val} 耗时 {time.time() - t_start:.1f}s", flush=True)

    summary = []
    for tag, val, *_ in plan:
        s = M.score_run(M.OUT / f"rt_{tag}.json")
        s["fp_filter_view"] = val
        summary.append(s)
    (LIVE / "main_rt_fpview_ab_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    for s in summary:
        print(s["tag"], "fp_view", s["fp_filter_view"], "fps", s["fps"], "lag", s["lag_mean_s"],
              "full", s["full_ledger"], "hand", s["hand_name"], flush=True)


if __name__ == "__main__":
    main()
