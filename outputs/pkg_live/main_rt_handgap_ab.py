# -*- coding: utf-8 -*-
"""主模型：手牌复核间隔 MAHJONG_HAND_RECHECK_GAP 真实 1x A/B（复用 main_rt_deadledger_ab.run_once）。"""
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
        ("HG12a", 1.2, 55.0, 25.0),
        ("HG24a", 2.4, 55.0, 25.0),
        ("HG24b", 2.4, 55.0, 25.0),
        ("HG12b", 1.2, 55.0, 25.0),
    ]
    for tag, hg, t0, dur in plan:
        # 直接复用 run_once，但需让 view 参数与 handgap 环境生效
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["MAHJONG_HAND_RECHECK_GAP"] = str(hg)
        out_file = M.OUT / f"rt_{tag}.json"
        out_file.unlink(missing_ok=True)
        # 用子进程包装调用 run_once 并自定义 tag，确保文件名可区分
        code = (
            "import sys; sys.path.insert(0, r'" + str(LIVE) + "');"
            "import main_rt_deadledger_ab as M; M.run_once("
            + repr(tag) + "," + str(1) + "," + str(t0) + "," + str(dur) + ")"
        )
        t_start = time.time()
        proc = SP.Popen([sys.executable, "-X", "utf8", "-c", code], env=env, stdout=SP.PIPE, stderr=SP.STDOUT)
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
        print(f"{tag} hg={hg} 耗时 {time.time() - t_start:.1f}s", flush=True)

    summary = []
    for tag, hg, _, _ in plan:
        s = M.score_run(M.OUT / f"rt_{tag}.json")
        s["hand_recheck_gap"] = hg
        summary.append(s)
    (LIVE / "main_rt_handgap_ab_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    for s in summary:
        print(s["tag"], "hg", s["hand_recheck_gap"], "fps", s["fps"], "lag", s["lag_mean_s"],
              "full", s["full_ledger"], "ana fast/full", s["ana_ms_fast_mean"], s["ana_ms_full_mean"], flush=True)


if __name__ == "__main__":
    main()
