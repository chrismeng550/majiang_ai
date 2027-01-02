# -*- coding: utf-8 -*-
"""live_arch 受控复现窗循环器（新1 第十轮，纯离线，argparse 防呆）。

对单个 live_arch 守卫用例循环跑 N 次，每次独立 basetemp（纪律：全量/专项均用
独立目录），faildump v3 常驻；每轮把（若有）re_livearch_diff.json 归档到该轮
目录。结束时输出汇总 JSON。

防呆：必须 --yes 才执行；默认只跑指定的单节点（绝不跑全量）；--n 上限 500。
用法：
    python outputs/验收/re_livearch_repro.py --n 200 --yes
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # 本脚本位于 outputs/验收/ 下两层
DEFAULT_NODE = "tests/test_live_arch_guards.py::test_representative_api_outputs_bit_identical_to_presplit"
PLUGIN = "new1_faildump_plugin_v3"


def main() -> int:
    ap = argparse.ArgumentParser(description="live_arch 单用例受控复现循环（纯离线，需 --yes）")
    ap.add_argument("--n", type=int, default=200, help="循环次数（上限 500）")
    ap.add_argument("--yes", action="store_true", help="确认执行（防呆必填）")
    ap.add_argument("--node", default=DEFAULT_NODE, help="pytest 单节点 id")
    ap.add_argument("--basetemp-root", default=str(ROOT / "outputs/_pt_livearch_r10"),
                    help="独立 basetemp 根目录（每轮 run_XXX 子目录）")
    ap.add_argument("--summary-out", default=str(ROOT / "outputs/验收/re_livearch_repro_summary.json"))
    ap.add_argument("--stop-on-fail", action="store_true", help="命中即停（默认跑满 N 统计命中率）")
    args = ap.parse_args()
    if not args.yes:
        ap.error("防呆：请显式传 --yes 确认执行（只跑单节点，不跑全量）")
    if not (1 <= args.n <= 500):
        ap.error("防呆：--n 取值 1..500")

    root = Path(args.basetemp_root)
    root.mkdir(parents=True, exist_ok=True)
    env_python = ROOT / ".venv/Scripts/python.exe"
    fails, hits = [], []
    t0 = time.time()
    for i in range(1, args.n + 1):
        bt = root / f"run_{i:03d}"
        bt.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(
            [str(env_python), "-X", "utf8", "-m", "pytest", args.node, "-q",
             f"--basetemp={bt}", "-p", PLUGIN],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
            env={**__import__("os").environ, "PYTHONPATH": "outputs/验收",
                 "NEW1_FAILDUMP_DIR": str(bt)},
        )
        ok = r.returncode == 0
        tail = (r.stdout or "").strip().splitlines()[-1] if (r.stdout or "").strip() else r.stderr[-200:]
        diff_in_bt = bt / "re_livearch_diff.json"
        if diff_in_bt.exists():  # 命中：插件已按轮写入 basetemp 目录（免竞态）
            hits.append({"iter": i, "archive": str(diff_in_bt)})
            fails.append({"iter": i, "rc": r.returncode, "tail": tail})
        elif not ok:
            fails.append({"iter": i, "rc": r.returncode, "tail": tail})
        if args.stop_on_fail and not ok:
            break
        if i % 20 == 0:
            print(f"[{i}/{args.n}] fails={len(fails)} hits_archived={len(hits)} elapsed={time.time()-t0:.0f}s", flush=True)

    summary = {
        "node": args.node, "n_planned": args.n, "n_run": len(fails) if args.stop_on_fail and fails else args.n,
        "fails": fails, "diff_archives": hits,
        "fail_count": len(fails), "duration_s": round(time.time() - t0, 1),
        "basetemp_root": str(root), "plugin": PLUGIN,
    }
    out = Path(args.summary_out)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n_planned", "fail_count", "duration_s")}, ensure_ascii=False))
    print(f"[saved] {out}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
