# -*- coding: utf-8 -*-
"""播放态追拍对实时识别的影响：足够样本量的交错 A/B（关/开各 N 轮），用均值±极差判断是否真有收益。"""
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
PY = ROOT / ".venv" / "Scripts" / "python.exe"

T0 = float(sys.argv[1]) if len(sys.argv) > 1 else 55.0
DUR = float(sys.argv[2]) if len(sys.argv) > 2 else 35.0
N = int(sys.argv[3]) if len(sys.argv) > 3 else 5

RUNS = []
for i in range(N):
    RUNS.append((f"OFF_{i}", "MAHJONG_PLAY_DENSE=0"))
    RUNS.append((f"ON_{i}", "MAHJONG_PLAY_DENSE=1"))
if int(time.time()) % 2 == 0:
    RUNS = RUNS[::-1]


def one(tag, env):
    out = LIVE / f"abpd_{tag}.json"
    if out.exists():
        out.unlink()
    cmd = [str(PY), "-X", "utf8", str(LIVE / "rt_eval_0_90.py"), "--t0", str(T0), "--dur", str(DUR),
           "--out", str(out), "--env", env]
    e = os.environ.copy()
    e["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.Popen(cmd, cwd=str(ROOT), env=e, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 60 + DUR * 3 + 200
    while time.time() < deadline:
        if out.exists() and out.stat().st_size > 200:
            break
        if p.poll() is not None:
            break
        time.sleep(2.0)
    time.sleep(2.0)
    if p.poll() is None:
        p.kill()
    if not out.exists():
        print(tag, "FAILED", flush=True)
        return None
    d = json.loads(out.read_text(encoding="utf-8"))
    r = d.get("rows_river_pos") or {}
    lg = d.get("ledger_pos") or {}
    row = {"tag": tag, "env": env, "A": r.get("all_correct"), "R": r.get("recall"), "T": r.get("top1"),
           "lP": lg.get("precision"), "lR": lg.get("recall"), "upd": d.get("snaps_per_s"),
           "lag": d.get("lag_mean"), "gt": r.get("gt")}
    print(f"[{tag:7s}] A={row['A']} R={row['R']} T={row['T']} | ledgP={row['lP']} R={row['lR']} "
          f"| upd/s={row['upd']} lag={row['lag']} gt={row['gt']}", flush=True)
    return row


def main():
    rows = [x for x in (one(t, e) for t, e in RUNS) if x]
    (LIVE / f"ab_playdense_{int(T0)}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 汇总 t0=%s dur=%s ===" % (T0, DUR))
    for side in ("OFF", "ON"):
        g = [x for x in rows if x["tag"].startswith(side)]
        for key in ("A", "R", "T", "lP", "lR", "upd", "lag"):
            vals = [x[key] for x in g if isinstance(x.get(key), (int, float))]
            if vals:
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                print(f"  {side:4s} {key:4s} mean={statistics.mean(vals):.4f} sd={sd:.4f} "
                      f"min={min(vals):.4f} max={max(vals):.4f} n={len(vals)}")


if __name__ == "__main__":
    main()
