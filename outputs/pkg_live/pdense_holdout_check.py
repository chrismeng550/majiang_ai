# -*- coding: utf-8 -*-
"""R8-P18 追拍收口的留出段验证：280-320s（远景小牌段）新默认 vs 强制旧行为，各 2 轮。"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
PY = ROOT / ".venv" / "Scripts" / "python.exe"

RUNS = [
    ("NEW_r0", "", 280.0),
    ("OLD_r1", "MAHJONG_PLAY_DENSE_ALWAYS=1", 280.0),
    ("OLD_r2", "MAHJONG_PLAY_DENSE_ALWAYS=1", 280.0),
    ("NEW_r3", "", 280.0),
    ("NEW_r4", "", 55.0),
    ("OLD_r5", "MAHJONG_PLAY_DENSE_ALWAYS=1", 55.0),
]


def one(tag, env, t0, dur=35.0):
    out = LIVE / f"pdense_{tag}.json"
    if out.exists():
        out.unlink()
    cmd = [str(PY), "-X", "utf8", str(LIVE / "rt_eval_0_90.py"), "--t0", str(t0), "--dur", str(dur), "--out", str(out)]
    if env:
        cmd += ["--env", env]
    e = os.environ.copy()
    e["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.Popen(cmd, cwd=str(ROOT), env=e, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 60 + dur * 3 + 180
    while time.time() < deadline:
        if out.exists() and out.stat().st_size > 200:
            break
        if p.poll() is not None:
            break
        time.sleep(2.0)
    time.sleep(3.0)
    if p.poll() is None:
        p.kill()
    if not out.exists():
        print(tag, "FAILED", flush=True)
        return None
    d = json.loads(out.read_text(encoding="utf-8"))
    r = d.get("rows_river_pos") or {}
    lg = d.get("ledger_pos") or {}
    print(f"[{tag:8s}] t0={t0} upd/s={d.get('snaps_per_s')} fast={d.get('fast_ratio')} lag={d.get('lag_mean')}/{d.get('lag_p90')} "
          f"| rows A={r.get('all_correct')} R={r.get('recall')} T={r.get('top1')} | ledgP={lg.get('precision')} R={lg.get('recall')} | gt={r.get('gt')}",
          flush=True)
    return {"tag": tag, "t0": t0, "rows": r, "ledger": lg, "upd": d.get("snaps_per_s"),
            "lag": d.get("lag_mean"), "fast": d.get("fast_ratio")}


def main():
    res = [x for x in (one(t, e, tt) for t, e, tt in RUNS) if x]
    (LIVE / "pdense_holdout_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    agg = {}
    for x in res:
        key = ("280" if x["t0"] == 280.0 else "55") + "_" + ("NEW" if x["tag"].startswith("NEW") else "OLD")
        agg.setdefault(key, []).append(x)
    print("\n=== 汇总（均值） ===")
    for k, v in sorted(agg.items()):
        a = [i["rows"].get("all_correct") for i in v if i["rows"]]
        rr = [i["rows"].get("recall") for i in v if i["rows"]]
        t1 = [i["rows"].get("top1") for i in v if i["rows"]]
        lp = [i["ledger"].get("precision") for i in v if i["ledger"]]
        up = [i["upd"] for i in v]
        print(f"{k}: n={len(v)} A={sum(a)/len(a):.4f} R={sum(rr)/len(rr):.4f} T={sum(t1)/len(t1):.4f} "
              f"ledgP={sum(lp)/len(lp):.4f} upd/s={sum(up)/len(up):.3f}")


if __name__ == "__main__":
    main()
