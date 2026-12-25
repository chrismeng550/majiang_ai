# -*- coding: utf-8 -*-
"""主模型：MAHJONG_UNOWNED_SEQ_ORDER 0 vs 1 真实 1x HUD 闪烁/乱序 A/B。"""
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


def hud_churn(raw_path: Path) -> dict:
    d = json.loads(raw_path.read_text(encoding="utf-8"))
    seg = (d["t0"], d["t0"] + d["dur"])
    snaps = sorted([s for s in d["snaps"] if seg[0] <= float(s.get("t") or 0) <= seg[1]],
                   key=lambda x: float(x["t"]))
    trans = rem = ren = inv = inv_tr = 0
    for i in range(1, len(snaps)):
        prev = list(zip(snaps[i - 1].get("unowned_tids") or [], snaps[i - 1]["unowned"]))
        cur = list(zip(snaps[i].get("unowned_tids") or [], snaps[i]["unowned"]))
        pft = snaps[i - 1].get("unowned_first_ts") or [0.0] * len(prev)
        cft = snaps[i].get("unowned_first_ts") or [0.0] * len(cur)
        # 若含 None track_id，用 (t, idx) 作回退 key
        prev = [(tid if tid is not None else ("_no_id", k), tile) for k, (tid, tile) in enumerate(prev)]
        cur = [(tid if tid is not None else ("_no_id", k), tile) for k, (tid, tile) in enumerate(cur)]
        trans += 1
        used = set()
        pairs = []
        for pi, (key, tile) in enumerate(prev):
            found = None
            for cj, (ck, ct) in enumerate(cur):
                if cj in used:
                    continue
                if ck == key:
                    found = cj
                    break
            if found is None:
                rem += 1
            else:
                used.add(found)
                pairs.append((pi, found))
                if cur[found][1] != tile:
                    ren += 1
        now_seq = [b for _, b in sorted(pairs)]
        iv = sum(1 for a in range(len(now_seq)) for b in range(a + 1, len(now_seq))
                 if now_seq[a] > now_seq[b])
        inv += iv
        if iv > 0:
            inv_tr += 1
    return {"snap_count_in_seg": len(snaps), "transitions": trans, "removed": rem,
            "renamed": ren, "order_inversions": inv, "order_inv_transitions": inv_tr}


def main():
    plan = [
        ("SQ0a", "0", 55.0, 25.0),
        ("SQ1a", "1", 55.0, 25.0),
        ("SQ1b", "1", 55.0, 25.0),
        ("SQ0b", "0", 55.0, 25.0),
    ]
    for tag, val, t0, dur in plan:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["MAHJONG_UNOWNED_SEQ_ORDER"] = val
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
        print(f"{tag} SEQ_ORDER={val} 耗时 {time.time() - t_start:.1f}s", flush=True)

    summary = []
    for tag, val, *_ in plan:
        raw = M.OUT / f"rt_{tag}.json"
        s = M.score_run(raw)
        s["unowned_seq_order"] = val
        s["hud_churn"] = hud_churn(raw)
        summary.append(s)
    (LIVE / "main_rt_seqorder_ab_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    for s in summary:
        print(s["tag"], "seq_order", s["unowned_seq_order"], "fps", s["fps"],
              "churn", s["hud_churn"], "full", s["full_ledger"], flush=True)


if __name__ == "__main__":
    main()
