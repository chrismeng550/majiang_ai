# -*- coding: utf-8 -*-
"""打印 main_jump_audit.json 里"位置对但牌名错"行的逐轨迹时间线（只读）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

LIVE = Path(__file__).resolve().parent
d = json.loads((LIVE / "main_jump_audit.json").read_text(encoding="utf-8"))
tag = sys.argv[1] if len(sys.argv) > 1 else "dense"
only_wrong = (sys.argv[2] == "wrong") if len(sys.argv) > 2 else True

blk = d[tag]
jumps = blk["jumps"]
lcs = blk["label_changes"]
rows = blk["wrong_name_rows"]

by_tid_j = {}
for j in jumps:
    by_tid_j.setdefault(int(j["track_id"]), []).append(j)
by_tid_c = {}
for c in lcs:
    by_tid_c.setdefault(int(c["track_id"]), []).append(c)

tids = []
if only_wrong:
    for r in rows:
        if r.get("track_id") is not None and int(r["track_id"]) not in tids:
            tids.append(int(r["track_id"]))
else:
    tids = sorted(by_tid_j)

print(f"=== {tag}: wrong_name_rows={len(rows)} tracks={len(tids)} ===")
for r in rows:
    print(f"  t={r['t']:>7} gt={r['gt']:<4} pred={r['pred']:<4} tid={r['track_id']} "
          f"jump={r['last_jump_kind']}@{r['last_jump_t']} d={r['last_jump_dist']} {r['last_jump_verdict']}")
print()
for tid in tids:
    print(f"--- track {tid} ---")
    for j in sorted(by_tid_j.get(tid, []), key=lambda x: x["t"]):
        print(f"  JUMP t={j['t']:>7} {j['kind']:<8} d={j['dist']:<5} label={j.get('label',''):<4} "
              f"gt_old={j.get('gt_old')} gt_new={j.get('gt_new')} verdict={j.get('verdict')}")
    for c in sorted(by_tid_c.get(tid, []), key=lambda x: x["t"]):
        print(f"  NAME t={c['t']:>7} {c['old']:<4}->{c['new']:<4} src={c['source']:<14} "
              f"post_jump={c['post_jump']} gt_here={c.get('gt_here')} new_is_gt={c['new_is_gt']}")
