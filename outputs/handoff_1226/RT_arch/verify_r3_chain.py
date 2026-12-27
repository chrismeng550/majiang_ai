# -*- coding: utf-8 -*-
import sys
import itertools
from pathlib import Path

sys.path.insert(0, "D:/AI-Projects/mahjong_ai_v1")
from mahjong import live_helpers as LH
from mahjong import live_server as LS

vals = [None, 0.0, 0.9, 1.0, 1.1, 1.9, 2.0, 2.1, 41.0, 41.3, 41.85, 42.0]
bad = 0
for ch, ts, tb, rt, afl, bf in itertools.product([0, 1, 2], vals, vals, vals, [0.0, 0.3, 1.1, 1.8], [False, True]):
    try:
        a = LS._compute_fast(ch, ts, tb, rt, afl, bf)
    except Exception:
        a = "E"
    try:
        b = LH._compute_fast(ch, ts, tb, rt, afl, bf)
    except Exception:
        b = "E"
    if a != b:
        bad += 1
print("fast 网格不一致数:", bad)

src = Path("D:/AI-Projects/mahjong_ai_v1/mahjong/live_server.py").read_text(encoding="utf-8")
i = src.find('res["table_history"] =')
j = src.rfind("_hist_raw = memory.history_rows(", 0, i)
region = src[j:i + 30]
pats = ["_drop_stale_occluded_history(", "filter_dead_history_rows(", "_filter_hand_band_history(",
        "apply_fp_filter(", "_exclude_meldzone_ledger_rows(", 'res["table_history"] =']
pos = [region.find(p) for p in pats]
print("链序位置:", pos, "OK:", all(p >= 0 for p in pos) and pos == sorted(pos))
