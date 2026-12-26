# -*- coding: utf-8 -*-
from pathlib import Path
import re

t = Path("D:/AI-Projects/mahjong_ai_v1/mahjong/table_memory.py").read_text(encoding="utf-8")
lines = t.splitlines()
pats = [r"class TileTrack", r"class TableMemory", r"def update\(", r"def history_rows\(",
        r"def _rebind_occluded\(", r"def rows\(", r"def _new_track\(", r"def _release",
        r"def _live\(", r"self\.misses \+= 1", r"state = OCCLUDED", r"removed = True",
        r"def _decide\(", r"def confirm\(", r"def _note_label_conflict", r"_gone\.append",
        r"def _stale", r"occlude_after", r"def summary\("]
for p in pats:
    for i, ln in enumerate(lines, 1):
        if re.search(p, ln):
            print(f"{p!r:28} line {i}: {ln.strip()[:90]}")
