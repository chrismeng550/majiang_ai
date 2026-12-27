# -*- coding: utf-8 -*-
"""R2 行为等价对照：live_server(新) vs live_server.py.bak_r1(旧，R2 前状态)。"""
import importlib.util
import itertools
import random
import re
import shutil
import sys
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
sys.path.insert(0, str(ROOT))

BAK_PY = ROOT / "outputs/handoff_1226/RT_arch/_r2_bak_mod.py"
shutil.copyfile(ROOT / "outputs/handoff_1226/RT_arch/live_server.py.bak_r1", BAK_PY)

from mahjong import live_server as LS  # noqa: E402

spec = importlib.util.spec_from_file_location("mahjong._r2_bak", BAK_PY)
BAK = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = BAK
spec.loader.exec_module(BAK)

errs = []
def cmp(name, *a, **kw):
    f1, f2 = getattr(BAK, name), getattr(LS, name)
    try:
        v1, e1 = f1(*a, **kw), None
    except Exception as e:  # noqa: BLE001
        v1, e1 = (), type(e).__name__
    try:
        v2, e2 = f2(*a, **kw), None
    except Exception as e:  # noqa: BLE001
        v2, e2 = (), type(e).__name__
    ok = (e1 == e2) and (v1 == v2)
    if not ok:
        errs.append((name, a, repr(v1)[:60], repr(v2)[:60], e1, e2))

# 1) _should_run_hand 全网格
for pace, fast, lk, ma, t, lh, hgap, sr, vp, fr, vg in itertools.product(
        [0, 1], [0, 1], [0, 1], [0, 1], [0.0, 1.2, 2.0, 4.0], [0.0, 1.0, 3.0],
        [0.6, 1.2, 3.5], [0, 1, 2, 3], [0, 1], [0, 1], [0.5, 0.6]):
    cmp("_should_run_hand", pace_v2=bool(pace), fast=bool(fast), hand_locked=bool(lk),
        manual_active=bool(ma), t=t, last_hand_full_t=lh, hgap=hgap, skipped_run=sr,
        v2_pending=bool(vp), fast_recheck_allowed=bool(fr), v2_gap_s=vg)

# 2) 其余纯函数
for n in range(0, 17):
    cmp("_hand_rest_count", n)
rng = random.Random(3)
POOLS = [[], ["1万"], ["5筒", "5筒", "东风", "红中"], (["白板", "2条", "8万"] * 4),
         [f"{i}条" for i in range(1, 10)] + ["东风", "南风", "红中"]]
for tiles in POOLS:
    for t in (tiles + [""]):
        cmp("_hand_tile_sort_key", t)
    rows = [{"box": [i * 90.0, 700.0, i * 90.0 + 80.0, 820.0], "tile": ti} for i, ti in enumerate(tiles)]
    sh = list(tiles)
    rng.shuffle(sh)
    srows = []
    for ti in sh:
        j = tiles.index(ti) if ti in tiles else 0
        srows.append(dict(rows[j]) if rows else {"box": [0, 0, 1, 1], "tile": ti})
    cmp("_order_tiles_by_box", tiles, rows)
    cmp("_order_tiles_by_box", sh, rows)
    cmp("_order_tiles_by_box", sh, srows)
    prev = list(sh)
    for _ in range(3):
        cmp("_stabilize_hand_display_order", prev, tiles, rows)
        cmp("_stabilize_hand_display_order", tiles, sh, [])
        prev = LS._stabilize_hand_display_order(prev, tiles, rows)

# 3) HandEvidenceTracker 相同喂序对比
seqs = [
    ["西风", "北风", "1万", "2万", "3万", "5筒", "6筒", "7筒", "8条", "9条", "红中", "发财", "白板"],
    ["西风", "北风", "1万", "2万", "3万", "5筒", "6筒", "7筒", "8条", "9条", "红中", "发财"],
    ["西风", "北风", "1万", "2万", "3万", "红中", "红中", "5筒", "6筒", "7筒", "8条", "9条", "发财"],
    ["1万", "1万", "2筒"],
    [],
]
def run(cls):
    tr = cls()
    out = []
    t = 10.0
    for phase in range(3):
        tiles = seqs[phase % len(seqs)]
        for rep in range(7):
            rr = [{"box": [i * 90.0, 700.0, i * 90.0 + 80.0, 820.0], "tile": ti, "tile_raw": ti, "conf": 0.9}
                  for i, ti in enumerate(tiles)]
            out.append(tr.update(t, rr, frame_h=1080.0))
            t += 0.3
        if phase == 1:
            tr.reset(seqs[2])
        t += 1.2
    return [(d.get("discard"), d.get("reason"), tuple(sorted(d.get("added") or [])),
             tuple(sorted(d.get("removed") or [])), d.get("full"), bool(d.get("pending"))) for d in out]

a1, a2 = run(BAK.HandEvidenceTracker), run(LS.HandEvidenceTracker)
seq_ok = a1 == a2

# 4) LiveSessionRecord 行为
mk = lambda mod: mod.LiveSessionRecord(session_id="s", video_path="v", start_time=0.0, end_time=9.0,
                                       doc=None, mode=LS.SIM_MODE, video_name="v", analysis=None)
ra, rb = mk(BAK), mk(LS)
meta_ok = ra.meta() == rb.meta() and ra.is_simulated == rb.is_simulated

# 5) 链序
src = (ROOT / "mahjong/live_server.py").read_text(encoding="utf-8")
i = src.find('res["table_history"] =')
j = src.rfind("_hist_raw = memory.history_rows(", 0, i)
region = src[j:i + 30]
pats = ["_drop_stale_occluded_history(", "filter_dead_history_rows(", "_filter_hand_band_history(",
        "apply_fp_filter(", "_exclude_meldzone_ledger_rows(", 'res["table_history"] =']
pos = [region.find(p) for p in pats]
chain_ok = all(p >= 0 for p in pos) and pos == sorted(pos)

print("grid_errors:", len(errs), errs[:2])
print("tracker_seq_ok:", seq_ok, "| record_meta_ok:", meta_ok, "| chain_ok:", chain_ok)
sys.exit(0 if (not errs and seq_ok and meta_ok and chain_ok) else 1)
