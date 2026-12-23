# -*- coding: utf-8 -*-
"""逐帧追踪指定 track_id 的输入证据与状态（调刷新/reid 用）。
用法：python trace_track.py 40:100 11 60:68 [mode]"""
from __future__ import annotations
import pickle, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_dynamic_ab import make_memory, _strip_cls

def main():
    seg = tuple(float(x) for x in sys.argv[1].split(":"))
    tid = int(sys.argv[2]); t0, t1 = (float(x) for x in sys.argv[3].split(":"))
    mode = sys.argv[4] if len(sys.argv) > 4 else "all"
    items = pickle.loads((ROOT / "outputs/pkg_live" / f"cache_dyn_{int(seg[0])}_{int(seg[1])}.pkl").read_bytes())
    from mahjong.vision_auto import _box_in_known
    mem = make_memory(row_box_mode="current", refresh_moved=True)
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        if mode == "all":
            mem.pick_recheck_ids(t, 999); known = []
        else:
            b = int(mode.split(":")[1]); ids = mem.pick_recheck_ids(t, b) if b else []
            known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [_strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        if t0 <= t <= t1:
            tr = mem._tracks.get(tid)
            if tr is None:
                print(f"t={t:.1f} no track {tid}"); continue
            row = next((r for r in tracked if r.get("track_id") == tid), None)
            d = next((r for r in rows_in if row and r.get("box") == row.get("box")), None)
            print(f"t={t:.1f} label={tr.label} src={tr.label_source} mov={tr.moving} moved={tr.moved} reid={tr.reid_active} "
                  f"settled={tr.settled} hits={tr.hits} misses={tr.misses} "
                  f"ref={tr.refresh_tile}/{tr.refresh_streak}/{tr.refresh_weight:.2f} "
                  f"| d.tile={d.get('tile') if d else None} det={d.get('det_tile') if d else None} "
                  f"cls={d.get('cls_tile') if d else None}/{d.get('cls_conf') if d else None} skip={d.get('cls_skipped') if d else None} "
                  f"row={row.get('tile') if row else None}")
if __name__ == "__main__":
    main()
