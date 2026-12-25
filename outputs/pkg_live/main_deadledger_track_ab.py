# -*- coding: utf-8 -*-
"""TrackedDeadLedger（接 TableMemory 已确认轨迹出口的死牌账本）离线 A/B。

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/main_deadledger_track_ab.py --grid
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/main_deadledger_track_ab.py --holdout --config '{...}'

调参只用 40–100 稠密/稀疏缓存；--holdout 才读取 280–320 留出缓存做验收。
输出 outputs/pkg_live/main_deadledger_track_ab.json。
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import dead_ledger_eval_lib as L
import eval_dynamic_ab as E
from mahjong.dead_ledger import TrackedDeadLedger, TrackedDeadLedgerConfig
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known

OUT = LIVE / "main_deadledger_track_ab.json"
_MEM_INPUT_CACHE: dict[str, list] = {}


def extract_mem_inputs(cache_name: str) -> list:
    """TableMemory 回放一次，抽出每帧喂给死牌账本的轨迹行快照（与基线同参）。"""
    if cache_name in _MEM_INPUT_CACHE:
        return _MEM_INPUT_CACHE[cache_name]
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    out = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        by_tid = {r["track_id"]: dict(r) for r in mem.history_rows()}
        for r in tracked:
            by_tid[r["track_id"]] = dict(r)
        out.append((float(t), list(by_tid.values()), motion))
    _MEM_INPUT_CACHE[cache_name] = out
    return out


def run_dl_on(mem_inputs: list, cfg: TrackedDeadLedgerConfig):
    dl = TrackedDeadLedger(cfg)
    frames = []
    ms = []
    for t, cand_in, motion in mem_inputs:
        ts = time.perf_counter()
        dl.update(t, cand_in, motion=motion, hand_boxes=[])
        ms.append((time.perf_counter() - ts) * 1000.0)
        frames.append((t, dl.snapshot()))
    ms.sort()
    summ = {
        "dl_update_ms_mean": round(sum(ms) / max(1, len(ms)), 4),
        "dl_update_ms_p95": round(ms[int(len(ms) * 0.95)], 4) if ms else None,
        "stats": dl.stats(),
    }
    return frames, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--config", default="")
    args = ap.parse_args()

    prev = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}

    if args.grid:
        grid = []
        for require_locked in (True, False):
            for min_track_hits in (2, 3, 4):
                for min_dwell_s in (0.0, 0.3, 0.6):
                    for min_dwell_locked_s in ((0.0, 0.5) if require_locked else (0.0,)):
                        grid.append(TrackedDeadLedgerConfig(
                            require_locked=require_locked, min_track_hits=min_track_hits,
                            min_dwell_s=min_dwell_s, min_dwell_locked_s=min_dwell_locked_s,
                            dedupe_center_px=28.0, dedupe_iou=0.42,
                        ))
        mem_d = extract_mem_inputs("cache_dyn_40_100_s3.pkl")
        mem_s = extract_mem_inputs("cache_dyn_40_100.pkl")
        prev["grid"] = []
        for i, cfg in enumerate(grid):
            fr_d, _ = run_dl_on(mem_d, cfg)
            r_d = L.eval_frames(fr_d, (40, 100))
            r_d.pop("per_snapshot", None)
            fr_s, _ = run_dl_on(mem_s, cfg)
            r_s = L.eval_frames(fr_s, (40, 100))
            r_s.pop("per_snapshot", None)
            f1d = 2 * r_d["precision"] * r_d["recall"] / max(1e-9, r_d["precision"] + r_d["recall"])
            f1s = 2 * r_s["precision"] * r_s["recall"] / max(1e-9, r_s["precision"] + r_s["recall"])
            entry = {"i": i, "cfg": cfg.__dict__, "dense": r_d, "sparse": r_s, "f1_mean": round((f1d + f1s) / 2.0, 4)}
            prev["grid"].append(entry)
            print(f"[{i:2d}] locked={int(cfg.require_locked)} hits={cfg.min_track_hits} dwell={cfg.min_dwell_s} ldwell={cfg.min_dwell_locked_s} "
                  f"| dense P={r_d['precision']} R={r_d['recall']} T={r_d['top1']} "
                  f"| sparse P={r_s['precision']} R={r_s['recall']} T={r_s['top1']} | F1m={entry['f1_mean']}", flush=True)
        best = max(prev["grid"], key=lambda e: e["f1_mean"])
        prev["best_grid"] = best
        OUT.write_text(json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")
        print("BEST", json.dumps({"i": best["i"], "cfg": best["cfg"], "f1_mean": best["f1_mean"]}, ensure_ascii=False), flush=True)

    if args.holdout:
        cfg = TrackedDeadLedgerConfig(**json.loads(args.config)) if args.config else None
        if cfg is None and "best_grid" in prev:
            cfg = TrackedDeadLedgerConfig(**prev["best_grid"]["cfg"])
        if cfg is None:
            raise SystemExit("需要 --config 或先 --grid")
        out_h = {}
        for cname, seg, tag in L.CACHE_SPECS:
            frames, summ = run_dl_on(extract_mem_inputs(cname), cfg)
            r = L.eval_frames(frames, seg)
            r.pop("per_snapshot", None)
            out_h[tag] = r
            out_h[tag]["summary"] = summ
            print(f"[EVAL] {tag}: P={r['precision']} R={r['recall']} T={r['top1']} "
                  f"churn removed={r['churn']['removed_events']} renamed={r['churn']['renamed_at_pos_events']} inv={r['churn']['order_inversions']}", flush=True)
        prev["holdout_eval"] = {"cfg": cfg.__dict__, "results": out_h}
        OUT.write_text(json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", OUT)


if __name__ == "__main__":
    main()
