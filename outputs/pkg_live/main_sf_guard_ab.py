# -*- coding: utf-8 -*-
"""死牌保护 A/B：针对 strong_refresh 跳位改名与已锁轨迹改名的准入约束。

只在离线回放脚本里 monkeypatch TableMemory._maybe_refresh_label / 参数做实验，不改生产默认。
调参集：40–100 稠密 + 稀疏；留出：280–320（仅在 --holdout 时读取）。
指标：
  1) HUD table_history 全量快照 P/R/Top1（dead_ledger_eval_lib 同口径）
  2) HUD table_history 闪烁 churn（相邻帧位置消失 / 同位置改名 / 逆序对）
  3) 已锁定轨迹改名次数（相邻帧同一 track_id 在 locked 且前后非用户确认时 tile 变化次数）
  4) 原 eval_snaps labels_v3 口径 all/recall/top1（与历史基线 0.7664 对照）
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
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
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.table_memory import TableMemory
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known

OUT = LIVE / "main_sf_guard_ab.json"
_ORIG_REFRESH = TableMemory._maybe_refresh_label

# 每个 worker 内缓存已读 pickle
_ITEMS: dict[str, list] = {}
_GT = None


def _load(cache_name: str):
    if cache_name not in _ITEMS:
        _ITEMS[cache_name] = pickle.loads((LIVE / cache_name).read_bytes())
    return _ITEMS[cache_name]


def make_variant_refresh(v: dict):
    sf_max_delta = v.get("sf_max_delta")          # None 表示不限制 strong_refresh 位移
    sf_block_settled = bool(v.get("sf_block_settled", False))
    sf_min_hits = v.get("sf_min_hits")            # 若设，strong_refresh 只在 hits>=N 的原轨道上禁用/限制? 这里用于屏蔽 strong_refresh 对已确认≥N帧轨迹
    settled_refresh_block = v.get("settled_refresh_block")  # 若非 None：tr.settled and tr.confirmed and hits>=N 时连普通 refresh 也禁掉

    def _wrapped(self, tr, d, t, delta):
        orig_sf = self.strong_refresh
        orig_allow = self.allow_stable_refresh
        try:
            if orig_sf:
                conf = float(d.get("cls_conf") if d.get("cls_conf") is not None else (d.get("conf") or 0.0))
                tile = str(d.get("cls_tile") or d.get("tile") or "")
                is_strong_cand = (
                    tr.label is not None and tile and tile != tr.label
                    and conf >= self.strong_refresh_conf
                    and not tr.user_fixed and not tr.event_frozen and tr.mark_key is None
                    and not tr.claimed and tr.meld_id is None
                    and (str(d.get("det_tile") or "") == tile or conf >= self.strong_refresh_any_conf)
                )
                if is_strong_cand:
                    block = False
                    if sf_max_delta is not None and float(delta) > float(sf_max_delta):
                        block = True
                    if sf_block_settled and bool(getattr(tr, "settled", False)):
                        block = True
                    if sf_min_hits is not None and int(getattr(tr, "hits", 0) or 0) >= int(sf_min_hits) and bool(getattr(tr, "confirmed", False)):
                        block = True
                    if block:
                        self.strong_refresh = False
            if settled_refresh_block is not None:
                if bool(getattr(tr, "settled", False)) and bool(getattr(tr, "confirmed", False)) and int(getattr(tr, "hits", 0) or 0) >= int(settled_refresh_block):
                    self.allow_stable_refresh = False
            _ORIG_REFRESH(self, tr, d, t, delta)
        finally:
            self.strong_refresh = orig_sf
            self.allow_stable_refresh = orig_allow
    return _wrapped


def run_one(cache_name: str, seg: tuple[float, float], v: dict) -> dict:
    items = _load(cache_name)
    TableMemory._maybe_refresh_label = make_variant_refresh(v)
    try:
        mem = E.make_memory(
            row_box_mode="current", refresh_moved=True, strong_refresh=True,
            strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
            meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
        )
        if v.get("gate") is not None:
            mem.gate = float(v["gate"])
        hud_frames = []
        phase_frames = []
        prev_locked_map = {}
        locked_label_changes = 0
        for it in items:
            t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
            ids = mem.pick_recheck_ids(t, 4)
            known = mem.locked_boxes(motion, exclude_ids=ids)
            rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
            tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
            vis = [r for r in tracked if r.get("tile") != "?"
                   and (not r.get("tentative") or float(r.get("det_conf") or 0.0) >= 0.30)]
            phase_frames.append({"t": float(t), "rows": [
                {"tile": str(r.get("tile") or ""), "box": list(r.get("box") or []), "det": "",
                 "cx": round((r["box"][0] + r["box"][2]) / 2.0, 1),
                 "cy": round((r["box"][1] + r["box"][3]) / 2.0, 1)} for r in vis if len(r.get("box") or []) >= 4
            ]})

            h = mem.history_rows()
            cur_locked = {}
            for r in h:
                tid = r.get("track_id")
                if r.get("locked"):
                    cur_locked[tid] = str(r.get("tile") or "")
            for tid, tl in cur_locked.items():
                if tid in prev_locked_map and prev_locked_map[tid] != tl:
                    locked_label_changes += 1
            prev_locked_map = cur_locked

            all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
            h2 = _drop_stale_occluded_history(h, all_tr, max_misses=int(v.get("max_misses", 8)))
            hm = v.get("hand_mode", "prod")
            if hm == "none":
                h2 = list(h2)
            else:
                h2 = _filter_hand_band_history(h2, [], 1920, 1080)
            h2 = [r for r in h2 if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
            hud_frames.append((float(t), [{"tile": str(r.get("tile") or ""), "box": r["box"]} for r in h2]))
    finally:
        TableMemory._maybe_refresh_label = _ORIG_REFRESH

    global _GT
    if _GT is None:
        _GT = E.load_gt()
    r_hud = L.eval_frames(hud_frames, seg)
    r_hud.pop("per_snapshot", None)
    r_ph = E.eval_snaps(phase_frames, _GT, seg)
    r_hud["locked_label_changes"] = locked_label_changes
    r_hud["v3_all"] = r_ph["all_correct_rate"]
    r_hud["v3_recall"] = r_ph["recall"]
    r_hud["v3_top1"] = r_ph["top1"]
    r_hud["churn_removed"] = r_hud["churn"]["removed_events"]
    r_hud["churn_renamed"] = r_hud["churn"]["renamed_at_pos_events"]
    r_hud["churn_inv"] = r_hud["churn"]["order_inversions"]
    r_hud.pop("churn", None)
    return r_hud


def _job(arg):
    idx, v = arg
    t0 = time.time()
    rd = run_one("cache_dyn_40_100_s3.pkl", (40, 100), v)
    rs = run_one("cache_dyn_40_100.pkl", (40, 100), v)
    return idx, v, rd, rs, round(time.time() - t0, 1)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--configs", default="")  # JSON 列表，holdout 用
    args = ap.parse_args()

    if args.holdout:
        cfgs = json.loads(args.configs)
        out = {}
        for i, v in enumerate(cfgs):
            r = run_one("cache_dyn_280_320.pkl", (280, 320), v)
            out[str(i)] = {"cfg": v, "holdout": r}
            print(f"[HOLDOUT] #{i} {v} -> {json.dumps(r, ensure_ascii=False)}", flush=True)
        (LIVE / "main_sf_guard_holdout.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    variants = [
        ("base_现状", {}),
        ("sf_d0.30", {"sf_max_delta": 0.30}),
        ("sf_d0.22", {"sf_max_delta": 0.22}),
        ("sf_d0.15", {"sf_max_delta": 0.15}),
        ("sf_block_settled", {"sf_block_settled": True}),
        ("sf_d0.22+block_settled", {"sf_max_delta": 0.22, "sf_block_settled": True}),
        ("sf_hits_ge3_d0.22", {"sf_max_delta": 0.22, "sf_min_hits": 3}),
        ("no_sf_关闭strong_refresh", {"sf_min_hits": 0}),
        ("sf_d0.22+settled_r3", {"sf_max_delta": 0.22, "settled_refresh_block": 3}),
        ("gate0.38", {"gate": 0.38}),
        ("sf_d0.22+gate0.38", {"sf_max_delta": 0.22, "gate": 0.38}),
        ("sf_d0.30+gate0.38", {"sf_max_delta": 0.30, "gate": 0.38}),
    ]
    results = {}
    with mp.Pool(4) as pool:
        for idx, v, rd, rs, sec in pool.imap_unordered(_job, list(enumerate(variants and [x[1] for x in variants]))):
            name = variants[idx][0]
            results[name] = {"cfg": v, "dense": rd, "sparse": rs, "wall_s": sec}
            print(f"{name:28s} [{sec:.0f}s] dense HUD P={rd['precision']} R={rd['recall']} T={rd['top1']} | 改名(锁后)={rd['locked_label_changes']} churn rm/ren/inv={rd['churn_removed']}/{rd['churn_renamed']}/{rd['churn_inv']} | v3_all={rd['v3_all']} "
                  f"|| sparse P={rs['precision']} R={rs['recall']} T={rs['top1']} 改名={rs['locked_label_changes']} v3_all={rs['v3_all']}", flush=True)
            (LIVE / "main_sf_guard_ab.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
