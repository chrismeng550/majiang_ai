# -*- coding: utf-8 -*-
"""模型 C5 第 1 步：未归属「开局旧牌」与「历史牌名冻结」三口径离线模拟（不改生产）。

三个变体以 TableMemory 子类方式在离线 emulate 里模拟，仅覆写 _mark_deal / _maybe_refresh_label：
  - BASE：当前 main 生产口径
  - V1「开局旧牌算 predeal」：_mark_deal 之后把当时 _tracks 中 first_t <= deal_t 且非 user_fixed 的轨迹标 predeal
  - V2「V1 + 已进历史条目牌名冻结」：V1 + _maybe_refresh_label 对 tr.confirmed 直接 return
  - V3「只 V2（历史牌名冻结），不改 predeal」：仅 _maybe_refresh_label 对 tr.confirmed 直接 return

输出 outputs/pkg_live/model_c5_unowned_variants.json（基线 + 三变体在 3 缓存的指标与 t=74.2 history）。
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E
import eval_phase_b as P
from mahjong.table_memory import TableMemory
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known

OUT = LIVE / "model_c5_unowned_variants.json"
SEGMENTS = [
    ("cache_dyn_40_100_s3.pkl", (40, 100), "40-100 dense"),
    ("cache_dyn_40_100.pkl", (40, 100), "40-100 sparse"),
    ("cache_dyn_280_320.pkl", (280, 320), "280-320 holdout"),
]


class V1Memory(TableMemory):
    """开局旧牌算 predeal：_mark_deal 后首帧已存在的轨迹标 predeal。"""
    def _mark_deal(self, t, sticky=True):
        super()._mark_deal(t, sticky)
        if self._deal_t is None:
            return
        dt = float(self._deal_t)
        for tr in self._live():
            if tr.user_fixed or tr.mark_key is not None:
                continue
            if float(tr.first_t) <= dt + 1e-6:
                tr.predeal = True
                tr.decided = False
                tr.zone, tr.zone_source = "", "det"
                tr.zone_uncertain = False
                tr.conflict = False


class V3Memory(TableMemory):
    """只冻结历史条目牌名：tr.confirmed 不再 _maybe_refresh_label 改写。"""
    def _maybe_refresh_label(self, tr, d, t, delta):
        if tr.confirmed:
            return
        return super()._maybe_refresh_label(tr, d, t, delta)


class V2Memory(V1Memory, V3Memory):
    """V1 + V3：开局旧牌算 predeal + 历史条目牌名冻结。"""
    pass


def make_mem(cls, **kw):
    return cls(
        {t: 4 for t in E.BASIC_TILE_NAMES} if hasattr(E, "BASIC_TILE_NAMES") else None,
        **kw,
    )


def build_mem(cls):
    """与 eval_phase_b.run 完全同参，仅替换类。"""
    from mahjong.tiles import BASIC_TILE_NAMES
    copies = {str(t): 4 for t in BASIC_TILE_NAMES}
    return cls(
        copies, turn_order=("我", "下家", "对家", "上家"), start_player="我",
        lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
        quality_weighting=True, live_turn_recovery=True, turn_recover_streak=2,
        occlude_after=4, live_meld_turn=True, live_ambiguity_pass=True,
        live_flag_release_hits=3, origin_strong_conf=0.80, origin_weak_mode=True,
        live_recovery_require_anchor=True, live_rotation_counting=True,
        live_tracking=True, assoc_margin=0.20, row_box_mode="current",
        refresh_moved=True, strong_refresh=True, strong_refresh_conf=0.90,
        strong_refresh_any_conf=0.97, ownership=False,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )


def run_variant(items, cls, gt):
    mem = build_mem(cls)
    frames = []
    hist742 = None
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        vis = [r for r in tracked if r.get("tile") != "?" and (not r.get("tentative") or float(r.get("det_conf") or 0.0) >= 0.30)]
        frames.append((float(t), [{"tile": str(r.get("tile") or ""), "tid": r.get("track_id"), "box": list(r.get("box") or [])} for r in vis]))
        if abs(float(t) - 74.2) < 0.2:
            hist = mem.history_rows()
            hist742 = {"t": round(float(t), 2), "deal_t": round(float(mem._deal_t), 2) if mem._deal_t is not None else None,
                       "n": len(hist), "tiles": [r["tile"] for r in hist],
                       "detail": [{"tid": r["track_id"], "tile": r["tile"],
                                   "first_t": round(float(mem._tracks[r["track_id"]].first_t), 2) if r["track_id"] in mem._tracks else None,
                                   "predeal": bool(mem._tracks[r["track_id"]].predeal) if r["track_id"] in mem._tracks else None}
                                  for r in hist]}
    return mem, frames, hist742


def evaluate_frames(frames, gt, seg):
    snaps = [{"t": t, "rows": [{"tile": r["tile"], "box": r["box"], "det": "",
                                "cx": round((r["box"][0] + r["box"][2]) / 2.0, 1) if len(r["box"]) >= 4 else None,
                                "cy": round((r["box"][1] + r["box"][3]) / 2.0, 1) if len(r["box"]) >= 4 else None}
                               for r in rows]} for t, rows in frames]
    r = E.eval_snaps(snaps, gt, seg)
    return {"all": r["all_correct_rate"], "recall": r["recall"], "top1": r["top1"],
            "correct": r["correct"], "gt_total": r["gt_total"], "fp_rows": r["fp_rows"]}


def main():
    gt = E.load_gt()
    variants = [("BASE", TableMemory), ("V1", V1Memory), ("V2", V2Memory), ("V3", V3Memory)]
    out = {}
    for name, seg, tag in SEGMENTS:
        items = pickle.loads((LIVE / name).read_bytes())
        out[tag] = {}
        for vname, cls in variants:
            mem, frames, hist742 = run_variant(items, cls, gt)
            res = evaluate_frames(frames, gt, seg)
            res["fixes"] = len(mem.fixes) if hasattr(mem, "fixes") else None
            res["hist742"] = hist742
            out[tag][vname] = res
            print(f"[{tag}] {vname:4s} all={res['all']} recall={res['recall']} top1={res['top1']} correct={res['correct']} fp_rows={res['fp_rows']} fixes={res['fixes']}", flush=True)
            if hist742 is not None:
                print(f"        t=74.2 hist={hist742['n']} tiles={hist742['tiles']}", flush=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
