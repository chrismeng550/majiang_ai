# -*- coding: utf-8 -*-
"""验证“NCC 自定位内碗门（仅裸露出时生效）”在 TableMemory 之前的拦截效果。"""
from __future__ import annotations

import collections
import json
import math
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "outputs" / "pkg_live"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))
sys.path.insert(0, str(HERE))

import cv2
import numpy as np

import dead_ledger_eval_lib as L
import eval_dynamic_ab as E
import replay_baseline as RB
from eval_stable_river import stability_metrics
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter
from mahjong.live_correct import _exclude_meldzone_ledger_rows
from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known


class BowlGate:
    """在线自校准内碗模板门：首帧模板 + NCC>=thr 才认定骰盅露出，只拦中心落在内碗内的候选框。"""

    def __init__(self, tpl_box=(802, 364, 892, 422), ncc_thr: float = 0.75, margin_px: float = 6.0,
                 search_xywh=(0.22, 0.12, 0.56, 0.50)):
        self.tpl_box = tpl_box  # 首帧标定框（像素）；生产可从归一化初始位置或标定生成
        self.ncc_thr = ncc_thr
        self.margin_px = margin_px
        self.search_xywh = search_xywh
        self._tpl_gray = None

    def _ensure_tpl(self, frame_gray):
        if self._tpl_gray is not None:
            return
        x1, y1, x2, y2 = [int(v) for v in self.tpl_box]
        self._tpl_gray = frame_gray[y1:y2, x1:x2].copy()

    def filter_dets(self, frame_gray, dets):
        if frame_gray is None or not dets:
            return dets, False, 0.0
        self._ensure_tpl(frame_gray)
        h, w = frame_gray.shape[:2]
        sx0 = int(self.search_xywh[0] * w)
        sy0 = int(self.search_xywh[1] * h)
        sx1 = int((self.search_xywh[0] + self.search_xywh[2]) * w)
        sy1 = int((self.search_xywh[1] + self.search_xywh[3]) * h)
        # 搜索窗内 template 尺寸按 w/1920 缩放
        scale = w / 1920.0
        th0, tw0 = self._tpl_gray.shape[:2]
        tw, th = max(8, int(round(tw0 * scale))), max(8, int(round(th0 * scale)))
        tpl = cv2.resize(self._tpl_gray, (tw, th)) if (tw, th) != (tw0, th0) else self._tpl_gray
        roi = frame_gray[sy0:sy1, sx0:sx1]
        if roi.shape[0] <= th or roi.shape[1] <= tw:
            return dets, False, 0.0
        res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < self.ncc_thr:
            return dets, False, float(max_val)
        bx1 = sx0 + max_loc[0] - self.margin_px
        by1 = sy0 + max_loc[1] - self.margin_px
        bx2 = bx1 + tw + 2 * self.margin_px
        by2 = by1 + th + 2 * self.margin_px
        kept = []
        for r in dets:
            b = r.get("box")
            if b and len(b) >= 4:
                cx, cy = (float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5
                if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                    continue  # 内碗本体误检
            kept.append(r)
        return kept, True, float(max_val)


def replay_with_bowl(items, use_bowl, ncc_thr=0.75, margin_px=6.0):
    cap = cv2.VideoCapture(str(ROOT / "data/uploads/麻将素材1.mp4"))
    gate = BowlGate(ncc_thr=ncc_thr, margin_px=margin_px) if use_bowl else None
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    frames, seq = [], []
    active_bowl_frames = 0
    removed_dets = 0
    for it in items:
        t = float(it["t"])
        rows = it["rows"]
        if use_bowl:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, fr = cap.read()
            if ok:
                gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                n0 = len(rows)
                rows, on, ncc = gate.filter_dets(gray, rows)
                if on:
                    active_bowl_frames += 1
                    removed_dets += (n0 - len(rows))
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(it["motion"], exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=it["motion"], fast=False, hand_tiles=it["hand"] or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = filter_dead_history_rows(h, hide_occluded=True)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        h = apply_fp_filter(h, now_t=float(t), tracks=all_tr)
        h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
        frames.append((t, h))
        u = [r for r in h if not r.get("meld") and not r.get("predeal") and not r.get("claimed")
             and str(r.get("tile") or "") not in ("", "?") and not (r.get("tentative") and not r.get("confirmed"))]
        seq.append((t, [(r["track_id"], str(r["tile"])) for r in u], u))
    cap.release()
    return frames, seq, {"bowl_active_frames": active_bowl_frames, "dets_removed_by_bowl": removed_dets}


def summarize(frames, seq, seg):
    r = L.eval_frames(frames, seg)
    st = stability_metrics(seq)
    ch = r["churn"]
    return {
        "P": r["precision"], "R": r["recall"], "Top1": r["top1"], "pos_R": r["pos_recall"],
        "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]],
        "st": {k: st[k] for k in ("len_mean", "shrink_events", "shrink_amount", "reentry", "label_changes", "mid_insert_frames", "new_items_total")},
    }


def main():
    out = {}
    for label, items, seg in (
        ("dense_0.3_40_100", pickle.loads((LIVE / "cache_dyn_40_100_s3.pkl").read_bytes()), (40, 100)),
        ("sparse_0.9_40_100", pickle.loads((LIVE / "cache_dyn_40_100_v5.pkl").read_bytes()), (40, 100)),
        ("holdout_280_320", pickle.loads((LIVE / "cache_dyn_280_320.pkl").read_bytes()), (280, 320)),
    ):
        for use_bowl in (False, True):
            fr, sq, info = replay_with_bowl(items, use_bowl)
            m = summarize(fr, sq, seg)
            m.update(info)
            out[f"{label}/bowl={int(use_bowl)}"] = m
            print(f"{label} bowl={use_bowl}:", json.dumps(m, ensure_ascii=False), flush=True)

    (HERE / "bowl_gate_official.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
