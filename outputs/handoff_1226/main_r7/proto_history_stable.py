# -*- coding: utf-8 -*-
"""主线 r7 原型 v2：history_rows 副本规则/去重排序稳定性离线 A/B。

变体（仅改 history_rows 的"保留谁"排序，不动轨迹本体）：
  base  : 现行（副本规则按 share 动态；dedup 按 misses/moving/share 动态）
  v_seq : 副本规则 & dedup 都优先"上桌早（seq 小）"的旧牌（死牌稳定显示，新重复轨迹让位）
  v_set : 副本规则优先"稳定确认"（confirmed/stable 且非 moving），再按 seq 小；dedup 同理
  v_hyb : 副本规则优先旧 seq；dedup 保持现行
  v_hyb2: 副本规则优先稳定确认；dedup 保持现行
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
LIVE = ROOT / "outputs/pkg_live"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "mahjong")); sys.path.insert(0, str(LIVE))

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
from mahjong.live_server import (  # noqa: E402
    _drop_stale_occluded_history, _filter_hand_band_history, filter_dead_history_rows,
    apply_fp_filter, _exclude_meldzone_ledger_rows,
)
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402
from mahjong.table_memory import OCCLUDED, ACTIVE  # noqa: E402


def is_w(r):
    if str(r.get("tile") or "") != "白板" and str(r.get("cls_tile") or "") != "白板":
        return False
    return float(r.get("det_conf") or 0) < 0.25 and float(r.get("face_score") or 0) < 0.40


def center(b):
    return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)


def events_per_frame(frames):
    rem = add = ren = 0
    for (_, a), (_, b) in zip(frames, frames[1:]):
        used = set()
        for i, ra in enumerate(a):
            ax, ay = center(ra["box"])
            best, bd = None, 45.0
            for j, rb in enumerate(b):
                if j in used:
                    continue
                bx, by = center(rb["box"])
                d = math.hypot(ax - bx, ay - by)
                if d <= bd:
                    best, bd = j, d
            if best is None:
                rem += 1
            else:
                used.add(best)
                if str(ra.get("tile")) != str(b[best].get("tile")):
                    ren += 1
        add += len(b) - len(used)
    n = max(1, len(frames) - 1)
    return {"removed": rem, "added": add, "renamed": ren, "per_frame": round((rem + add + ren) / n, 3)}


def make_variant_methods(mode):
    """返回 (history_rows_fn, dedup_fn)，绑定到 mem 实例。"""
    from collections import defaultdict

    def history_rows(self):
        with self._lock:
            self._restore_protected_labels()
            chain = [tr for tr in self._chain() if not tr.hidden and not tr.claimed]
            by_tile = defaultdict(list)
            for tr in chain:
                tile = str(tr.label or "")
                if tile:
                    by_tile[tile].append(tr)
            drop = set()
            for tile, group in by_tile.items():
                limit = self.copies_of(tile)
                if len(group) <= limit:
                    continue
                if mode in ("v_seq", "v_hyb"):
                    key = lambda tr: (bool(tr.user_fixed or tr.mark_key is not None), -int(tr.seq))
                else:  # v_set / v_hyb2
                    stable = 1 if (tr.state == ACTIVE and not tr.moving and tr.misses == 0) else 0
                    key = lambda tr: (bool(tr.user_fixed or tr.mark_key is not None), stable, -int(tr.seq))
                ranked = sorted(group, key=key, reverse=True)
                for tr in ranked[limit:]:
                    drop.add(tr.track_id)
            kept = [tr for tr in chain if tr.track_id not in drop]
            if self.hist_dedup:
                kept = self._dedup_history_positions(kept)
            return [self._row(tr) for tr in kept]

    def dedup(self, items):
        if len(items) < 2:
            return items
        def rank(tr):
            return (
                1 if (tr.user_fixed or tr.mark_key is not None or tr.event_frozen) else 0,
                -int(tr.seq),
            )
        ordered = sorted(items, key=rank, reverse=True)
        kept, dropped = [], set()
        for tr in ordered:
            label = str(tr.label or self._top(tr)[0] or "")
            drop_it = False
            for k in kept:
                klabel = str(k.label or self._top(k)[0] or "")
                if label and klabel and label != klabel:
                    continue
                ax1, ay1, ax2, ay2 = (float(v) for v in tr.box[:4])
                bx1, by1, bx2, by2 = (float(v) for v in k.box[:4])
                aw, bw = max(1.0, ax2 - ax1), max(1.0, bx2 - bx1)
                scale = max(40.0, (aw + bw) / 2.0)
                dist = math.hypot(((ax1 + ax2) - (bx1 + bx2)) / 2.0, ((ay1 + ay2) - (by1 + by2)) / 2.0) / scale
                iou = E.__dict__.get("box_iou")
                from mahjong.table_memory import box_iou as _iou
                iou = _iou(tr.box, k.box)
                if dist <= self.hist_dup_dist or iou >= self.hist_dup_iou:
                    drop_it = True; break
                stale = (tr.misses >= self.occlude_after or tr.state == OCCLUDED
                         or k.misses >= self.occlude_after or k.state == OCCLUDED)
                if stale and dist <= 1.05:
                    drop_it = True; break
            if drop_it:
                dropped.add(tr.track_id)
            else:
                kept.append(tr)
        if not dropped:
            return items
        return [tr for tr in items if tr.track_id not in dropped]

    return history_rows, dedup


def replay(cache_name, mode):
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    import types
    if mode != "base":
        hr, dd = make_variant_methods(mode)
        mem.history_rows = types.MethodType(hr, mem)
        if mode in ("v_seq", "v_set"):
            mem._dedup_history_positions = types.MethodType(dd, mem)
    frames = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        rows = [r for r in rows if not is_w(r)]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = filter_dead_history_rows(h, hide_occluded=True)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        h = apply_fp_filter(h, now_t=float(t), tracks=all_tr)
        h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
        view = [{"tile": str(r.get("tile") or ""), "box": list(r["box"]), "track_id": r.get("track_id")}
                for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
        frames.append((float(t), view))
    return frames


def main():
    res = {}
    for cname, tag in (("cache_dyn_40_100_s3_v5.pkl", "dense"), ("cache_dyn_40_100_v5.pkl", "sparse")):
        res[tag] = {}
        for mode in ("base", "v_seq", "v_set", "v_hyb", "v_hyb2"):
            frames = replay(cname, mode)
            for seg in ((64, 83), (40, 100)):
                sub = [(t, r) for t, r in frames if seg[0] - 1 <= t <= seg[1] + 1]
                ev = L.eval_frames([(t, L.filter_output_rows(r)) for t, r in sub], seg)
                e = events_per_frame(sub)
                key = f"{mode}@{seg}"
                res[tag][key] = {"P": ev["precision"], "R": ev["recall"], "Top1": ev["top1"],
                                 "correct": ev["correct"], "gt": ev["gt_rows"], "pred": ev["pred_rows"],
                                 "churn": [ev["churn"]["removed_events"], ev["churn"]["renamed_at_pos_events"], ev["churn"]["order_inversions"]],
                                 "events": e}
                print(f"[{tag}] {key}: P {ev['precision']:.4f} R {ev['recall']:.4f} Top1 {ev['top1']:.4f} c{ev['correct']}/{ev['gt_rows']} churn{[ev['churn']['removed_events'], ev['churn']['renamed_at_pos_events'], ev['churn']['order_inversions']]} ev/frame {e['per_frame']} (r{e['removed']}/a{e['added']}/n{e['renamed']})")
    (ROOT / "outputs/handoff_1226/main_r7/proto_history_stable.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
