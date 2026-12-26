# -*- coding: utf-8 -*-
"""主线 r7 原型：牌河视图时间稳定（名称滞回 + 短暂遮挡宽限）离线 A/B。

不改生产代码；在离线生产视图帧上后处理，比较 P/R/Top1/churn 与"可见闪烁事件"。
"""
from __future__ import annotations

import math
import pickle
import sys
from collections import Counter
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


def is_w(r):
    if str(r.get("tile") or "") != "白板" and str(r.get("cls_tile") or "") != "白板":
        return False
    return float(r.get("det_conf") or 0) < 0.25 and float(r.get("face_score") or 0) < 0.40


def center(b):
    return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)


def base_replay(cache_name):
    """返回 [(t, view_rows, raw_hist_rows)]，view_rows=生产视图过滤后的行（含 track_id/box/tile/state/misses）。"""
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    out = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        rows = [r for r in rows if not is_w(r)]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        h_raw = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h1 = filter_dead_history_rows(h_raw, hide_occluded=True)
        h1 = _filter_hand_band_history(h1, [], 1920, 1080)
        h1 = apply_fp_filter(h1, now_t=float(t), tracks=all_tr)
        h1 = _exclude_meldzone_ledger_rows(h1, 1920, 1080)
        view = [dict(r) for r in h1 if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
        raw = [dict(r) for r in h_raw if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
        out.append((float(t), view, raw))
    return out


def eval_events(frames):
    """按 45px 1-1 匹配计算可见行 removed/added/renamed 事件总数（与用户可见闪烁对应）。"""
    rem = add = ren = 0
    for (_, a), (_, b) in zip(frames, frames[1:]):
        used = set(); pairs = []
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
                used.add(best); pairs.append((i, best))
                if str(ra.get("tile")) != str(b[best].get("tile")):
                    ren += 1
        add += len(b) - len(used)
    n = max(1, len(frames) - 1)
    return {"removed": rem, "added": add, "renamed": ren, "events_per_frame": round((rem + add + ren) / n, 3)}


class Stabilizer:
    """视图时间稳定：同一位置/轨迹的牌名需连续 hold_frames 帧一致才切换；短暂遮挡宽限 grace_frames。"""

    def __init__(self, hold_frames=2, grace_frames=0, min_visible_frames=3, match_px=40.0):
        self.hold = int(hold_frames)
        self.grace = int(grace_frames)
        self.min_vis = int(min_visible_frames)
        self.match_px = float(match_px)
        self.entries = []  # {tid, tile, box, last_seen_i, vis_i, cand_tile, cand_streak, held_i}
        self.i = -1

    def _find(self, row):
        tid = row.get("track_id")
        rx, ry = center(row["box"])
        best, bd = None, self.match_px
        for k, e in enumerate(self.entries):
            if tid is not None and e["tid"] == tid:
                return k
        for k, e in enumerate(self.entries):
            ex, ey = center(e["box"])
            d = math.hypot(rx - ex, ry - ey)
            if d <= bd:
                best, bd = k, d
        return best

    def step(self, rows, raw_rows=None):
        self.i += 1
        raw_ids = {r.get("track_id") for r in (raw_rows or []) if r.get("track_id") is not None}
        used = set()
        out_entries = []
        # 匹配当前行
        matched = {}
        for r in rows:
            k = self._find(r)
            if k is not None and k in matched:
                # 已被占用：按距离重新找
                k = None
            if k is not None:
                matched[k] = r
                used.add(k)
        for k, e in enumerate(self.entries):
            if k in matched:
                r = matched[k]
                new_tile = str(r.get("tile") or "")
                if new_tile == e["tile"]:
                    e["cand_tile"], e["cand_streak"] = "", 0
                else:
                    if e["cand_tile"] == new_tile:
                        e["cand_streak"] += 1
                    else:
                        e["cand_tile"], e["cand_streak"] = new_tile, 1
                    if e["cand_streak"] >= self.hold:
                        e["tile"] = new_tile
                        e["cand_tile"], e["cand_streak"] = "", 0
                e["box"] = list(r["box"])
                e["tid"] = r.get("track_id", e["tid"])
                e["last_seen_i"] = self.i
                e["vis_i"] += 1
                e["held_i"] = 0
                out_entries.append(e)
            else:
                # 当前视图没有：若在 raw 里（只是被 dead/fp 过滤）且曾经稳定可见，短暂宽限保留
                tid = e["tid"]
                in_raw = tid in raw_ids
                can_hold = (self.grace > 0 and in_raw and e["vis_i"] >= self.min_vis
                            and (self.i - e["last_seen_i"]) <= self.grace)
                if can_hold:
                    e["held_i"] += 1
                    out_entries.append(e)
                # 否则丢弃
        # 新行
        for r in rows:
            if any(r is m for m in matched.values()):
                continue
            tile = str(r.get("tile") or "")
            out_entries.append({
                "tid": r.get("track_id"), "tile": tile, "box": list(r["box"]),
                "last_seen_i": self.i, "vis_i": 1, "cand_tile": "", "cand_streak": 0, "held_i": 0,
            })
        self.entries = out_entries
        return [{"tile": e["tile"], "box": list(e["box"]), "track_id": e["tid"]} for e in self.entries]


def run_variant(base, hold=2, grace=0, min_vis=3):
    stab = Stabilizer(hold_frames=hold, grace_frames=grace, min_visible_frames=min_vis)
    frames = []
    for t, view, raw in base:
        frames.append((t, stab.step(view, raw)))
    return frames


def eval_metrics(frames, seg):
    f2 = [(t, L.filter_output_rows(rows)) for t, rows in frames]
    ev = L.eval_frames(f2, seg)
    return {
        "P": ev["precision"], "R": ev["recall"], "Top1": ev["top1"], "correct": ev["correct"],
        "gt": ev["gt_rows"], "pred": ev["pred_rows"],
        "churn": [ev["churn"]["removed_events"], ev["churn"]["renamed_at_pos_events"], ev["churn"]["order_inversions"]],
    }


def main():
    import json
    res = {}
    for cname in ("cache_dyn_40_100_s3_v5.pkl", "cache_dyn_40_100_v5.pkl"):
        base = base_replay(cname)
        tag = "dense" if "s3" in cname else "sparse"
        res[tag] = {}
        for seg in ((64, 83), (40, 100)):
            seg_base = [(t, v) for t, v, _ in base if seg[0] - 1 <= t <= seg[1] + 1]
            m0 = eval_metrics(seg_base, seg); e0 = eval_events(seg_base)
            res[tag][str(seg)] = {"base": {"metrics": m0, "events": e0}}
            for name, hold, grace in (("hold2", 2, 0), ("hold3", 3, 0), ("hold2_grace3", 2, 3), ("hold2_grace5", 2, 5)):
                fr = run_variant([(t, v, r) for t, v, r in base if seg[0] - 1 <= t <= seg[1] + 1], hold=hold, grace=grace)
                m = eval_metrics(fr, seg); e = eval_events(fr)
                res[tag][str(seg)][name] = {"metrics": m, "events": e}
                print(f"[{tag}] seg={seg} {name}: P {m['P']:.4f} R {m['R']:.4f} Top1 {m['Top1']:.4f} c{m['correct']}/{m['gt']} churn{m['churn']} | events/frame {e0['events_per_frame']}->{e['events_per_frame']} (rem {e0['removed']}->{e['removed']}, add {e0['added']}->{e['added']}, ren {e0['renamed']}->{e['renamed']})")
            print(f"[{tag}] seg={seg} base : P {m0['P']:.4f} R {m0['R']:.4f} Top1 {m0['Top1']:.4f} c{m0['correct']}/{m0['gt']} churn{m0['churn']} | events/frame {e0['events_per_frame']} (rem {e0['removed']}, add {e0['added']}, ren {e0['renamed']})")
    (ROOT / "outputs/handoff_1226/main_r7/proto_stabilize.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
