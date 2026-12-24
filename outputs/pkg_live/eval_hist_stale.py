# -*- coding: utf-8 -*-
"""确定性离线评测：未归属 history 过滤策略（去 OCCLUDED 残留 / meld_zone 候选等）对 recall/precision/延迟的影响。"""
from __future__ import annotations
import json, math, pickle, statistics, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))
import eval_dynamic_ab as E
from mahjong.vision_auto import _box_in_known
from mahjong.live_server import _filter_hand_band_history

gt_rows = [json.loads(l) for l in open(ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl", encoding="utf-8-sig") if l.strip()]


def gt_frames_in(seg):
    by_f = defaultdict(list)
    for r in gt_rows:
        if r.get("zone") != "中间出牌区" or str(r.get("tile") or "") in ("", "未知"):
            continue
        t = float(r["t_ms"]) / 1000.0
        if seg[0] <= t <= seg[1]:
            by_f[r["frame"]].append(r)
    out = []
    for f, gl in by_f.items():
        if len(gl) >= 3:
            out.append((float(gl[0]["t_ms"]) / 1000.0,
                        [{"tile": str(g["tile"]), "cx": float(g["cx"]), "cy": float(g["cy"])} for g in gl]))
    out.sort(key=lambda x: x[0])
    return out


def collect(items):
    """跑一遍记忆，记录每帧历史行的丰富信息（含 state/misses/hits/src），之后离线筛变体秒算。"""
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
    )
    frames = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        byid = {tr.track_id: tr for tr in list(mem._tracks.values()) + list(mem._gone)}
        rich = []
        for r in mem.history_rows():
            tr = byid.get(r["track_id"])
            rich.append({
                "tile": str(r["tile"]), "box": r.get("box"),
                "state": (tr.state if tr else "?"), "misses": (tr.misses if tr else 0),
                "hits": (tr.hits if tr else 0), "seq": r.get("seq"), "first_t": r.get("first_t"),
            })
        frames.append((float(t), rich))
    return frames


def filt(rich, key, param):
    out = []
    for r in rich:
        if key == "stale":
            if r["state"] == "occluded" and r["misses"] > param:
                continue
        elif key == "stale_any":
            if r["misses"] > param:
                continue
        out.append((r["tile"], r["box"]))
    # 过滤后再套 ≤4 上限（与生产 history_rows 一致）
    by_t = defaultdict(list)
    for t, b in out:
        by_t[t].append((t, b))
    return out


def score(frames, seg, key, param):
    gfs = gt_frames_in(seg)
    t_rec = t_g = t_p = 0
    per_frame = []
    for ft, rich in frames:
        h = filt(rich, key, param)
        per_frame.append((ft, h))
    for tg, glist in gfs:
        ft, h = min(per_frame, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > 0.45:
            continue
        pairs = []
        for i, (tile, b) in enumerate(h):
            if not b or len(b) < 4:
                continue
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            for j, g in enumerate(glist):
                d = math.hypot(cx - g["cx"], cy - g["cy"])
                if d <= 45:
                    pairs.append((d, i, j))
        pairs.sort()
        up, ug = set(), set()
        for d, i, j in pairs:
            if i in up or j in ug:
                continue
            up.add(i); ug.add(j)
            if h[i][0] == glist[j]["tile"]:
                t_rec += 1
        t_g += len(glist); t_p += len(h)
    delays = []
    for tg, glist in gfs:
        for g in glist:
            best = None
            for ft, h in per_frame:
                if ft < tg - 0.3 or ft > tg + 4.0:
                    continue
                for tile, b in h:
                    if tile != g["tile"] or not b or len(b) < 4:
                        continue
                    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                    if math.hypot(cx - gx_, gy_) if False else (math.hypot(cx - g["cx"], cy - g["cy"]) <= 45):
                        best = ft - tg
                        break
                if best is not None:
                    break
            if best is not None:
                delays.append(best)
    return (f"rec={t_rec / max(1, t_g):.4f}({t_rec}/{t_g}) prec={t_rec / max(1, t_p):.4f}({t_rec}/{t_p}) "
            f"delay_med={statistics.median(delays) if delays else None}")


def main():
    spec = [("cache_dyn_40_100_s3.pkl", (40, 100), "40-100 dense"),
            ("cache_dyn_40_100.pkl", (40, 100), "40-100 sparse"),
            ("cache_dyn_280_320.pkl", (280, 320), "280-320 holdout")]
    for name, seg, tag in spec:
        items = pickle.loads((LIVE / name).read_bytes())
        fr = collect(items)
        print(f"===== {tag} =====", flush=True)
        for key, param, label in [("none", 0, "BASE"), ("stale", 4, "occluded miss>4"), ("stale", 8, "occluded miss>8"),
                                  ("stale", 12, "occluded miss>12"), ("stale_any", 4, "miss>4(any state)"),
                                  ("stale_any", 6, "miss>6(any state)")]:
            print(f"  {label:20s} {score(fr, seg, key, param)}", flush=True)


if __name__ == "__main__":
    main()
