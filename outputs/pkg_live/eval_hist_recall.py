# -*- coding: utf-8 -*-
"""确定性离线评测：未归属历史准入策略（解决“慢、漏、顺序”）。

变体：
  BASE：现生产 `memory.history_rows()`（需 confirmed，即连续 2 帧命中才进）
  H1  ：BASE + 当前可见 ACTIVE、已锁定牌名(label 非空)、misses==0、非 meld/claimed/pending/predeal/移动 的行（首锁即入）
  H2  ：同 H1，但额外要求该帧 `src` 非空且 `hits>=2`? 不需要——H1 对照即可；另加 H3（含 hits>=1 的锁定行由 BASE 已覆盖）

指标（固定 GT 帧集合、固定最近缓存帧，完全确定性）：
  - hist_recall / hist_precision（45px 一对一贪心，labels_v4 中间出牌区，固定 GT 帧 >=3 行）
  - new_tile_delay_median_s：每个 GT 位置从 GT 时刻起，到 history 里首次出现该牌名的时间差（秒）中位数
  - hand_band_rows：history 中落在手牌带 (cy/h>=0.64) 的条数合计（越低越好，已用过滤去掉）
"""
from __future__ import annotations
import json, math, pickle, statistics, sys
from collections import Counter
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))
import eval_dynamic_ab as E
from mahjong.table_memory import ACTIVE
from mahjong.live_server import _filter_hand_band_history

gt_rows = [json.loads(l) for l in open(ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl", encoding="utf-8-sig") if l.strip()]


def gt_frames_in(seg):
    from collections import defaultdict
    by_f = {}
    for r in gt_rows:
        if r.get("zone") != "中间出牌区" or str(r.get("tile") or "") in ("", "未知"):
            continue
        t = float(r["t_ms"]) / 1000.0
        if seg[0] <= t <= seg[1]:
            by_f.setdefault(r["frame"], []).append(r)
    out = []
    for f, gl in by_f.items():
        if len(gl) < 3:
            continue
        t = float(gl[0]["t_ms"]) / 1000.0
        out.append((t, [{"tile": str(g["tile"]), "cx": float(g["cx"]), "cy": float(g["cy"])} for g in gl]))
    out.sort(key=lambda x: x[0])
    return out


def extra_rows_for_mem(mem) -> list[dict]:
    out = []
    for tr in mem._tracks.values():
        if tr.confirmed or not tr.live or tr.label is None:
            continue
        if tr.state != ACTIVE or tr.misses != 0 or tr.moving:
            continue
        if tr.pending_association or tr.meld_id is not None or tr.claimed:
            continue
        if tr.hidden or tr.retracted or mem._is_predeal(tr):
            continue
        if mem.live_tracking and tr.zone_source == "meld_zone" and tr.meld_id is None:
            continue
        out.append(mem._row(tr))
    return out


def apply_cap_rows(mem, rows: list[dict]) -> list[dict]:
    # 与 history_rows 相同的 ≤4 副本上限（按 evidence 排序保留强者）
    by_t = {}
    for r in rows:
        by_t.setdefault(str(r.get("tile") or ""), []).append(r)
    drop = set()
    for tile, group in by_t.items():
        limit = mem.copies_of(tile)
        if len(group) <= limit:
            continue
        ranked = sorted(group, key=lambda r: (-float(r.get("seq") or 0)), reverse=True)
        # 保持按 seq 顺序优先（与 history_rows 相近）：ranked[limit:] 压掉 seq 大的（后建的）
        drop.update(id(r) for r in group if r.get("seq") not in {x.get("seq") for x in sorted(group, key=lambda x: x.get("seq") or 0)[:limit]})
    return [r for r in rows if id(r) not in drop]


def run_cache(items, seg, variant):
    from mahjong.vision_auto import _box_in_known
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
    )
    per_frame_hist = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        if variant in ("H1",):
            h = sorted(h + extra_rows_for_mem(mem), key=lambda r: int(r.get("seq") or 0))
            h = apply_cap_rows(mem, h)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        per_frame_hist.append((float(t), [(str(r.get("tile") or ""), r.get("box")) for r in h]))
    return per_frame_hist


def score(per_frame_hist, seg):
    gfs = gt_frames_in(seg)
    # 找每个 GT 帧对应的缓存帧（同一 GT 帧在 BASE/H1 里用同一个缓存帧索引 → 分母完全一致）
    t_rec = t_g = t_p = 0
    matched_keys = []
    for tg, glist in gfs:
        ft, hist = min(per_frame_hist, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > 0.45:
            continue
        pairs = []
        for i, (tile, b) in enumerate(hist):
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
            if hist[i][0] == glist[j]["tile"]:
                t_rec += 1
        t_g += len(glist); t_p += len(hist)
        matched_keys.append((ft, glist))
    # 延迟：每个 GT 格点首次正确出现的 ft - tg
    delays = []
    for tg, glist in [(t, g) for t, g in gfs]:
        for g in glist:
            gx, gy = g["cx"], g["cy"]
            best = None
            for ft, hist in per_frame_hist:
                if ft < tg - 0.3 or ft > tg + 4.0:
                    continue
                for tile, b in hist:
                    if tile != g["tile"] or not b or len(b) < 4:
                        continue
                    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                    if math.hypot(cx - gx, cy - gy) <= 45:
                        best = ft - tg
                        break
                if best is not None:
                    break
            if best is not None:
                delays.append(best)
    return {
        "recall": round(t_rec / max(1, t_g), 4), "rec_n": f"{t_rec}/{t_g}",
        "precision": round(t_rec / max(1, t_p), 4), "prec_n": f"{t_rec}/{t_p}",
        "delay_median_s": round(statistics.median(delays), 3) if delays else None,
        "delay_mean_s": round(statistics.mean(delays), 3) if delays else None,
        "ever_matched": f"{len(delays)}/{t_g}",
    }


def main():
    spec = [("cache_dyn_40_100_s3.pkl", (40, 100), "40-100 dense"),
            ("cache_dyn_40_100.pkl", (40, 100), "40-100 sparse"),
            ("cache_dyn_280_320.pkl", (280, 320), "280-320 holdout")]
    for name, seg, tag in spec:
        items = pickle.loads((LIVE / name).read_bytes())
        for v in ("BASE", "H1"):
            r = score(run_cache(items, seg, v), seg)
            print(f"[{tag}] {v:4s} {json.dumps(r, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
