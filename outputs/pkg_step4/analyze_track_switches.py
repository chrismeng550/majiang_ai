# -*- coding: utf-8 -*-
"""Step 4 第四阶段：密集牌堆轨迹身份关联诊断（只读 bench_p2_live.json）。

枚举 40–100s / 280–320s 两段所有相邻结果帧（间隔 <=1.8s）的一对一最近邻实体，
找出 first_t(ft) 发生变化的 track switch 事件，逐条导出：
  segment,t_prev,t_cur,dt,ft_prev,ft_cur,tile_prev,tile_cur,det_prev,det_cur,
  disp_px,dx,dy,hits_prev,hits_cur,src_prev,src_cur,cc_prev,cc_cur,top3_cur,reason

原因分类（互斥，优先级自上而下）：
  time_gap                相邻结果帧间隔 >1.5s（采样/跳转造成，不是真身份切换）
  position_jump           匹配到的位置跳了 >45px（关联/位移造成）
  same_tile_recreated     牌名相同、位置未动但 ft 变了（轨迹断裂后重建 / 同牌面交换）
  identity_switch_diff_tile  牌名变了、位置未动（相邻两张牌身份交换，会直接导致牌名错）
  other

另统计每段重复行（同帧同 ft 出现多次）与同位置同牌名新 ft 重复事件。

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_step4/analyze_track_switches.py
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "outputs" / "pkg_live" / "bench_p2_live.json"
OUT = ROOT / "outputs" / "pkg_step4"
OUT.mkdir(parents=True, exist_ok=True)

MATCH_PX = 45.0
FRAME_GAP_S = 1.8
FT_EPS = 0.05


def center(r):
    cx, cy = r.get("cx"), r.get("cy")
    if cx is None or cy is None:
        return None
    try:
        return float(cx), float(cy)
    except (TypeError, ValueError):
        return None


def match_across(prev_rows, cur_rows):
    """45px 一对一最近邻（与 track_metrics_lib._match_across 同逻辑）。"""
    used, out = set(), []
    for rb in cur_rows:
        cb = center(rb)
        if cb is None:
            continue
        best, best_d = None, MATCH_PX
        for i, ra in enumerate(prev_rows):
            if i in used:
                continue
            ca = center(ra)
            if ca is None:
                continue
            d = math.hypot(cb[0] - ca[0], cb[1] - ca[1])
            if d <= best_d:
                best, best_d = i, d
        if best is not None:
            used.add(best)
            out.append((prev_rows[best], rb, best_d))
    return out


def classify(dt, disp, tile_prev, tile_cur):
    if dt > 1.5:
        return "time_gap"
    if disp > MATCH_PX:
        return "position_jump"
    if tile_prev == tile_cur:
        return "same_tile_recreated"
    return "identity_switch_diff_tile"


def run_segment(seg):
    seg_name = f"{seg['segment'][0]:g}-{seg['segment'][1]:g}s"
    frames = sorted(
        (f for f in (seg.get("results_dump") or []) if f.get("rows") is not None),
        key=lambda s: float(s.get("t") or 0.0),
    )
    events = []
    dup_rows = 0
    dup_events = 0
    for i in range(1, len(frames)):
        prev, cur = frames[i - 1], frames[i]
        t_prev, t_cur = float(prev.get("t") or 0.0), float(cur.get("t") or 0.0)
        dt = t_cur - t_prev
        if not (0 < dt <= FRAME_GAP_S):
            continue
        rows_p = prev.get("rows") or []
        rows_c = cur.get("rows") or []
        # 同帧同 ft 且同牌名、位置相近（<=45px）才算重复检测行
        for i, ra in enumerate(rows_c):
            ca = center(ra)
            if ca is None:
                continue
            for rb in rows_c[i + 1:]:
                cb = center(rb)
                if cb is None:
                    continue
                if str(ra.get("ft")) == str(rb.get("ft")) and str(ra.get("tile")) == str(rb.get("tile")) \
                        and math.hypot(ca[0] - cb[0], ca[1] - cb[1]) <= MATCH_PX:
                    dup_rows += 1
        for ra, rb, dist in match_across(rows_p, rows_c):
            try:
                fta = float(ra.get("ft") or 0.0)
                ftb = float(rb.get("ft") or 0.0)
            except (TypeError, ValueError):
                continue
            if abs(fta - ftb) <= FT_EPS:
                continue
            ca, cb = center(ra), center(rb)
            dx = (cb[0] - ca[0]) if ca and cb else 0.0
            dy = (cb[1] - ca[1]) if ca and cb else 0.0
            disp = math.hypot(dx, dy)
            tp, tc = str(ra.get("tile") or ""), str(rb.get("tile") or "")
            ft_prev_cur = any(abs(float(r.get("ft") or 0.0) - fta) <= FT_EPS for r in rows_c)
            ft_cur_prev = any(abs(float(r.get("ft") or 0.0) - ftb) <= FT_EPS for r in rows_p)
            if ft_prev_cur and ft_cur_prev:
                reason = "coexist_track_swap"
            elif not ft_prev_cur and not ft_cur_prev:
                reason = "track_recreated_or_swap"
            else:
                reason = classify(dt, disp, tp, tc)
            events.append({
                "segment": seg_name,
                "t_prev": round(t_prev, 3),
                "t_cur": round(t_cur, 3),
                "dt": round(dt, 3),
                "ft_prev": round(fta, 3),
                "ft_cur": round(ftb, 3),
                "tile_prev": tp,
                "tile_cur": tc,
                "det_prev": str(ra.get("det") or ""),
                "det_cur": str(rb.get("det") or ""),
                "disp_px": round(disp, 1),
                "dx": round(dx, 1),
                "dy": round(dy, 1),
                "hits_prev": ra.get("hits"),
                "hits_cur": rb.get("hits"),
                "src_prev": str(ra.get("src") or ""),
                "src_cur": str(rb.get("src") or ""),
                "cc_prev": ra.get("cc"),
                "cc_cur": rb.get("cc"),
                "top3_cur": "|".join(str(x) for x in (rb.get("top3") or [])),
                "ft_prev_alive_cur": ft_prev_cur,
                "ft_cur_alive_prev": ft_cur_prev,
                "reason": reason,
            })
    # 同位置同牌名、以更新 ft 再次出现（<=1.5s）——重复事件
    for i in range(1, len(frames)):
        prev, cur = frames[i - 1], frames[i]
        t_prev, t_cur = float(prev.get("t") or 0.0), float(cur.get("t") or 0.0)
        dt = t_cur - t_prev
        if not (0 < dt <= FRAME_GAP_S):
            continue
        for rb in cur.get("rows") or []:
            cb = center(rb)
            if cb is None:
                continue
            for ra in prev.get("rows") or []:
                ca = center(ra)
                if ca is None:
                    continue
                if math.hypot(cb[0] - ca[0], cb[1] - ca[1]) > MATCH_PX:
                    continue
                if str(ra.get("tile")) != str(rb.get("tile")):
                    continue
                try:
                    fta, ftb = float(ra.get("ft") or 0), float(rb.get("ft") or 0)
                except (TypeError, ValueError):
                    continue
                if 0.05 < (ftb - fta) <= 1.5:
                    dup_events += 1
                    break
    return seg_name, events, dup_rows, dup_events


def main():
    data = json.loads(BENCH.read_text(encoding="utf-8"))
    all_events = []
    summary = []
    for seg in data.get("segments") or []:
        name, events, dup_rows, dup_events = run_segment(seg)
        all_events.extend(events)
        cnt = Counter(e["reason"] for e in events)
        summary.append({
            "segment": name,
            "track_switches": len(events),
            "time_gap": cnt.get("time_gap", 0),
            "position_jump": cnt.get("position_jump", 0),
            "same_tile_recreated": cnt.get("same_tile_recreated", 0),
            "identity_switch_diff_tile": cnt.get("identity_switch_diff_tile", 0),
            "coexist_track_swap": cnt.get("coexist_track_swap", 0),
            "track_recreated_or_swap": cnt.get("track_recreated_or_swap", 0),
            "dup_rows_same_ft": dup_rows,
            "dup_events_new_ft": dup_events,
        })
    cols = [
        "segment", "t_prev", "t_cur", "dt", "ft_prev", "ft_cur",
        "tile_prev", "tile_cur", "det_prev", "det_cur",
        "disp_px", "dx", "dy", "hits_prev", "hits_cur",
        "src_prev", "src_cur", "cc_prev", "cc_cur", "top3_cur",
        "ft_prev_alive_cur", "ft_cur_alive_prev", "reason",
    ]
    with (OUT / "track_switch_events.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for e in all_events:
            w.writerow({k: e.get(k) for k in cols})
    with (OUT / "track_switch_summary.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()) if summary else [])
        w.writeheader()
        for s in summary:
            w.writerow(s)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"events={len(all_events)} -> {OUT / 'track_switch_events.csv'}")
    # 典型事件打印
    for e in all_events[:10]:
        print(e["segment"], e["t_prev"], "->", e["t_cur"], e["ft_prev"], "->", e["ft_cur"],
              e["tile_prev"], "->", e["tile_cur"], "disp", e["disp_px"], e["reason"])


if __name__ == "__main__":
    main()
