# -*- coding: utf-8 -*-
"""Step 4 第四阶段：用真实 track_id 做确定性回放，导出密集牌堆的轨迹身份切换明细。

固定帧序列（40–100s 每 0.9s 一帧；280–320s 每 0.9s 一帧），跑 analyze_frame(full) 缓存，
喂给与 live_server 相同参数的 TableMemory，逐帧记录 memory.rows() 全量字段，然后：
  - 相邻快照按中心 45px 一对一匹配，track_id 变化 → switch 事件（真实 track_id，不是 ft）；
  - 记录切换前后 track_id、box、中心位移、IoU、牌名/检测/分类置信度、碰撞/待确认/移动状态、
    是否旧轨迹仍存活、是否牌名变化；
  - 统计每段 switch 数、牌名变化数、重复事件（同位置同牌名新 track 出现 <=1.5s）。
输出：outputs/pkg_step4/track_switch_replay_events.csv / track_switch_replay_summary.json

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_step4/replay_track_switches.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
OUT = ROOT / "outputs" / "pkg_step4"
OUT.mkdir(parents=True, exist_ok=True)

COPIES = {t: 4 for t in __import__("mahjong.tiles", fromlist=["BASIC_TILE_NAMES"]).BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]
TURN_ORDER = ("我", "下家", "对家", "上家")
MATCH_PX = 45.0
SEGMENTS = [(40.0, 100.0), (280.0, 320.0)]


def _center(row):
    b = row.get("box") or []
    if len(b) >= 4:
        return (float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0
    return None


def _iou(a, b):
    if not a or not b or len(a) < 4 or len(b) < 4:
        return 0.0
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, aa + ab - inter)


CACHE = OUT / "replay_detection_cache.jsonl"


def build_cache(eng, rules, reader):
    """返回 [(segment, t, table_rows, hand_tiles), ...]；检测结果落盘缓存（与 TableMemory 版本无关）。"""
    if CACHE.exists():
        seq = []
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                seq.append((r["seg"], r["t"], r["rows"], r["hand"]))
        print(f"使用检测缓存 {CACHE.name}（{len(seq)} 帧）", flush=True)
        return seq
    seq = []
    for start, end in SEGMENTS:
        t = start
        while t < end:
            frame = reader.read_at(t)
            if frame is None:
                break
            res = eng.analyze_frame(frame, rules, fast=False)
            seq.append((f"{start:g}-{end:g}s", t, res.get("table") or [], res.get("hand_tiles") or []))
            t += 0.9
    with CACHE.open("w", encoding="utf-8") as fh:
        for seg, t, rows, hand in seq:
            fh.write(json.dumps({"seg": seg, "t": t, "rows": rows, "hand": hand}, ensure_ascii=False) + "\n")
    return seq


def run_memory(seq):
    from mahjong.table_memory import TableMemory

    mem = TableMemory(
        COPIES, turn_order=TURN_ORDER, start_player="我",
        lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
        quality_weighting=True, live_tracking=True, live_turn_recovery=True,
        turn_recover_streak=2, assoc_margin=0.20,
        occlude_after=4,   # 与 live_server._ensure_table_memory 在线参数一致（遮挡保留更久）
    )
    snaps = []
    for seg, t, rows, hand in seq:
        mem.update(t, rows, fast=False, hand_tiles=hand or HAND)
        snap = []
        for r in mem.rows():
            snap.append({
                "track_id": r.get("track_id"),
                "box": list(r.get("box") or []),
                "cx": round((_center(r) or (0, 0))[0], 1),
                "cy": round((_center(r) or (0, 0))[1], 1),
                "tile": r.get("tile"),
                "det": r.get("det_tile"),
                "cls_tile": r.get("cls_tile") if "cls_tile" in r else "",
                "cls_conf": r.get("cls_conf"),
                "det_conf": r.get("det_conf"),
                "hits": r.get("hits"),
                "first_t": r.get("first_t"),
                "src": r.get("source"),
                "collision": bool(r.get("collision")),
                "pending_association": bool(r.get("pending_association")),
                "moved": bool(r.get("moved")),
                "settled": bool(r.get("settled")),
                "tentative": bool(r.get("tentative")),
                "occluded": bool(r.get("occluded")),
                "zone": r.get("zone"),
                "zone_uncertain": bool(r.get("zone_uncertain")),
                "top3": "|".join(
                    f"{c.get('tile')}:{c.get('share')}" for c in (r.get("candidates") or [])[:3]
                ) if r.get("candidates") else "",
            })
        snaps.append((seg, t, snap))
    return snaps, mem


def analyze_snaps(snaps):
    events = []
    dup_events = 0
    seg_counts = defaultdict(Counter)
    for i in range(1, len(snaps)):
        seg, t, cur = snaps[i]
        seg_p, t_prev, prev = snaps[i - 1]
        if seg != seg_p:
            continue
        dt = t - t_prev
        # 1:1 匹配（45px）：先按真实 track_id 配对同身份行，再对剩余行做最近邻。
        # 纯贪心最近邻会把同 id 的行抢配给相邻轨迹，制造单向 coexist 假切换（Step 4 报告 4.1 口径问题）。
        used, used_cur, pairs = set(), set(), []
        prev_by_id = {}
        for j, ra in enumerate(prev):
            prev_by_id.setdefault(ra["track_id"], j)
        for k, rb in enumerate(cur):
            j = prev_by_id.get(rb["track_id"])
            if j is None or j in used:
                continue
            ra = prev[j]
            d = math.hypot(rb["cx"] - ra["cx"], rb["cy"] - ra["cy"])
            if d <= MATCH_PX:
                used.add(j)
                used_cur.add(k)
                pairs.append((ra, rb, d))
        for k, rb in enumerate(cur):
            if k in used_cur:
                continue
            cb = (rb["cx"], rb["cy"])
            best, best_d = None, MATCH_PX
            for j, ra in enumerate(prev):
                if j in used:
                    continue
                d = math.hypot(cb[0] - ra["cx"], cb[1] - ra["cy"])
                if d <= best_d:
                    best, best_d = j, d
            if best is not None:
                used.add(best)
                pairs.append((prev[best], rb, best_d))
        prev_ids = {r["track_id"] for r in prev}
        cur_ids = {r["track_id"] for r in cur}
        for ra, rb, dist in pairs:
            if ra["track_id"] == rb["track_id"]:
                continue
            seg_counts[seg]["track_switches"] += 1
            tile_changed = ra["tile"] != rb["tile"]
            if tile_changed:
                seg_counts[seg]["tile_changed_switches"] += 1
            old_alive = ra["track_id"] in cur_ids
            new_existed = rb["track_id"] in prev_ids
            if old_alive and new_existed:
                reason = "coexist_swap"
            elif not old_alive and not new_existed:
                reason = "recreated_or_swap"
            elif not old_alive and new_existed:
                reason = "old_track_replaced"
            else:
                reason = "old_still_alive_new_added"
            seg_counts[seg][reason] += 1
            events.append({
                "segment": seg, "t_prev": round(t_prev, 3), "t_cur": round(t, 3), "dt": round(dt, 3),
                "track_id_prev": ra["track_id"], "track_id_cur": rb["track_id"],
                "first_t_prev": ra["first_t"], "first_t_cur": rb["first_t"],
                "tile_prev": ra["tile"], "tile_cur": rb["tile"],
                "det_prev": ra["det"], "det_cur": rb["det"],
                "cls_tile_prev": ra["cls_tile"], "cls_tile_cur": rb["cls_tile"],
                "cls_conf_cur": rb["cls_conf"], "det_conf_cur": rb["det_conf"],
                "disp_px": round(dist, 1),
                "iou": round(_iou(ra["box"], rb["box"]), 3),
                "cx_prev": ra["cx"], "cy_prev": ra["cy"], "cx_cur": rb["cx"], "cy_cur": rb["cy"],
                "hits_prev": ra["hits"], "hits_cur": rb["hits"],
                "src_prev": ra["src"], "src_cur": rb["src"],
                "collision_prev": ra["collision"], "collision_cur": rb["collision"],
                "pending_prev": ra["pending_association"], "pending_cur": rb["pending_association"],
                "moved_prev": ra["moved"], "moved_cur": rb["moved"],
                "settled_prev": ra["settled"], "settled_cur": rb["settled"],
                "occluded_prev": ra["occluded"], "occluded_cur": rb["occluded"],
                "top3_cur": rb["top3"],
                "tile_changed": tile_changed, "reason": reason,
            })
        # 重复事件：同位置 <=45px 同牌名，但 track_id 不同且新 track 的 first_t 在 1.5s 内
        for rb in cur:
            for ra in prev:
                if ra["track_id"] == rb["track_id"] or ra["tile"] != rb["tile"]:
                    continue
                d = math.hypot(rb["cx"] - ra["cx"], rb["cy"] - ra["cy"])
                if d <= MATCH_PX and rb["track_id"] not in prev_ids:
                    try:
                        if 0 < float(rb["first_t"]) - float(ra["first_t"]) <= 1.5:
                            dup_events += 1
                    except (TypeError, ValueError):
                        pass
    summary = {seg: dict(cnt) for seg, cnt in seg_counts.items()}
    return events, dup_events, summary


def main():
    from mahjong.glasses import load_ruleset_config
    from mahjong.vision_auto import get_vision_engine
    from mahjong.video import VideoFrameReader

    rules = load_ruleset_config("hainan_mahjong")
    if CACHE.exists():
        seq = build_cache(None, rules, None)   # 有检测缓存：不需要模型/视频（便于基线对照回放）
    else:
        eng = get_vision_engine()
        if not eng.warmup():
            raise SystemExit(f"模型未就绪：{eng.load_error}")
        reader = VideoFrameReader(str(VIDEO))
        print("构建缓存（40–100s、280–320s 每 0.9s 一帧）…", flush=True)
        seq = build_cache(eng, rules, reader)
        reader.close()
    print(f"缓存 {len(seq)} 帧，回放 TableMemory…", flush=True)
    snaps, mem = run_memory(seq)
    events, dup_events, summary = analyze_snaps(snaps)
    cols = list(events[0].keys()) if events else []
    with (OUT / "track_switch_replay_events.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for e in events:
            w.writerow(e)
    out = {"frames": len(seq), "events": len(events), "dup_events": dup_events,
           "summary": summary, "fixes": len(mem.fixes)}
    (OUT / "track_switch_replay_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    for e in events[:15]:
        print(e["segment"], e["t_prev"], "->", e["t_cur"], "id", e["track_id_prev"], "->", e["track_id_cur"],
              e["tile_prev"], "->", e["tile_cur"], "disp", e["disp_px"], "iou", e["iou"], e["reason"])


if __name__ == "__main__":
    main()
