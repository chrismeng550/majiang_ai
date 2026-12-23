# -*- coding: utf-8 -*-
"""R7-HY-B 任务1：牌河新增牌事件提取与人工归属标注包。

对原视频 40~320s 每 0.9s 抽帧，用现有检测器 analyze_frame 取 table 行（预填参考列 tile），
按「同牌名 + 45px 内上一帧不存在、且连续 2 帧存在」定义一次「牌河新增牌」事件。
每个事件输出前 1.2s 内 4 张时刻的整帧图（960 宽），供人工看图判断「哪一侧的手放的牌」。

归属标签 player 与 tile_correct 一律留空，模型输出仅作预填参考列，不自动填归属。

CSV 列：event_id,t_ms,tile,cx,cy,player,tile_correct
输出：outputs/pkg_step5/owner_events_v1/owner_events.csv
      outputs/pkg_step5/owner_events_v1/owner_events/<event_id>/f0..f3.jpg
      outputs/pkg_step5/owner_events_v1/extract_summary.json

用法: .venv/Scripts/python.exe -X utf8 outputs/pkg_step5/build_owner_events.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
OUT = ROOT / "outputs" / "pkg_step5" / "owner_events_v1"
FRAMES_DIR = OUT / "owner_events"
CSV_PATH = OUT / "owner_events.csv"
SUMMARY_PATH = OUT / "extract_summary.json"

START_S = 40.0
END_S = 320.0
STEP_S = 0.9
MATCH_PX = 45.0
# 牌河候选区（归一化）：排除副露带（meld_zone_lookup）与本家手牌区（y>0.585）
RIVER_X = (0.27, 0.85)
RIVER_Y = (0.20, 0.585)
DEDUP_S = 1.8
MAX_EVENTS = 100
IMG_W = 960
JPG_Q = 90
# 事件前 1.2s 窗口内 4 张时刻（相对事件 t，含事件帧便于核对牌名）
PRE_OFFSETS = (-1.2, -0.8, -0.4, 0.0)


def _center(box) -> tuple[float, float] | None:
    if not box or len(box) < 4:
        return None
    try:
        return ((float(box[0]) + float(box[2])) / 2.0,
                (float(box[1]) + float(box[3])) / 2.0)
    except (TypeError, ValueError):
        return None


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _river_rows(res: dict, w: int, h: int, meld_zone_lookup) -> list[dict]:
    """保留落在牌河候选区、且不在任何副露带的 table 行。"""
    out = []
    for r in (res.get("table") or []):
        tile = str(r.get("tile") or "")
        if not tile or tile == "未知":
            continue
        c = _center(r.get("box"))
        if c is None:
            continue
        nx, ny = c[0] / w, c[1] / h
        if not (RIVER_X[0] <= nx <= RIVER_X[1] and RIVER_Y[0] <= ny <= RIVER_Y[1]):
            continue
        if meld_zone_lookup and meld_zone_lookup(r.get("box")):
            continue
        out.append({"tile": tile, "cx": c[0], "cy": c[1], "box": r.get("box"),
                    "det_tile": str(r.get("det_tile") or ""),
                    "conf": float(r.get("conf") or 0.0)})
    return out


def _exists(prev: list[dict], tile: str, c: tuple[float, float]) -> bool:
    return any(r["tile"] == tile and _dist((r["cx"], r["cy"]), c) <= MATCH_PX for r in prev)


def _match_in(rows: list[dict], tile: str, c: tuple[float, float]) -> dict | None:
    best, bd = None, MATCH_PX
    for r in rows:
        if r["tile"] != tile:
            continue
        d = _dist((r["cx"], r["cy"]), c)
        if d <= bd:
            best, bd = r, d
    return best


def _save_frame(img: np.ndarray, out: Path) -> None:
    h, w = img.shape[:2]
    if w != IMG_W:
        nh = int(round(h * IMG_W / w))
        img = cv2.resize(img, (IMG_W, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPG_Q])
    if ok:
        buf.tofile(str(out))


def main() -> None:
    from mahjong.glasses import load_ruleset_config
    from mahjong.table_regions import meld_zone_of_box
    from mahjong.video import VideoFrameReader
    from mahjong.vision_auto import get_vision_engine

    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")

    reader = VideoFrameReader(str(VIDEO))
    times = []
    t = START_S
    while t <= END_S + 1e-6:
        times.append(round(t, 3))
        t += STEP_S
    w = h = None
    per_frame: list[list[dict]] = []
    try:
        for i, ts in enumerate(times):
            frame = reader.read_at(ts)
            if frame is None:
                per_frame.append([])
                continue
            if w is None:
                h, w = frame.shape[:2]
            res = eng.analyze_frame(frame, rules, fast=False)
            per_frame.append(_river_rows(res, w, h, lambda b: meld_zone_of_box(b, w, h)))
            if (i + 1) % 50 == 0:
                print(f"detected {i+1}/{len(times)} frames (t={ts:.1f}s)", flush=True)
    finally:
        reader.close()

    # 事件判定：同牌名+45px 内上一帧不存在、连续 2 帧存在
    raw_events = []
    for i in range(len(times) - 1):
        cur, nxt, prev = per_frame[i], per_frame[i + 1], (per_frame[i - 1] if i > 0 else [])
        for r in cur:
            c = (r["cx"], r["cy"])
            if _exists(prev, r["tile"], c):
                continue
            m2 = _match_in(nxt, r["tile"], c)
            if m2 is None:
                continue
            cx, cy = (r["cx"] + m2["cx"]) / 2.0, (r["cy"] + m2["cy"]) / 2.0
            raw_events.append({
                "t_ms": int(round(times[i] * 1000)),
                "tile": r["tile"], "cx": round(cx, 1), "cy": round(cy, 1),
                "det_tile": r["det_tile"], "conf": round(r["conf"], 3),
            })
    # 去重：同位置 45px 且 <=1.8s 只保留最早一次
    dedup = []
    for ev in sorted(raw_events, key=lambda x: x["t_ms"]):
        if any(abs(ev["t_ms"] - e["t_ms"]) <= DEDUP_S * 1000
               and _dist((ev["cx"], ev["cy"]), (e["cx"], e["cy"])) <= MATCH_PX
               for e in dedup):
            continue
        dedup.append(ev)
    # 机械等间隔抽样到目标上限
    if len(dedup) > MAX_EVENTS:
        idx = [round(i * (len(dedup) - 1) / (MAX_EVENTS - 1)) for i in range(MAX_EVENTS)]
        events = [dedup[i] for i in idx]
        sampled = True
    else:
        events = dedup
        sampled = False

    OUT.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    reader = VideoFrameReader(str(VIDEO))
    try:
        for k, ev in enumerate(events):
            eid = f"E{k:04d}"
            ev["event_id"] = eid
            fdir = FRAMES_DIR / eid
            fdir.mkdir(parents=True, exist_ok=True)
            for fi, off in enumerate(PRE_OFFSETS):
                ts = max(0.0, ev["t_ms"] / 1000.0 + off)
                img = reader.read_at(ts)
                if img is not None:
                    _save_frame(img, fdir / f"f{fi}.jpg")
    finally:
        reader.close()

    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["event_id", "t_ms", "tile", "cx", "cy", "player", "tile_correct"])
        for ev in events:
            wr.writerow([ev["event_id"], ev["t_ms"], ev["tile"], ev["cx"], ev["cy"], "", ""])

    summary = {
        "video": str(VIDEO), "frame_size": [w, h],
        "params": {"start_s": START_S, "end_s": END_S, "step_s": STEP_S,
                   "match_px": MATCH_PX, "dedup_s": DEDUP_S, "max_events": MAX_EVENTS,
                   "pre_offsets_s": list(PRE_OFFSETS), "img_width": IMG_W,
                   "river_x_norm": list(RIVER_X), "river_y_norm": list(RIVER_Y)},
        "frames_scanned": len(times), "frames_with_frame": sum(1 for x in per_frame if x),
        "raw_events": len(raw_events), "dedup_events": len(dedup),
        "events": len(events), "sampled": sampled,
        "note": "player 与 tile_correct 留空；tile 为模型预填参考列，归属必须由人工看图确认",
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("events", len(events), "raw", len(raw_events), "dedup", len(dedup), "sampled", sampled)
    print("wrote", CSV_PATH, "and", FRAMES_DIR)


if __name__ == "__main__":
    main()
