# -*- coding: utf-8 -*-
"""Step 5A 第 1 节：只读诊断手来向（origin）证据覆盖与缺失原因。

输入：
  - outputs/pkg_step4/replay_detection_cache.jsonl（112 帧检测结果缓存，40–100s / 280–320s 每 0.9s）
  - 视频帧（只读抽帧，640 宽缩略图，与 live_server.recent_frames 一致）
步骤：
  1. 用缓存回放 TableMemory（与在线参数一致）找「新轨迹」事件（first_t≈t、非手牌）；
  2. 对每个新轨迹，用 detect_hand_origin 在几种帧窗口上计算 origin：
       sparse_play  = [t]                     当前播放态（上一帧 t-0.9 间隔 >0.45s，凑不满 3 帧）
       dense_paused = [t-0.35, t, t+0.35]     暂停探针窗口
       dense_post   = [t, t+0.3, t+0.6]       本轮要加的播放中追拍窗口
       dense_ref    = [t-0.45, t-0.3, t-0.15, t, t+0.15, t+0.3]  高密参考（无人工真值，仅作参考口径）
  3. 统计 origin_zone 覆盖率（可用率：samples>=2 且 conf>=0.60 且非 ambiguous）、origin_conf 分布、
     与高密参考的一致率，以及不可用原因（无运动肤色样本/低置信/歧义）。
输出：outputs/pkg_step5/origin_diagnosis.csv / origin_diagnosis_summary.json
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

CACHE = ROOT / "outputs" / "pkg_step4" / "replay_detection_cache.jsonl"
OUT = ROOT / "outputs" / "pkg_step5"
OUT.mkdir(parents=True, exist_ok=True)
VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"

COPIES = {t: 4 for t in __import__("mahjong.tiles", fromlist=["BASIC_TILE_NAMES"]).BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]
TURN_ORDER = ("我", "下家", "对家", "上家")
ZONES = ("我", "下家", "对家", "上家")


def load_cache():
    seq = []
    for line in CACHE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        seq.append((r["seg"], float(r["t"]), r.get("rows") or [], r.get("hand") or []))
    return seq


def replay_new_tracks(seq):
    from mahjong.table_memory import TableMemory

    mem = TableMemory(
        COPIES, turn_order=TURN_ORDER, start_player="我",
        lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
        quality_weighting=True, live_tracking=True, live_turn_recovery=True,
        turn_recover_streak=2, assoc_margin=0.20, occlude_after=4,
    )
    events = []
    for seg, t, rows, hand in seq:
        mem.update(t, rows, fast=False, hand_tiles=hand or HAND)
        for r in mem.rows():
            try:
                ft = float(r.get("first_t") or 0.0)
            except (TypeError, ValueError):
                continue
            if abs(ft - t) > 0.06:
                continue
            box = r.get("box") or []
            if len(box) < 4:
                continue
            events.append({
                "seg": seg, "t": round(t, 3), "track_id": r.get("track_id"),
                "tile": str(r.get("tile") or ""), "zone": str(r.get("zone") or ""),
                "zone_uncertain": bool(r.get("zone_uncertain")),
                "det_tile": str(r.get("det_tile") or ""),
                "hits": r.get("hits"), "box": [float(v) for v in box[:4]],
                "cx": (float(box[0]) + float(box[2])) / 2.0,
                "cy": (float(box[1]) + float(box[3])) / 2.0,
            })
    return events


def main():
    from mahjong.glasses import load_ruleset_config  # noqa: F401
    from mahjong.live_server import _origin_hint_usable, _estimate_origin_enhanced
    from mahjong.table_regions import detect_hand_origin
    from mahjong.video import VideoFrameReader
    import cv2

    seq = load_cache()
    print(f"缓存 {len(seq)} 帧，回放找新轨迹…", flush=True)
    events = replay_new_tracks(seq)
    print(f"新轨迹事件 {len(events)} 条", flush=True)

    # 需要的小图时间点
    offsets = {
        "sparse_play": [0.0],
        "dense_paused": [-0.35, 0.0, 0.35],
        "dense_post": [0.0, 0.3, 0.6],
        "dense_ref": [-0.45, -0.3, -0.15, 0.0, 0.15, 0.3],
    }
    need_times = sorted({round(e["t"] + o, 3) for e in events for os_ in offsets.values() for o in os_})

    reader = VideoFrameReader(str(VIDEO))
    small = {}
    for tt in need_times:
        try:
            frame = reader.read_at(tt)
        except Exception:
            frame = None
        if frame is None:
            continue
        h, w = frame.shape[:2]
        r = 640.0 / float(w)
        g = cv2.resize(frame, (640, max(1, int(round(h * r)))), interpolation=cv2.INTER_AREA)
        small[tt] = g
    reader.close()
    print(f"读取小图 {len(small)}/{len(need_times)} 个时间点", flush=True)

    def frames_for(e, offs):
        out = []
        for o in offs:
            tt = round(e["t"] + o, 3)
            f = small.get(tt)
            if f is not None:
                out.append((tt, f))
        return out

    rows_out = []
    for e in events:
        h, w = small[round(e["t"], 3)].shape[:2] if round(e["t"], 3) in small else (360, 640)
        scale = 640.0 / 1920.0
        sbox = [v * scale for v in e["box"]]
        res = {}
        for name, offs in offsets.items():
            fl = frames_for(e, offs)
            try:
                o = detect_hand_origin(fl, sbox) if fl else {}
            except Exception:
                o = {}
            try:
                o2 = _estimate_origin_enhanced(fl, sbox) if fl else {}
            except Exception:
                o2 = {}
            res[name] = {
                "player": str(o.get("player") or ""),
                "conf": float(o.get("confidence") or 0.0),
                "samples": int(o.get("samples") or 0),
                "ambiguous": bool(o.get("ambiguous")),
                "usable": bool(_origin_hint_usable(o)) if o else False,
                "n_frames": len(fl),
                "v2_player": str(o2.get("player") or ""),
                "v2_conf": float(o2.get("confidence") or 0.0),
                "v2_samples": int(o2.get("samples") or 0),
                "v2_ambiguous": bool(o2.get("ambiguous")),
                "v2_usable": bool(_origin_hint_usable(o2)) if o2 else False,
            }
        ref = res["dense_ref"]
        rec = {
            "seg": e["seg"], "t": e["t"], "track_id": e["track_id"], "tile": e["tile"],
            "zone": e["zone"], "cx": round(e["cx"], 1), "cy": round(e["cy"], 1),
        }
        for name in offsets:
            rec[f"{name}_player"] = res[name]["player"]
            rec[f"{name}_conf"] = round(res[name]["conf"], 3)
            rec[f"{name}_samples"] = res[name]["samples"]
            rec[f"{name}_usable"] = res[name]["usable"]
            rec[f"{name}_ambiguous"] = res[name]["ambiguous"]
            rec[f"{name}_v2_player"] = res[name]["v2_player"]
            rec[f"{name}_v2_conf"] = round(res[name]["v2_conf"], 3)
            rec[f"{name}_v2_samples"] = res[name]["v2_samples"]
            rec[f"{name}_v2_usable"] = res[name]["v2_usable"]
            rec[f"{name}_v2_ambiguous"] = res[name]["v2_ambiguous"]
        # 与高密参考一致率（仅当参考可用）
        for name in ("sparse_play", "dense_paused", "dense_post"):
            rec[f"{name}_agree_ref"] = (
                bool(ref["usable"] and res[name]["usable"] and res[name]["player"] == ref["player"])
                if ref["usable"] else None
            )
            rec[f"{name}_v2_agree_ref"] = (
                bool(ref["v2_usable"] and res[name]["v2_usable"] and res[name]["v2_player"] == ref["v2_player"])
                if ref["v2_usable"] else None
            )
        rows_out.append(rec)

    cols = list(rows_out[0].keys()) if rows_out else []
    with (OUT / "origin_diagnosis.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows_out:
            w.writerow(r)

    summary = {"new_tracks": len(rows_out), "segments": {}}
    for seg in sorted({r["seg"] for r in rows_out}):
        rs = [r for r in rows_out if r["seg"] == seg]
        s = {"n": len(rs)}
        for name in offsets:
            us = [r for r in rs if r[f"{name}_usable"]]
            confs = [r[f"{name}_conf"] for r in rs if r[f"{name}_conf"] > 0]
            s[name] = {
                "usable": len(us),
                "usable_rate": round(len(us) / max(1, len(rs)), 3),
                "conf_p50": round(sorted(confs)[len(confs) // 2], 3) if confs else None,
                "conf_p90": round(sorted(confs)[int(len(confs) * 0.9)], 3) if confs else None,
                "players": dict(Counter(r[f"{name}_player"] for r in us)),
                "ambiguous": sum(1 for r in rs if r[f"{name}_ambiguous"]),
                "samples0": sum(1 for r in rs if r[f"{name}_samples"] == 0),
            }
            s[name]["v2_usable"] = sum(1 for r in rs if r[f"{name}_v2_usable"])
            s[name]["v2_usable_rate"] = round(s[name]["v2_usable"] / max(1, len(rs)), 3)
            v2c = [r[f"{name}_v2_conf"] for r in rs if r[f"{name}_v2_conf"] > 0]
            s[name]["v2_conf_p50"] = round(sorted(v2c)[len(v2c) // 2], 3) if v2c else None
            s[name]["v2_players"] = dict(Counter(r[f"{name}_v2_player"] for r in rs if r[f"{name}_v2_usable"]))
            if name != "dense_ref":
                ag = [r[f"{name}_agree_ref"] for r in rs if r[f"{name}_agree_ref"] is not None]
                s[name]["agree_ref"] = f"{sum(ag)}/{len(ag)}" if ag else "n/a"
                ag2 = [r[f"{name}_v2_agree_ref"] for r in rs if r[f"{name}_v2_agree_ref"] is not None]
                s[name]["v2_agree_ref"] = f"{sum(ag2)}/{len(ag2)}" if ag2 else "n/a"
        summary["segments"][seg] = s
    (OUT / "origin_diagnosis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
