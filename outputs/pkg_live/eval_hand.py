# -*- coding: utf-8 -*-
"""本家手牌识别评估（labels_v3 我手牌行）：单帧 analyze_frame 的手牌行 vs GT，45px 一对一。

同时给出两套口径：
- raw：analyze_frame 直接输出的 hand 行（检测+分类上限）；
- live：再经过实时链路 _filter_hand_rows（横带/跨牌伪框过滤，ref 跨帧沿用）后的手牌行。
用法：python eval_hand.py 40:100 [max_frames] [--detail]
"""
from __future__ import annotations
import json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
MATCH_PX = 45.0


def _eval_rows(rows, grows):
    used = set()
    matched = correct = 0
    miss = []
    wrong = []
    for g in grows:
        gx, gy = float(g["cx"]), float(g["cy"])
        best, bd = None, MATCH_PX
        for j, r in enumerate(rows):
            if j in used:
                continue
            b = r["box"]
            d = math.hypot((b[0] + b[2]) / 2 - gx, (b[1] + b[3]) / 2 - gy)
            if d <= bd:
                best, bd = j, d
        if best is None:
            miss.append((str(g["tile"]), round(gx), round(gy)))
            continue
        used.add(best)
        matched += 1
        if str(rows[best].get("tile") or "") == str(g["tile"]):
            correct += 1
        else:
            wrong.append((str(g["tile"]), str(rows[best].get("tile") or "")))
    return matched, correct, miss, wrong


def main():
    seg = tuple(float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "40:100").split(":"))
    max_frames = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].replace(".", "").isdigit() else 999
    by_t = defaultdict(list)
    for line in LABELS.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if str(r.get("zone") or "") != "我手牌" or str(r.get("tile") or "") in ("", "未知"):
            continue
        t = float(r["t_ms"]) / 1000.0
        if seg[0] <= t <= seg[1]:
            by_t[t].append(r)
    keys = sorted(by_t)[:max_frames]
    from mahjong.glasses import load_ruleset_config
    from mahjong.live_server import _filter_hand_rows
    from mahjong.vision_auto import get_vision_engine
    from mahjong.video import VideoFrameReader
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit("模型未就绪")
    rules = load_ruleset_config("hainan_mahjong")
    reader = VideoFrameReader(str(VIDEO))
    stats = {
        "raw": {"frames": 0, "gt_total": 0, "matched": 0, "correct": 0, "rows": 0, "miss": Counter(), "wrong": Counter()},
        "live": {"frames": 0, "gt_total": 0, "matched": 0, "correct": 0, "rows": 0, "miss": Counter(), "wrong": Counter()},
    }
    miss_detail = []
    ref = None
    for t in keys:
        frame = reader.read_at(t)
        if frame is None:
            continue
        res = eng.analyze_frame(frame, rules, fast=False)
        raw_rows = [r for r in (res.get("hand") or []) if r.get("box") and len(r["box"]) >= 4]
        live_rows, _dropped, ref = _filter_hand_rows(raw_rows, ref, frame_h=res.get("frame_h"))
        grows = by_t[t]
        for name, rows in (("raw", raw_rows), ("live", live_rows)):
            st = stats[name]
            st["frames"] += 1
            st["gt_total"] += len(grows)
            st["rows"] += len(rows)
            m, c, miss, wrong = _eval_rows(rows, grows)
            st["matched"] += m
            st["correct"] += c
            for tile, gx, gy in miss:
                st["miss"][tile] += 1
                if name == "live":
                    miss_detail.append((round(t, 2), tile, gx, gy))
            for a, b in wrong:
                st["wrong"][f"{a}->{b}"] += 1
    reader.close()
    out = {"seg": seg}
    for name, st in stats.items():
        out[name] = {
            "frames": st["frames"], "gt_total": st["gt_total"], "matched": st["matched"],
            "correct": st["correct"],
            "recall": round(st["matched"] / max(st["gt_total"], 1), 4),
            "top1": round(st["correct"] / max(st["matched"], 1), 4),
            "rate": round(st["correct"] / max(st["gt_total"], 1), 4),
            "rows_mean": round(st["rows"] / max(st["frames"], 1), 2),
            "miss_tile": st["miss"].most_common(12),
            "wrong_pairs": st["wrong"].most_common(8),
        }
    if "--detail" in sys.argv:
        out["miss_detail_first"] = miss_detail[:12]
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
