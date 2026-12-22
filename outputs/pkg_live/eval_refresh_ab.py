# -*- coding: utf-8 -*-
"""稳定错名刷新通道的确定性 A/B 验证。

固定同一批离线帧序列（40–100s 每 0.9s 一帧），先一次性跑 analyze_frame 缓存
(t, table_rows, fast, hand)，再把完全相同的输入分别喂给两个 TableMemory：
  A: allow_stable_refresh=False（P0 语义）
  B: allow_stable_refresh=True （本轮新增的刷新通道）
唯一变量是刷新开关，排除实时时钟/CPU 争用导致的帧率波动。用 A1 的去重快照口径
（每个 gt_t_ms 取时间最近 1 帧、45px 最近邻、0.45s 容差）在 labels_v3 上算 Top1，
并统计 stale_lock_det_right（det==gt 但 tile!=gt）错例数。

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_refresh_ab.py
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
OUT = ROOT / "outputs" / "pkg_live" / "eval_refresh_ab.json"

MATCH_PX = 45.0
TOL_S = 0.45
COPIES = {t: 4 for t in __import__("mahjong.tiles", fromlist=["BASIC_TILE_NAMES"]).BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]
TURN_ORDER = ("我", "下家", "对家", "上家")


def load_gt():
    by_t = defaultdict(list)
    for line in LABELS.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if str(r.get("zone") or "") == "我手牌" or str(r.get("tile") or "") in ("", "未知"):
            continue
        by_t[int(r["t_ms"])].append(r)
    return dict(by_t)


def build_cache():
    import cv2
    from mahjong.glasses import load_ruleset_config
    from mahjong.vision_auto import get_vision_engine
    from mahjong.video import VideoFrameReader

    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    rules = load_ruleset_config("hainan_mahjong")
    reader = VideoFrameReader(str(VIDEO))
    seq = []
    n = 0
    t = 40.0
    while t < 100.0:
        frame = reader.read_at(t)
        if frame is None:
            break
        fast = (n % 6 == 5)  # ~17% fast，贴近 bench_p0b 的 11/57
        res = eng.analyze_frame(frame, rules, fast=fast)
        seq.append((t, res.get("table") or [], fast, res.get("hand_tiles") or []))
        n += 1
        t += 0.9
    reader.close()
    return seq


def run_memory(seq, allow):
    from mahjong.table_memory import TableMemory

    mem = TableMemory(COPIES, turn_order=TURN_ORDER, start_player="我",
                      lock_min_hits=3, fast_weight=0.25, allow_stable_refresh=allow)
    snaps = []
    for t, rows, fast, hand in seq:
        mem.update(t, rows, fast=fast, hand_tiles=hand or HAND)
        rows_now = []
        for r in mem.rows():
            box = r.get("box") or [0, 0, 0, 0]
            rows_now.append({
                "tile": r.get("tile"), "det": r.get("det_tile"),
                "cx": (box[0] + box[2]) / 2.0, "cy": (box[1] + box[3]) / 2.0,
                "hits": r.get("hits"), "first_t": r.get("first_t"),
                "src": r.get("source"), "zone": r.get("zone"),
            })
        snaps.append((t, rows_now))
    return snaps, mem


def eval_snaps(snaps, gt, label):
    """去重快照口径：每个 gt_t_ms 取时间最近的 1 个 snap。"""
    total = matched = correct = stale = 0
    wrong = []
    for gt_t, gt_rows in gt.items():
        gt_s = gt_t / 1000.0
        best = min(snaps, key=lambda s: abs(s[0] - gt_s))
        if abs(best[0] - gt_s) > TOL_S:
            continue
        preds = best[1]
        used = set()
        total += len(gt_rows)
        for pr in preds:
            if pr["cx"] is None or pr["cy"] is None:
                continue
            best_j, best_d = None, MATCH_PX
            for j, g in enumerate(gt_rows):
                if j in used:
                    continue
                d = math.hypot(pr["cx"] - float(g["cx"]), pr["cy"] - float(g["cy"]))
                if d <= best_d:
                    best_j, best_d = j, d
            if best_j is None:
                continue
            used.add(best_j)
            g = gt_rows[best_j]
            matched += 1
            if pr["tile"] == g["tile"]:
                correct += 1
            else:
                if pr["det"] == g["tile"] and pr["tile"] != g["tile"]:
                    stale += 1
                wrong.append((g["tile"], pr["tile"], pr["det"]))
    res = {
        "label": label, "gt_total": total, "matched": matched, "correct": correct,
        "top1": round(correct / matched, 4) if matched else None,
        "stale_lock_det_right": stale,
        "wrong_top": [list(x) for x in sorted(
            __import__("collections").Counter(wrong).items(), key=lambda kv: -kv[1]
        )[:10]],
    }
    return res


def main():
    gt = load_gt()
    print(f"GT 标注帧 {len(gt)}，缓存帧序列构建中…", flush=True)
    seq = build_cache()
    print(f"缓存 {len(seq)} 帧，跑两条记忆线…", flush=True)
    snaps_a, mem_a = run_memory(seq, False)
    snaps_b, mem_b = run_memory(seq, True)
    ra = eval_snaps(snaps_a, gt, "A_refresh_OFF")
    rb = eval_snaps(snaps_b, gt, "B_refresh_ON")
    out = {
        "n_frames": len(seq), "gt_frames": len(gt),
        "A": ra, "B": rb,
        "delta_top1": round((rb["top1"] or 0) - (ra["top1"] or 0), 4),
        "fixes_A": len(mem_a.fixes), "fixes_B": len(mem_b.fixes),
        "refresh_fixes_B": sum(1 for f in mem_b.fixes if "刷新锁错牌名" in f["reason"]),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
