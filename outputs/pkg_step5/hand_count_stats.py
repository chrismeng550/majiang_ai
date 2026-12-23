# -*- coding: utf-8 -*-
"""Step 5A-R2：手牌张数变化（hand_count 差分）作为出牌锚点的可用率/误报率统计。

只读数据、只输出证据与统计（不改 TableMemory 消费逻辑）：
  * 帧序列：outputs/pkg_step4/replay_detection_cache.jsonl（40–100s、280–320s 每 0.9s 一帧，含 hand_tiles）；
  * 真实出牌：outputs/pkg_step5/origin_gt.jsonl 中 true_player != unknown 的人工确认事件（30 条）；
  * 手牌张数：len(hand_tiles)（0 视为该帧手牌未识别 → 缺失）；
  * 张数变化：相邻可用帧 |Δn|>=1 记一次「变化」；Δn<=-1 记一次「下降」；
  * 出牌锚点：某次变化的时间区间 (t_prev, t_cur] 内（或距 t 在 ±0.45s 内）有真实出牌 → 命中；
  * 可用率 = 真实出牌中，其前后一帧区间出现张数下降的比例；
  * 误报率 = 所有张数下降里，区间内没有真实出牌的比例。
输出：outputs/pkg_step5/hand_count_stats.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "pkg_step5"
CACHE = ROOT / "outputs" / "pkg_step4" / "replay_detection_cache.jsonl"


def main():
    frames = [json.loads(l) for l in CACHE.read_text(encoding="utf-8").splitlines() if l.strip()]
    gt = [json.loads(l) for l in (OUT / "origin_gt.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    discards = [r for r in gt if r.get("true_player") != "unknown"]
    by_seg = {}
    for seg in sorted({f["seg"] for f in frames}):
        xs = sorted([f for f in frames if f["seg"] == seg], key=lambda x: x["t"])
        counts = [(float(f["t"]), len(f.get("hand") or [])) for f in xs]
        # 缺失（0 张）不参与差分
        avail = [(t, n) for t, n in counts if n > 0]
        trans = []  # (t_prev, t_cur, dn)
        for (t0, n0), (t1, n1) in zip(avail, avail[1:]):
            if t1 - t0 <= 2.0:
                trans.append((t0, t1, n1 - n0))
        seg_gt = [float(r["t"]) for r in discards if seg.split("-")[0] <= str(float(r["t"])) <= seg.split("-")[1].replace("s", "")]
        # 用 t 直接按段过滤（更稳）
        lo, hi = [float(v) for v in seg.replace("s", "").split("-")]
        seg_gt = [float(r["t"]) for r in discards if lo <= float(r["t"]) <= hi]
        drops = [tr for tr in trans if tr[2] <= -1]
        changes = [tr for tr in trans if abs(tr[2]) >= 1]

        def near(t, tr):
            return (tr[0] - 0.45) <= t <= (tr[1] + 0.45)

        # 真实出牌：前后一帧区间是否有下降 / 任何变化
        hit_drop = sum(1 for t in seg_gt if any(near(t, tr) for tr in drops))
        hit_change = sum(1 for t in seg_gt if any(near(t, tr) for tr in changes))
        # 下降事件里有多少是误报（附近无真实出牌）
        fp_drops = sum(1 for tr in drops if not any(tr[0] - 0.45 <= t <= tr[1] + 0.45 for t in seg_gt))
        fp_changes = sum(1 for tr in changes if not any(tr[0] - 0.45 <= t <= tr[1] + 0.45 for t in seg_gt))
        by_seg[seg] = {
            "frames": len(counts),
            "frames_with_hand": len(avail),
            "hand_missing_frames": len(counts) - len(avail),
            "hand_count_hist": {str(k): sum(1 for _, n in counts if n == k) for k in sorted({n for _, n in counts})},
            "transitions": len(trans),
            "drop_transitions": len(drops),
            "any_change_transitions": len(changes),
            "gt_discards": len(seg_gt),
            "gt_with_drop": hit_drop,
            "gt_with_any_change": hit_change,
            "availability_drop": round(hit_drop / len(seg_gt), 3) if seg_gt else None,
            "availability_any_change": round(hit_change / len(seg_gt), 3) if seg_gt else None,
            "drop_false_positives": fp_drops,
            "drop_false_positive_rate": round(fp_drops / len(drops), 3) if drops else None,
            "any_change_false_positives": fp_changes,
            "any_change_false_positive_rate": round(fp_changes / len(changes), 3) if changes else None,
        }
    tot_gt = sum(v["gt_discards"] for v in by_seg.values())
    tot_hit = sum(v["gt_with_drop"] for v in by_seg.values())
    tot_drops = sum(v["drop_transitions"] for v in by_seg.values())
    tot_fp = sum(v["drop_false_positives"] for v in by_seg.values())
    tot_trans = sum(v["transitions"] for v in by_seg.values())
    out = {
        "source": "replay_detection_cache.jsonl(0.9s) + origin_gt labeled discards",
        "by_segment": by_seg,
        "overall": {
            "gt_discards": tot_gt,
            "gt_with_drop": tot_hit,
            "availability_drop": round(tot_hit / tot_gt, 3) if tot_gt else None,
            "drop_transitions": tot_drops,
            "transitions": tot_trans,
            "drop_false_positives": tot_fp,
            "drop_false_positive_rate": round(tot_fp / tot_drops, 3) if tot_drops else None,
            "drop_rate_per_transition": round(tot_drops / tot_trans, 3) if tot_trans else None,
        },
        "caveat": "0.9s 稀疏帧 + 手牌识别噪声大（张数在 7~15 波动）；仅作可用率/误报率证据，不建议直接消费。",
    }
    (OUT / "hand_count_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
