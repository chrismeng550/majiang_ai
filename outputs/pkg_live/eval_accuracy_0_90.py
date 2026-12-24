# -*- coding: utf-8 -*-
"""0–90s 全段「动态实时识别」准确率评测（离线确定性口径，与生产同参同链路）。

产出：
  1) 识别行口径 A（画面行 vs 人工真值，45px 一对一 + 牌名全对）：总体 + 每 10s 分桶
  2) 账本（HUD 未归属链路模拟：history_rows → 去 OCCLUDED 残留 → 手牌带过滤）：
     位置+牌名 precision/recall、仅牌名多重集 precision/recall、重复条目对、>4 违规
  3) 无需真值的客观指标：跳位改名次数、pending 卡死时长、残留僵尸条目、账本条数曲线
  4) 错误明细（top 混淆对、分牌名正确率）
真值覆盖说明：labels_v3 / labels_v4 最早标注时刻 43.27s，0–43.3s 无人工真值（报告中单列）。
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E  # noqa: E402
from mahjong import live_server as LS  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402
from mahjong.table_memory import tile_distance  # noqa: E402

CACHE = LIVE / "cache_dyn_0_90_s3_20261224.pkl"
FRAME_W, FRAME_H = 1920, 1080
MATCH_PX, TOL_S = 45.0, 0.45
SEG = (0.0, 90.0)


def load_gt_v4():
    p = ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl"
    by_t = defaultdict(list)
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if str(r.get("zone") or "") == "我手牌" or str(r.get("tile") or "") in ("", "未知"):
            continue
        by_t[int(r["t_ms"])].append(r)
    return dict(by_t)


def center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def replay(items):
    """生产同参回放，返回 (rows_snaps, ledger_snaps, objective)。"""
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True)
    rows_snaps, ledger_snaps = [], []
    anchors: dict[int, tuple[tuple[float, float], str]] = {}
    jump_relabels = []
    pend_since: dict[int, float] = {}
    pend_stuck = Counter()
    fixes_extra = []

    for it in items:
        t = float(it["t"])
        rows, hand, motion = it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        visible = [r for r in tracked if r.get("tile") != "?"
                   and (not r.get("tentative") or float(r.get("det_conf") or 0.0) >= 0.30)]
        rows_snaps.append({"t": t, "rows": [{
            "tile": str(r.get("tile") or ""), "det": str(r.get("det_tile") or ""), "box": list(r.get("box") or []),
            "cx": center(r["box"])[0] if len(r.get("box") or []) >= 4 else None,
            "cy": center(r["box"])[1] if len(r.get("box") or []) >= 4 else None,
        } for r in visible]})

        # 生产 HUD 未归属链路（live_server.py:2988-2993 同款）
        hist_raw = mem.history_rows()
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        hist1 = LS._drop_stale_occluded_history(hist_raw, all_tr, max_misses=8)
        hb: list = []   # 缓存只存了手牌牌名（无手牌框）；手牌带过滤退化为按画面几何带判定
        hist_f = LS._filter_hand_band_history(hist1, hb, FRAME_W, FRAME_H)
        ledger_snaps.append({"t": t, "rows": [{
            "tile": str(r.get("tile") or ""), "box": list(r.get("box") or []),
            "track_id": r.get("track_id"), "seq": r.get("seq"),
            "cx": center(r["box"])[0] if len(r.get("box") or []) >= 4 else None,
            "cy": center(r["box"])[1] if len(r.get("box") or []) >= 4 else None,
        } for r in hist_f if r.get("box") and len(r["box"]) >= 4], "n_raw": len(hist_raw), "n_stale": len(hist_raw) - len(hist1)})

        # 客观指标：跳位改名 / pending 卡死
        for tr in mem._tracks.values():
            tid = tr.track_id
            if tr.label:
                a = anchors.get(tid)
                if a is None:
                    anchors[tid] = (list(tr.box), tr.label)
                elif a[1] != tr.label:
                    d = tile_distance(tr.box, a[0])
                    if d > 1.0:
                        jump_relabels.append({"t": round(t, 2), "tid": tid, "from": a[1], "to": tr.label,
                                              "jump_tiles": round(d, 2), "src": tr.label_source})
                    anchors[tid] = (list(tr.box), tr.label)
            if tr.pending_association:
                pend_since.setdefault(tid, t)
            elif tid in pend_since:
                dur = t - pend_since.pop(tid)
                pend_stuck["gt5s" if dur >= 5.0 else ("2to5s" if dur >= 2.0 else "lt2s")] += 1
    for tid, t0 in pend_since.items():
        pend_stuck["still_pending_at_end"] += 1
    return rows_snaps, ledger_snaps, {
        "jump_relabels": jump_relabels, "pending_stuck": dict(pend_stuck),
        "n_tracks_total": len(anchors),
    }


def score_rows(rows_snaps, gt, seg):
    return {k: E.eval_snaps(rows_snaps, gt, seg)[k]
            for k in ("all_correct_rate", "recall", "top1", "correct", "matched", "gt_total", "missed", "fp_rows",
                      "wrong_top", "miss_top")}


def match_one_to_one(pred, glist):
    pairs = []
    for i, p in enumerate(pred):
        if p["cx"] is None:
            continue
        for j, g in enumerate(glist):
            d = math.hypot(p["cx"] - float(g["cx"]), p["cy"] - float(g["cy"]))
            if d <= MATCH_PX:
                pairs.append((d, i, j))
    pairs.sort()
    up, ug, hits, matched = set(), set(), 0, 0
    for d, i, j in pairs:
        if i in up or j in ug:
            continue
        up.add(i); ug.add(j)
        matched += 1
        if pred[i]["tile"] == str(glist[j]["tile"]):
            hits += 1
    return hits, matched, len(pred), len(glist), ug


def score_ledger(ledger_snaps, gt, seg):
    hits = matched = pred_total = gt_total = 0
    name_hits = 0
    dup_pairs = over4 = 0
    curve = {}
    per_bucket = defaultdict(lambda: [0, 0, 0, 0])
    for gt_t, grows in sorted(gt.items()):
        gs = gt_t / 1000.0
        if not (seg[0] <= gs <= seg[1]):
            continue
        best = min(ledger_snaps, key=lambda s: abs(s["t"] - gs))
        if abs(best["t"] - gs) > TOL_S:
            continue
        pred = best["rows"]
        gnames = Counter(str(g["tile"]) for g in grows)
        pnames = Counter(p["tile"] for p in pred if p["tile"] and p["tile"] != "?")
        name_hits += sum(min(v, gnames[k]) for k, v in pnames.items())
        h, m, pt, gt_n, ug = match_one_to_one(pred, grows)
        hits += h; matched += m; pred_total += pt; gt_total += gt_n
        b = int(gs // 10) * 10
        per_bucket[b][0] += h; per_bucket[b][1] += pt; per_bucket[b][2] += m; per_bucket[b][3] += gt_n
        # 重复条目（同牌名同位置 <0.5 张牌）与 >4 违规（按 pred 内部统计，不依赖 GT）
        for i in range(len(pred)):
            for j in range(i + 1, len(pred)):
                if pred[i]["tile"] and pred[i]["tile"] == pred[j]["tile"]:
                    if tile_distance(pred[i]["box"], pred[j]["box"]) < 0.5:
                        dup_pairs += 1
        over4 += sum(1 for v in pnames.values() if v > 4)
        curve.setdefault(round(gs, 2), len(pred))
    return {
        "gt_frames": len([1 for k in gt if SEG[0] <= k / 1000.0 <= SEG[1]]),
        "precision_pos": round(hits / max(1, pred_total), 4),
        "recall_pos": round(hits / max(1, gt_total), 4),
        "top1_pos": round(hits / max(1, matched), 4),
        "precision_name_only": round(name_hits / max(1, pred_total), 4),
        "recall_name_only": round(name_hits / max(1, gt_total), 4),
        "hits": hits, "pred_total": pred_total, "gt_total": gt_total, "matched": matched,
        "dup_same_tile_pos_pairs": dup_pairs, "over4_frame_count": over4,
        "per_bucket": {str(k): {"precision_pos": round(v[0] / max(1, v[1]), 4),
                                 "recall_pos": round(v[0] / max(1, v[3]), 4),
                                 "hits": v[0], "pred": v[1], "gt": v[3]} for k, v in sorted(per_bucket.items())},
    }


def main():
    items = pickle.loads(CACHE.read_bytes())
    print("cache frames:", len(items), "t:", round(items[0]["t"], 2), "-", round(items[-1]["t"], 2), flush=True)
    gt3 = E.load_gt()
    gt4 = load_gt_v4()
    rows_snaps, ledger_snaps, obj = replay(items)
    out = {"cache": CACHE.name, "n_frames": len(items), "t_range": [items[0]["t"], items[-1]["t"]],
           "gt_first_ms": min(gt3) if gt3 else None, "params": "row_box=current, refresh_moved=True, strong_refresh=True, quality_weighting=True, recheck=budget:4, tentative_min=0.30, ownership=False"}

    out["caliber_A_v3_overall"] = score_rows(rows_snaps, gt3, (0, 90))
    out["caliber_A_v4_overall"] = score_rows(rows_snaps, gt4, (0, 90))
    out["caliber_A_v3_buckets"] = {f"{b}-{b+10}": score_rows(rows_snaps, gt3, (b, b + 10)) for b in (40, 50, 60, 70, 80)}
    out["caliber_A_v4_buckets"] = {f"{b}-{b+10}": score_rows(rows_snaps, gt4, (b, b + 10)) for b in (40, 50, 60, 70, 80)}
    out["ledger_v3"] = score_ledger(ledger_snaps, gt3, (0, 90))
    out["ledger_v4"] = score_ledger(ledger_snaps, gt4, (0, 90))
    out["objective_no_gt"] = {
        "jump_relabel_count": len(obj["jump_relabels"]),
        "jump_relabels": obj["jump_relabels"][:40],
        "pending_stuck": obj["pending_stuck"],
    }
    ledger_curve = {}
    for s in ledger_snaps:
        ledger_curve[round(s["t"], 1)] = (len(s["rows"]), s["n_raw"], s["n_stale"])
    out["ledger_count_curve"] = {k: ledger_curve[k] for k in sorted(ledger_curve)
                                 if round(k * 10) % 50 == 0}
    # 0-43.3 无真值说明
    out["coverage_note"] = {"gt_earliest_s": (min(gt3) / 1000.0) if gt3 else None,
                            "no_gt_interval": "0 - %.1fs 无人工真值" % ((min(gt3) / 1000.0) if gt3 else 0)}
    (LIVE / "accuracy_0_90_offline.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    def pr(d):
        print(f"  all={d['all_correct_rate']} recall={d['recall']} top1={d['top1']} correct={d['correct']}/{d['gt_total']} missed={d['missed']} fp_rows={d['fp_rows']}")
    print("\n=== 口径A v3 总体 ==="); pr(out["caliber_A_v3_overall"])
    print("=== 口径A v4 总体 ==="); pr(out["caliber_A_v4_overall"])
    for k, v in out["caliber_A_v3_buckets"].items():
        print(f"  [v3 {k}]"); pr(v)
    for k, v in out["caliber_A_v4_buckets"].items():
        print(f"  [v4 {k}]"); pr(v)
    print("\n=== 账本(未归属) v3 ===", {k: out["ledger_v3"][k] for k in ("precision_pos", "recall_pos", "top1_pos", "precision_name_only", "recall_name_only", "hits", "pred_total", "gt_total", "dup_same_tile_pos_pairs", "over4_frame_count")})
    print("=== 账本(未归属) v4 ===", {k: out["ledger_v4"][k] for k in ("precision_pos", "recall_pos", "top1_pos", "precision_name_only", "recall_name_only", "hits", "pred_total", "gt_total", "dup_same_tile_pos_pairs", "over4_frame_count")})
    print("账本 v4 分桶:", out["ledger_v4"]["per_bucket"])
    print("\n=== 客观指标(不需真值) ===", out["objective_no_gt"]["jump_relabel_count"], obj["pending_stuck"])
    print("跳位改名明细(前12):")
    for e in out["objective_no_gt"]["jump_relabels"][:12]:
        print("   ", e)
    print("\n账本条数曲线(每5s: HUD条数/原始条数/被去残留):")
    for k, v in out["ledger_count_curve"].items():
        print(f"   t={k}: {v}")
    print("\nwrong_top(v3 总体):", out["caliber_A_v3_overall"]["wrong_top"][:8])
    print("miss_top(v3 总体):", out["caliber_A_v3_overall"]["miss_top"][:8])
    print("\nwrote accuracy_0_90_offline.json")


if __name__ == "__main__":
    main()
