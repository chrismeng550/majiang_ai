# -*- coding: utf-8 -*-
"""模型 C 第 1/2 步：未归属 history 逐帧重放、去重来源、打牌顺序与离线接入评估。

口径：
  - 距离（张牌）= 两框中心欧氏距离 / 两框中较大宽度（与 docs/MODEL_C 任务示例一致）。
  - 同牌近距离对阈值 <0.9 张牌；去重接入阈值 max_dist=0.35；复活 max_dist=0.75/max_age=45。
  - GT 物理牌簇：labels_v3 60-120s 桌面行（排除我手牌/空/未知）按同牌名+45px 聚类。
  - 顺序指标：GT 物理簇首次出现时间与 history.first_t 一对一匹配（同牌、<=1.2 张、|dt|<=8s），
    计算 Kendall tau / 相邻牌序正确率；错序 Top10 为逆序对。

用法: .venv/Scripts/python.exe -X utf8 outputs/pkg_live/analyze_history_order.py
输出: stdout JSON（不写额外文件）
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mahjong.history_dedupe import (  # noqa: E402
    dedupe_history_rows_detail, revive_gone_match, tile_center_dist,
)

LIVE = Path(__file__).resolve().parent
BENCH = LIVE / "bench_r8p4_60_120.json"
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
NEAR_PX = 0.9
GT_CLUSTER_PX = 45.0


def _center(box):
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


def _gt_clusters(seg):
    rows = [json.loads(l) for l in LABELS.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    rows = [r for r in rows if str(r.get("zone") or "") != "我手牌"
            and str(r.get("tile") or "") not in ("", "未知")
            and seg[0] <= float(r["t_ms"]) / 1000.0 <= seg[1]]
    clusters = []
    for r in sorted(rows, key=lambda x: x["t_ms"]):
        for c in clusters:
            if c["tile"] == r["tile"] and math.hypot(c["cx"] - float(r["cx"]), c["cy"] - float(r["cy"])) <= GT_CLUSTER_PX:
                c["members"].append(r)
                c["cx"] = sum(float(m["cx"]) for m in c["members"]) / len(c["members"])
                c["cy"] = sum(float(m["cy"]) for m in c["members"]) / len(c["members"])
                break
        else:
            clusters.append({"tile": r["tile"], "cx": float(r["cx"]), "cy": float(r["cy"]),
                             "t_first": float(r["t_ms"]) / 1000.0, "members": [r]})
    return rows, clusters


def _near_pairs(hist):
    pairs = []
    for i in range(len(hist)):
        for j in range(i + 1, len(hist)):
            a, b = hist[i], hist[j]
            if a.get("tile") != b.get("tile"):
                continue
            d = tile_center_dist(a["box"], b["box"])
            if d < NEAR_PX:
                pairs.append({"dist": round(d, 3), "tile": a["tile"],
                              "a": {"track_id": a["track_id"], "seq": a["seq"],
                                    "first_t": a["first_t"], "tile": a["tile"], "box": a["box"]},
                              "b": {"track_id": b["track_id"], "seq": b["seq"],
                                    "first_t": b["first_t"], "tile": b["tile"], "box": b["box"]}})
    return sorted(pairs, key=lambda x: x["dist"])


def _cluster_of(box, tile, clusters):
    cx, cy = _center(box)
    best, bd = None, 1e9
    for idx, c in enumerate(clusters):
        if c["tile"] != tile:
            continue
        d = math.hypot(cx - c["cx"], cy - c["cy"])
        if d < bd:
            best, bd = idx, d
    return best if bd <= GT_CLUSTER_PX else None


def main():
    d = json.loads(BENCH.read_text(encoding="utf-8"))
    s = d["segments"][0]
    dump = s["results_dump"]
    seg = tuple(s["segment"])
    gt_rows, clusters = _gt_clusters(seg)

    per_frame = []
    for f in dump:
        h = f.get("history") or []
        per_frame.append({"t": round(float(f["t"]), 3), "history_n": len(h),
                          "tile_counts": dict(Counter(x.get("tile") for x in h)),
                          "near_pairs_n": len(_near_pairs(h))})
    last_hist = dump[-1]["history"]
    near_last = _near_pairs(last_hist)

    # 生命周期（rows 与 history）
    rows_by_tid = defaultdict(lambda: {"rows_t": [], "tiles": [], "history_t": [], "history_tiles": []})
    for f in dump:
        t = float(f["t"])
        for r in f.get("rows") or []:
            tid = r.get("tid")
            if tid is None:
                continue
            e = rows_by_tid[tid]
            e["rows_t"].append(t)
            if r.get("tile"):
                e["tiles"].append(str(r["tile"]))
        for h in f.get("history") or []:
            tid = h.get("track_id")
            if tid is None:
                continue
            e = rows_by_tid[tid]
            e["history_t"].append(t)
            if h.get("tile"):
                e["history_tiles"].append(str(h["tile"]))
    lifecycle = []
    for tid, e in sorted(rows_by_tid.items()):
        def _uniq(seq):
            out = []
            for x in seq:
                if not out or out[-1] != x:
                    out.append(x)
            return out
        life = {
            "track_id": tid,
            "rows_first_t": round(min(e["rows_t"]), 3) if e["rows_t"] else None,
            "rows_last_t": round(max(e["rows_t"]), 3) if e["rows_t"] else None,
            "history_first_t": round(min(e["history_t"]), 3) if e["history_t"] else None,
            "history_last_t": round(max(e["history_t"]), 3) if e["history_t"] else None,
            "tile_changes": _uniq(e["tiles"] + e["history_tiles"]),
            "relabeled": len(set(e["tiles"] + e["history_tiles"])) > 1,
        }
        if e["history_t"]:
            ht = sorted(set(round(x, 2) for x in e["history_t"]))
            gaps = [(b - a) for a, b in zip(ht, ht[1:]) if b - a > 1.5]
            life["disappeared_from_history"] = bool(gaps)
            life["reappeared_in_history"] = bool(gaps) and (ht[-1] >= float(dump[-1]["t"]) - 1.5)
        else:
            life["disappeared_from_history"] = False
            life["reappeared_in_history"] = False
        lifecycle.append(life)

    # 重复来源分类（启发式，GT 无法唯一确定物理牌身份）：
    #   (a) 同牌近距离 + first_t 相差 >2s（旧轨迹已进 _gone 或仍 live 未匹配上，新检测另建轨迹）
    #   (b) 涉及 track_id 牌名改写（relabel）
    #   (c) 其余（可能是合法不同张）
    dup_sources = {"a_new_track_same_physical": [], "b_relabel": [], "c_legal_distinct": []}
    relabel_tids = {x["track_id"] for x in lifecycle if x["relabeled"]}
    for p in near_last:
        a, b = p["a"], p["b"]
        if abs(float(a["first_t"]) - float(b["first_t"])) > 2.0:
            dup_sources["a_new_track_same_physical"].append(p)
        elif a["track_id"] in relabel_tids or b["track_id"] in relabel_tids:
            dup_sources["b_relabel"].append(p)
        else:
            dup_sources["c_legal_distinct"].append(p)

    def compute_order(hist_rows, max_dt: float = 3.0):
        used = set()
        matches = []
        for c in sorted(clusters, key=lambda x: x["t_first"]):
            best = None
            for i, h in enumerate(hist_rows):
                if i in used or h.get("tile") != c["tile"]:
                    continue
                dt = abs(float(h["first_t"]) - c["t_first"])
                if dt > max_dt:
                    continue
                cx, cy = _center(h["box"])
                dd = math.hypot(cx - c["cx"], cy - c["cy"]) / max(float(h["box"][2]) - float(h["box"][0]), 1.0)
                if dd > 1.2:
                    continue
                score = dt + dd
                if best is None or score < best[0]:
                    best = (score, i, dt, dd)
            if best is not None:
                used.add(best[1])
                matches.append({"gt_t": round(c["t_first"], 3), "tile": c["tile"],
                                "seq": hist_rows[best[1]]["seq"], "track_id": hist_rows[best[1]]["track_id"],
                                "first_t": float(hist_rows[best[1]]["first_t"]),
                                "dt": round(best[2], 3), "dd": round(best[3], 3)})
        matches.sort(key=lambda x: x["gt_t"])
        con = dis = adj_ok = adj_tot = 0
        inversions = []
        for i in range(len(matches)):
            for j in range(i + 1, len(matches)):
                a, b = matches[i], matches[j]
                if a["gt_t"] == b["gt_t"] or a["first_t"] == b["first_t"]:
                    continue
                if (a["first_t"] - b["first_t"]) * (a["gt_t"] - b["gt_t"]) > 0:
                    con += 1
                else:
                    dis += 1
                    inversions.append({"gt_earlier": a, "gt_later": b,
                                       "order_gap_s": round(abs(a["first_t"] - b["first_t"]), 3)})
        for a, b in zip(matches, matches[1:]):
            if a["gt_t"] == b["gt_t"]:
                continue
            adj_tot += 1
            if a["first_t"] <= b["first_t"]:
                adj_ok += 1
        return {"matched_pairs": len(matches), "concordant": con, "discordant": dis,
                "kendall_tau": round((con - dis) / (con + dis), 4) if (con + dis) else None,
                "adjacent_correct": adj_ok, "adjacent_total": adj_tot,
                "adjacent_correct_rate": round(adj_ok / adj_tot, 4) if adj_tot else None,
                "top10": [], "inversions": inversions}

    order = compute_order(last_hist, max_dt=3.0)
    order_loose = compute_order(last_hist, max_dt=8.0)
    top10 = []
    for inv in sorted(order_loose["inversions"], key=lambda x: -x["order_gap_s"])[:10]:
        a, b = inv["gt_earlier"], inv["gt_later"]
        if a["dt"] > 1.0:
            reason = "漏检迟到/重复建轨排到队尾"
        elif b["dt"] > 1.0:
            reason = "后牌先落定(first_t更早)"
        elif a["track_id"] in relabel_tids or b["track_id"] in relabel_tids:
            reason = "relabel"
        else:
            reason = "first_t与真实落点时间偏差"
        top10.append({"reason": reason, "order_gap_s": inv["order_gap_s"],
                      "earlier": a, "later": b})
    order.pop("inversions", None)
    order["top10"] = top10

    # 离线接入评估：末帧 history -> dedupe_history_rows_detail + revive_gone_match
    kept, removed = dedupe_history_rows_detail(last_hist, max_dist=0.35)
    false_merges = 0
    merge_detail = []
    for rm in removed:
        r = rm["removed"]
        ca = _cluster_of(r["box"], r["tile"], clusters)
        ck = _cluster_of(next(x for x in kept if x.get("seq") == rm["kept_seq"])["box"],
                         r["tile"], clusters)
        same_physical = (ca is not None and ck is not None and ca == ck)
        if not same_physical:
            false_merges += 1
        merge_detail.append({"removed_seq": r["seq"], "removed_tid": r["track_id"],
                             "removed_t": r["first_t"], "kept_seq": rm["kept_seq"],
                             "same_gt_physical_cluster": same_physical})
    # 模拟 revive_gone_match：把末帧 history 中同牌近距离的较晚条目当作 _gone 候选
    revive_candidates = []
    for p in near_last:
        a = dict(p["a"], tile=p["tile"], confirmed=True, hidden=False, claimed=False,
                 retracted=False, meld_id=None, pending_association=False, predeal=False,
                 last_t=p["a"]["first_t"])
        det = {"box": p["b"]["box"], "tile": p["tile"], "conf": 0.9,
               "t": p["b"]["first_t"] + 1.0}
        tid = revive_gone_match(det, [a], max_dist=0.75, max_age=45.0)
        revive_candidates.append({"pair": [p["a"]["track_id"], p["b"]["track_id"]],
                                  "dist": p["dist"], "revived_tid": tid})
    revive_hits = sum(1 for x in revive_candidates if x["revived_tid"] is not None)
    # 确定性离线回放：把 revive 命中的较晚条目删掉（保留较早 track 的 seq/first_t）
    drop_tids = {p["b"]["track_id"] for p, c in zip(near_last, revive_candidates)
                 if c["revived_tid"] is not None}
    after_revive = [h for h in last_hist if h["track_id"] not in drop_tids]
    order_after = compute_order(after_revive, max_dt=3.0)
    order_after_loose = compute_order(after_revive, max_dt=8.0)
    for x in (order, order_loose, order_after, order_after_loose):
        x.pop("inversions", None)
        x.pop("top10", None)

    out = {
        "segment": list(seg), "dump_frames": len(dump),
        "baseline": {"gt_total": s["gt_total"], "gt_matched": s["gt_matched"],
                     "gt_correct": s["gt_correct"], "gt_recall": s["gt_recall"],
                     "gt_top1": s["gt_top1"], "history_last_n": len(last_hist),
                     "near_pairs_last_n": len(near_last), "gt_rows": len(gt_rows),
                     "gt_physical_clusters": len(clusters)},
        "per_frame": per_frame,
        "near_pairs_last": near_last,
        "lifecycle": lifecycle,
        "dup_sources": {k: len(v) for k, v in dup_sources.items()},
        "dup_sources_samples": {k: v[:5] for k, v in dup_sources.items()},
        "order": {"strict_dt3": order, "loose_dt8": order_loose, "top10_from_loose": top10},
        "order_after_revive": {"strict_dt3": order_after, "loose_dt8": order_after_loose},
        "offline_replay": {
            "current_history_n": len(last_hist), "current_near_pairs_n": len(near_last),
            "after_dedupe_history_n": len(kept),
            "after_dedupe_near_pairs_n": len(_near_pairs(kept)),
            "merged_rows": len(removed), "suspected_false_merges": false_merges,
            "merge_detail": merge_detail,
            "revive_pair_candidates": len(revive_candidates), "revive_match_hits": revive_hits,
            "after_revive_history_n": len(after_revive),
            "after_revive_near_pairs_n": len(_near_pairs(after_revive)),
            "after_revive_dropped_tids": sorted(drop_tids),
            "dedupe_max_dist": 0.35, "revive_max_dist": 0.75, "revive_max_age": 45.0,
        },
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
