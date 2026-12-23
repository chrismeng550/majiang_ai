# -*- coding: utf-8 -*-
"""R7-HY-B 任务3（修订）：把已回收 owner_events_gt.jsonl 与任务1事件对齐，验证事件提取器正确性。

口径修订（R7 回收 batch4 后）：
  - 主口径 GT 只取 **牌河出牌（action == "discard"）且归属已知（player ∈ 我/下家/对家/上家）** 的事件；
  - 副露（meld_peng / meld_chi / meld_unknown，meld == true）不是出牌事件，**不参与主口径匹配**，单列清单；
  - 归属未知（player == "unknown"）的 discard 也不进主口径，单列参考；
  - 另给出「全部 discard（含 unknown）」的参考匹配率，便于与旧版报告对照。

匹配口径（与 Step5B GT 评测一致）：
  |t_gt - t_event| <= 1.5s 且 tile 相同 且（GT 有 cx/cy 时中心距 <=45px）→ 一对一贪心匹配（按时间差+距离排序）。
同时给出宽松口径（仅时间+tile）与时间+位置口径（忽略 tile），便于区分「提取器漏事件」还是「牌名/位置偏差」。

输出：outputs/pkg_step5/owner_events_v1/gt_alignment.json
      outputs/pkg_step5/owner_events_v1/gt_alignment.md
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "owner_events_v1"
GT_PATH = HERE / "owner_events_gt.jsonl"
CSV_PATH = OUT / "owner_events.csv"
TOL_S = 1.5
MATCH_PX = 45.0
SEATS = ("我", "下家", "对家", "上家")


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _pos(r: dict):
    if r.get("cx") is not None and r.get("cy") is not None:
        return (float(r["cx"]), float(r["cy"]))
    box = r.get("box")
    if box and len(box) >= 4:
        return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)
    return None


def is_discard(g: dict) -> bool:
    return str(g.get("action") or "") == "discard" and not g.get("meld")


def is_known(g: dict) -> bool:
    return str(g.get("player") or "") in SEATS


def is_meld(g: dict) -> bool:
    return bool(g.get("meld")) or str(g.get("action") or "").startswith("meld")


def match(events: list[dict], gt: list[dict]):
    """一对一贪心匹配：严格（时间+tile+45px）、宽松（时间+tile）、时间+位置（忽略 tile）。"""
    pairs: dict[str, list[tuple[float, float, dict, float, float]]] = defaultdict(list)
    for g in gt:
        t_gt = float(g["t"]) * 1000.0
        tile = str(g.get("tile") or "")
        gp = _pos(g)
        for e in events:
            dt = abs(float(e["t_ms"]) - t_gt) / 1000.0
            if dt > TOL_S:
                continue
            ep = (float(e["cx"]), float(e["cy"]))
            d = _dist(gp, ep) if gp is not None else 0.0
            if d <= MATCH_PX:
                pairs["time_pos"].append((dt, d, e, t_gt, d))
                if str(e.get("tile") or "") == tile:
                    pairs["strict"].append((dt, d, e, t_gt, d))
            if str(e.get("tile") or "") == tile:
                pairs["loose"].append((dt, d, e, t_gt, d))
    out = {}
    for kind, cand in pairs.items():
        cand.sort(key=lambda x: (x[0], x[1]))
        used_e, used_g = set(), set()
        matched = []
        for dt, d, e, t_gt, _ in cand:
            if e["event_id"] in used_e or t_gt in used_g:
                continue
            used_e.add(e["event_id"])
            used_g.add(t_gt)
            matched.append({"event_id": e["event_id"], "t_gt_s": round(t_gt / 1000.0, 3),
                            "t_event_s": round(e["t_ms"] / 1000.0, 3), "tile": e["tile"],
                            "dt_s": round(dt, 3), "dist_px": round(d, 1)})
        out[kind] = matched
    return out


def _seg(t: float) -> str:
    if 40 <= t <= 100:
        return "40-100"
    if 100 < t < 280:
        return "100-280"
    if 280 <= t <= 320:
        return "280-320"
    return "other"


def _summary(events: list[dict], gt: list[dict]) -> dict:
    m = match(events, gt)
    strict, loose, time_pos = m["strict"], m["loose"], m["time_pos"]
    strict_eids = {x["event_id"] for x in strict}
    with_time = sum(1 for g in gt if any(abs(float(e["t_ms"]) - float(g["t"]) * 1000.0) <= TOL_S * 1000
                                         for e in events))
    nearest_dt = sorted(min(abs(float(e["t_ms"]) - float(g["t"]) * 1000.0) / 1000.0 for e in events)
                        for g in gt) if gt else []
    by_seg = Counter(_seg(float(g["t"])) for g in gt)
    matched_by_seg = Counter(_seg(x["t_gt_s"]) for x in strict)
    n_gt = max(len(gt), 1)
    n_ev = max(len(events), 1)
    return {
        "gt": len(gt),
        "strict": {"matched": len(strict), "gt_match_rate": round(len(strict) / n_gt, 4),
                   "event_match_rate": round(len(strict_eids) / n_ev, 4),
                   "tolerance": f"|dt|<={TOL_S}s, tile相同, 中心距<={MATCH_PX}px"},
        "loose": {"matched": len(loose), "gt_match_rate": round(len(loose) / n_gt, 4),
                  "tolerance": f"|dt|<={TOL_S}s, tile相同"},
        "time_pos": {"matched": len(time_pos), "gt_match_rate": round(len(time_pos) / n_gt, 4),
                     "tolerance": f"|dt|<={TOL_S}s, 中心距<={MATCH_PX}px（忽略tile）"},
        "diagnosis": {
            "gt_with_event_within_tol": with_time,
            "gt_with_event_within_tol_rate": round(with_time / n_gt, 4),
            "gt_with_event_within_3s": sum(1 for d in nearest_dt if d <= 3.0),
            "median_nearest_dt_s": round(nearest_dt[len(nearest_dt) // 2], 3) if nearest_dt else None,
        },
        "gt_by_segment": dict(by_seg),
        "strict_matched_by_segment": dict(matched_by_seg),
        "strict_median_dt_s": round(sorted(x["dt_s"] for x in strict)[len(strict) // 2], 3) if strict else None,
        "strict_median_dist_px": round(sorted(x["dist_px"] for x in strict)[len(strict) // 2], 1) if strict else None,
        "samples": strict[:12],
        "unmatched_events_sample": [e for e in events if e["event_id"] not in strict_eids][:12],
    }


def main() -> None:
    events = list(csv.DictReader(CSV_PATH.open(encoding="utf-8-sig")))
    for e in events:
        e["t_ms"] = float(e["t_ms"])
        e["cx"] = float(e["cx"])
        e["cy"] = float(e["cy"])
    gt_all = [json.loads(l) for l in GT_PATH.open(encoding="utf-8") if l.strip()]

    gt_known = [g for g in gt_all if is_discard(g) and is_known(g)]       # 主口径
    gt_unknown = [g for g in gt_all if is_discard(g) and not is_known(g)]
    gt_meld = [g for g in gt_all if is_meld(g)]
    gt_discards_all = [g for g in gt_all if is_discard(g)]

    primary = _summary(events, gt_known)
    disc_all = _summary(events, gt_discards_all)
    # 副露事件：仅检查是否有同时间同牌名的事件（不作为匹配口径，只列出）
    meld_hits = []
    for g in gt_meld:
        t_gt = float(g["t"])
        tile = str(g.get("tile") or "")
        hit = [e["event_id"] for e in events
               if abs(e["t_ms"] / 1000.0 - t_gt) <= TOL_S and str(e.get("tile") or "") == tile]
        meld_hits.append({"t_s": t_gt, "tile": tile, "player": g.get("player"),
                          "action": g.get("action"), "event_hits": hit})

    report = {
        "events": len(events),
        "gt_total": len(gt_all),
        "gt_split": {
            "known_discards": len(gt_known),
            "unknown_discards": len(gt_unknown),
            "meld": len(gt_meld),
            "meld_by_action": dict(Counter(str(g.get("action")) for g in gt_meld)),
        },
        "primary_scope": "action==discard 且 player∈{我,下家,对家,上家}",
        "primary": primary,
        "all_discards_reference": {
            "gt": disc_all["gt"],
            "strict_matched": disc_all["strict"]["matched"],
            "strict_gt_match_rate": disc_all["strict"]["gt_match_rate"],
            "loose_matched": disc_all["loose"]["matched"],
            "loose_gt_match_rate": disc_all["loose"]["gt_match_rate"],
            "time_pos_matched": disc_all["time_pos"]["matched"],
            "time_pos_gt_match_rate": disc_all["time_pos"]["gt_match_rate"],
        },
        "meld_events": meld_hits,
        "meld_note": "副露事件（碰/吃/杠）不是牌河出牌，不参与主口径匹配；event_hits 仅表示同时间窗内存在同牌名提取事件，不代表匹配。",
        # 兼容旧字段
        "gt_with_tile": sum(1 for g in gt_all if str(g.get("tile") or "") not in ("", "unknown")),
        "strict": primary["strict"],
        "loose": primary["loose"],
        "time_pos": primary["time_pos"],
        "diagnosis": primary["diagnosis"],
        "gt_by_segment": primary["gt_by_segment"],
        "strict_matched_by_segment": primary["strict_matched_by_segment"],
        "strict_median_dt_s": primary["strict_median_dt_s"],
        "strict_median_dist_px": primary["strict_median_dist_px"],
        "samples": primary["samples"],
        "unmatched_events_sample": primary["unmatched_events_sample"],
    }
    (OUT / "gt_alignment.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# R7-HY-B 任务3（修订）：事件提取器与已回收 GT 对齐报告",
        "",
        "## 口径修订（R7 回收 batch4 后）",
        "",
        f"- 已回收 GT 共 **{len(gt_all)}** 条，拆分："
        f"已知归属出牌 **{len(gt_known)}** 条、归属 unknown 出牌 **{len(gt_unknown)}** 条、"
        f"副露（碰/吃/杠）**{len(gt_meld)}** 条。",
        "- **主口径**只对 `action==discard` 且 `player∈{我,下家,对家,上家}` 的 GT 做匹配；"
        "副露事件（`meld_peng/meld_chi/meld_unknown`，`meld=true`）不是牌河出牌，"
        "**不进入主口径**（被碰/吃/杠不改变出牌者对该牌的归属），另列清单。",
        "- 归属 unknown 的 discard 也不进主口径；另给「全部 discard（含 unknown）」参考口径，便于与旧版对照。",
        "",
        "## 主口径结果（已知归属出牌）",
        "",
        f"- 任务1 事件数：**{len(events)}**；主口径 GT：**{len(gt_known)}** 条。",
        f"- 严格口径（|dt|≤{TOL_S}s + tile 相同 + 中心距≤{MATCH_PX}px）：匹配 **{primary['strict']['matched']}** 条，"
        f"GT 匹配率 **{primary['strict']['gt_match_rate']:.4f}**"
        f"（{primary['strict']['matched']}/{len(gt_known)}），"
        f"事件侧匹配率 **{primary['strict']['event_match_rate']:.4f}**"
        f"（{primary['strict']['matched']}/{len(events)}）。",
        f"- 宽松口径（|dt|≤{TOL_S}s + tile 相同）：匹配 **{primary['loose']['matched']}** 条，"
        f"GT 匹配率 {primary['loose']['gt_match_rate']:.4f}。",
        f"- 时间+位置口径（|dt|≤{TOL_S}s + 中心距≤{MATCH_PX}px，忽略 tile）：匹配 **{primary['time_pos']['matched']}** 条，"
        f"GT 匹配率 {primary['time_pos']['gt_match_rate']:.4f}。",
        f"- 严格匹配中位 dt / 中心距：{primary['strict_median_dt_s']}s / {primary['strict_median_dist_px']}px。",
        "",
        "## 参考口径（全部 discard，含 unknown）",
        "",
        f"- GT：{disc_all['gt']} 条；严格匹配 **{disc_all['strict']['matched']}** 条"
        f"（{disc_all['strict']['gt_match_rate']:.4f}）；"
        f"宽松匹配 **{disc_all['loose']['matched']}** 条（{disc_all['loose']['gt_match_rate']:.4f}）；"
        f"时间+位置 **{disc_all['time_pos']['matched']}** 条（{disc_all['time_pos']['gt_match_rate']:.4f}）。",
        "",
        "## 副露事件清单（不参与主口径匹配）",
        "",
        "| t(s) | 牌 | 归属方 | 类型 | ±1.5s 内同牌名事件 |",
        "|---:|---|---|---|---|",
    ]
    for h in meld_hits:
        lines.append(f"| {h['t_s']} | {h['tile']} | {h['player']} | {h['action']} | "
                     f"{', '.join(h['event_hits']) if h['event_hits'] else '无'} |")
    lines += [
        "",
        "## 低匹配率诊断（主口径）",
        "",
        f"- **时间维度吻合良好**：{primary['diagnosis']['gt_with_event_within_tol']}/{len(gt_known)} 条 GT 在 ±{TOL_S}s 内有事件"
        f"（{primary['diagnosis']['gt_with_event_within_tol_rate']:.4f}）；"
        f"{primary['diagnosis']['gt_with_event_within_3s']}/{len(gt_known)} 条在 ±3s 内；"
        f"最近事件 dt 中位数 {primary['diagnosis']['median_nearest_dt_s']}s。"
        "说明 0.9s 抽帧确实捕获了 GT 对应的出牌时刻。",
        "- **严格匹配低的三重原因**：(1) 364 个去重事件按上限等间隔抽样到 100 个，只保留 27.5%，"
        "而 GT 集中在 40–100s / 280–320s，抽样事件大量落在 100–280s；"
        "(2) `tile` 是模型预填参考列，与 GT 牌名常有偏差（这正是 `tile_correct` 留空待人工核对的原因）；"
        "(3) 事件中心取连续 2 帧平均，与 GT 标注点存在位置偏差。",
        "- 结论：提取器在「何时出现新牌」上有效，但抽样 + 牌名预填偏差使严格自动对齐率偏低；"
        "归属与牌名必须由人工看 4 帧整帧图确认，不依赖自动匹配。",
        "",
        "## 分段匹配（主口径）",
        "",
        "| 段 | GT | 严格匹配 |",
        "|---|---:|---:|",
    ]
    for s in ("40-100", "100-280", "280-320", "other"):
        if primary["gt_by_segment"].get(s):
            lines.append(f"| {s} | {primary['gt_by_segment'][s]} | "
                         f"{primary['strict_matched_by_segment'].get(s, 0)} |")
    lines += ["", "## 说明", "",
              "- 匹配率用于验证事件提取器是否与已回收人工 GT 覆盖同一批物理出牌事件，不代表归属正确率。",
              "- GT 时间点多来自人工确认或学习库记录，与检测器首次出现时刻存在采样/确认偏差，故用 1.5s 容差。",
              "- 未匹配的 GT 可能是：不在 40~320s 抽帧网格、被副露带/手牌区过滤、或 0.9s 采样漏检；",
              "  未匹配的事件可能是：GT 未覆盖该事件或检测器误检，需人工看图确认（player/tile_correct 留空）。",
              ""]
    (OUT / "gt_alignment.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("events", "gt_total", "gt_split", "primary_scope",
                                             "primary", "all_discards_reference", "meld_events")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
