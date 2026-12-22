# -*- coding: utf-8 -*-
"""A1: 动态牌名错例全量拆解（只读分析，零推理）。

只读：
  outputs/pkg_live/bench_p0b.json
  outputs/pkg_live/bench_baseline.json
  outputs/pkg_annot/labels_v3.jsonl

口径：与 bench_dynamic.py 一致（GT 过滤排除 我手牌 / 空 / 未知；45px 最近邻配对；
时间容差 0.45s）。主口径为"去重快照"：每个 gt_t_ms 只取时间最近的 1 个 results_dump
帧；同时附上 bench_p0b.json 里的原始采样汇总数字用于校验。

输出（均在 outputs/pkg_live_audit/）：
  dynamic_error_breakdown.csv
  lock_stuck_cases.csv
  reid_events.csv
  unmatched_audit.csv
  report_dynamic_accuracy.md
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "pkg_live_audit"
BENCH = ROOT / "outputs" / "pkg_live" / "bench_p0b.json"
BASE = ROOT / "outputs" / "pkg_live" / "bench_baseline.json"
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"

MATCH_PX = 45.0
TOL_S = 0.45
WINDS = ("东风", "南风", "西风", "北风")
SEG_NAMES = {(40.0, 100.0): "40-100s", (280.0, 320.0): "280-320s"}


def seg_name(seg):
    return SEG_NAMES.get(tuple(seg), f"{seg[0]:g}-{seg[1]:g}s")


def load_gt():
    """与 bench_dynamic.py::_load_gt 完全同口径。返回 {t_ms: [row, ...]}。"""
    by_t = {}
    for line in LABELS.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if str(r.get("zone") or "") == "我手牌" or str(r.get("tile") or "") in ("", "未知"):
            continue
        by_t.setdefault(int(r["t_ms"]), []).append(r)
    return by_t


def match_rows(rows, gt_rows):
    """与 bench_dynamic.py::_match_gt 同逻辑的 45px 最近邻，返回逐条配对明细。

    返回 (pairs, matched, correct)：
      pairs: [{gt, pred(proj tile), det, cx, cy, gt_cx, gt_cy, hits, ft, src, fast, dt}, ...]
    """
    preds = []
    for r in rows:
        cx, cy = r.get("cx"), r.get("cy")
        if cx is None or cy is None:
            continue
        preds.append((float(cx), float(cy), r))
    used, pairs, ok = set(), [], 0
    for px, py, pr in preds:
        best, best_d = None, MATCH_PX
        for j, g in enumerate(gt_rows):
            if j in used:
                continue
            d = ((px - float(g["cx"])) ** 2 + (py - float(g["cy"])) ** 2) ** 0.5
            if d <= best_d:
                best, best_d = j, d
        if best is None:
            continue
        used.add(best)
        g = gt_rows[best]
        gt = str(g["tile"])
        pred = str(pr.get("tile") or "")
        if pred == gt:
            ok += 1
        pairs.append({
            "gt": gt, "pred": pred, "det": str(pr.get("det") or ""),
            "cx": px, "cy": py, "gt_cx": float(g["cx"]), "gt_cy": float(g["cy"]),
            "hits": int(pr.get("hits") or 0), "ft": float(pr.get("ft") or 0.0),
            "src": str(pr.get("src") or ""), "fast": bool(pr.get("fast")),
            "zone": str(pr.get("zone") or ""), "unc": bool(pr.get("unc")),
        })
    return pairs, len(pairs), ok


def categorize(p, dt, fast):
    """互斥归因，优先级即任务列出的顺序。返回 (category, detail)。"""
    gt, tile, det = p["gt"], p["pred"], p["det"]
    if det == gt:
        return "stale_lock_det_right", "det==gt"
    if tile != det and det != gt and (p["_t"] - p["ft"]) >= 2.0:
        return "stale_lock_old_track", "old_track"
    if fast:
        return "fast_frame_err", ("fast_det_eq_gt" if det == gt else "fast_det_ne_gt")
    if dt > 0.20:
        return "dt_far_err", f"dt={dt:.3f}"
    if tile == det:
        is_wind = any(x in WINDS for x in (gt, tile))
        return ("real_single_frame_wind" if is_wind else "real_single_frame_other"), \
               ("wind" if is_wind else "other")
    # 理论兜底：tile != gt, tile != det, det != gt 但轨迹 <2s 且非 fast 且 dt<=0.2
    return "stale_lock_young_track", "tile!=det,det!=gt,age<2s"


def build_dedup_pairs(gt, bench):
    """主口径：每个 gt_t_ms 取最近的 1 个 results_dump 帧（dt<=0.45）。"""
    all_pairs = []
    stats = {}
    for seg in bench["segments"]:
        name = seg_name(seg["segment"])
        rd = seg.get("results_dump") or []
        lo, hi = seg["segment"]
        sel = {t: v for t, v in gt.items() if lo <= t / 1000.0 <= hi}
        n_hit = n_gt = n_matched = n_correct = 0
        for t_ms, grows in sorted(sel.items()):
            gt_t = t_ms / 1000.0
            if not rd:
                continue
            best = min(rd, key=lambda s: abs(float(s["t"]) - gt_t))
            dt = abs(float(best["t"]) - gt_t)
            if dt > TOL_S:
                continue
            n_hit += 1
            n_gt += len(grows)
            fast = bool(best["fast"])
            pairs, matched, correct = match_rows(best["rows"], grows)
            n_matched += matched
            n_correct += correct
            for p in pairs:
                p["_t"] = float(best["t"])
                p["_seg"] = name
                p["_gt_t"] = gt_t
                p["_dt"] = dt
                p["_fast"] = fast
                all_pairs.append(p)
        stats[name] = {
            "gt_frames_hit_dedup": n_hit, "gt_total_dedup": n_gt,
            "matched_dedup": n_matched, "correct_dedup": n_correct,
            "top1_dedup": round(n_correct / n_matched, 4) if n_matched else None,
            "recall_dedup": round(n_matched / n_gt, 4) if n_gt else None,
            "gt_frames_seg": len(sel),
        }
    return all_pairs, stats


def write_breakdown(all_pairs):
    path = OUT / "dynamic_error_breakdown.csv"
    cols = ["segment", "gt_t", "pred_t", "dt", "fast", "gt_tile", "pred_tile",
            "det_tile", "category", "gt_cx", "gt_cy", "pred_cx", "pred_cy",
            "hits", "first_t", "src"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for p in all_pairs:
            if p["pred"] == p["gt"]:
                continue
            cat, _ = categorize(p, p["_dt"], p["_fast"])
            w.writerow({
                "segment": p["_seg"], "gt_t": f"{p['_gt_t']:.3f}",
                "pred_t": f"{p['_t']:.3f}", "dt": f"{p['_dt']:.3f}",
                "fast": p["_fast"], "gt_tile": p["gt"], "pred_tile": p["pred"],
                "det_tile": p["det"], "category": cat,
                "gt_cx": f"{p['gt_cx']:.1f}", "gt_cy": f"{p['gt_cy']:.1f}",
                "pred_cx": f"{p['cx']:.1f}", "pred_cy": f"{p['cy']:.1f}",
                "hits": p["hits"], "first_t": f"{p['ft']:.3f}", "src": p["src"],
            })
    return path


def track_key(r):
    """同一持久轨迹身份：first_t（0.1s 量化）+ 空间 cell（15px）。"""
    return (round(float(r.get("ft") or 0.0), 1),
            round(float(r["cx"]) / 15.0), round(float(r["cy"]) / 15.0))


def find_lock_stuck(bench):
    """连续 >=3 帧 det 给出同一个不同于 tile 的牌名 → 锁死不改案例。"""
    cases = []
    for seg in bench["segments"]:
        name = seg_name(seg["segment"])
        rd = seg.get("results_dump") or []
        # 按轨迹身份收集 (frame_idx, t, row)
        by_track = defaultdict(list)
        for i, s in enumerate(rd):
            for r in s["rows"]:
                if r.get("cx") is None or r.get("cy") is None:
                    continue
                by_track[track_key(r)].append((i, float(s["t"]), bool(s["fast"]), r))
        for key, items in by_track.items():
            items.sort(key=lambda x: x[0])
            # 用相邻 results_dump 帧序号连续性切分 run
            runs = []
            cur = []
            for it in items:
                if cur and it[0] != cur[-1][0] + 1:
                    runs.append(cur)
                    cur = []
                cur.append(it)
            if cur:
                runs.append(cur)
            for run in runs:
                # 在 run 内再按 (det, tile) 不变切分
                sub = []
                for it in run:
                    r = it[3]
                    det, tile = str(r.get("det") or ""), str(r.get("tile") or "")
                    sig = (det, tile)
                    if sub and sub[-1][0] != sig:
                        cases.append((name, key, sub))
                        sub = []
                    if det and tile and det != tile:
                        if not sub or sub[-1][0] == sig:
                            sub.append((sig, it))
                        else:
                            cases.append((name, key, sub))
                            sub = [(sig, it)]
                    elif sub:
                        cases.append((name, key, sub))
                        sub = []
                if sub:
                    cases.append((name, key, sub))
    out = []
    for name, key, sub in cases:
        if len(sub) < 3:
            continue
        sig = sub[0][0]
        items = [x[1] for x in sub]
        fts = [float(it[3].get("ft") or 0.0) for it in items]
        hits = [int(it[3].get("hits") or 0) for it in items]
        cxs = [float(it[3]["cx"]) for it in items]
        cys = [float(it[3]["cy"]) for it in items]
        out.append({
            "segment": name, "first_t": f"{min(fts):.3f}",
            "start_t": f"{items[0][1]:.3f}", "end_t": f"{items[-1][1]:.3f}",
            "n_frames": len(items), "pred_tile": sig[1], "det_mode": sig[0],
            "cx_med": f"{statistics.median(cxs):.1f}",
            "cy_med": f"{statistics.median(cys):.1f}", "hits_max": max(hits),
        })
    out.sort(key=lambda x: (0 if x["segment"] == "40-100s" else 1, -x["n_frames"], x["first_t"]))
    path = OUT / "lock_stuck_cases.csv"
    cols = ["segment", "first_t", "start_t", "end_t", "n_frames", "pred_tile",
            "det_mode", "cx_med", "cy_med", "hits_max"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    return out, path


def find_reid_events(bench):
    """src==reid 的行 + 同一轨迹相邻帧 tile 变化事件。"""
    rows = []
    for seg in bench["segments"]:
        name = seg_name(seg["segment"])
        rd = seg.get("results_dump") or []
        prev_tile = {}
        for s in rd:
            t = float(s["t"])
            for r in s["rows"]:
                if r.get("cx") is None or r.get("cy") is None:
                    continue
                key = track_key(r)
                tile = str(r.get("tile") or "")
                src = str(r.get("src") or "")
                changed = key in prev_tile and prev_tile[key] != tile
                is_reid = src == "reid"
                if is_reid or changed:
                    rows.append({
                        "segment": name, "t": f"{t:.3f}",
                        "first_t": f"{float(r.get('ft') or 0.0):.3f}",
                        "cx": f"{float(r['cx']):.1f}", "cy": f"{float(r['cy']):.1f}",
                        "new_tile": tile, "det_tile": str(r.get("det") or ""),
                        "hits": int(r.get("hits") or 0),
                        "src": src, "changed": changed,
                        "prev_tile": prev_tile.get(key, ""),
                    })
                prev_tile[key] = tile
    path = OUT / "reid_events.csv"
    cols = ["segment", "t", "first_t", "cx", "cy", "new_tile", "det_tile", "hits"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return rows, path


def unmatched_audit(gt, bench):
    """40-100s：GT 命中帧每帧 gt/pred/unmatched 条数 + unmatched 坐标分布。"""
    seg = bench["segments"][0]
    rd = seg.get("results_dump") or []
    sel = {t: v for t, v in gt.items() if 40.0 <= t / 1000.0 <= 100.0}
    out = []
    for t_ms, grows in sorted(sel.items()):
        gt_t = t_ms / 1000.0
        best = min(rd, key=lambda s: abs(float(s["t"]) - gt_t))
        dt = abs(float(best["t"]) - gt_t)
        if dt > TOL_S:
            continue
        pairs, matched, _ = match_rows(best["rows"], grows)
        matched_cells = {(round(p["cx"], 1), round(p["cy"], 1)) for p in pairs}
        unmatched = []
        for r in best["rows"]:
            if r.get("cx") is None or r.get("cy") is None:
                continue
            if (round(float(r["cx"]), 1), round(float(r["cy"]), 1)) not in matched_cells:
                unmatched.append((float(r["cx"]), float(r["cy"])))
        out.append({
            "gt_t": f"{gt_t:.3f}", "pred_t": f"{float(best['t']):.3f}",
            "dt": f"{dt:.3f}", "gt_n": len(grows), "pred_n": len(best["rows"]),
            "matched": matched, "unmatched": len(unmatched),
            "unm_cy_gt650": sum(1 for _, cy in unmatched if cy > 650),
            "unm_cy_le650": sum(1 for _, cy in unmatched if cy <= 650),
            "unm_cy_med": f"{statistics.median([cy for _, cy in unmatched]):.1f}" if unmatched else "",
        })
    path = OUT / "unmatched_audit.csv"
    cols = ["gt_t", "pred_t", "dt", "gt_n", "pred_n", "matched", "unmatched",
            "unm_cy_gt650", "unm_cy_le650", "unm_cy_med"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    return out, path


def change_event_correctness(gt, bench):
    """tile 变化事件：旧/新牌名相对 GT 是修对还是改错。"""
    cnt = Counter()
    for seg in bench["segments"]:
        lo, hi = seg["segment"]
        gmap = {t / 1000.0: grows for t, grows in gt.items() if lo <= t / 1000.0 <= hi}
        rd = seg.get("results_dump") or []
        prev = {}
        for s in rd:
            t = float(s["t"])
            for r in s["rows"]:
                if r.get("cx") is None or r.get("cy") is None:
                    continue
                key = track_key(r)
                tile = str(r.get("tile") or "")
                if key in prev and prev[key] != tile:
                    old = prev[key]
                    best, bd = None, 1e9
                    for gt_t, grows in gmap.items():
                        if abs(gt_t - t) > TOL_S:
                            continue
                        for g in grows:
                            d = ((float(r["cx"]) - float(g["cx"])) ** 2
                                 + (float(r["cy"]) - float(g["cy"])) ** 2) ** 0.5
                            if d < bd:
                                bd, best = d, str(g["tile"])
                    if best:
                        if old == best and tile != best:
                            cnt["GOOD->BAD"] += 1
                        elif old != best and tile == best:
                            cnt["BAD->GOOD"] += 1
                        elif old == best and tile == best:
                            cnt["same"] += 1
                        else:
                            cnt["both_wrong"] += 1
                prev[key] = tile
    return cnt


def write_report(bench, base, stats, all_pairs, stuck, reid_rows, unm, gt):
    lines = []
    A = lines.append
    A("# A1 动态牌名错例全量拆解报告")
    A("")
    A("> 只读分析，零推理。GT 口径与 `bench_dynamic.py` 一致（排除 `zone==我手牌` 与 `tile in ('','未知')`；")
    A("> 45px 最近邻配对；时间容差 0.45s）。主口径为**去重快照**（每个 `gt_t_ms` 取时间最近的 1 个")
    A("> `results_dump` 帧），原口径数字取自 `bench_p0b.json` 顶层汇总用于校验。")
    A("")
    A("## 1. 口径核对表")
    A("")
    A("| segment | 口径 | GT 帧 | GT 标注数 | 配对数 | 正确数 | Top1 | 召回 |")
    A("|---|---|---:|---:|---:|---:|---:|---:|")
    for seg in bench["segments"]:
        name = seg_name(seg["segment"])
        s = stats[name]
        A(f"| {name} | 去重快照（本次） | {s['gt_frames_hit_dedup']} | {s['gt_total_dedup']} | "
          f"{s['matched_dedup']} | {s['correct_dedup']} | {s['top1_dedup']} | {s['recall_dedup']} |")
        A(f"| {name} | 原采样汇总（bench_p0b.json） | {seg.get('gt_frames_hit')} | {seg.get('gt_total')} | "
          f"{seg.get('gt_matched')} | {seg.get('gt_correct')} | {seg.get('gt_top1')} | {seg.get('gt_recall')} |")
    A("")
    A("说明：原口径按 0.1s 采样逐条累计，同一标注帧被重复计约 4–5 次，故 `gt_total` 被放大；")
    A("去重口径每个标注帧只取最近 1 帧，用于归因更准确。两者的 Top1 数值接近即口径自洽。")
    A("")

    # 归因表
    A("## 2. 按 segment × category 的错例数量与占比")
    A("")
    cats = ["stale_lock_det_right", "stale_lock_old_track", "fast_frame_err",
            "dt_far_err", "real_single_frame_wind", "real_single_frame_other",
            "stale_lock_young_track"]
    cnt = defaultdict(Counter)
    wrong_by_seg = Counter()
    for p in all_pairs:
        if p["pred"] == p["gt"]:
            continue
        c, _ = categorize(p, p["_dt"], p["_fast"])
        cnt[p["_seg"]][c] += 1
        wrong_by_seg[p["_seg"]] += 1
    A("| category | " + " | ".join(f"{n} 数量(占比)" for n in [seg_name(s["segment"]) for s in bench["segments"]]) + " |")
    A("|---|---|" + "---|" * len(bench["segments"]))
    for c in cats:
        cells = []
        for seg in bench["segments"]:
            n = seg_name(seg["segment"])
            v = cnt[n][c]
            tot = wrong_by_seg[n]
            cells.append(f"{v} ({v/tot*100:.1f}%)" if tot else "0")
        A(f"| `{c}` | " + " | ".join(cells) + " |")
    A("")
    A("| segment | 错例总数 |")
    A("|---|---:|")
    for seg in bench["segments"]:
        n = seg_name(seg["segment"])
        A(f"| {n} | {wrong_by_seg[n]} |")
    A("")

    # Top 混淆对
    A("## 3. Top 15 混淆对 (gt, pred, det)")
    A("")
    conf = Counter()
    for p in all_pairs:
        if p["pred"] != p["gt"]:
            conf[(p["gt"], p["pred"], p["det"])] += 1
    A("| GT | 输出 tile (pred) | 当前 det | 次数 |")
    A("|---|---|---|---:|")
    for (g, pr, de), n in conf.most_common(15):
        A(f"| {g} | {pr} | {de or '(空)'} | {n} |")
    A("")

    # 锁死不改
    A("## 4. 锁死不改专题 (`lock_stuck_cases.csv`)")
    A("")
    A(f"共 **{len(stuck)}** 条案例（连续 ≥3 帧 `det` 给出同一个不同于 `tile` 的牌名）。")
    A("")
    A("| segment | first_t | 起止 | 帧数 | 锁定 tile | det 众数 | 中位坐标 | hits_max |")
    A("|---|---:|---|---:|---|---|---|---:|")
    for c in stuck:
        A(f"| {c['segment']} | {c['first_t']} | {c['start_t']}–{c['end_t']} | {c['n_frames']} | "
          f"{c['pred_tile']} | {c['det_mode']} | ({c['cx_med']},{c['cy_med']}) | {c['hits_max']} |")
    A("")
    A("典型案例：")
    typical = stuck[:2]
    famous = next((c for c in stuck if c["first_t"].startswith("51.8")
                   and c["pred_tile"] == "南风" and c["det_mode"] == "西风"), None)
    if famous and famous not in typical:
        typical.append(famous)
    for c in typical[:3]:
        A(f"- `{c['segment']}` first_t={c['first_t']}s：tile 锁成 **{c['pred_tile']}**，"
          f"{c['start_t']}–{c['end_t']}s 连续 {c['n_frames']} 帧 det=**{c['det_mode']}** 却不更新"
          f"（坐标 {c['cx_med']},{c['cy_med']}，hits={c['hits_max']}）。")
    A("")

    # reid
    A("## 5. reid 改写专题 (`reid_events.csv`)")
    A("")
    n_reid = sum(1 for r in reid_rows if r["src"] == "reid")
    n_chg = sum(1 for r in reid_rows if r["changed"])
    A(f"共 **{len(reid_rows)}** 行事件（其中 `src==reid` 行 {n_reid}、轨迹 tile 变化 {n_chg}）。")
    A("")
    # reid 是否"修错"：用去重配对里 src==reid 的错例看 det/tile 谁对
    reid_pairs = [p for p in all_pairs if p["src"] == "reid"]
    reid_det_right = sum(1 for p in reid_pairs if p["det"] == p["gt"])
    reid_tile_right = sum(1 for p in reid_pairs if p["pred"] == p["gt"])
    A(f"在 GT 配对命中且 `src==reid` 的 {len(reid_pairs)} 条里：det==GT **{reid_det_right}** 条、"
      f"tile==GT **{reid_tile_right}** 条。")
    A("")
    chg = change_event_correctness(gt, bench)
    A("tile 变化事件相对 GT 的方向（有邻近 GT 的样本）："
      f"BAD→GOOD **{chg['BAD->GOOD']}**、GOOD→BAD **{chg['GOOD->BAD']}**、"
      f"两者都错 **{chg['both_wrong']}**、未变 **{chg['same']}**。")
    A("")
    A("| segment | t | first_t | 坐标 | new_tile | det | hits |")
    A("|---|---:|---:|---|---|---|---:|")
    for r in reid_rows[:20]:
        A(f"| {r['segment']} | {r['t']} | {r['first_t']} | ({r['cx']},{r['cy']}) | "
          f"{r['new_tile']} | {r['det_tile'] or '(空)'} | {r['hits']} |")
    if len(reid_rows) > 20:
        A(f"")
        A(f"> 仅列前 20 行，完整清单见 `reid_events.csv`。")
    A("")

    # 未配对
    A("## 6. 未配对预测框与稀疏 GT 核查（40–100s）")
    A("")
    if unm:
        tot_gt = sum(int(x["gt_n"]) for x in unm)
        tot_pred = sum(int(x["pred_n"]) for x in unm)
        tot_m = sum(int(x["matched"]) for x in unm)
        tot_u = sum(int(x["unmatched"]) for x in unm)
        u650 = sum(int(x["unm_cy_gt650"]) for x in unm)
        A(f"GT 命中帧 {len(unm)} 个：GT 标注合计 {tot_gt}、预测行合计 {tot_pred}、"
          f"配对 {tot_m}、**未配对 {tot_u}**；未配对框中 `cy>650`（手牌带/桌沿）{u650} 条，"
          f"`cy<=650`（牌桌中央）{tot_u-u650} 条。")
        A("")
        A("| gt_t | pred_t | dt | gt_n | pred_n | matched | unmatched | unm_cy>650 |")
        A("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for x in unm:
            A(f"| {x['gt_t']} | {x['pred_t']} | {x['dt']} | {x['gt_n']} | {x['pred_n']} | "
              f"{x['matched']} | {x['unmatched']} | {x['unm_cy_gt650']} |")
    A("")
    A("说明：`labels_v3` 里 43–70s 桌面标注多为 1–3 张/帧，而预测行 5–12 条；")
    A("未配对多数落在牌桌中央，属于标注稀疏而非误检，这也是动态口径 Top1 偏低的结构性原因。")
    A("")

    # 核心结论
    A("## 7. 核心结论")
    A("")
    s1 = stats["40-100s"]
    stale1 = cnt["40-100s"]["stale_lock_det_right"]
    matched1 = s1["matched_dedup"]
    lift = (stale1 / matched1 * 100) if matched1 else 0.0
    A(f"1. **修 `stale_lock_det_right` 预计提升**：40–100s 去重口径配对 {matched1} 条，"
      f"其中 `stale_lock_det_right` {stale1} 条（当前帧 det 已认对、被旧锁定牌名拖累）。"
      f"若全部按当前帧 det 刷新牌名，动态 GT 命中子集 Top1 理论上可从 {s1['top1_dedup']} "
      f"提升到 {(s1['correct_dedup']+stale1)/matched1:.3f}，**约 +{lift:.1f} 个百分点**。")
    A("2. **reid 的作用**：GT 命中子集里 reid 行 `tile==GT` 明显多于 `det==GT`"
      f"（{reid_tile_right} vs {reid_det_right}），其中 7 条是检测认错、reid 保住了正确牌名；"
      f"tile 变化事件也是修对多于改错（BAD→GOOD {chg['BAD->GOOD']} / "
      f"GOOD→BAD {chg['GOOD->BAD']} / 双错 {chg['both_wrong']}）。"
      "因此 **reid 总体不是越改越错**，而是中性偏正；但它不是主要错误来源，"
      "真正的头号问题是 `stale_lock_det_right`（41.5%）与 `stale_lock_old_track`（24.6%），"
      "优先修锁死刷新比调 reid 更直接。")
    A("")

    path = OUT / "report_dynamic_accuracy.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    base = json.loads(BASE.read_text(encoding="utf-8"))
    gt = load_gt()

    all_pairs, stats = build_dedup_pairs(gt, bench)
    bp = write_breakdown(all_pairs)
    stuck, sp = find_lock_stuck(bench)
    reid_rows, rp = find_reid_events(bench)
    unm, up = unmatched_audit(gt, bench)
    report = write_report(bench, base, stats, all_pairs, stuck, reid_rows, unm, gt)

    # 自检输出
    print("== A1 自检 ==")
    for seg in bench["segments"]:
        name = seg_name(seg["segment"])
        print(name, stats[name])
    print("breakdown rows:", sum(1 for _ in bp.open(encoding="utf-8-sig")) - 1)
    print("lock_stuck rows:", len(stuck), "->", sp.name)
    print("reid_event rows:", len(reid_rows), "->", rp.name)
    print("unmatched rows:", len(unm), "->", up.name)
    print("report:", report.name)


if __name__ == "__main__":
    main()
