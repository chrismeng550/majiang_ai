# -*- coding: utf-8 -*-
"""幽灵白板防护（withhold_ghost_white）三缓存离线 A/B。

背景：用户反馈 t≈75.4s 中央牌河 8 张只识别出 6 张且多出一个白板。实查发现 vision_auto 在
t=73–77s 反复把低置信检测框（det_conf 0.10–0.44）里的无纹理白色区域（sharpness 23–97）
分类成白板（幽灵白板），这些行进入 TableMemory 变成幽灵轨迹（tid55/56 等）留在未归属牌河。

本脚本在 3 个缓存（40–100 稠密 201 帧 / 40–100 稀疏 67 帧 / 280–320 留出 45 帧）上做同缓存 A/B：
  - base：现状（不加防护）
  - G1  ：tile==白板 & det_conf<0.5 & sharpness<150 → 改 '?'（保位置框，原判名记 candidate_tile）
  - G2  ：G1 再加 quality<0.7
  - G3  ：更保守 det_conf<0.40 & sharpness<150（最终采用，写入生产默认）
指标（均为 phase_b 同口径：45px 一对一贪心、|dt|<=0.45s 最近缓存帧）：
  - rows_raw：all/recall/top1/gt_total/fp_rows（E.eval_snaps 口径）
  - rows_denoised：去掉 GT 同牌 45px 重复后的 all/recall/top1（_match_stats 口径）
  - ledger_final：跑完后 mem.history_rows()（经手牌带过滤）与全段 GT 45px 一对一：
    precision/recall/entries/ghost_white（牌名=白板但 45px 内无白板 GT 的条数）
  - white_rows_nongt：帧级可见白板行中非 GT 的数量（幽灵白板曝光量）

只读生产代码与缓存，不改任何生产/测试/已有文件；输出 outputs/pkg_live/eval_ghost_white_ab.json。
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E
from eval_main_speed_ab import _match_stats
from eval_phase_b import center
from mahjong.live_server import _filter_hand_band_history
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known, is_ghost_white_row, withhold_ghost_white_rows

OUT = LIVE / "eval_ghost_white_ab.json"
TOL_S = 0.45
MATCH_PX = 45.0


def apply_variant(rows, variant):
    rows = [dict(r) for r in rows]
    if variant == "base":
        return rows
    if variant == "G1":
        withhold_ghost_white_rows(rows, det_conf_max=0.50)
        return rows
    if variant == "G3":
        withhold_ghost_white_rows(rows)
        return rows
    for r in rows:
        if str(r.get("tile") or "") != "白板":
            continue
        dc = float(r.get("det_conf") if r.get("det_conf") is not None else (r.get("conf") or 0.0))
        sh = float(r.get("sharpness") or 0.0)
        q = float(r.get("quality") or 0.0)
        if variant == "G2":
            hit = dc < 0.50 and sh < 150.0 and q < 0.70
        elif variant == "G3":
            hit = dc < 0.40 and sh < 150.0
        elif variant == "G4":
            hit = dc < 0.35 and sh < 150.0
        else:
            hit = False
        if hit:
            r["candidate_tile"] = "白板"
            r["withhold_reason"] = "low_conf_low_texture_white"
            r["tile"] = "?"
            r["vis_state"] = "side"
            r["readable"] = False
            r["cls_top3"] = list(r.get("class_top3") or [])
    return rows


def replay(items, seg, variant):
    gt = E.load_gt()
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080))
    frames = []
    n_withheld = 0
    for it in items:
        t, hand, motion = it["t"], it["hand"], it["motion"]
        rows = apply_variant(it["rows"], variant)
        n_withheld += sum(1 for r in rows if str(r.get("tile")) == "?" and r.get("withhold_reason"))
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        vis = [r for r in tracked if r.get("tile") != "?"
               and (not r.get("tentative") or float(r.get("det_conf") or 0.0) >= 0.30)]
        frames.append((float(t), [{
            "tile": str(r.get("tile") or ""), "tid": r.get("track_id"),
            "box": list(r.get("box") or []),
            "cx": round((r["box"][0] + r["box"][2]) / 2.0, 1) if len(r.get("box") or []) >= 4 else None,
            "cy": round((r["box"][1] + r["box"][3]) / 2.0, 1) if len(r.get("box") or []) >= 4 else None,
        } for r in vis]))
    # 账本（history_rows 经手牌带过滤）
    hist = mem.history_rows()
    hist = _filter_hand_band_history(hist, [], 1920, 1080)
    return mem, frames, gt, hist, n_withheld


def ledger_stats(hist, gt, seg):
    a, b = seg
    gt_all = []
    for k, grows in sorted(gt.items()):
        if not (a <= k / 1000.0 <= b):
            continue
        for g in grows:
            if str(g.get("zone") or "") == "区域外":
                continue
            gt_all.append((float(g["cx"]), float(g["cy"]), str(g["tile"])))
    used = set()
    matched = correct = ghost_white = 0
    ghost_entries = []
    for r in hist:
        box = r.get("box") or []
        tile = str(r.get("tile") or "")
        if len(box) < 4:
            continue
        cx, cy = (float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0
        bj, bd = None, MATCH_PX
        for j, (gx, gy, gtile) in enumerate(gt_all):
            if j in used:
                continue
            d = math.hypot(cx - gx, cy - gy)
            if d <= bd:
                bj, bd = j, d
        if bj is not None:
            used.add(bj)
            matched += 1
            if tile == gt_all[bj][2]:
                correct += 1
        if tile == "白板":
            near_white = any(
                gt_all[j][2] == "白板" and math.hypot(cx - gt_all[j][0], cy - gt_all[j][1]) <= MATCH_PX
                for j in range(len(gt_all))
            )
            if not near_white:
                ghost_white += 1
                ghost_entries.append({
                    "tid": r.get("track_id"), "first_t": r.get("first_t"), "seq": r.get("seq"),
                    "box": [round(float(v), 1) for v in box],
                })
    n = len([r for r in hist if len(r.get("box") or []) >= 4])
    return {
        "entries": n, "matched": matched, "correct": correct,
        "precision": round(matched / max(1, n), 4),
        "recall": round(matched / max(1, len(gt_all)), 4),
        "all_correct": round(correct / max(1, len(gt_all)), 4),
        "top1": round(correct / max(1, matched), 4),
        "gt_total": len(gt_all),
        "ghost_white": ghost_white, "ghost_white_entries": ghost_entries[:8],
    }


def white_nongt(frames, gt):
    """帧级可见白板行中 45px 内没有白板 GT 的数量（幽灵白板曝光量）。"""
    n = 0
    for t, rows in frames:
        grows = []
        for k, gs in gt.items():
            if abs(k / 1000.0 - t) <= TOL_S:
                grows += gs
        for r in rows:
            if r["tile"] != "白板" or r["cx"] is None:
                continue
            if not any(str(g.get("tile")) == "白板" and math.hypot(float(g["cx"]) - r["cx"], float(g["cy"]) - r["cy"]) <= MATCH_PX for g in grows):
                n += 1
    return n


def evaluate(items, seg, variant):
    mem, frames, gt, hist, n_withheld = replay(items, seg, variant)
    snaps = [{"t": t, "rows": [{"tile": r["tile"], "box": r["box"], "det": "", "cx": r["cx"], "cy": r["cy"]} for r in rows]}
             for t, rows in frames]
    r = E.eval_snaps(snaps, gt, seg)
    rows_by_k = {}
    for k in sorted(gt):
        gs = k / 1000.0
        if not (seg[0] <= gs <= seg[1]):
            continue
        ft, rows = min(frames, key=lambda fr: abs(fr[0] - gs))
        if abs(ft - gs) <= TOL_S:
            rows_by_k[k] = [{"tile": rr["tile"], "box": rr["box"]} for rr in rows]
    ms = _match_stats(rows_by_k, gt, seg)
    return {
        "withheld_rows": n_withheld,
        "rows_raw": {k: r[k] for k in ("all_correct_rate", "recall", "top1", "correct", "matched", "gt_total", "fp_rows")},
        "rows_denoised": ms["denoised"],
        "rows_raw_ms": ms["raw"],
        "ledger_final": ledger_stats(hist, gt, seg),
        "white_rows_nongt": white_nongt(frames, gt),
        "wrong_top": r["wrong_top"],
    }


def main():
    spec = [
        ("cache_dyn_40_100_s3.pkl", (40, 100), "40-100 dense"),
        ("cache_dyn_40_100.pkl", (40, 100), "40-100 sparse"),
        ("cache_dyn_280_320.pkl", (280, 320), "280-320 holdout"),
    ]
    variants = ["base", "G1", "G2", "G3"]
    out = {"variants": variants, "results": {}}
    for name, seg, tag in spec:
        items = pickle.loads((LIVE / name).read_bytes())
        out["results"][tag] = {}
        for v in variants:
            r = evaluate(items, seg, v)
            out["results"][tag][v] = r
            rr, dn, lg = r["rows_raw"], r["rows_denoised"], r["ledger_final"]
            print(f"[{tag}] {v:4s} raw all={rr['all_correct_rate']} rec={rr['recall']} top1={rr['top1']} fp={rr['fp_rows']} | "
                  f"den all={dn['all_rate']} rec={dn['recall45']} top1={dn['pair_top1']} | "
                  f"ledger P={lg['precision']} R={lg['recall']} all={lg['all_correct']} n={lg['entries']} ghostW={lg['ghost_white']} | "
                  f"white_nongt={r['white_rows_nongt']} withheld={r['withheld_rows']}", flush=True)
            OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
