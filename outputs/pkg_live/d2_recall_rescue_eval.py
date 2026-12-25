# -*- coding: utf-8 -*-
"""D2-R2：真牌进不了 history_rows() 的漏召回漏斗归因 + 视图层补入准入门离线验证。

阶段：
  --stage attr   漏斗归因（稠密+稀疏+留出只读统计，不做任何补入）
  --stage grid   按归因结果调 rescue 准入门参数（只用稠密+稀疏，≤40 组）
  --stage final  选定参数后在留出段跑 1 次终验，并写出结果 JSON

不调用 ONNX、不跑实时；只读已有 pickle 缓存做纯 Python 回放。
"""
from __future__ import annotations

import argparse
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

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
from mahjong.recall_rescue_cand import infer_gate, recover_missing_dead_rows  # noqa: E402
from mahjong.table_memory import TENTATIVE  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402

MATCH_PX = 45.0
CACHES = {
    "dense": ("cache_dyn_40_100_s3.pkl", (40, 100)),
    "sparse": ("cache_dyn_40_100.pkl", (40, 100)),
    "holdout": ("cache_dyn_280_320.pkl", (280, 320)),
}
EXPECTED = {
    "dense": {"P": 0.8645, "R": 0.8196},
    "sparse": {"P": 0.7717, "R": 0.6514},
    "holdout": {"P": 0.9231, "R": 0.8372},
}
GATE_LABEL = {
    "a_none": "a) 无轨迹（检测漏了/没匹配上）",
    "a_row_only": "a2) 有检测行但未建/未匹配成轨迹",
    "z_wrong_name": "z) 位置有轨迹但牌名与真值不符（错名，非漏召回）",
    "b_unconfirmed": "b) 未确认/TENTATIVE（观察不够）",
    "c_pending": "c) pending_association（身份待确认）",
    "d_meld": "d) 副露/副露带候补未归队",
    "e_predeal": "e) predeal 开局就在桌上",
    "f_dedup": "f) 被 _dedup_history_positions 合并掉",
    "g_copies": "g) 被 4 张副本上限丢弃",
    "h_flag": "h) claimed/hidden/retracted",
    "i_view": "i) 已在 history_rows 但被视图层过滤",
    "y_other": "x) 其它（未归类）",
}


def center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def within(box, cx, cy, px=MATCH_PX):
    if not box or len(box) < 4:
        return False
    x, y = center(box)
    return abs(x - cx) <= px and abs(y - cy) <= px


def gt_at(glist, cx, cy, px=MATCH_PX):
    """真值里 (cx,cy) 附近有没有牌（返回该 GT 行或 None）。"""
    for g in glist:
        if math.hypot(float(g["cx"]) - cx, float(g["cy"]) - cy) <= px:
            return g
    return None


def nearest(items, cx, cy, px=MATCH_PX):
    """在带 box 的列表里找中心距 (cx,cy) 最近的一项（≤px 才算命中）。"""
    best, bd = None, px * 1.4143
    for it in items:
        b = it.get("box")
        if not b or len(b) < 4:
            continue
        d = math.hypot(center(b)[0] - cx, center(b)[1] - cy)
        if d <= bd:
            bd, best = d, it
    return best


def replay(cache_name: str) -> list[dict]:
    """生产同参回放，逐帧采集内部轨迹 + history_rows + 视图链输出。"""
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda b: meld_zone_of_box(b, 1920, 1080),
    )
    frames = []
    for it in items:
        t = float(it["t"])
        rows, hand, motion = it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)

        hist_ids = {tr.track_id for tr in mem._history()}
        chain = [tr for tr in mem._chain() if not tr.hidden and not tr.claimed]
        chain_ids = {tr.track_id for tr in chain}
        # 复刻 history_rows 的副本上限与位置去重，拿到「被谁在哪一步丢掉」
        by_tile: dict[str, list] = defaultdict(list)
        for tr in chain:
            if tr.label:
                by_tile[str(tr.label)].append(tr)
        copies_drop: set[int] = set()
        for tile, group in by_tile.items():
            limit = mem.copies_of(tile)
            if len(group) <= limit:
                continue
            ranked = sorted(group, key=lambda tr: (bool(tr.user_fixed or tr.mark_key is not None),
                                                   round(float(mem._top(tr)[1]), 4), -int(tr.seq)), reverse=True)
            copies_drop |= {tr.track_id for tr in ranked[limit:]}
        kept = [tr for tr in chain if tr.track_id not in copies_drop]
        kept2 = mem._dedup_history_positions(kept) if getattr(mem, "hist_dedup", False) else kept
        dedup_drop = {tr.track_id for tr in kept} - {tr.track_id for tr in kept2}

        hr = mem.history_rows()
        hr_ids = {r.get("track_id") for r in hr}
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        v = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
        v = filter_dead_history_rows(v, hide_occluded=True)
        v = _filter_hand_band_history(v, [], 1920, 1080)
        v = apply_fp_filter(v, now_t=t, tracks=all_tr)
        view = [{"tile": str(r.get("tile") or ""), "box": list(r.get("box") or []), "track_id": r.get("track_id")} for r in v]

        cands = []
        for tr in all_tr:
            share = 0.0
            try:
                _lab, share, _tot = mem._top(tr)
            except Exception:
                pass
            cands.append({
                "track_id": tr.track_id, "tile": str(tr.label or ""), "box": list(tr.box or []),
                "seq": tr.seq, "first_t": float(tr.first_t), "last_t": float(getattr(tr, "last_t", t) or t),
                "hits": int(tr.hits), "misses": int(tr.misses), "state": str(tr.state or ""),
                "track_state": str(getattr(tr, "state", "") or ""),
                "confirmed": bool(tr.confirmed), "pending_association": bool(tr.pending_association),
                "collision": bool(tr.collision), "meld_id": tr.meld_id,
                "zone_source": str(getattr(tr, "zone_source", "") or ""),
                "claimed": bool(tr.claimed), "hidden": bool(tr.hidden), "retracted": bool(tr.retracted),
                "predeal": bool(tr.predeal) or bool(mem._is_predeal(tr)), "live": bool(tr.live),
                "user_fixed": bool(tr.user_fixed), "share": round(float(share), 4),
                "det_conf": float(getattr(tr, "det_conf", 0.0) or 0.0),
                "class_conf": float(getattr(tr, "class_conf", 0.0) or 0.0),
                "conf": float(getattr(tr, "conf", 0.0) or 0.0),
                "in_history": tr.track_id in hist_ids, "in_chain": tr.track_id in chain_ids,
                "copies_drop": tr.track_id in copies_drop, "dedup_drop": tr.track_id in dedup_drop,
                "in_hr": tr.track_id in hr_ids, "in_view": any(c["track_id"] == tr.track_id for c in view),
            })
        frames.append({"t": t, "view": view, "hr": [{"tile": str(r.get("tile") or ""), "box": list(r.get("box") or [])} for r in hr],
                      "cands": cands, "input_rows": [{"tile": str(r.get("tile") or ""), "box": list(r.get("box") or []),
                                                      "conf": float(r.get("conf") or 0.0)} for r in rows]})
    return frames


def gate_of(cand, gt_tile, frames_frame) -> str:
    if cand is None:
        ir = nearest(frames_frame["input_rows"], gt_tile["cx"], gt_tile["cy"])
        if ir is not None and ir["tile"] == str(gt_tile["tile"]):
            return "a_row_only"
        return "a_none"
    if str(cand["tile"]) != str(gt_tile["tile"]):
        return "z_wrong_name"
    if cand["claimed"] or cand["hidden"] or cand["retracted"]:
        return "h_flag"
    if cand["pending_association"]:
        return "c_pending"
    if not cand["in_history"]:
        return "b_unconfirmed"
    if cand["predeal"]:
        return "e_predeal"
    if cand["meld_id"] is not None or cand["zone_source"] == "meld_zone":
        return "d_meld"
    if cand["copies_drop"]:
        return "g_copies"
    if cand["dedup_drop"]:
        return "f_dedup"
    if cand["in_hr"] and not cand["in_view"]:
        return "i_view"
    if cand["in_view"]:
        return "y_other"      # 在视图里但牌名/位置匹配失败
    return "y_other"


def attribute(frames, seg) -> dict:
    """GT 全量快照时刻：每张真牌要么命中，要么归因到某个漏口。

    两级判定（避免把「牌名错」误算成「被门槛挡住」）：
      位置级：视图里 45px 内有同牌名行 → 命中；
      否则再看
        - 视图里别处是否已有该牌名的行（数量够，只是位置漂）→ n_named_elsewhere
        - 是否有「牌名正确但被挡在视图外」的内部轨迹（≤60px）→ r_rescuable（补入理论上限）
        - 是否只有同位置错名轨迹 → z_wrong_name
        - 什么都没有 → a_*
    同时统计每个漏口挡住的 TP / FP，用来挑「最冤枉」的那一环。
    """
    miss = Counter()
    blocked_tp = Counter()
    blocked_fp = Counter()
    rescuable_gates = Counter()
    hit = 0
    gt_total = 0
    gt_frames = 0
    miss_detail = []
    snaps = [(t, g) for t, g in sorted(L.gt_snapshots().items()) if seg[0] - 0.45 <= t <= seg[1] + 0.45]
    for tg, glist in snaps:
        fr = min(frames, key=lambda f: abs(f["t"] - tg))
        if abs(fr["t"] - tg) > 0.45:
            continue
        gt_frames += 1
        gt_total += len(glist)
        view_tiles = Counter(str(r["tile"]) for r in fr["view"] if r["tile"])
        for g in glist:
            gt_tile = str(g["tile"])
            m = nearest(fr["view"], g["cx"], g["cy"])
            if m is not None and m["tile"] == gt_tile:
                hit += 1
                continue
            cand = nearest(fr["cands"], g["cx"], g["cy"])
            # 有没有「牌名正确却被挡」的轨迹（这就是补入能救的理论上限）
            good = [c for c in fr["cands"]
                    if c["tile"] == gt_tile and not c["in_view"] and within(c["box"], g["cx"], g["cy"], 60.0)]
            if good:
                gts = gate_of(good[0], g, fr)
                if gts not in ("z_wrong_name", "a_none", "a_row_only"):
                    miss["r_rescuable"] += 1
                    rescuable_gates[gts] += 1
                    miss_detail.append({"t": round(tg, 2), "tile": gt_tile, "gate": "r_rescuable",
                                        "inner": gts, "track_id": good[0]["track_id"],
                                        "hits": good[0]["hits"], "share": good[0]["share"]})
                    continue
            if view_tiles.get(gt_tile, 0) > 0:
                miss["n_named_elsewhere"] += 1      # 牌名在账本里有，只是这条的位置漂了
                continue
            gate = gate_of(cand, g, fr)
            miss[gate] += 1
            if gate not in ("a_none", "a_row_only"):
                miss_detail.append({"t": round(tg, 2), "tile": gt_tile, "gate": gate,
                                    "track_id": (cand or {}).get("track_id"), "hits": (cand or {}).get("hits"),
                                    "share": (cand or {}).get("share"), "state": (cand or {}).get("state"),
                                    "wrong_label": (cand or {}).get("tile")})
        # 被挡住的轨迹：按 GT 判定它是 TP 还是 FP
        used = set()
        for c in fr["cands"]:
            if c["in_view"] or not c["tile"] or c["tile"] == "?":
                continue
            j_hit = None
            for j, gg in enumerate(glist):
                if j in used or str(gg["tile"]) != c["tile"]:
                    continue
                if within(c["box"], gg["cx"], gg["cy"]):
                    j_hit = j
                    break
            if j_hit is not None:
                used.add(j_hit)
                blocked_tp[infer_gate(c)] += 1
            else:
                # 位置上没有同牌名真值：要么真值在那儿是别的牌（错名），要么那里根本没牌（幽灵）
                g_at = gt_at(glist, *center(c["box"]))
                blocked_fp["ghost_no_gt" if g_at is None else "wrong_tile_at_pos"] += 1
    out = {
        "gt_frames": gt_frames, "gt_total": gt_total, "hit_in_view": hit,
        "recall_view": round(hit / max(1, gt_total), 4),
        "miss_by_gate": {GATE_LABEL.get(k, k): v for k, v in sorted(miss.items(), key=lambda x: -x[1])},
        "miss_counts": dict(miss),
        "rescuable_by_inner_gate": dict(rescuable_gates),
        "blocked_tp_by_gate": dict(blocked_tp),
        "blocked_fp_kinds": dict(blocked_fp),
        "miss_detail": miss_detail[:80],
    }
    return out


def build_rescued(frames, **kw) -> list[tuple[float, list[dict]]]:
    """把补入准入门作用到每帧视图输出上，返回 L.eval_frames 需要的 (t, rows) 序列。"""
    return [(fr["t"], recover_missing_dead_rows(fr["view"], fr["cands"], now_t=fr["t"], **kw)) for fr in frames]


def _metrics(res: dict) -> dict:
    ch = res["churn"]
    return {"P": res["precision"], "R": res["recall"], "Top1": res["top1"],
            "removed": ch["removed_events"], "renamed": ch["renamed_at_pos_events"],
            "order_inv": ch["order_inversions"],
            "churn_total": ch["removed_events"] + ch["renamed_at_pos_events"] + ch["order_inversions"],
            "correct": res["correct"], "pred_rows": res["pred_rows"], "gt_rows": res["gt_rows"]}


def eval_view(frames, seg) -> dict:
    """不加 rescue 的基线（生产视图链输出）。"""
    return _metrics(L.eval_frames([(f["t"], f["view"]) for f in frames], seg))


def eval_pairs(pairs, seg) -> dict:
    """已构造好的 (t, rows) 序列（用于加 rescue 后评分）。"""
    return _metrics(L.eval_frames(pairs, seg))


GATE_SETS = {
    "f": ("f_dedup",),
    "f+i": ("f_dedup", "i_view"),
    "f+i+g": ("f_dedup", "i_view", "g_copies"),
    "all": ("b_unconfirmed", "c_pending", "f_dedup", "g_copies", "i_view"),
}


def grid_stage(data, frames_by_cache):
    """网格 ≤40 组，只用稠密+稀疏调参。"""
    base = {n: eval_view(f, CACHES[n][1]) for n, f in frames_by_cache.items()}
    for n in base:
        exp = EXPECTED[n]
        ok = abs(base[n]["P"] - exp["P"]) < 0.002 and abs(base[n]["R"] - exp["R"]) < 0.002
        print(f"[基线核对 {n}] P={base[n]['P']} R={base[n]['R']} Top1={base[n]['Top1']} churn={base[n]['removed']}/{base[n]['renamed']}/{base[n]['order_inv']}"
              f" {'OK' if ok else 'MISMATCH ' + str(exp)}", flush=True)
    combos = []
    for gname, gates in GATE_SETS.items():
        for mh in (1, 2, 3):
            combos.append({"gates": gname, "allow_gates": gates, "min_hits": mh,
                           "min_share": 0.6, "min_conf": 0.5, "max_misses": 8})
    for gname in ("f+i", "all"):
        for ms in (0.4, 0.8):
            for mc in (0.3, 0.7):
                combos.append({"gates": gname, "allow_gates": GATE_SETS[gname], "min_hits": 2,
                               "min_share": ms, "min_conf": mc, "max_misses": 8})
    combos.append({"gates": "f+i", "allow_gates": GATE_SETS["f+i"], "min_hits": 2,
                   "min_share": 0.6, "min_conf": 0.5, "max_misses": 3})
    combos.append({"gates": "f+i", "allow_gates": GATE_SETS["f+i"], "min_hits": 2,
                   "min_share": 0.6, "min_conf": 0.5, "max_misses": 99})
    combos.append({"gates": "all", "allow_gates": GATE_SETS["all"], "min_hits": 2,
                   "min_share": 0.6, "min_conf": 0.5, "max_misses": 99, "max_age_s": 3.0})
    combos.append({"gates": "all", "allow_gates": GATE_SETS["all"], "min_hits": 2,
                   "min_share": 0.6, "min_conf": 0.5, "max_misses": 8, "max_age_s": 6.0})
    assert len(combos) <= 40, f"网格超过 40 组: {len(combos)}"
    rows = []
    for cfg in combos:
        kw = {k: v for k, v in cfg.items() if k != "gates"}
        line = {"cfg": cfg, "caches": {}}
        for name, fr in frames_by_cache.items():
            got = eval_pairs(build_rescued(fr, **kw), CACHES[name][1])
            line["caches"][name] = {"got": got, "dP": round(got["P"] - base[name]["P"], 4),
                                    "dR": round(got["R"] - base[name]["R"], 4),
                                    "dChurn": got["churn_total"] - base[name]["churn_total"]}
        rows.append(line)
        ds = line["caches"].get("dense", {}).get("got", {})
        sp = line["caches"].get("sparse", {}).get("got", {})
        print(f"  gates={cfg['gates']:6s} hits={cfg['min_hits']} share={cfg['min_share']} conf={cfg['min_conf']} "
              f"miss<={cfg['max_misses']}{(' age=' + str(cfg.get('max_age_s'))) if cfg.get('max_age_s') else '':8s}"
              f" | dense P={ds.get('P')}({line['caches']['dense']['dP']:+}) R={ds.get('R')}({line['caches']['dense']['dR']:+}) "
              f"| sparse P={sp.get('P')}({line['caches']['sparse']['dP']:+}) R={sp.get('R')}({line['caches']['sparse']['dR']:+})", flush=True)
    data["grid"] = {"baseline": base, "combos": len(combos), "rows": rows}
    return base, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="attr")
    ap.add_argument("--out", default=str(LIVE / "d2_recall_rescue_results.json"))
    args = ap.parse_args()
    data = {}
    if Path(args.out).exists():
        try:
            data = json.loads(Path(args.out).read_text(encoding="utf-8"))
        except Exception:
            data = {}

    if args.stage in ("grid", "final"):
        frames_by_cache = {n: (replay(CACHES[n][0]) if n in ("dense", "sparse") else None)
                           for n in ("dense", "sparse")}
        frames_by_cache = {k: v for k, v in frames_by_cache.items() if v}
        print("\n===== 网格调参（稠密+稀疏） =====", flush=True)
        base, rows = grid_stage(data, frames_by_cache)
        feas = []
        for r in rows:
            d, s = r["caches"]["dense"], r["caches"]["sparse"]
            if s["got"]["R"] >= 0.72 and s["got"]["P"] >= 0.74 and d["got"]["R"] >= base["dense"]["R"] and d["got"]["P"] >= base["dense"]["P"] - 0.01:
                feas.append(r)
        best = max(rows, key=lambda r: r["caches"]["sparse"]["got"]["R"] + r["caches"]["dense"]["got"]["R"]
                   + 3 * r["caches"]["sparse"]["got"]["P"] + 3 * r["caches"]["dense"]["got"]["P"])
        data["grid_pass"] = {"feasible_count": len(feas), "best_by_score": best,
                            "target": "sparse R>=0.72 & P>=0.74, dense R 不降 & P 降幅<1pp"}
        print(f"\n  达到及格线的组合数 = {len(feas)}；综合最优组合 = {json.dumps(best['cfg'], ensure_ascii=False)}", flush=True)
        print(f"  其结果 dense P={best['caches']['dense']['got']['P']} R={best['caches']['dense']['got']['R']} / "
              f"sparse P={best['caches']['sparse']['got']['P']} R={best['caches']['sparse']['got']['R']}", flush=True)

    if args.stage == "final":
        cfg = data["grid_pass"]["best_by_score"]["cfg"]
        kw = {k: v for k, v in cfg.items() if k != "gates"}
        print("\n===== 留出段单次终验 =====", flush=True)
        frh = replay(CACHES["holdout"][0])
        bh = eval_view(frh, CACHES["holdout"][1])
        gh = eval_pairs(build_rescued(frh, **kw), CACHES["holdout"][1])
        ok = abs(bh["P"] - EXPECTED["holdout"]["P"]) < 0.002 and abs(bh["R"] - EXPECTED["holdout"]["R"]) < 0.002
        data["holdout_final"] = {
            "cfg": cfg, "baseline": bh, "got": gh, "baseline_check_ok": ok,
            "dP": round(gh["P"] - bh["P"], 4), "dR": round(gh["R"] - bh["R"], 4),
            "dChurn": gh["churn_total"] - bh["churn_total"],
        }
        print(f"  基线核对 {'OK' if ok else 'MISMATCH'}: P={bh['P']} R={bh['R']} Top1={bh['Top1']} churn={bh['removed']}/{bh['renamed']}/{bh['order_inv']}", flush=True)
        print(f"  加 rescue : P={gh['P']} (Δ{data['holdout_final']['dP']:+}) R={gh['R']} (Δ{data['holdout_final']['dR']:+}) "
              f"Top1={gh['Top1']} churn={gh['removed']}/{gh['renamed']}/{gh['order_inv']}", flush=True)
        Path(args.out).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", args.out, flush=True)
        return

    if args.stage == "attr":
        out = {}
        for name, (cache, seg) in CACHES.items():
            frames = replay(cache)
            a = attribute(frames, seg)
            out[name] = a
            print(f"\n===== {name} =====  GT帧={a['gt_frames']} GT牌={a['gt_total']} 视图命中={a['hit_in_view']} "
                  f"R_view={a['recall_view']}", flush=True)
            for lab, n in a["miss_by_gate"].items():
                print(f"   {lab:44s} {n:4d}", flush=True)
            print("   被挡轨迹中确为真牌(TP):", a["blocked_tp_by_gate"], flush=True)
            print("   被挡轨迹按GT无对应(FP类):", a["blocked_fp_kinds"], flush=True)
        data["attribution"] = out

    Path(args.out).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
