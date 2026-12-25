# -*- coding: utf-8 -*-
"""DD（P1.1）：`_dedup_history_positions` 漏口归因复核 + 合并资格候选离线验证。

阶段：
  --stage attr   桶优先级修正版归因（先判 dedup，再判 wrong_name/drift/其它），稠密+稀疏
  --stage ab     monkeypatch 替换合并判定后的 P/R/Top1/churn/重现 网格，稠密+稀疏
  --stage final  参数定稿后在留出段跑唯一一次终验

只读 pkl 缓存做纯 Python 回放：不加载 ONNX、不跑 1x、不改任何生产文件。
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
from mahjong.dd_merge_policy_cand import dedup_by_policy, merge_allowed, pair_geometry  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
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
DEDUP_LOG: list[dict] = []          # 每次 policy 合并的明细（reason 统计用）


def center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def within(box, cx, cy, px=MATCH_PX):
    if not box or len(box) < 4:
        return False
    x, y = center(box)
    return abs(x - cx) <= px and abs(y - cy) <= px


def nearest(items, cx, cy, px=MATCH_PX):
    best, bd = None, px * 1.4143
    for it in items:
        b = it.get("box")
        if not b or len(b) < 4:
            continue
        d = math.hypot(center(b)[0] - cx, center(b)[1] - cy)
        if d <= bd:
            bd, best = d, it
    return best


def tr_dict(mem, tr, gone_ids):
    try:
        _lab, share, _tot = mem._top(tr)
    except Exception:
        share = 0.0
    return {
        "track_id": int(tr.track_id), "label": str(tr.label or _lab_or_empty(mem, tr) or ""),
        "label_raw": str(tr.label or ""),
        "box": [float(v) for v in (tr.box or [0, 0, 1, 1])],
        "misses": int(tr.misses), "state": str(tr.state or ""), "first_t": float(tr.first_t),
        "last_t": float(getattr(tr, "last_t", 0.0) or 0.0), "seq": int(tr.seq), "hits": int(tr.hits),
        "share": round(float(share), 4), "user_fixed": bool(tr.user_fixed),
        "mark_key": getattr(tr, "mark_key", None) is not None, "event_frozen": bool(getattr(tr, "event_frozen", False)),
        "collision": bool(tr.collision), "moving": bool(getattr(tr, "moving", False)),
        "gone": int(tr.track_id) in gone_ids,
        "confirmed": bool(tr.confirmed), "pending_association": bool(tr.pending_association),
        "in_history": None, "in_chain": None, "copies_drop": None, "dedup_drop": None,
        "in_hr": None, "in_view": None, "predeal": None, "meld_id": tr.meld_id,
        "zone_source": str(getattr(tr, "zone_source", "") or ""),
        "claimed": bool(tr.claimed), "hidden": bool(tr.hidden), "retracted": bool(getattr(tr, "retracted", False)),
    }


def _lab_or_empty(mem, tr):
    try:
        return mem._top(tr)[0]
    except Exception:
        return ""


def policy_dedup(mem, kept, params):
    """用候选策略替换生产的同名合并判定（只影响 history_rows 输出）。"""
    gone_ids = {tr.track_id for tr in mem._gone}
    dicts = [tr_dict(mem, tr, gone_ids) for tr in kept]
    _kept_dicts, dropped = dedup_by_policy(dicts, enabled=True, **params)
    if dropped:
        DEDUP_LOG.extend(dropped)
    keep_ids = {d["track_id"] for d in _kept_dicts}
    return [tr for tr in kept if tr.track_id in keep_ids]


def replay(name, seg, mode="production", params=None, capture=False):
    """生产同参回放；mode=production 用原方法，mode=policy 用候选判定。"""
    DEDUP_LOG.clear()
    items = pickle.loads((LIVE / name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda b: meld_zone_of_box(b, 1920, 1080),
    )
    if mode == "policy":
        mem._dedup_history_positions = lambda kept, _m=mem, _p=dict(params or {}): policy_dedup(_m, kept, _p)
    frames, snaps = [], []
    for it in items:
        t = float(it["t"])
        rows, hand, motion = it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)

        hr = mem.history_rows()
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        v = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
        v = filter_dead_history_rows(v, hide_occluded=True)
        v = _filter_hand_band_history(v, [], 1920, 1080)
        v = apply_fp_filter(v, now_t=t, tracks=all_tr)
        view = [{"tile": str(r.get("tile") or ""), "box": list(r.get("box") or []), "track_id": r.get("track_id")}
                for r in v]
        frames.append((t, view))

        if capture:
            hist_ids = {tr.track_id for tr in mem._history()}
            chain = [tr for tr in mem._chain() if not tr.hidden and not tr.claimed]
            chain_ids = {tr.track_id for tr in chain}
            by_tile = defaultdict(list)
            for tr in chain:
                if tr.label:
                    by_tile[str(tr.label)].append(tr)
            copies_drop = set()
            for tile, group in by_tile.items():
                limit = mem.copies_of(tile)
                if len(group) <= limit:
                    continue
                ranked = sorted(group, key=lambda tr: (bool(tr.user_fixed or tr.mark_key is not None),
                                                       round(float(mem._top(tr)[1]), 4), -int(tr.seq)), reverse=True)
                copies_drop |= {tr.track_id for tr in ranked[limit:]}
            pre = [tr for tr in chain if tr.track_id not in copies_drop]
            post = mem._dedup_history_positions(pre) if getattr(mem, "hist_dedup", False) else pre
            dedup_drop = {tr.track_id for tr in pre} - {tr.track_id for tr in post}
            hr_ids = {r.get("track_id") for r in hr}
            cands = []
            for tr in all_tr:
                d = tr_dict(mem, tr, {x.track_id for x in mem._gone})
                d.update({
                    "in_history": tr.track_id in hist_ids, "in_chain": tr.track_id in chain_ids,
                    "copies_drop": tr.track_id in copies_drop, "dedup_drop": tr.track_id in dedup_drop,
                    "in_hr": tr.track_id in hr_ids, "in_view": any(c["track_id"] == tr.track_id for c in view),
                    "predeal": bool(tr.predeal) or bool(mem._is_predeal(tr)),
                })
                cands.append(d)
            snaps.append({"t": t, "view": view, "cands": cands, "dedup_merged": sorted(dedup_drop),
                          "input_rows": [{"tile": str(r.get("tile") or ""), "box": list(r.get("box") or [])} for r in rows]})
    return frames, snaps, dict(Counter(x["reason"] for x in DEDUP_LOG))


def reappear_3s(frames):
    """同 track_id 在视图里消失后 3s 内又出现的次数（条目闪进闪出）。"""
    seen = defaultdict(list)
    for t, view in frames:
        for r in view:
            if r.get("track_id") is not None:
                seen[int(r["track_id"])].append(t)
    n = 0
    for times in seen.values():
        times = sorted(set(round(x, 3) for x in times))
        for a, b in zip(times, times[1:]):
            if 0.25 <= (b - a) <= 3.0:
                n += 1
    return n


def metrics(res):
    return {"P": res["precision"], "R": res["recall"], "Top1": res["top1"],
            "churn": [res["churn"]["removed_events"], res["churn"]["renamed_at_pos_events"],
                      res["churn"]["order_inversions"]],
            "correct": res["correct"], "pred_rows": res["pred_rows"], "gt_rows": res["gt_rows"]}


def base_view(name, seg):
    fr, _, _ = replay(name, seg, mode="production")
    m = metrics(L.eval_frames(fr, seg))
    m["reappear_3s"] = reappear_3s(fr)
    return m, fr


# ---------------------------------------------------------------- 归因（桶优先级修正）
def _attr(snaps, seg, label_field="label"):
    """漏口归因：先判 dedup，再判 wrong_name / drift / 其它。label_field 控制牌名口径。"""
    miss, detail = Counter(), []
    hit = gt_total = gt_frames = 0
    snaps_t = [(t, g) for t, g in sorted(L.gt_snapshots().items()) if seg[0] - 0.45 <= t <= seg[1] + 0.45]
    for tg, glist in snaps_t:
        fr = min(snaps, key=lambda f: abs(f["t"] - tg))
        if abs(fr["t"] - tg) > 0.45:
            continue
        gt_frames += 1
        gt_total += len(glist)
        view_tiles = Counter(str(r["tile"]) for r in fr["view"] if r["tile"])
        for g in glist:
            gt = str(g["tile"])
            m = nearest(fr["view"], g["cx"], g["cy"])
            if m is not None and m["tile"] == gt:
                hit += 1
                continue
            good = [c for c in fr["cands"] if c[label_field] == gt and not c["in_view"]
                    and within(c["box"], g["cx"], g["cy"], 60.0)]
            # 1) 先判 dedup
            ddrop = [c for c in good if c["dedup_drop"]]
            if ddrop:
                c = ddrop[0]
                keeper = min((k for k in fr["cands"] if k[label_field] == gt and k["in_view"] and not k["dedup_drop"]
                              and not k["copies_drop"]),
                             key=lambda k: pair_geometry(c, k)[0], default=None)
                kind, would = "unknown", None
                if keeper is not None:
                    dist, iou = pair_geometry(c, keeper)
                    would, why = merge_allowed(c, keeper)
                    stale_c = c["state"] == "OCCLUDED" or c["misses"] >= 3 or c["gone"]
                    stale_k = keeper["state"] == "OCCLUDED" or keeper["misses"] >= 3 or keeper["gone"]
                    kind = ("both_active" if not (stale_c or stale_k)
                            else "both_stale" if (stale_c and stale_k) else "successor")
                    detail.append({"t": round(tg, 2), "tile": gt, "gate": "f_dedup", "kind": kind,
                                   "would_merge": would, "why": why, "tid": c["track_id"],
                                   "keeper": keeper["track_id"], "dist": round(dist, 3), "iou": round(iou, 3),
                                   "misses": c["misses"], "keeper_misses": keeper["misses"],
                                   "hits": c["hits"], "share": c["share"]})
                else:
                    detail.append({"t": round(tg, 2), "tile": gt, "gate": "f_dedup", "kind": "no_keeper",
                                   "tid": c["track_id"], "misses": c["misses"], "hits": c["hits"]})
                miss["f_dedup"] += 1
                continue
            if any(c["copies_drop"] for c in good):
                miss["g_copies"] += 1
                continue
            if any(c["claimed"] or c["hidden"] or c["retracted"] for c in good):
                miss["h_flag"] += 1
                continue
            if any(c["pending_association"] for c in good):
                miss["c_pending"] += 1
                continue
            # 2) 牌名已在账本别处（位置漂移）
            if view_tiles.get(gt, 0) > 0:
                miss["n_named_elsewhere"] += 1
                continue
            # 3) 同位置有轨迹但牌名错
            cand = nearest(fr["cands"], g["cx"], g["cy"])
            if cand is not None and cand[label_field] and cand[label_field] != gt:
                miss["z_wrong_name"] += 1
                detail.append({"t": round(tg, 2), "tile": gt, "gate": "z_wrong_name", "tid": cand["track_id"],
                               "wrong_label": cand["label"], "misses": cand["misses"], "state": cand["state"]})
                continue
            # 4) 其它门槛 / 无轨迹
            if good:
                c = good[0]
                gate = ("b_unconfirmed" if (not c["in_history"] or not c["confirmed"] or c["state"] == TENTATIVE)
                        else "e_predeal" if c["predeal"]
                        else "d_meld" if (c["meld_id"] is not None or c["zone_source"] == "meld_zone")
                        else "i_view" if (c["in_hr"] and not c["in_view"]) else "y_other")
                miss[gate] += 1
                continue
            ir = nearest(fr["input_rows"], g["cx"], g["cy"])
            miss["a_row_only" if (ir is not None and ir["tile"] == gt) else "a_none"] += 1
    total_miss = gt_total - hit
    kinds = Counter(x.get("kind") for x in detail if x["gate"] == "f_dedup")
    would_keep = sum(1 for x in detail if x["gate"] == "f_dedup" and x.get("would_merge") is False)
    return {"gt_frames": gt_frames, "gt_total": gt_total, "hit_in_view": hit,
            "recall_view": round(hit / max(1, gt_total), 4), "miss_total": total_miss,
            "miss_counts": dict(miss.most_common()),
            "miss_share": {k: round(v / max(1, total_miss), 4) for k, v in miss.items() if k == "f_dedup"},
            "dedup_kinds": dict(kinds), "dedup_would_be_refused": would_keep,
            "detail": detail[:120]}


def attribute(snaps, seg, name):
    """两套牌名口径各跑一次：`label`（= `tr.label or 投票`，与 history_rows 出牌名一致）与 `label_raw`（仅 `tr.label`）。"""
    main = _attr(snaps, seg, "label")
    strict = _attr(snaps, seg, "label_raw")
    main["miss_counts_strict"] = strict["miss_counts"]
    main["dedup_kinds_strict"] = strict["dedup_kinds"]
    main["dedup_would_be_refused_strict"] = strict["dedup_would_be_refused"]
    return main


def stage_attr():
    out = {}
    for n, (fn, seg) in CACHES.items():
        if n == "holdout":
            continue
        _, snaps, _ = replay(fn, seg, mode="production", capture=True)
        out[n] = attribute(snaps, seg, n)
        mc = out[n]["miss_counts"]
        print(f"[{n}] GT={out[n]['gt_total']} 命中={out[n]['hit_in_view']} 漏口={out[n]['miss_total']}")
        print("     修正后归因:", json.dumps(mc, ensure_ascii=False))
        print(f"     f_dedup 占漏口 {out[n]['miss_share'].get('f_dedup', 0):.1%} 类型={out[n]['dedup_kinds']} "
              f"新策略会拒绝合并={out[n]['dedup_would_be_refused']}")
        print(f"     仅 tr.label 口径: {json.dumps(out[n]['miss_counts_strict'], ensure_ascii=False)} "
              f"f_dedup={out[n]['miss_counts_strict'].get('f_dedup', 0)} 类型={out[n]['dedup_kinds_strict']}")
        merged = sum(len(f["dedup_merged"]) for f in snaps)
        print(f"     全片 dedup 合并轨迹数(逐帧累计)={merged}")
    return out


# ---------------------------------------------------------------- A/B 网格
GRID = [
    ("production(基线)", None),
    ("P1 默认 接续3帧/双框0.35", {}),
    ("P2 接续2帧", {"successor_min_misses": 2}),
    ("P3 接续4帧", {"successor_min_misses": 4}),
    ("P4 双框0.50", {"double_max_dist_tiles": 0.5}),
    ("P5 双框0.25", {"double_max_dist_tiles": 0.25}),
    ("P6 放宽窗0.90", {"stale_dist": 0.90}),
    ("P7 不要求后继时序", {"require_successor_order": False}),
    ("P8 接续5帧+双框0.40", {"successor_min_misses": 5, "double_max_dist_tiles": 0.4}),
    # 证据门：两条都活跃时，只有双方 hits/份额都够硬才当成「两张真牌」，弱的一方仍按重复/幽灵合并
    ("P9 证据门hits>=8", {"active_min_hits": 8}),
    ("P10 hits>=8+share>=.6", {"active_min_hits": 8, "active_min_share": 0.6}),
    ("P11 hits>=15+share>=.7", {"active_min_hits": 15, "active_min_share": 0.7}),
    ("P12 hits>=8+不要求时序", {"active_min_hits": 8, "require_successor_order": False}),
    ("P13 hits>=8+share>=.6+不限时序", {"active_min_hits": 8, "active_min_share": 0.6,
                                    "require_successor_order": False}),
    ("P14 hits>=20+share>=.6+不限时序", {"active_min_hits": 20, "active_min_share": 0.6,
                                     "require_successor_order": False}),
]


def stage_ab(bases):
    res = {}
    for label, params in GRID:
        row = {"name": label, "caches": {}}
        for n, (fn, seg) in CACHES.items():
            if n == "holdout":
                continue
            if params is None:
                m = dict(bases[n])
            else:
                fr, _, rstat = replay(fn, seg, mode="policy", params=params)
                m = metrics(L.eval_frames(fr, seg))
                m["reappear_3s"] = reappear_3s(fr)
                m["merge_reasons"] = rstat
                m["merged_total"] = sum(rstat.values())
            b = bases[n]
            m.update({"dP": round(m["P"] - b["P"], 4), "dR": round(m["R"] - b["R"], 4),
                      "dReappear": m["reappear_3s"] - b["reappear_3s"]})
            row["caches"][n] = m
            print(f"  {label:24s} [{n}] P={m['P']}({m['dP']:+}) R={m['R']}({m['dR']:+}) Top1={m['Top1']} "
                  f"churn={m['churn']} 重现3s={m['reappear_3s']}({m['dReappear']:+})"
                  + (f" 合并{m['merged_total']}" if "merged_total" in m else ""))
        res[label] = row
        print()
    return res


def stage_final(bases, params):
    """留出段唯一一次终验：基线（生产原方法）与候选各跑一遍，同一进程内完成，不参与任何调参。"""
    fn, seg = CACHES["holdout"]
    fr0, snaps0, _ = replay(fn, seg, mode="production", capture=True)
    m0 = metrics(L.eval_frames(fr0, seg))
    m0["reappear_3s"] = reappear_3s(fr0)
    m0["attr"] = _attr(snaps0, seg, "label")
    fr1, _, rstat = replay(fn, seg, mode="policy", params=params)
    m1 = metrics(L.eval_frames(fr1, seg))
    m1["reappear_3s"] = reappear_3s(fr1)
    m1["merge_reasons"] = rstat
    m1["merged_total"] = sum(rstat.values())
    m1.update({"dP": round(m1["P"] - m0["P"], 4), "dR": round(m1["R"] - m0["R"], 4),
               "dReappear": m1["reappear_3s"] - m0["reappear_3s"]})
    print(f"  [holdout] 基线 P={m0['P']} R={m0['R']} Top1={m0['Top1']} churn={m0['churn']} 重现3s={m0['reappear_3s']} "
          f"correct/pred/gt={m0['correct']}/{m0['pred_rows']}/{m0['gt_rows']}")
    print(f"  [holdout] 候选 P={m1['P']}({m1['dP']:+}) R={m1['R']}({m1['dR']:+}) Top1={m1['Top1']} churn={m1['churn']} "
          f"重现3s={m1['reappear_3s']}({m1['dReappear']:+}) 合并{m1['merged_total']}")
    print(f"  [holdout] 基线归因 {json.dumps(m0['attr']['miss_counts'], ensure_ascii=False)}")
    ok = (m1["dP"] >= -0.002 and m1["dR"] >= -0.002
          and all(b <= a for a, b in zip(m1["churn"], m0["churn"])) and m1["dReappear"] <= 0)
    print(f"  [holdout] 全面不劣判定: {'PASS → 可建议上线' if ok else 'FAIL → 不建议上线'}")
    return {"baseline": m0, "candidate": m1, "params": params, "all_not_worse": bool(ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["attr", "ab", "final", "all"])
    ap.add_argument("--final-params", default="{}", help="留出终验用的候选参数 JSON")
    ap.add_argument("--final-variant", default="", help="留出终验用的网格档位名（从 GRID 取参数，优先于 --final-params）")
    args = ap.parse_args()
    p = LIVE / "dd_merge_results.json"
    out = {}
    if p.exists():                     # 合并已有结果，分阶段跑不丢数据
        try:
            out = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            out = {}
    if args.stage in ("ab", "all"):
        print("=== 基线自检（生产原方法逐位复现交接表） ===")
        bases = {}
        for n, (fn, seg) in CACHES.items():
            if n == "holdout":
                continue
            m, _ = base_view(fn, seg)
            okP = abs(m["P"] - EXPECTED[n]["P"]) < 0.002
            okR = abs(m["R"] - EXPECTED[n]["R"]) < 0.002
            print(f"  [{n}] P={m['P']} R={m['R']} Top1={m['Top1']} churn={m['churn']} 重现3s={m['reappear_3s']} "
                  f"correct/pred/gt={m['correct']}/{m['pred_rows']}/{m['gt_rows']} 基线核对 {'OK' if okP and okR else 'FAIL'}")
            bases[n] = m
        out["baseline"] = bases
    else:
        bases = out.get("baseline", {})
    if args.stage in ("attr", "all"):
        print("\n=== 4.1 桶优先级修正归因（先判 dedup） ===")
        out["attr"] = stage_attr()
    if args.stage in ("ab", "all"):
        print("=== 4.2 P1.1 合并资格候选 A/B（monkeypatch，稠密+稀疏） ===")
        out["ab"] = stage_ab(bases)
    if args.stage in ("final", "all") and out.get("ab"):
        fp = json.loads(args.final_params)
        if args.final_variant:
            hit = [p for nm, p in GRID if nm == args.final_variant]
            if not hit:
                raise SystemExit("未知档位名：" + args.final_variant)
            fp = dict(hit[0] or {})
        print(f"=== 留出段唯一一次终验 档位={args.final_variant or '(inline)'} "
              f"params={json.dumps(fp, ensure_ascii=False)} ===")
        out["final"] = stage_final(bases, fp)
        out["final"]["variant"] = args.final_variant
    p = LIVE / "dd_merge_results.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", p)


if __name__ == "__main__":
    main()
