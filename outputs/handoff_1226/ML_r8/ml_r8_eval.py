# -*- coding: utf-8 -*-
"""ML R8 离线 A/B：稠密+稀疏双口径验证「陈旧错名连续高置信冲突替换」候选。

运行时 monkeypatch mem._observe，不改生产文件；不跑 1x，不碰 280-320 留出。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
HERE = ROOT / "outputs/handoff_1226/ML_r8"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "outputs/pkg_live"))

import dead_ledger_eval_lib as L  # noqa: E402
import ml_r8_forensics as F  # noqa: E402
from mahjong import ml_r8_stale_label_replace_cand as C  # noqa: E402

SEG = (40.0, 100.0)
CACHES = {"dense": "cache_dyn_40_100_s3_v5.pkl", "sparse": "cache_dyn_40_100_v5.pkl"}


def _evidence(tr, rows, use_raw_cls):
    tc = F.cc(tr.box)
    best, bd = None, 25.0
    for r in rows or ():
        d = math.hypot(F.cc(r["box"])[0] - tc[0], F.cc(r["box"])[1] - tc[1])
        if d <= bd:
            bd, best = d, r
    if best is None:
        return {}
    out = {"cls_tile": "", "cls_conf": 0.0,
           "det_tile": str(best.get("det_tile") or best.get("tile") or ""),
           "det_conf": float(best.get("det_conf") or best.get("conf") or 0.0)}
    if use_raw_cls or not best.get("cls_skipped"):
        out["cls_tile"] = str(best.get("cls_tile") or "")
        out["cls_conf"] = float(best.get("cls_conf") or 0.0)
    return out


def pick_pairs(frames):
    """按 L.eval_frames 的 GT 快照 + 45px 一对一贪心，返回 [(t, gt_tile, pred_tile), ...]。"""
    snaps = L.gt_snapshots()
    out = []
    for tg, glist in sorted(snaps.items()):
        if not (SEG[0] - L.TOL_S <= tg <= SEG[1] + L.TOL_S):
            continue
        ft, rows = min(frames, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > L.TOL_S:
            continue
        used = set()
        for p in rows:
            px, py = F.cc(p["box"])
            bj, bd = None, 45.0
            for j, g in enumerate(glist):
                if j in used:
                    continue
                d = math.hypot(px - float(g["cx"]), py - float(g["cy"]))
                if d <= bd:
                    bj, bd = j, d
            if bj is not None:
                used.add(bj)
                out.append((round(tg, 3), str(glist[bj]["tile"]), str(p["tile"])))
    return out


def pair_map(pairs):
    """按 (t, gt_tile, 同帧同牌序号) 对齐，避免基线/候选配对条数不同导致 zip 错位。"""
    seen = Counter(); out = {}
    for t, g, p in pairs:
        k = (t, g, seen[(t, g)]); seen[(t, g)] += 1
        out[k] = p
    return out


def stale_case_stats(frames, step):
    """复用取证归因，统计陈旧错名案例数与西/北风混淆对。"""
    snaps = L.gt_snapshots()
    cases = []
    for tg, glist in sorted(snaps.items()):
        if not (SEG[0] - 0.45 <= tg <= SEG[1] + 0.45):
            continue
        fr = min(frames, key=lambda f: abs(f["t"] - tg))
        if abs(fr["t"] - tg) > 0.45:
            continue
        view = fr["view"]
        used = set()
        for g in glist:
            gc = (float(g["cx"]), float(g["cy"]))
            gt_tile = str(g["tile"])
            bj, bd = None, 45.0
            for j, r in enumerate(view):
                if j in used:
                    continue
                d = math.hypot(F.cc(r["box"])[0] - gc[0], F.cc(r["box"])[1] - gc[1])
                if d <= bd:
                    bj, bd = j, d
            if bj is None:
                continue
            used.add(bj)
            vr = view[bj]
            if vr["tile"] == gt_tile or not vr["tile"] or gt_tile == "未知":
                continue
            tc = F.cc(vr["box"])
            own_dets = [d for d in fr["raw_dets"] if math.hypot(F.cc(d["box"])[0] - tc[0], F.cc(d["box"])[1] - tc[1]) <= 25.0]
            own_det = max(own_dets, key=lambda d: max(d["cls_conf"], d["conf"])) if own_dets else None
            gt_dets = [d for d in fr["raw_dets"]
                       if math.hypot(F.cc(d["box"])[0] - gc[0], F.cc(d["box"])[1] - gc[1]) <= 45.0
                       and (d["tile"] == gt_tile or d["cls_tile"] == gt_tile)]
            gt_det = max(gt_dets, key=lambda d: max(d["cls_conf"], d["conf"])) if gt_dets else None
            st = fr["tracks"].get(int(vr["track_id"])) if vr.get("track_id") is not None else None
            b = F.classify(st, own_det, gt_det, gt_tile)
            cases.append({"t": round(tg, 3), "gt": gt_tile, "label": vr["tile"], "bucket": b})
    stale = [c for c in cases if "错位" not in c["bucket"] and "均无正确证据" not in c["bucket"]]
    wind = Counter((c["gt"], c["label"]) for c in cases if {c["gt"], c["label"]} == {"西风", "北风"})
    return {
        "wrong_label_cases": len(cases),
        "stale_cases": len(stale),
        "buckets": dict(Counter(c["bucket"] for c in cases)),
        "west_north_pairs": {f"{k[0]}→{k[1]}": v for k, v in wind.items()},
        "cases": cases,
    }


def run_one(cache_name, cfg, enabled, use_raw_cls, base_pairs=None):
    stats = {"replaces": [], "blocked": Counter(), "reasons": Counter()}
    state = C.StaleReplaceState(cfg or {})
    on_observe = None
    if enabled:
        def on_observe(mem, tr, d, t, raw_rows):
            ev = _evidence(tr, raw_rows, use_raw_cls)
            dec = state.observe(tr, ev, t)
            stats["reasons"][dec.reason] += 1
            if dec.replace:
                old = str(tr.label or "")
                tr.label = dec.new_tile
                tr.label_source = "ml_r8_replace"
                tr.votes = {dec.new_tile: dec.conf}
                tr.conflict = False
                tr.label_conflict = None
                mem._add_fix(t, tr, old, "R8连续高置信分类冲突替换")
                stats["replaces"].append({
                    "t": round(float(t), 3), "tid": int(tr.track_id),
                    "from": old, "to": dec.new_tile, "conf": dec.conf,
                    "streak": dec.streak, "reason": dec.reason,
                })
            elif dec.note_conflict:
                stats["blocked"][dec.reason] += 1
    frames = F.replay(cache_name, on_observe=on_observe)
    view_frames = [(f["t"], f["view"]) for f in frames]
    m = L.eval_frames(view_frames, SEG)
    sc = stale_case_stats(frames, 0.3)
    pairs = pick_pairs(view_frames)
    fixed = broken = 0
    if base_pairs is not None:
        bm, cm = pair_map(base_pairs), pair_map(pairs)
        for k, bp in bm.items():
            if k not in cm:
                continue
            cp = cm[k]; g = k[1]
            if bp != g and cp == g:
                fixed += 1
            elif bp == g and cp != g:
                broken += 1
    ch = m["churn"]
    return {
        "metrics": {"P": m["precision"], "R": m["recall"], "Top1": m["top1"],
                    "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]],
                    "correct": m["correct"], "pred_rows": m["pred_rows"], "gt_rows": m["gt_rows"]},
        "stale": sc, "fixed": fixed, "broken": broken,
        "hook": {"replaces": stats["replaces"], "n_replaces": len(stats["replaces"]),
                 "blocked": dict(stats["blocked"]), "reasons": dict(stats["reasons"])},
        "pairs": pairs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--enabled", action="store_true")
    ap.add_argument("--raw-cls", action="store_true")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = json.loads(args.cfg)
    result = {"tag": args.tag, "enabled": args.enabled, "use_raw_cls": args.raw_cls, "cfg": cfg, "caches": {}}
    for name, cache in CACHES.items():
        base = None
        if args.enabled and name == "dense":
            # 基线配对用于 fixed/broken（同一缓存内独立复算）
            pass
        r = run_one(cache, cfg, args.enabled, args.raw_cls, None)
        result["caches"][name] = r
        m = r["metrics"]
        print(f"[{args.tag}/{name}] P={m['P']} R={m['R']} Top1={m['Top1']} churn={m['churn']} "
              f"stale={r['stale']['stale_cases']} wrong={r['stale']['wrong_label_cases']} "
              f"west_north={r['stale']['west_north_pairs']} replaces={r['hook']['n_replaces']}", flush=True)
    # 统一计算 fixed/broken（与 baseline 同缓存同配对顺序）
    base_res = json.loads((HERE / "ml_r8_ab_baseline.json").read_text(encoding="utf-8")) if (HERE / "ml_r8_ab_baseline.json").exists() else None
    if args.enabled and base_res is not None:
        for name in CACHES:
            bp = base_res["caches"][name]["pairs"]
            cp = result["caches"][name]["pairs"]
            fx = br = 0
            bmap, cmap = pair_map(bp), pair_map(cp)
            for k, b in bmap.items():
                if k not in cmap: continue
                c = cmap[k]; g = k[1]
                if b != g and c == g: fx += 1
                elif b == g and c != g: br += 1
            result["caches"][name]["fixed"] = fx
            result["caches"][name]["broken"] = br
            print(f"  vs baseline [{name}]: fixed={fx} broken={br}", flush=True)
    out = Path(args.out) if args.out else HERE / f"ml_r8_ab_{args.tag}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
