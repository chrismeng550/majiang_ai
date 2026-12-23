# -*- coding: utf-8 -*-
"""Step 5A-R2：v2.2 规则实验（多轨迹加权聚合 + bbox 距离 + 侧别先验），在真实帧轨迹上评估。

输入：outputs/pkg_step5/origin_tracks_raw.json（live_server._origin_tracks 真实帧结果）
输出：控制台 sweep；定稿参数再回写 mahjong/live_server.py。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mahjong.table_regions import SIDE_TO_PLAYER  # noqa: E402

OUT = ROOT / "outputs" / "pkg_step5"
DATA = json.loads((OUT / "origin_tracks_raw.json").read_text(encoding="utf-8"))


def vec_side(dx, dy, short_side=360.0, min_frac=0.035):
    if abs(dx) + abs(dy) < 1e-6:
        return ""
    if max(abs(dx), abs(dy)) >= min_frac * short_side:
        if abs(dx) >= abs(dy):
            return "right" if dx > 0 else "left"
        return "top" if dy < 0 else "bottom"
    return ""


def bbox_dist(b, tgt):
    tcx, tcy = tgt
    dx = max(b["x1"] - tcx, 0.0, tcx - b["x2"])
    dy = max(b["y1"] - tcy, 0.0, tcy - b["y2"])
    return math.hypot(dx, dy)


def geo_prior(b, P):
    w = {}
    e = set(b.get("edges") or [])
    area = float(b.get("area") or 0.0)
    bw = max(1.0, float(b.get("w") or 1.0))
    bh = max(1.0, float(b.get("h") or 1.0))
    ar = bw / bh
    nx, ny = float(b.get("nx") or 0.0), float(b.get("ny") or 0.0)
    # 跨边巨块（同时贴 bottom+top）：近景本人手臂（从底边横跨画面）
    if "bottom" in e and "top" in e and area >= P["span_area"]:
        w["bottom"] = P["w_span"]
        return w
    if "bottom" in e:
        if area >= P["big_area"]:
            w["bottom"] = P["w_big"]
        else:
            w["right"] = P["w_small_r"]
            w["bottom"] = P["w_small_b"]
    if "left" in e:
        w["left"] = w.get("left", 0.0) + P["w_left"]
    if "top" in e:
        if "left" in e:
            w["left"] = w.get("left", 0.0) + P["w_top_wide"]
        elif "right" in e and "bottom" not in e and area >= P["tr_area"]:
            # 顶+右巨块：本人从右下伸到上方的长臂（不是下家）
            w["bottom"] = w.get("bottom", 0.0) + P["w_tr"]
        elif "bottom" not in e and bw >= P["top_w"] and ar >= P["top_ar"]:
            w["left"] = w.get("left", 0.0) + P["w_top_wide"]
        else:
            w["top"] = w.get("top", 0.0) + P["w_top"]
    if "right" in e and "bottom" not in e:
        w["right"] = w.get("right", 0.0) + P["w_right"]
    if not e:
        dists = {"top": ny, "bottom": 1.0 - ny, "left": nx, "right": 1.0 - nx}
        s = min(dists, key=dists.get)
        w[s] = w.get(s, 0.0) + P["w_none"]
    return w


def track_votes(tr, k, P):
    votes = {}

    def add(p, w):
        if p and w > 0:
            votes[p] = votes.get(p, 0.0) + w

    n = len(tr)
    kk = tr[k]
    if k > 0:
        s0 = tr[0]
        add(SIDE_TO_PLAYER.get(vec_side(s0["cx"] - kk["cx"], s0["cy"] - kk["cy"]), ""), P["w_vec"])
    if k < n - 1:
        s1 = tr[-1]
        add(SIDE_TO_PLAYER.get(vec_side(s1["cx"] - kk["cx"], s1["cy"] - kk["cy"]), ""), P["w_vec"] * 0.85)
    for b in tr:
        wt = min(1.2, 0.5 + float(b["area"]) / 20000.0)
        for side, sw in geo_prior(b, P).items():
            add(SIDE_TO_PLAYER.get(side, ""), sw * wt * P["w_geo"])
    for b in (tr[0], tr[-1]):
        nx, ny = b["nx"], b["ny"]
        dists = {"top": ny, "bottom": 1.0 - ny, "left": nx, "right": 1.0 - nx}
        if ny > 0.55 and nx > 0.55:
            dists["bottom"] *= 0.6
        add(SIDE_TO_PLAYER.get(min(dists, key=dists.get), ""), P["w_pos"])
    return votes


def predict(tracks, tgt, P):
    cands = []
    for tr in tracks:
        if not tr:
            continue
        k = min(range(len(tr)), key=lambda i: bbox_dist(tr[i], tgt))
        bd = bbox_dist(tr[k], tgt)
        if bd > P["bd_max"]:
            continue
        amax = max(float(b["area"]) for b in tr)
        n = len(tr)
        sc = (min(amax, P["area_cap"]) ** P["area_pow"]) / (P["dist_c"] + bd) * (0.6 + 0.4 * min(1.0, n / 3.0))
        cands.append((sc, tr, k, bd, amax, n))
    if not cands:
        return {"player": "", "raw": 0.0, "amb": False, "share": 0.0, "n": 0, "k": 0, "bd": 0.0}
    cands.sort(key=lambda x: -x[0])
    votes = {}
    if P["mode"] == "single":
        sc, tr, k, bd, amax, n = cands[0]
        tv = track_votes(tr, k, P)
        tot = sum(tv.values()) or 1.0
        votes = {p: v / tot for p, v in tv.items()}
    else:
        tot_sc = sum(c[0] for c in cands[: P["topk"]])
        for sc, tr, k, bd, amax, n in cands[: P["topk"]]:
            tv = track_votes(tr, k, P)
            tvt = sum(tv.values())
            if tvt <= 0:
                continue
            w = (sc / tot_sc) if tot_sc > 0 else 0.0
            for p, v in tv.items():
                votes[p] = votes.get(p, 0.0) + w * v / tvt
        sc, tr, k, bd, amax, n = cands[0]
    if not votes:
        return {"player": "", "raw": 0.0, "amb": False, "share": 0.0, "n": n, "k": k, "bd": bd}
    total = sum(votes.values())
    ranked = sorted(votes.items(), key=lambda kv: -kv[1])
    player, top = ranked[0]
    second = float(ranked[1][1]) if len(ranked) >= 2 else 0.0
    share = top / total
    amb = bool(len(ranked) >= 2 and second >= P["amb_ratio"] * total)
    shape = 1.0 if (n >= 2 and 0 < k < n - 1) else P["shape_end"]
    sample_q = 1.0 if n >= 2 else P["sample_1"]
    raw = min(1.0, share * shape * sample_q)
    return {"player": player, "raw": round(raw, 3), "amb": amb, "share": round(share, 3),
            "n": n, "k": k, "bd": round(bd, 1), "votes": {p: round(v, 2) for p, v in votes.items()}}


def combine(pA, pB, P):
    rA, rB = pA["raw"], pB["raw"]
    uA = bool(pA["player"]) and not pA["amb"] and rA >= P["u_min"]
    uB = bool(pB["player"]) and not pB["amb"] and rB >= P["u_min"]
    if uA and uB and pA["player"] == pB["player"]:
        return pA["player"], min(1.0, 0.5 * (rA + rB) + P["agree_bonus"]), False, True
    if uA and uB:
        if rB >= P["veto"]:
            return "", 0.55 * max(rA, rB), True, False
        return pA["player"], rA * P["dis_scale"], False, False
    if uA:
        return pA["player"], rA * P["a_scale"], False, False
    if uB:
        return pB["player"], rB * P["b_scale"], False, False
    return "", 0.0, False, False


def evaluate(P):
    rows = []
    for eid, d in DATA.items():
        pA = predict(d["A"]["tracks"], d["A"]["tgt"], P)
        pB = predict(d["B"]["tracks"], d["B"]["tgt"], P)
        pl, raw, amb, agree = combine(pA, pB, P)
        rows.append((eid, d["true"], d["quality"], pl, raw, amb, agree, pA, pB))
    return rows


def score(rows, th):
    preds = [r for r in rows if r[3] and r[4] >= th and not r[5]]
    lab = [r for r in preds if r[1] != "unknown"]
    cor = sum(1 for r in lab if r[3] == r[1])
    unk = len(preds) - len(lab)
    return dict(pred=len(preds), cov=round(len(preds) / len(rows), 3), lab=len(lab), cor=cor,
                prec=round(cor / len(lab), 3) if lab else None, unk=unk,
                prec_cons=round(cor / len(preds), 3) if preds else None)


BASE = dict(mode="agg", topk=4, area_cap=60000.0, area_pow=0.5, dist_c=20.0, bd_max=180.0,
            span_area=60000.0, w_span=2.6, big_area=20000.0, w_big=2.4, w_small_r=0.8, w_small_b=0.6,
            w_left=1.3, w_top_wide=1.1, w_top=1.1, w_right=1.2, w_none=0.5, top_w=190.0, top_ar=1.3,
            tr_area=25000.0, w_tr=1.8, w_vec=1.0, w_geo=1.0, w_pos=0.35, amb_ratio=0.35,
            shape_end=0.8, sample_1=0.7, u_min=0.45, agree_bonus=0.15, veto=0.65,
            dis_scale=0.85, a_scale=0.9, b_scale=0.7)


def report(P, detail=False):
    rows = evaluate(P)
    for th in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
        print(" ", th, score(rows, th))
    if detail:
        for r in rows:
            if r[1] == "unknown":
                continue
            ok = "OK " if r[3] == r[1] else ("ERR" if r[3] else "---")
            print(f" {ok} {r[0]} gt={r[1]:>3} q={r[2]:>4} pred={r[3] or '-':>3} raw={r[4]:.2f} amb={int(r[5])} "
                  f"agree={int(r[6])} A={r[7]['player']}({r[7]['raw']}) B={r[8]['player']}({r[8]['raw']})")
    return rows


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--detail", action="store_true")
    args = ap.parse_args()
    print("v2.2 BASE sweep:")
    report(BASE, detail=args.detail)
