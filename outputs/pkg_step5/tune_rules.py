# -*- coding: utf-8 -*-
"""Step 5A-R2：在 origin_tracks_raw.json（真实帧 640 宽轨迹特征）上快速迭代 v2.1 规则参数。

不读视频、不改业务逻辑；定稿参数再回写到 mahjong/live_server.py 并用 eval_origin_calib.py 复验。
"""
from __future__ import annotations

import itertools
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


def geo_prior(b, P):
    w = {}
    e = set(b.get("edges") or [])
    area = float(b.get("area") or 0.0)
    bw = max(1.0, float(b.get("w") or 1.0))
    bh = max(1.0, float(b.get("h") or 1.0))
    ar = bw / bh
    nx, ny = float(b.get("nx") or 0.0), float(b.get("ny") or 0.0)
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


def predict(tracks, tgt, P):
    tcx, tcy = tgt
    cands = []
    for tr in tracks:
        if not tr:
            continue
        k = min(range(len(tr)), key=lambda i: tr[i]["dist"])
        dmin = float(tr[k]["dist"])
        amax = max(float(b["area"]) for b in tr)
        n = len(tr)
        score = (amax ** P["area_pow"]) / (P["dist_c"] + dmin) * (0.6 + 0.4 * min(1.0, n / 3.0))
        cands.append((score, tr, k, dmin, amax, n))
    if not cands:
        return {"player": "", "raw": 0.0, "amb": False, "share": 0.0, "n": 0, "k": 0}
    cands.sort(key=lambda x: -x[0])
    score, tr, k, dmin, amax, n = cands[0]
    votes = {}

    def add(p, w):
        if p and w > 0:
            votes[p] = votes.get(p, 0.0) + w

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
    if not votes:
        return {"player": "", "raw": 0.0, "amb": False, "share": 0.0, "n": n, "k": k}
    total = sum(votes.values())
    ranked = sorted(votes.items(), key=lambda kv: -kv[1])
    player, top = ranked[0]
    second = float(ranked[1][1]) if len(ranked) >= 2 else 0.0
    share = top / total
    amb = bool(len(ranked) >= 2 and second >= P["amb_ratio"] * total)
    shape = 1.0 if (n >= 2 and 0 < k < n - 1) else P["shape_end"]
    sample_q = 1.0 if n >= 2 else P["sample_1"]
    raw = min(1.0, share * shape * sample_q)
    return {"player": player, "raw": round(raw, 3), "amb": amb, "share": round(share, 3), "n": n, "k": k}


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
    return len(preds), len(preds) / len(rows), len(lab), cor, (cor / len(lab) if lab else 0.0)


BASE = dict(big_area=20000.0, w_big=2.2, w_small_r=0.8, w_small_b=0.6, w_left=1.3, w_top_wide=1.1,
            w_top=1.1, w_right=1.2, w_none=0.5, top_w=190.0, top_ar=1.3,
            area_pow=0.5, dist_c=20.0, w_vec=1.0, w_geo=1.0, w_pos=0.35, amb_ratio=0.35,
            shape_end=0.8, sample_1=0.7, u_min=0.45, agree_bonus=0.15, veto=0.65,
            dis_scale=0.85, a_scale=0.9, b_scale=0.7)

if __name__ == "__main__":
    rows = evaluate(BASE)
    print("BASE sweep:")
    for th in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
        print(" ", th, score(rows, th))
    print("detail:")
    for r in rows:
        if r[1] == "unknown":
            continue
        ok = "OK " if r[3] == r[1] else ("ERR" if r[3] else "---")
        print(f" {ok} {r[0]} gt={r[1]:>3} q={r[2]:>4} pred={r[3] or '-':>3} raw={r[4]:.2f} amb={int(r[5])} agree={int(r[6])} A={r[7]['player']}({r[7]['raw']}) B={r[8]['player']}({r[8]['raw']})")
