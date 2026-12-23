# -*- coding: utf-8 -*-
"""Step 5A-R2：手来向 v2.1 校准原型（离线，仅用于评测与调参；最终实现移植到 mahjong/live_server.py）。

在 origin_gt.jsonl 上：
  * 预读视频帧（640 宽，与在线 recent_frames 一致）并缓存为 JPEG 字节，加速多轮实验；
  * 逐事件提取「运动肤色块」样本（bbox/面积/是否贴画面边缘）；
  * 试验不同规则组合（边缘归属侧别先验 / 向量方向 / 形状门槛 / 多窗口投票 / 置信度映射）；
  * 输出 precision / coverage / 分箱校准。
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from mahjong.table_regions import SIDE_TO_PLAYER, skin_mask  # noqa: E402
from mahjong.video import VideoFrameReader  # noqa: E402

OUT = ROOT / "outputs" / "pkg_step5"
VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
OFFS = (-0.45, -0.35, -0.3, -0.15, 0.0, 0.15, 0.3, 0.35, 0.45, 0.6)
MIN_AREA_FRAC = 0.0006


def load_gt():
    return [json.loads(l) for l in (OUT / "origin_gt.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def build_cache(force=False):
    path = OUT / "origin_frames_cache.pkl"
    if path.exists() and not force:
        return pickle.loads(path.read_bytes())
    gt = load_gt()
    reader = VideoFrameReader(str(VIDEO))
    cache = {}
    try:
        for r in gt:
            for off in OFFS:
                tt = round(float(r["t"]) + off, 2)
                if tt in cache:
                    continue
                try:
                    f = reader.read_at(tt)
                except Exception:
                    f = None
                if f is None:
                    cache[tt] = None
                    continue
                h, w = f.shape[:2]
                f = cv2.resize(f, (640, max(1, int(round(h * 640.0 / w)))), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", f, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                cache[tt] = buf.tobytes() if ok else None
    finally:
        reader.close()
    path.write_bytes(pickle.dumps(cache, protocol=4))
    return cache


def decode(cache, tt):
    raw = cache.get(round(tt, 2))
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def blobs_for_window(cache, t, offs, tile_box_1920):
    """返回每帧 (tt, blobs)，blob = dict(cx,cy,x1,y1,x2,y2,area,dist,edges)。"""
    w = 640.0
    h = 360.0
    s = w / 1920.0
    tcx = (tile_box_1920[0] + tile_box_1920[2]) / 2.0 * s
    tcy = (tile_box_1920[1] + tile_box_1920[3]) / 2.0 * s
    diag = math.hypot(w, h)
    out = []
    prev = None
    for off in offs:
        tt = round(t + off, 2)
        f = decode(cache, tt)
        if f is None:
            continue
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        mask = skin_mask(f)
        moving = np.zeros_like(mask)
        if prev is not None:
            diff = cv2.absdiff(gray, prev)
            _, mv = cv2.threshold(diff, 12, 255, cv2.THRESH_BINARY)
            moving = cv2.bitwise_and(mask, mv)
            moving = cv2.dilate(moving, np.ones((5, 5), np.uint8), iterations=1)
        prev = gray
        cs, _ = cv2.findContours(moving, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs = []
        for c in cs:
            a = float(cv2.contourArea(c))
            if a < MIN_AREA_FRAC * w * h:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            cx, cy = x + bw / 2.0, y + bh / 2.0
            dist = math.hypot(cx - tcx, cy - tcy)
            if dist > 0.75 * diag:
                continue
            edges = []
            if y + bh >= h - 3:
                edges.append("bottom")
            if x <= 3:
                edges.append("left")
            if y <= 3:
                edges.append("top")
            if x + bw >= w - 3:
                edges.append("right")
            blobs.append({
                "cx": cx, "cy": cy, "x1": x, "y1": y, "x2": x + bw, "y2": y + bh,
                "area": a, "dist": dist, "edges": edges,
                "nx": cx / w, "ny": cy / h, "w": bw, "h": bh,
            })
        out.append((tt, blobs))
    return out, (tcx, tcy)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    c = build_cache(force=args.force)
    print("frames cached:", len(c))


# ---------------- 轨迹聚类与规则实验 ----------------
def tracks_for_window(cache, t, offs, box, link_px=48.0):
    """按帧提取全部运动肤色块，跨帧最近邻聚类成轨迹。返回 (tracks, tgt)。"""
    out, (tcx, tcy) = blobs_for_window(cache, t, offs, box)
    tracks = []
    active = []
    for tt, blobs in out:
        used = set()
        new_active = []
        for tr in active:
            last = tr[-1]
            best, bd = None, link_px
            for i, b in enumerate(blobs):
                if i in used:
                    continue
                d = math.hypot(b["cx"] - last["cx"], b["cy"] - last["cy"])
                if d < bd:
                    best, bd = b, d
            if best is not None:
                used.add(blobs.index(best))
                tr.append(dict(best, t=tt))
                new_active.append(tr)
            else:
                tracks.append(tr)
        for i, b in enumerate(blobs):
            if i in used:
                continue
            tr = [dict(b, t=tt)]
            new_active.append(tr)
        active = new_active
    tracks.extend(active)
    return tracks, (tcx, tcy)


def edge_side(b):
    """blob 贴哪条画面边：bottom > left > top > right（第一视角：底边=我）。"""
    e = b.get("edges") or []
    for s in ("bottom", "left", "top", "right"):
        if s in e:
            return s
    return ""


def side_to_player(side):
    return {"bottom": "我", "left": "上家", "top": "对家", "right": "下家"}.get(side, "")


def vec_side(dx, dy, short_side=360.0, min_frac=0.035):
    if abs(dx) + abs(dy) < 1e-6:
        return ""
    if max(abs(dx), abs(dy)) >= min_frac * short_side:
        if abs(dx) >= abs(dy):
            return "right" if dx > 0 else "left"
        return "top" if dy < 0 else "bottom"
    return ""


def predict_window(tracks, tgt, rule="edge"):
    """从轨迹集合选「放牌手」并给出 player/score/features。"""
    tcx, tcy = tgt
    cands = []
    for tr in tracks:
        if not tr:
            continue
        # 轨迹里离目标最近的样本
        k = min(range(len(tr)), key=lambda i: tr[i]["dist"])
        dmin = tr[k]["dist"]
        amax = max(b["area"] for b in tr)
        n = len(tr)
        # 轨迹权重：越近、越大、样本越多越可信
        score = (amax ** 0.5) / (20.0 + dmin) * (0.6 + 0.4 * min(1.0, n / 3.0))
        cands.append((score, tr, k, dmin, amax, n))
    if not cands:
        return {"player": "", "score": 0.0, "n": 0}
    cands.sort(key=lambda x: -x[0])
    score, tr, k, dmin, amax, n = cands[0]
    votes = {}

    def add(p, w):
        if p and w > 0:
            votes[p] = votes.get(p, 0.0) + w

    # 1) 向量票（放置时刻→更早 / 更晚样本）
    kk = tr[k]
    if k > 0:
        s0 = tr[0]
        add(side_to_player(vec_side(s0["cx"] - kk["cx"], s0["cy"] - kk["cy"])), 1.0)
    if k < n - 1:
        s1 = tr[-1]
        add(side_to_player(vec_side(s1["cx"] - kk["cx"], s1["cy"] - kk["cy"])), 0.85)
    # 2) 边缘归属票（贴边）
    edge_w = 1.2 if rule in ("edge", "edge+vec") else 0.0
    if edge_w > 0:
        for b in tr:
            es = edge_side(b)
            if es:
                add(side_to_player(es), edge_w * min(1.0, b["area"] / 8000.0 + 0.4))
    # 3) 手区位置票（按 blob 中心靠哪条边，底边优先带）
    for b in (tr[0], tr[-1]):
        nx, ny = b["nx"], b["ny"]
        dists = {"top": ny, "bottom": 1.0 - ny, "left": nx, "right": 1.0 - nx}
        if ny > 0.55 and nx > 0.55:
            # 右下角：第一视角多为本人右臂（从底边/右下伸入）
            dists["bottom"] *= 0.6
        add(side_to_player(min(dists, key=dists.get)), 0.35)
    if not votes:
        return {"player": "", "score": 0.0, "n": n}
    total = sum(votes.values())
    ranked = sorted(votes.items(), key=lambda kv: -kv[1])
    player, top = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    share = top / total
    amb = second >= 0.35 * total
    return {"player": player, "score": round(score, 2), "share": round(share, 3),
            "amb": amb, "n": n, "votes": {k2: round(v, 2) for k2, v in votes.items()},
            "dmin": round(dmin, 1), "amax": round(amax)}


def eval_rule(gt, cache, rule="edge", win=(-0.35, 0.0, 0.3, 0.6)):
    rows = []
    for r in gt:
        tr, tgt = tracks_for_window(cache, r["t"], win, r["box"])
        p = predict_window(tr, tgt, rule=rule)
        rows.append((r, p))
    return rows


def blob_side_prior(b):
    """由 blob 几何给各侧先验权重（第一视角：底边=我、左=上家、顶=对家、右=下家）。"""
    w = {}
    e = set(b.get("edges") or [])
    area = b["area"]
    bw = max(1.0, b["w"])
    bh = max(1.0, b["h"])
    ar = bw / bh
    nx, ny = b["nx"], b["ny"]
    if "bottom" in e:
        if area >= 20000:
            w["bottom"] = 2.2          # 近景大手臂（本人右/左臂）
        else:
            w["right"] = 0.8           # 右侧玩家的手臂在右下角
            w["bottom"] = 0.6
    if "left" in e:
        w["left"] = w.get("left", 0.0) + 1.3
    if "top" in e:
        if "left" in e or (ar >= 1.5 and nx < 0.75):
            w["left"] = w.get("left", 0.0) + 1.1   # 上家横伸手臂（上左长条）
        else:
            w["top"] = w.get("top", 0.0) + 1.1
    if "right" in e and "bottom" not in e:
        w["right"] = w.get("right", 0.0) + 1.2
    if not e:
        # 未贴边：按中心位置软归属
        dists = {"top": ny, "bottom": 1.0 - ny, "left": nx, "right": 1.0 - nx}
        s = min(dists, key=dists.get)
        w[s] = w.get(s, 0.0) + 0.5
    return w


def predict_track2(tracks, tgt, w_vec=1.0, w_geo=1.0, w_pos=0.35):
    tcx, tcy = tgt
    cands = []
    for tr in tracks:
        if not tr:
            continue
        k = min(range(len(tr)), key=lambda i: tr[i]["dist"])
        dmin = tr[k]["dist"]
        amax = max(b["area"] for b in tr)
        n = len(tr)
        score = (amax ** 0.5) / (20.0 + dmin) * (0.6 + 0.4 * min(1.0, n / 3.0))
        cands.append((score, tr, k, dmin, amax, n))
    if not cands:
        return {"player": "", "score": 0.0, "n": 0, "share": 0.0, "amb": True}
    cands.sort(key=lambda x: -x[0])
    score, tr, k, dmin, amax, n = cands[0]
    votes = {}

    def add(p, w):
        if p and w > 0:
            votes[p] = votes.get(p, 0.0) + w

    kk = tr[k]
    if w_vec > 0:
        if k > 0:
            s0 = tr[0]
            add(side_to_player(vec_side(s0["cx"] - kk["cx"], s0["cy"] - kk["cy"])), w_vec * 1.0)
        if k < n - 1:
            s1 = tr[-1]
            add(side_to_player(vec_side(s1["cx"] - kk["cx"], s1["cy"] - kk["cy"])), w_vec * 0.85)
    if w_geo > 0:
        for b in tr:
            wt = min(1.2, 0.5 + b["area"] / 20000.0)
            for side, sw in blob_side_prior(b).items():
                add(side_to_player(side), w_geo * sw * wt)
    if w_pos > 0:
        for b in (tr[0], tr[-1]):
            nx, ny = b["nx"], b["ny"]
            dists = {"top": ny, "bottom": 1.0 - ny, "left": nx, "right": 1.0 - nx}
            if ny > 0.55 and nx > 0.55:
                dists["bottom"] *= 0.6
            add(side_to_player(min(dists, key=dists.get)), w_pos)
    if not votes:
        return {"player": "", "score": round(score, 2), "share": 0.0, "amb": True, "n": n}
    total = sum(votes.values())
    ranked = sorted(votes.items(), key=lambda kv: -kv[1])
    player, top = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    share = top / total
    amb = second >= 0.35 * total
    return {"player": player, "score": round(score, 2), "share": round(share, 3),
            "amb": amb, "n": n, "votes": {k2: round(v, 2) for k2, v in votes.items()},
            "dmin": round(dmin, 1), "amax": round(amax), "tr": tr, "k": k}


def eval_track2(gt, cache, win, **kw):
    rows = []
    for r in gt:
        tr, tgt = tracks_for_window(cache, r["t"], win, r["box"])
        p = predict_track2(tr, tgt, **kw)
        rows.append((r, p))
    return rows


def raw_conf(p):
    tr = p.get("tr") or []
    n = len(tr)
    if not p.get("player") or n == 0:
        return 0.0
    shape = 1.0 if (n >= 2 and 0 < p.get("k", 0) < n - 1) else 0.8
    sample_q = 1.0 if n >= 2 else 0.7
    return round(float(p.get("share") or 0.0) * shape * sample_q, 3)


def combine_ab(pA, pB):
    """多窗口投票：两窗口一致升 conf；不一致标 ambiguous；单窗口打折。"""
    cA, cB = raw_conf(pA), raw_conf(pB)
    uA = bool(pA.get("player")) and not pA.get("amb") and cA >= 0.45
    uB = bool(pB.get("player")) and not pB.get("amb") and cB >= 0.45
    if uA and uB and pA["player"] == pB["player"]:
        return {"player": pA["player"], "conf": min(1.0, 0.5 * (cA + cB) + 0.15),
                "amb": False, "agree": True, "cA": cA, "cB": cB}
    if uA and uB and pA["player"] != pB["player"]:
        return {"player": "", "conf": 0.55 * max(cA, cB), "amb": True, "agree": False,
                "cA": cA, "cB": cB}
    if uA or uB:
        p = pA if uA else pB
        c = cA if uA else cB
        return {"player": p["player"], "conf": c * 0.85, "amb": bool(p.get("amb")),
                "agree": False, "single": "A" if uA else "B", "cA": cA, "cB": cB}
    return {"player": "", "conf": 0.0, "amb": False, "agree": False, "cA": cA, "cB": cB}


def sweep(rows, key_fn, ths=(0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)):
    out = []
    for th in ths:
        preds = [(r, p) for r, p in rows if p.get("player") and p.get("conf", 0) >= th]
        lab = [(r, p) for r, p in preds if r["true_player"] != "unknown"]
        cor = sum(1 for r, p in lab if p["player"] == r["true_player"])
        out.append((th, len(preds), len(preds) / max(1, len(rows)), len(lab), cor,
                    round(cor / max(1, len(lab)), 3) if lab else None))
    return out


def predict_final(pA, pB):
    """A 窗口为主、B 窗口确认；返回 player / raw / conf / amb / agree。"""
    rA, rB = raw_conf(pA), raw_conf(pB)
    uA = bool(pA.get("player")) and not pA.get("amb") and rA >= 0.45
    uB = bool(pB.get("player")) and not pB.get("amb") and rB >= 0.45
    if uA and uB and pA["player"] == pB["player"]:
        raw = min(1.0, 0.5 * (rA + rB) + 0.15)
        return {"player": pA["player"], "raw": round(raw, 3), "amb": False,
                "agree": True, "rA": rA, "rB": rB}
    if uA and uB:
        raw = 0.55 * max(rA, rB)
        return {"player": "", "raw": round(raw, 3), "amb": True, "agree": False,
                "rA": rA, "rB": rB, "a": pA["player"], "b": pB["player"]}
    if uA:
        return {"player": pA["player"], "raw": round(rA * 0.9, 3), "amb": False,
                "agree": False, "single": "A", "rA": rA, "rB": rB}
    if uB:
        return {"player": pB["player"], "raw": round(rB * 0.75, 3), "amb": False,
                "agree": False, "single": "B", "rA": rA, "rB": rB}
    return {"player": "", "raw": 0.0, "amb": False, "agree": False, "rA": rA, "rB": rB}


def predict_v21(pA, pB, b_veto=0.65):
    """v2.1 最终组合规则：A 窗口为主，B 窗口确认/否决。"""
    rA, rB = raw_conf(pA), raw_conf(pB)
    uA = bool(pA.get("player")) and not pA.get("amb") and rA >= 0.45
    uB = bool(pB.get("player")) and not pB.get("amb") and rB >= 0.45
    if uA and uB and pA["player"] == pB["player"]:
        raw = min(1.0, 0.5 * (rA + rB) + 0.15)
        return {"player": pA["player"], "raw": round(raw, 3), "amb": False, "agree": True,
                "rA": rA, "rB": rB}
    if uA and uB:
        if rB >= b_veto:
            return {"player": "", "raw": round(0.55 * max(rA, rB), 3), "amb": True,
                    "agree": False, "rA": rA, "rB": rB, "a": pA["player"], "b": pB["player"]}
        return {"player": pA["player"], "raw": round(rA * 0.85, 3), "amb": False,
                "agree": False, "rA": rA, "rB": rB, "a": pA["player"], "b": pB["player"]}
    if uA:
        return {"player": pA["player"], "raw": round(rA * 0.9, 3), "amb": False,
                "agree": False, "single": "A", "rA": rA, "rB": rB}
    if uB:
        return {"player": pB["player"], "raw": round(rB * 0.7, 3), "amb": False,
                "agree": False, "single": "B", "rA": rA, "rB": rB}
    return {"player": "", "raw": 0.0, "amb": False, "agree": False, "rA": rA, "rB": rB}


def calib_map(raw: float) -> float:
    """raw score -> 校准 conf（分箱后 conf>=0.72 箱真实精度>=80%）。"""
    pts = [(0.0, 0.0), (0.30, 0.30), (0.45, 0.45), (0.55, 0.62), (0.65, 0.72), (0.80, 0.82), (1.0, 0.92)]
    x = max(0.0, min(1.0, float(raw)))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return round(y0 + (y1 - y0) * (x - x0) / (x1 - x0), 3)
    return 0.92
