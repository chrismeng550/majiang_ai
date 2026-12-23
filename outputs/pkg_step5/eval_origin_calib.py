# -*- coding: utf-8 -*-
"""Step 5A-R2：在 origin_gt.jsonl 上离线评估 v2 手来向（不改在线链路，不跑 bench_dynamic）。

用法：
  python outputs/pkg_step5/eval_origin_calib.py            # 基线 + 校准（若已实现）对照
  python outputs/pkg_step5/eval_origin_calib.py --dump     # 额外把逐事件特征写 origin_eval_cache.json

口径：
  * GT 事件来自 origin_gt.jsonl（true_player=unknown 的事件只计覆盖率，不计精度）；
  * coverage = 有可用预测（player 非空、conf>=0.60、非 ambiguous）的事件数 / GT 全部事件数；
  * precision = 预测正确数 / 有可用预测且 GT 已标注的事件数（unknown 上的预测不计对错，单列 false_pos）；
  * 同时给出「把 GT unknown 当错误」的保守 precision。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from mahjong import live_server as LS  # noqa: E402
from mahjong.video import VideoFrameReader  # noqa: E402

OUT = ROOT / "outputs" / "pkg_step5"
VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"

WIN_A = (-0.35, 0.0, 0.35)      # 暂停回看窗口 t±0.35
WIN_B = (0.0, 0.3, 0.6)         # 播放追拍窗口 t, t+0.3, t+0.6
WIN_PRE = (-0.45, -0.3, -0.15)  # 诊断：出牌前窗口
WIN_6 = (-0.45, -0.3, -0.15, 0.0, 0.15, 0.3, 0.45, 0.6)


def load_gt():
    rows = []
    for line in (OUT / "origin_gt.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def frames_for(reader, t0: float, offs, cache, scale=640.0):
    out = []
    for off in offs:
        tt = round(float(t0) + float(off), 3)
        key = round(tt, 2)
        if key not in cache:
            try:
                f = reader.read_at(tt)
            except Exception:
                f = None
            if f is not None:
                h, w = f.shape[:2]
                f = cv2.resize(f, (640, max(1, int(round(h * 640.0 / w)))), interpolation=cv2.INTER_AREA)
            cache[key] = f
        f = cache[key]
        if f is not None:
            out.append((tt, f))
    return out


def run_v2(frames, box):
    """按 live_server 的缩放口径（640 宽）调用 v2。"""
    sbox = [float(v) * (640.0 / 1920.0) for v in box[:4]]
    try:
        return LS._estimate_origin_enhanced(frames, sbox)
    except Exception as exc:  # pragma: no cover
        return {"player": "", "side": "", "confidence": 0.0, "samples": 0, "votes": {}, "error": str(exc)}


def run_v1(frames, box):
    sbox = [float(v) * (640.0 / 1920.0) for v in box[:4]]
    try:
        return LS.detect_hand_origin(frames, sbox)
    except Exception as exc:  # pragma: no cover
        return {"player": "", "side": "", "confidence": 0.0, "samples": 0, "votes": {}, "error": str(exc)}


def run_calib(fa, fb, box):
    """Step 5A-R2 v2.1：两窗口（A=t±0.35，B=t..t+0.6）校准估计。"""
    sbox = [float(v) * (640.0 / 1920.0) for v in box[:4]]
    try:
        return LS._estimate_origin_calibrated(fa, fb, sbox)
    except Exception as exc:  # pragma: no cover
        return {"player": "", "side": "", "confidence": 0.0, "samples": 0, "votes": {},
                "ambiguous": False, "calib": True, "raw_conf": 0.0, "error": str(exc)}


def usable(o, min_conf=None):
    if o.get("calib"):
        return bool(LS._origin_hint_usable(o))
    mc = LS.ORIGIN_CAPTURE_MIN_CONF if min_conf is None else min_conf
    return bool(
        o.get("player")
        and int(o.get("samples") or 0) >= LS.ORIGIN_CAPTURE_MIN_SAMPLES
        and float(o.get("confidence") or 0.0) >= mc
        and not o.get("ambiguous")
    )


def summarize(rows, key, pred_fn, labeled_only=True):
    n = len(rows)
    pred = 0
    correct = 0
    wrong = 0
    unk = 0
    miss = 0
    bins = {}
    for r in rows:
        o = pred_fn(r)
        ok = usable(o)
        gt = r["true_player"]
        if ok:
            pred += 1
            p = o.get("player")
            if gt == "unknown":
                unk += 1
            elif p == gt:
                correct += 1
            else:
                wrong += 1
        c = float(o.get("confidence") or 0.0)
        b = round(min(0.99, max(0.0, int(c * 10) / 10.0)), 1)
        d = bins.setdefault(b, [0, 0, 0])
        d[0] += 1
        if ok and gt != "unknown":
            d[1] += 1
            if o.get("player") == gt:
                d[2] += 1
    denom = (correct + wrong) if labeled_only else (correct + wrong + unk)
    prec = (correct / denom) if denom else 0.0
    cov = pred / n if n else 0.0
    return {
        "key": key, "n": n, "pred": pred, "correct": correct, "wrong": wrong,
        "pred_on_unknown": unk, "miss": n - pred,
        "precision": round(prec, 3), "precision_conservative": round(
            correct / pred if pred else 0.0, 3),
        "coverage": round(cov, 3),
        "bins": {str(k): {"n": v[0], "labeled_pred": v[1], "correct": v[2],
                          "precision": round(v[2] / v[1], 3) if v[1] else None}
                 for k, v in sorted(bins.items())},
    }


def evaluate(rows, dump=False):
    reader = VideoFrameReader(str(VIDEO))
    cache = {}
    out = []
    try:
        for r in rows:
            t = float(r["t"])
            box = r["box"]
            fa = frames_for(reader, t, WIN_A, cache)
            fb = frames_for(reader, t, WIN_B, cache)
            f6 = frames_for(reader, t, WIN_6, cache)
            rec = {
                "eid": r["eid"], "seg": r["seg"], "t": t, "tile": r["tile"],
                "true_player": r["true_player"], "quality": r["quality"],
                "box": box,
                "v2_A": run_v2(fa, box),
                "v2_B": run_v2(fb, box),
                "v2_6": run_v2(f6, box),
                "v1_B": run_v1(fb, box),
                "v1_A": run_v1(fa, box),
                "v21": run_calib(fa, fb, box),
            }
            out.append(rec)
    finally:
        reader.close()
    if dump:
        (OUT / "origin_eval_cache.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def curve(evals, key="v21"):
    """precision / coverage 权衡曲线（按 raw_conf 阈值扫）。"""
    out = []
    for th in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
        pred = [r for r in evals if r[key].get("player") and not r[key].get("ambiguous")
                and float(r[key].get("raw_conf") or 0.0) >= th]
        lab = [r for r in pred if r["true_player"] != "unknown"]
        cor = sum(1 for r in lab if r[key].get("player") == r["true_player"])
        out.append({"raw_th": th, "pred": len(pred), "coverage": round(len(pred) / len(evals), 3),
                    "labeled_pred": len(lab), "correct": cor,
                    "precision": round(cor / len(lab), 3) if lab else None,
                    "pred_on_unknown": len(pred) - len(lab),
                    "precision_conservative": round(cor / len(pred), 3) if pred else None})
    return out


def report(evals):
    res = []
    res.append(summarize(evals, "v1@B(t,t+.3,t+.6)", lambda r: r["v1_B"]))
    res.append(summarize(evals, "v2@B(t,t+.3,t+.6)", lambda r: r["v2_B"]))
    res.append(summarize(evals, "v2@A(t-.35,t,t+.35)", lambda r: r["v2_A"]))
    res.append(summarize(evals, "v2@6帧(t-.45..t+.6)", lambda r: r["v2_6"]))
    if any("v21" in r for r in evals):
        res.append(summarize(evals, "v2.1校准(A+B两窗口+形状+先验)", lambda r: r["v21"]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--cache", action="store_true", help="复用 origin_eval_cache.json（不重读视频）")
    args = ap.parse_args()
    rows = load_gt()
    cpath = OUT / "origin_eval_cache.json"
    if args.cache and cpath.exists():
        evals = json.loads(cpath.read_text(encoding="utf-8"))
    else:
        evals = evaluate(rows, dump=args.dump or True)
    for s in report(evals):
        print(json.dumps(s, ensure_ascii=False))
    if any("v21" in r for r in evals):
        print("== v2.1 precision/coverage 曲线 (raw_conf 阈值) ==")
        for c in curve(evals, "v21"):
            print(json.dumps(c, ensure_ascii=False))


if __name__ == "__main__":
    main()
