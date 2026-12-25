# -*- coding: utf-8 -*-
"""真实 1x `_auto_worker` 全链路评测驱动（0–90s）：画面行 / HUD 未归属 / 本家手牌 三口径打分。

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/rt_eval_0_90.py --out outputs/pkg_live/rt_live_r1.json
只读生产代码与真值，不改任何生产文件；结果 JSON 供汇总报告使用。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

from indep_1x_audit import find_video, apply_mode_env  # noqa: E402

MATCH_PX, TOL_S = 45.0, 0.45


def load_gt_all(seg):
    """同时返回 出牌区GT 与 手牌GT（labels_v4，含 zone 过滤）。"""
    p = ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl"
    river = defaultdict(list)
    hand = defaultdict(list)
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        z = str(r.get("zone") or "")
        tile = str(r.get("tile") or "")
        if tile in ("", "未知"):
            continue
        t = float(r["t_ms"]) / 1000.0
        if not (seg[0] <= t <= seg[1]):
            continue
        row = {"tile": tile, "cx": float(r["cx"]), "cy": float(r["cy"])}
        if z == "我手牌":
            hand[int(r["t_ms"])].append(row)
        elif z == "中间出牌区":
            river[int(r["t_ms"])].append(row)
    return dict(river), dict(hand)


def one2one(pred, grows):
    pairs = []
    for i, p in enumerate(pred):
        if p.get("cx") is None:
            continue
        for j, g in enumerate(grows):
            d = math.hypot(p["cx"] - g["cx"], p["cy"] - g["cy"])
            if d <= MATCH_PX:
                pairs.append((d, i, j))
    pairs.sort()
    up, ug, hits, matched = set(), set(), 0, 0
    for d, i, j in pairs:
        if i in up or j in ug:
            continue
        up.add(i); ug.add(j)
        matched += 1
        if pred[i]["tile"] == grows[j]["tile"]:
            hits += 1
    return hits, matched, len(pred), len(grows)


def name_multiset(pred, grows):
    pc = Counter(p["tile"] for p in pred if p["tile"] and p["tile"] != "?")
    gc = Counter(g["tile"] for g in grows)
    inter = sum(min(v, gc[k]) for k, v in pc.items())
    return inter, sum(pc.values()), sum(gc.values())


def center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def run_once(t0, dur, doc_lo: float = 0.0, doc_hi: float = 200.0):
    apply_mode_env("post")
    from mahjong import live_server as LS
    from mahjong.glasses import load_ruleset_config
    from mahjong.live import build_replay_document, build_simulated_document
    from mahjong.live_server import LiveAnalysisSession, LiveSessionRecord

    video = find_video()
    rules = load_ruleset_config("hainan_mahjong")
    doc = build_replay_document(build_simulated_document(rules, doc_lo, doc_hi, seed=3), doc_lo, doc_hi, mode="sync")[0]
    t_start = max(doc_lo, t0 - 6.0)
    t_end = min(doc_hi - 1.0, t0 + dur + 2.0)
    analysis = LiveAnalysisSession(doc, start_time=t_start, end_time=t_end, mode="sync", video_name=video.name)
    record = LiveSessionRecord(
        session_id=f"rt_{int(time.time())}", video_path=str(video), start_time=t_start, end_time=t_end,
        doc=doc, mode="sync", video_name=video.name, analysis=analysis, rule_set_id="hainan_mahjong",
        rule_name="海南麻将", own_hand=[], learning_dir=None, auto_enabled=True, auto_status="warming",
        target_t=t_start, owner_enabled=False,
    )
    snaps = []
    stop = threading.Event()
    tw0 = time.perf_counter()

    def clock():
        while not stop.is_set() and record.auto_status != "running":
            time.sleep(0.02)
        start = time.perf_counter()
        cur = t0
        while not stop.is_set() and cur <= t0 + dur:
            record.target_t = round(cur, 4)
            time.sleep(0.28)
            cur = t0 + (time.perf_counter() - start)

    def poller():
        last = None
        while not stop.is_set():
            with record.auto_lock:
                r = record.auto_result
            if r is not None and r is not last:
                last = r
                snaps.append({
                    "wall": round(time.perf_counter() - tw0, 2),
                    "t": r.get("t"), "input_t": r.get("input_t"), "fast": bool(r.get("fast")),
                    "target_t": round(float(getattr(record, "target_t", 0.0) or 0.0), 3),
                    "rows": [{"tile": str(x.get("tile") or ""), "det": str(x.get("det_tile") or ""),
                              "tentative": bool(x.get("tentative")), "det_conf": float(x.get("det_conf") or 0.0),
                              "box": list(x.get("box") or []),
                              "cx": center(x["box"])[0] if x.get("box") and len(x["box"]) >= 4 else None,
                              "cy": center(x["box"])[1] if x.get("box") and len(x["box"]) >= 4 else None}
                             for x in (r.get("table_tracks") or [])],
                    "ledger": [{"tile": str(x.get("tile") or ""), "box": list(x.get("box") or []),
                                "track_id": x.get("track_id"), "seq": x.get("seq"),
                                "cx": center(x["box"])[0] if x.get("box") and len(x["box"]) >= 4 else None,
                                "cy": center(x["box"])[1] if x.get("box") and len(x["box"]) >= 4 else None}
                               for x in (r.get("table_history") or [])],
                    "hand": [{"tile": str(x.get("tile") or ""), "box": list(x.get("box") or []),
                              "cx": center(x["box"])[0] if x.get("box") and len(x["box"]) >= 4 else None,
                              "cy": center(x["box"])[1] if x.get("box") and len(x["box"]) >= 4 else None}
                             for x in (r.get("hand") or []) if isinstance(x, dict)],
                    "hand_tiles": [str(x) for x in (r.get("hand_tiles") or [])],
                    "n_melds": len(r.get("melds") or []),
                })
            else:
                time.sleep(0.01)

    th_w = threading.Thread(target=LS._auto_worker, args=(record,), daemon=True)
    th_c = threading.Thread(target=clock, daemon=True)
    th_p = threading.Thread(target=poller, daemon=True)
    th_w.start(); th_c.start(); th_p.start()
    th_c.join(timeout=dur + 40.0)
    time.sleep(0.5)
    stop.set()
    record.auto_stop.set()
    th_w.join(timeout=10.0)
    th_p.join(timeout=3.0)
    return snaps, record.auto_status, record.auto_error


def score(snaps, river, hand_gt, t0, dur):
    vis = [s for s in snaps if s["t"] is not None]
    if not vis:
        return {"error": "no snaps"}
    lags = [round(float(s["target_t"]) - float(s["input_t"]), 3) for s in vis
            if s.get("target_t") is not None and s.get("input_t") is not None]
    lags_pos = [x for x in lags if x >= 0]
    out = {
        "n_snaps": len(vis), "span_s": [min(s["t"] for s in vis), max(s["t"] for s in vis)],
        "snaps_per_s": round(len(vis) / dur, 3),
        "fast_ratio": round(sum(1 for s in vis if s["fast"]) / len(vis), 3),
        "lag_mean": round(sum(lags_pos) / max(1, len(lags_pos)), 3),
        "lag_p90": round(sorted(lags_pos)[max(0, int(len(lags_pos) * 0.9) - 1)] if lags_pos else None, 3),
        "lag_max": max(lags_pos) if lags_pos else None,
    }
    # 画面行口径（生产 tentative 过滤一致）
    for gname, gt in (("river", river),):
        h = m = pt = gn = nh = npp = ngn = 0
        bk = defaultdict(lambda: [0, 0, 0, 0])
        for tms, grows in sorted(gt.items()):
            gs = tms / 1000.0
            if not (t0 <= gs <= t0 + dur):
                continue
            best = min(vis, key=lambda s: abs(float(s["t"]) - gs))
            if abs(float(best["t"]) - gs) > TOL_S:
                continue
            rows = [r for r in best["rows"] if r["tile"] != "?" and (not r["tentative"] or r["det_conf"] >= 0.30)]
            _h, _m, _p, _g = one2one(rows, grows)
            h += _h; m += _m; pt += _p; gn += _g
            b = int(gs // 10) * 10
            bk[b][0] += _h; bk[b][2] += _m; bk[b][3] += _g
            _nh, _npp, _ngn = name_multiset(rows, grows)
            nh += _nh; npp += _npp; ngn += _ngn
        out[f"rows_{gname}_pos"] = {"all_correct": round(h / max(1, gn), 4), "recall": round(m / max(1, gn), 4),
                                     "top1": round(h / max(1, m), 4), "precision_pos": round(h / max(1, pt), 4),
                                     "hits": h, "matched": m, "pred": pt, "gt": gn}
        out[f"rows_{gname}_buckets"] = {str(k): {"all_correct": round(v[0] / max(1, v[3]), 4),
                                                 "recall": round(v[2] / max(1, v[3]), 4),
                                                 "top1": round(v[0] / max(1, v[2]), 4), "gt": v[3]}
                                        for k, v in sorted(bk.items())}
        out[f"rows_{gname}_name"] = {"precision": round(nh / max(1, npp), 4), "recall": round(nh / max(1, ngn), 4)}
    # 账本（HUD 已过滤口径）
    h = m = pt = gn = nh = npp = ngn = 0
    for tms, grows in sorted(river.items()):
        gs = tms / 1000.0
        if not (t0 <= gs <= t0 + dur):
            continue
        best = min(vis, key=lambda s: abs(float(s["t"]) - gs))
        if abs(float(best["t"]) - gs) > TOL_S:
            continue
        rows = [r for r in best["ledger"] if r["cx"] is not None]
        _h, _m, _p, _g = one2one(rows, grows)
        h += _h; m += _m; pt += _p; gn += _g
        _nh, _npp, _ngn = name_multiset(rows, grows)
        nh += _nh; npp += _npp; ngn += _ngn
    out["ledger_pos"] = {"precision": round(h / max(1, pt), 4), "recall": round(h / max(1, gn), 4),
                         "top1": round(h / max(1, m), 4), "hits": h, "pred": pt, "gt": gn}
    out["ledger_name"] = {"precision": round(nh / max(1, npp), 4), "recall": round(nh / max(1, ngn), 4)}
    # 本家手牌（名称集合口径，位置匹配辅助）
    hp = hr = hph = hpp = hrg = 0
    for tms, grows in sorted(hand_gt.items()):
        gs = tms / 1000.0
        if not (t0 <= gs <= t0 + dur):
            continue
        best = min(vis, key=lambda s: abs(float(s["t"]) - gs))
        if abs(float(best["t"]) - gs) > TOL_S:
            continue
        rows = [{"tile": x} for x in best["hand_tiles"] if x]
        _nh, _npp, _ngn = name_multiset(rows, grows)
        hph += _nh; hpp += _npp; hrg += _ngn
    out["hand_name"] = {"precision": round(hph / max(1, hpp), 4), "recall": round(hph / max(1, hrg), 4),
                        "hits": hph, "pred": hpp, "gt": hrg}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=90.0)
    ap.add_argument("--out", default=str(LIVE / "rt_live_r1.json"))
    ap.add_argument("--env", default="", help="逗号分隔 KEY=VAL，在导入 live_server 前设置，用于吞吐参数 A/B")
    ap.add_argument("--doc-lo", type=float, default=0.0)
    ap.add_argument("--doc-hi", type=float, default=340.0)
    args = ap.parse_args()
    for pair in [p for p in args.env.split(",") if p.strip()]:
        k, _, v = pair.partition("=")
        k, v = k.strip(), v.strip()
        if not k:
            continue
        if v == "" or v.lower() == "none":
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    os.environ.setdefault("MAHJONG_WHITE_GUARD", "1")
    snaps, status, err = run_once(args.t0, args.dur, args.doc_lo, args.doc_hi)
    river, hand_gt = load_gt_all((0.0, args.doc_hi))
    res = score(snaps, river, hand_gt, args.t0, args.dur)
    res.update({"status": status, "error": err, "t0": args.t0, "dur": args.dur,
                "env": {k: os.environ.get(k) for k in ("MAHJONG_HAND_ORDER_STABLE", "MAHJONG_FAST_TABLE_MODE", "MAHJONG_FAST_ROI_GAP", "MAHJONG_KEYFRAME_GATE")},
                "snaps_raw": [{k: s[k] for k in ("t", "input_t", "fast", "hand_tiles")} for s in snaps]})
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "snaps_raw"}, ensure_ascii=False, indent=2), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
