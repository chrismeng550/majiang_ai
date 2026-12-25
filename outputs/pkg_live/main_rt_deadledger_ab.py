# -*- coding: utf-8 -*-
"""主模型专用：MAHJONG_DEAD_LEDGER_VIEW 真实 1x `_auto_worker` A/B。

用法（主进程串行调度子进程，每轮独立环境变量）：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/main_rt_deadledger_ab.py --suite
单次运行：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/main_rt_deadledger_ab.py --run OFF1 --view 0 --t0 55 --dur 25
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
OUT = LIVE / "main_rt_deadledger_ab_raw"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

MATCH_PX, TOL_S = 45.0, 0.45


def get_video() -> Path:
    import eval_dynamic_ab as E
    p = Path(E.VIDEO)
    if p.exists():
        return p
    for cand in (ROOT / "data" / "uploads").glob("*.mp4"):
        if "BV1hr" in cand.name or "沉浸式" in cand.name:
            return cand
    raise SystemExit("未找到主素材视频")


def center(box):
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


def run_once(tag: str, view: int, t0: float, dur: float) -> dict:
    os.environ["MAHJONG_DEAD_LEDGER_VIEW"] = str(view)
    from mahjong import live_server as LS
    from mahjong.glasses import build_glasses_view, load_ruleset_config
    from mahjong.live import build_replay_document, build_simulated_document
    from mahjong.live_server import LiveAnalysisSession, LiveSessionRecord
    from mahjong.vision_auto import get_vision_engine

    video = get_video()
    rules = load_ruleset_config("hainan_mahjong")
    doc = build_replay_document(build_simulated_document(rules, 0.0, 200.0, seed=3), 0.0, 200.0, mode="sync")[0]
    t_start = max(0.0, t0 - 6.0)
    t_end = min(199.0, t0 + dur + 2.0)
    analysis = LiveAnalysisSession(doc, start_time=t_start, end_time=t_end, mode="sync", video_name=video.name)
    record = LiveSessionRecord(
        session_id=f"main_dl_{tag}", video_path=str(video), start_time=t_start, end_time=t_end,
        doc=doc, mode="sync", video_name=video.name, analysis=analysis, rule_set_id="hainan_mahjong",
        rule_name="海南麻将", own_hand=[], learning_dir=None, auto_enabled=True, auto_status="warming",
        target_t=t_start, owner_enabled=False,
    )

    eng = get_vision_engine()
    orig_ana = eng.analyze_frame
    ana_calls = []
    tw0 = time.perf_counter()

    def wrapped_ana(frame, rules_, *a, **kw):
        ts = time.perf_counter()
        out = orig_ana(frame, rules_, *a, **kw)
        dt = (time.perf_counter() - ts) * 1000.0
        rows = out.get("table") or []
        ana_calls.append({
            "wall": round(ts - tw0, 3), "fast": bool(kw.get("fast")), "roi": kw.get("roi"),
            "ms": round(dt, 1), "n_rows": len(rows),
            "n_cls_skipped": sum(1 for r in rows if r.get("cls_skipped")),
            "n_cls": sum(1 for r in rows if not r.get("cls_skipped")),
        })
        return out

    eng.analyze_frame = wrapped_ana

    snaps = []
    stop = threading.Event()
    last_id = [None]
    holder = {"target": [t_start]}

    def clock():
        while not stop.is_set() and record.auto_status != "running":
            time.sleep(0.02)
        base = time.perf_counter()
        while not stop.is_set():
            cur = t_start + (time.perf_counter() - base)
            record.target_t = round(cur, 4)
            if cur >= t0 + dur:
                break
            time.sleep(0.30)

    def poller():
        last_target = t_start
        while not stop.is_set():
            now = t_start + (time.perf_counter() - poller.base) if hasattr(poller, "base") else t_start
            with record.auto_lock:
                r = record.auto_result
            if r is not None and r is not last_id[0]:
                last_id[0] = r
                # 播放时钟当前位置（墙钟映射）
                play_now = float(record.target_t)
                snaps.append({
                    "wall": round(time.perf_counter() - tw0, 3),
                    "play_t": play_now, "t": r.get("t"), "input_t": r.get("input_t"),
                    "fast": bool(r.get("fast")),
                    "hand": list(r.get("hand") or []), "hand_tiles": list(r.get("hand_tiles") or []),
                    "table": [dict(x) for x in (r.get("table") or [])],
                    "table_history": [dict(x) for x in (r.get("table_history") or [])],
                    "melds": [dict(x) for x in (r.get("melds") or [])],
                    "turn": r.get("turn"),
                })
            else:
                time.sleep(0.01)

    th_w = threading.Thread(target=LS._auto_worker, args=(record,), daemon=True)
    th_c = threading.Thread(target=clock, daemon=True)
    th_p = threading.Thread(target=poller, daemon=True)
    th_w.start(); th_c.start(); th_p.start()
    try:
        th_c.join(timeout=dur + 40.0)
        time.sleep(0.4)
    finally:
        stop.set(); record.auto_stop.set()
        th_w.join(timeout=10.0); th_p.join(timeout=3.0)
        eng.analyze_frame = orig_ana

    for s in snaps:
        auto = {"ok": True, "hand_tiles": s["hand_tiles"], "hand": s["hand"],
                "table": s["table"], "table_history": s["table_history"],
                "melds": s["melds"], "turn": s["turn"] or {}}
        try:
            v = build_glasses_view(doc, rules, {}, s["hand"], float(s["t"] or 0.0), {},
                                   auto_result=auto, owner_enabled=False)
            s["unowned"] = [str(x.get("tile")) for x in (v["rivers"].get("未归属", {}).get("ordered") or [])]
            s["unowned_tids"] = [x.get("track_id") for x in (v["rivers"].get("未归属", {}).get("ordered") or [])]
            s["unowned_first_ts"] = [x.get("t") for x in (v["rivers"].get("未归属", {}).get("ordered") or [])]
            s["pool_unseen"] = (v.get("pool") or v.get("unseen") or {})
        except Exception as exc:
            s["unowned"] = []
            s["hud_error"] = str(exc)

    res = {
        "tag": tag, "view": view, "t0": t0, "dur": dur,
        "env_view": os.environ.get("MAHJONG_DEAD_LEDGER_VIEW"),
        "status": record.auto_status, "error": record.auto_error,
        "n_snaps": len(snaps), "snaps": snaps, "ana_calls": ana_calls,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"rt_{tag}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"[rt {tag}] status={record.auto_status} snaps={len(snaps)} ana={len(ana_calls)} RESULT_READY", flush=True)
    sys.stdout.flush(); sys.stderr.flush()
    # 数据已完整落盘；父进程检测到文件后通过 TerminateProcess 立即回收，避开 Windows CRT 线程清理卡死
    time.sleep(600)


def load_gt_v4(seg):
    river_all, river_only, hand = defaultdict(list), defaultdict(list), defaultdict(list)
    p = ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl"
    for line in p.open(encoding="utf-8-sig"):
        if not line.strip():
            continue
        r = json.loads(line)
        tile, z = str(r.get("tile") or ""), str(r.get("zone") or "")
        if tile in ("", "未知"):
            continue
        t = float(r["t_ms"]) / 1000.0
        if not (seg[0] <= t <= seg[1]):
            continue
        row = {"tile": tile, "cx": float(r["cx"]), "cy": float(r["cy"])}
        if z == "我手牌":
            hand[int(r["t_ms"])].append(row)
        elif z == "中间出牌区":
            river_only[int(r["t_ms"])].append(row)
            river_all[int(r["t_ms"])].append(row)
        elif z not in ("区域外",):
            river_all[int(r["t_ms"])].append(row)
    full = {k: v for k, v in river_all.items() if len(v) >= 4 and k in hand}
    return full, dict(river_only)


def one2one(pred, grows):
    pairs = []
    for i, p in enumerate(pred):
        for j, g in enumerate(grows):
            d = math.hypot(p["cx"] - g["cx"], p["cy"] - g["cy"])
            if d <= MATCH_PX:
                pairs.append((d, i, j))
    pairs.sort()
    up, ug, hits, matched = set(), set(), 0, 0
    for _, i, j in pairs:
        if i in up or j in ug:
            continue
        up.add(i); ug.add(j); matched += 1
        if pred[i]["tile"] == grows[j]["tile"]:
            hits += 1
    return hits, matched, len(pred), len(grows)


def score_run(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    seg = (d["t0"], d["t0"] + d["dur"])
    full_gt, sparse_gt = load_gt_v4((seg[0] - 2.0, seg[1] + 2.0))
    snaps = sorted([s for s in d["snaps"] if s.get("t") is not None], key=lambda x: float(x["t"]))

    lags = [max(0.0, float(s["play_t"]) - float(s["t"])) for s in snaps]
    lags_s = sorted(lags)
    out = {
        "tag": d["tag"], "view": d["view"], "t0": d["t0"], "dur": d["dur"],
        "n_snaps": len(snaps), "fps": round(len(snaps) / d["dur"], 3),
        "fast_share": round(sum(1 for s in snaps if s["fast"]) / max(1, len(snaps)), 3),
        "lag_mean_s": round(statistics.mean(lags), 3) if lags else None,
        "lag_p50_s": round(statistics.median(lags), 3) if lags else None,
        "lag_p90_s": round(lags_s[min(len(lags_s) - 1, int(0.9 * len(lags_s)))], 3) if lags else None,
    }
    ana = d["ana_calls"]
    fa = [a["ms"] for a in ana if a["fast"]]
    na = [a["ms"] for a in ana if not a["fast"]]
    out["ana_ms_fast_mean"] = round(statistics.mean(fa), 1) if fa else None
    out["ana_ms_full_mean"] = round(statistics.mean(na), 1) if na else None
    out["ana_cls_per_frame_mean"] = round(statistics.mean([a["n_cls"] for a in ana]), 2) if ana else None

    # 位置匹配：用 table_history 中对应牌名的框（HUD 未归属来自 table_history）
    for label, gt in (("full", full_gt), ("sparse", sparse_gt)):
        h = mp = pt = gn = 0
        frames = 0
        for k, grows in sorted(gt.items()):
            t_gt = k / 1000.0
            if not (seg[0] <= t_gt <= seg[1]):
                continue
            cands = [s for s in snaps if abs(float(s["t"]) - t_gt) <= TOL_S]
            if not cands:
                continue
            s = min(cands, key=lambda x: abs(float(x["t"]) - t_gt))
            frames += 1
            # 用 table_history 位置（未归属来自 history_rows），与 HUD 牌名多重集对齐
            hist = s["table_history"]
            pred_pos = [{"tile": str(r.get("tile")), "cx": center(r["box"])[0], "cy": center(r["box"])[1]}
                        for r in hist if r.get("box") and r.get("tile")]
            h1, m1, p1, g1 = one2one(pred_pos, grows)
            h += h1; mp += m1; pt += p1; gn += g1
        out[f"{label}_ledger"] = {
            "frames": frames, "gt": gn, "pred": pt, "hits": h, "matched": mp,
            "precision": round(h / max(1, pt), 4), "recall": round(h / max(1, gn), 4),
            "top1": round(h / max(1, mp), 4),
        }
    # t=75.377 前后快照的未归属列表
    near75 = [s for s in snaps if abs(float(s["t"]) - 75.377) <= 2.0]
    if near75:
        s = min(near75, key=lambda x: abs(float(x["t"]) - 75.377))
        out["near_75_377"] = {"t": s["t"], "unowned": s["unowned"], "n": len(s["unowned"])}
    # 手牌名称多重集精度/召回
    hand_gt = {}
    hp4 = ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl"
    for line in hp4.open(encoding="utf-8-sig"):
        if not line.strip():
            continue
        r = json.loads(line)
        if str(r.get("zone") or "") != "我手牌" or str(r.get("tile") or "") in ("", "未知"):
            continue
        t_gt = float(r["t_ms"]) / 1000.0
        if seg[0] - 1.0 <= t_gt <= seg[1] + 1.0:
            hand_gt.setdefault(int(r["t_ms"]), []).append({"tile": str(r["tile"])})
    hp = hr = hgn = 0
    for k, grows in sorted(hand_gt.items()):
        t_gt = k / 1000.0
        if not (seg[0] <= t_gt <= seg[1]):
            continue
        cands = [s for s in snaps if abs(float(s["t"]) - t_gt) <= TOL_S]
        if not cands:
            continue
        s = min(cands, key=lambda x: abs(float(x["t"]) - t_gt))
        hc = Counter(s["hand_tiles"] or [])
        gc = Counter(g["tile"] for g in grows)
        hp += sum(min(v, gc[n]) for n, v in hc.items())
        hr += sum(hc.values())
        hgn += sum(gc.values())
    out["hand_name"] = {"precision": round(hp / max(1, hr), 4), "recall": round(hp / max(1, hgn), 4),
                        "gt_rows": hgn}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--view", type=int, default=1)
    ap.add_argument("--t0", type=float, default=55.0)
    ap.add_argument("--dur", type=float, default=25.0)
    ap.add_argument("--suite", action="store_true")
    args = ap.parse_args()
    if args.run:
        run_once(args.run, args.view, args.t0, args.dur)
    elif args.suite:
        plan = [
            ("OFF1", 0, 55.0, 25.0), ("ON1", 1, 55.0, 25.0),
            ("ON2", 1, 55.0, 25.0), ("OFF2", 0, 55.0, 25.0),
            ("OFF_B", 0, 95.0, 15.0), ("ON_B", 1, 95.0, 15.0),
        ]
        import subprocess as SP
        OUT.mkdir(parents=True, exist_ok=True)
        for tag, view, t0, dur in plan:
            out_file = OUT / f"rt_{tag}.json"
            out_file.unlink(missing_ok=True)
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            cmd = [sys.executable, "-X", "utf8", str(Path(__file__)),
                   "--run", tag, "--view", str(view), "--t0", str(t0), "--dur", str(dur)]
            t_start_p = time.time()
            proc = SP.Popen(cmd, env=env, stdout=SP.PIPE, stderr=SP.STDOUT, text=True)
            try:
                # 等结果文件写完（或 stdout 出现 RESULT_READY）
                deadline = time.time() + 150.0
                while time.time() < deadline:
                    if out_file.exists() and out_file.stat().st_size > 100:
                        time.sleep(0.3)
                        break
                    if proc.poll() is not None:
                        break
                    time.sleep(0.3)
            finally:
                # 强制结束本轮子进程，释放模型内存与 CPU
                try:
                    proc.kill()
                    proc.wait(timeout=10)
                except Exception as e:
                    print("kill err", e, flush=True)
            if not out_file.exists():
                raise SystemExit(f"{tag} 未产出结果文件，子进程退出码 {proc.returncode}")
            summary_append = tag
            print(f"完成轮次 {tag} 耗时 {time.time() - t_start_p:.1f}s", flush=True)
        summary = []
        for tag, *_ in plan:
            summary.append(score_run(OUT / f"rt_{tag}.json"))
        (LIVE / "main_rt_deadledger_ab_results.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        for s in summary:
            print(s["tag"], "view", s["view"], "fps", s["fps"], "lag", s["lag_mean_s"],
                  "full", s["full_ledger"], "sparse", s["sparse_ledger"], flush=True)


if __name__ == "__main__":
    main()
