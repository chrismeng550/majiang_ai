# -*- coding: utf-8 -*-
"""主模型：手牌复核策略 1x A/B（验证 fast 帧跳过手牌复核能否打破 ~1s/帧 自锁）。"""
from __future__ import annotations

import json
import os
import statistics
import subprocess as SP
import sys
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
OUT = LIVE / "main_rt_handskip_raw"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E  # noqa: E402
from mahjong.glasses import build_glasses_view, load_ruleset_config  # noqa: E402
from mahjong.live import build_replay_document, build_simulated_document  # noqa: E402


def run_one(tag: str, t0: float, dur: float) -> None:
    # 环境变量由父进程传入
    from mahjong import live_server as LS
    from mahjong.live_server import LiveAnalysisSession, LiveSessionRecord
    from mahjong.vision_auto import get_vision_engine

    video = Path(E.VIDEO)
    rules = load_ruleset_config("hainan_mahjong")
    doc = build_replay_document(build_simulated_document(rules, 0.0, 200.0, seed=3), 0.0, 200.0, mode="sync")[0]
    t_start = max(0.0, t0 - 6.0)
    t_end = min(199.0, t0 + dur + 2.0)
    analysis = LiveAnalysisSession(doc, start_time=t_start, end_time=t_end, mode="sync", video_name=video.name)
    record = LiveSessionRecord(
        session_id=f"hs_{tag}", video_path=str(video), start_time=t_start, end_time=t_end,
        doc=doc, mode="sync", video_name=video.name, analysis=analysis, rule_set_id="hainan_mahjong",
        rule_name="海南麻将", own_hand=[], learning_dir=None, auto_enabled=True, auto_status="warming",
        target_t=t_start, owner_enabled=False,
    )
    eng = get_vision_engine()
    orig_ana = eng.analyze_frame
    ana = []

    def wrapped_ana(frame, rules_, *a, **kw):
        ts = time.perf_counter()
        out = orig_ana(frame, rules_, *a, **kw)
        ms = (time.perf_counter() - ts) * 1000
        ana.append({
            "fast": bool(kw.get("fast")), "skip_hand": bool(kw.get("skip_hand")),
            "roi": kw.get("roi"), "ms": round(ms, 1),
            "n_rows": len(out.get("table") or []),
            "n_cls": sum(1 for r in (out.get("table") or []) if not r.get("cls_skipped")),
        })
        return out

    eng.analyze_frame = wrapped_ana
    snaps = []
    stop = threading.Event()
    last_id = [None]
    tw0 = time.perf_counter()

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
        while not stop.is_set():
            with record.auto_lock:
                r = record.auto_result
            if r is not None and r is not last_id[0]:
                last_id[0] = r
                snaps.append({
                    "play_t": float(record.target_t), "t": r.get("t"), "input_t": r.get("input_t"),
                    "fast": bool(r.get("fast")), "hand_tiles": list(r.get("hand_tiles") or []),
                    "hand_locked": bool(getattr(record.hand_lock, "locked", False)),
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
        th_c.join(timeout=dur + 45.0)
        time.sleep(0.4)
    finally:
        stop.set(); record.auto_stop.set()
        th_w.join(timeout=10.0); th_p.join(timeout=3.0)
        eng.analyze_frame = orig_ana

    for s in snaps:
        auto = {"ok": True, "hand_tiles": s["hand_tiles"], "hand": [],
                "table": s["table"], "table_history": s["table_history"],
                "melds": s["melds"], "turn": s["turn"] or {}}
        try:
            v = build_glasses_view(doc, rules, {}, s["hand_tiles"], float(s["t"] or 0.0), {},
                                   auto_result=auto, owner_enabled=False)
            un = v["rivers"].get("未归属", {}).get("ordered") or []
            s["unowned"] = [str(x.get("tile")) for x in un]
            s["unowned_tids"] = [x.get("track_id") for x in un]
        except Exception:
            s["unowned"] = []
            s["unowned_tids"] = []

    out = {"tag": tag, "t0": t0, "dur": dur, "status": record.auto_status, "error": record.auto_error,
           "env_hfr": os.environ.get("MAHJONG_HAND_FAST_RECHECK"),
           "env_hrg": os.environ.get("MAHJONG_HAND_RECHECK_GAP"),
           "snaps": snaps, "ana": ana}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"hs_{tag}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    sys.stdout.flush(); sys.stderr.flush()
    time.sleep(600)


def score(raw_p: Path) -> dict:
    import dead_ledger_eval_lib as L
    d = json.loads(raw_p.read_text(encoding="utf-8"))
    seg = (d["t0"], d["t0"] + d["dur"])
    snaps = sorted([s for s in d["snaps"] if s.get("t") is not None], key=lambda x: float(x["t"]))
    ana = d["ana"]
    lags = [max(0.0, float(s["play_t"]) - float(s["t"])) for s in snaps]
    ls = sorted(lags)

    # 画面行 GT 打分（labels_v4 中间出牌区 ±0.45s）
    gt_r = {}
    gt_h = {}
    for line in (ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl").open(encoding="utf-8-sig"):
        if not line.strip():
            continue
        r = json.loads(line)
        t = float(r["t_ms"]) / 1000.0
        if not (seg[0] - 1 <= t <= seg[1] + 1):
            continue
        tile, z = str(r.get("tile") or ""), str(r.get("zone") or "")
        if tile in ("", "未知"):
            continue
        if z == "中间出牌区":
            gt_r.setdefault(int(r["t_ms"]), []).append({"tile": tile, "cx": float(r["cx"]), "cy": float(r["cy"])})
        elif z == "我手牌":
            gt_h.setdefault(int(r["t_ms"]), []).append(tile)
    full_gt, _ = __import__("main_rt_deadledger_ab").load_gt_v4((seg[0] - 1, seg[1] + 1))
    for k in list(full_gt):
        full_gt[k] = [{"tile": str(g["tile"]), "cx": float(g["cx"]), "cy": float(g["cy"])} for g in full_gt[k]]

    def one2one(pred, grows):
        pairs = []
        for i, p in enumerate(pred):
            for j, g in enumerate(grows):
                dd = ((p["cx"] - g["cx"]) ** 2 + (p["cy"] - g["cy"]) ** 2) ** 0.5
                if dd <= 45.0:
                    pairs.append((dd, i, j))
        pairs.sort()
        up, ug, h, m = set(), set(), 0, 0
        for _, i, j in pairs:
            if i in up or j in ug:
                continue
            up.add(i); ug.add(j); m += 1
            if pred[i]["tile"] == grows[j]["tile"]:
                h += 1
        return h, m, len(pred), len(grows)

    rh = rm = rp = rg = 0
    lr_h = lr_p = lr_g = lr_m = 0
    for k, gl in gt_r.items():
        t = k / 1000.0
        if not (seg[0] <= t <= seg[1]):
            continue
        c = [s for s in snaps if abs(float(s["t"]) - t) <= 0.45]
        if not c:
            continue
        s = min(c, key=lambda x: abs(float(x["t"]) - t))
        rows = [{"tile": str(r.get("tile")), "cx": (r["box"][0] + r["box"][2]) / 2, "cy": (r["box"][1] + r["box"][3]) / 2}
                for r in s["table"] if r.get("tile") not in (None, "?", "")]
        h, m, p, g = one2one(rows, gl)
        rh += h; rm += m; rp += p; rg += g

    # 未归属全量快照（table_history 位置）
    fh = fp = fg = fm = 0; n_f = 0
    for k, gl in full_gt.items():
        t = k / 1000.0
        if not (seg[0] <= t <= seg[1]):
            continue
        c = [s for s in snaps if abs(float(s["t"]) - t) <= 0.45]
        if not c:
            continue
        n_f += 1
        s = min(c, key=lambda x: abs(float(x["t"]) - t))
        rows = [{"tile": str(r.get("tile")), "cx": (r["box"][0] + r["box"][2]) / 2, "cy": (r["box"][1] + r["box"][3]) / 2}
                for r in s["table_history"] if r.get("box") and r.get("tile")]
        h, m, p, g = one2one(rows, gl)
        fh += h; fp += p; fg += g; fm += m

    # 手牌多重集
    hp = hr = hg = 0
    for k, gl in gt_h.items():
        t = k / 1000.0
        if not (seg[0] <= t <= seg[1]):
            continue
        c = [s for s in snaps if abs(float(s["t"]) - t) <= 0.45]
        if not c:
            continue
        s = min(c, key=lambda x: abs(float(x["t"]) - t))
        hc, gc = Counter(s["hand_tiles"]), Counter(gl)
        hp += sum(min(v, gc[n]) for n, v in hc.items())
        hr += sum(hc.values()); hg += sum(gc.values())

    fa_ms = [a["ms"] for a in ana if a["fast"]]
    na_ms = [a["ms"] for a in ana if not a["fast"]]
    sh_true = sum(1 for a in ana if a["skip_hand"])
    return {
        "tag": d["tag"], "env_hfr": d["env_hfr"], "env_hrg": d["env_hrg"],
        "n_snaps": len(snaps), "fps": round(len(snaps) / d["dur"], 3),
        "fast_ratio": round(sum(1 for s in snaps if s["fast"]) / max(1, len(snaps)), 3),
        "skip_hand_share": round(sh_true / max(1, len(ana)), 3),
        "lag_mean": round(statistics.mean(lags), 3) if lags else None,
        "lag_p90": round(ls[min(len(ls) - 1, int(0.9 * len(ls)))], 3) if ls else None,
        "ana_ms_mean": round(statistics.mean([a["ms"] for a in ana]), 1) if ana else None,
        "ana_ms_fast_mean": round(statistics.mean(fa_ms), 1) if fa_ms else None,
        "ana_ms_full_mean": round(statistics.mean(na_ms), 1) if na_ms else None,
        "cls_rows_mean": round(statistics.mean([a["n_cls"] for a in ana]), 2) if ana else None,
        "river_rows_P": round(rh / max(1, rp), 4), "river_rows_all": round(rh / max(1, rg), 4),
        "river_rows_recall": round(rm / max(1, rg), 4), "river_rows_top1": round(rh / max(1, rm), 4),
        "unowned_full_P": round(fh / max(1, fp), 4), "unowned_full_R": round(fh / max(1, fg), 4),
        "unowned_full_top1": round(fh / max(1, fm), 4), "unowned_frames": n_f,
        "hand_P": round(hp / max(1, hr), 4), "hand_R": round(hp / max(1, hg), 4),
    }


if __name__ == "__main__":
    plan = [
        ("BASE1", None, None, 55.0, 25.0),
        ("F0_1", "0", None, 55.0, 25.0),
        ("F0G3_1", "0", "3.0", 55.0, 25.0),
        ("F0G3_2", "0", "3.0", 55.0, 25.0),
        ("F0_2", "0", None, 55.0, 25.0),
        ("BASE2", None, None, 55.0, 25.0),
    ]
    for tag, hfr, hrg, t0, dur in plan:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        if hfr is not None:
            env["MAHJONG_HAND_FAST_RECHECK"] = hfr
        else:
            env.pop("MAHJONG_HAND_FAST_RECHECK", None)
        if hrg is not None:
            env["MAHJONG_HAND_RECHECK_GAP"] = hrg
        else:
            env.pop("MAHJONG_HAND_RECHECK_GAP", None)
        out_file = OUT / f"hs_{tag}.json"
        out_file.unlink(missing_ok=True)
        code = f"import sys; sys.path.insert(0, r'{LIVE}'); import main_rt_handskip_ab as M; M.run_one('{tag}',{t0},{dur})"
        ts = time.time()
        proc = SP.Popen([sys.executable, "-X", "utf8", "-c", code], env=env, stdout=SP.PIPE, stderr=SP.STDOUT)
        try:
            deadline = time.time() + 180.0
            while time.time() < deadline:
                if out_file.exists() and out_file.stat().st_size > 100:
                    time.sleep(0.3)
                    break
                if proc.poll() is not None:
                    break
                time.sleep(0.4)
        finally:
            proc.kill()
            proc.wait(timeout=10)
        print(f"{tag} done in {time.time() - ts:.1f}s", flush=True)

    res = [score(OUT / f"hs_{tag}.json") for tag, *_ in plan]
    (LIVE / "main_rt_handskip_ab_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in res:
        print(json.dumps(r, ensure_ascii=False), flush=True)
