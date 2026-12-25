# -*- coding: utf-8 -*-
"""RT-R5：干净独占 CPU 的 1x 速度 A/B（MAHJONG_HAND_PACE_V2）+ 95.7s 假副露现场取证。

运行（Windows，仓库根目录；本脚本是唯一持 RT.lock 的 1x 进程，串行跑子进程）：
    .venv/Scripts/python.exe -X utf8 outputs/pkg_live/rt_r5_speed_ab.py
子进程环境变量由父进程按组设置：
    MAHJONG_HAND_PACE_V2=0 | 1
    MAHJONG_HAND_RECHECK_GAP=2.4（仅 1g 组）
    MAHJONG_HAND_FAST_RECHECK 由 live_server 按 pace_v2 自动设默认（0/1）
段：t0=55 dur=25（含 75.377s 截图）、t0=88 dur=18（含 95.7s 截图）。
子进程写完 <tag>.json 后 sleep(600)，父进程确认文件写完后 kill 自己启动的子进程（避免 CRT 僵尸锁）。
"""
from __future__ import annotations
import collections
import json
import math
import os
import statistics
import subprocess as SP
import sys
import threading
import time
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
RAW = LIVE / "rt_r5_raw"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E  # noqa: E402
from mahjong.glasses import build_glasses_view, load_ruleset_config  # noqa: E402
from mahjong.live import build_replay_document, build_simulated_document  # noqa: E402


def _track_snap(tr, mem, t):
    box = list(getattr(tr, "box", []) or [])
    sb = list(getattr(tr, "settled_box", []) or [])
    def _c(b):
        return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0) if len(b) >= 4 else (0.0, 0.0)
    d = math.hypot(_c(box)[0] - _c(sb)[0], _c(box)[1] - _c(sb)[1]) if len(sb) >= 4 else None
    return {
        "track_id": tr.track_id, "tile": str(tr.label or ""),
        "misses": int(getattr(tr, "misses", 0) or 0),
        "track_state": mem._track_state(tr) if hasattr(mem, "_track_state") else "",
        "state": str(getattr(tr, "state", "") or ""),
        "occluded": bool(getattr(tr, "occluded", False)) or str(getattr(tr, "state", "")) == "occluded",
        "tentative": bool(getattr(tr, "tentative", False)) or str(getattr(tr, "state", "")) == "tentative",
        "hits": int(getattr(tr, "hits", 0) or 0),
        "settled": bool(getattr(tr, "settled", False)),
        "collision": bool(getattr(tr, "collision", False)),
        "first_t": round(float(tr.first_t), 3), "last_t": round(float(tr.last_t), 3),
        "box": [round(float(v), 1) for v in box],
        "settled_box": [round(float(v), 1) for v in sb] if sb else None,
        "box_vs_settled_px": round(d, 1) if d is not None else None,
        "meld_zone": str(mem._meld_zone_of(box) or "") if hasattr(mem, "_meld_zone_of") else "",
    }


def run_one(tag: str, t0: float, dur: float) -> None:
    from mahjong import live_server as LS
    from mahjong.live_server import LiveAnalysisSession, LiveSessionRecord
    from mahjong.table_memory import TableMemory
    from mahjong.vision_auto import get_vision_engine

    video = Path(E.VIDEO)
    rules = load_ruleset_config("hainan_mahjong")
    doc = build_replay_document(build_simulated_document(rules, 0.0, 200.0, seed=3), 0.0, 200.0, mode="sync")[0]
    t_start = max(0.0, t0 - 6.0)
    t_end = min(199.0, t0 + dur + 2.0)
    analysis = LiveAnalysisSession(doc, start_time=t_start, end_time=t_end, mode="sync", video_name=video.name)
    record = LiveSessionRecord(
        session_id=f"rt5_{tag}", video_path=str(video), start_time=t_start, end_time=t_end,
        doc=doc, mode="sync", video_name=video.name, analysis=analysis, rule_set_id="hainan_mahjong",
        rule_name="海南麻将", own_hand=[], learning_dir=None, auto_enabled=True, auto_status="warming",
        target_t=t_start, owner_enabled=False,
    )
    eng = get_vision_engine()
    orig_ana = eng.analyze_frame
    ana = []
    meld_dumps = []

    def wrapped_ana(frame, rules_, *a, **kw):
        ts = time.perf_counter()
        out = orig_ana(frame, rules_, *a, **kw)
        ms = (time.perf_counter() - ts) * 1000
        ana.append({
            "fast": bool(kw.get("fast")), "skip_hand": bool(kw.get("skip_hand")),
            "ms": round(ms, 1), "n_rows": len(out.get("table") or []),
            "n_cls": sum(1 for r in (out.get("table") or []) if not r.get("cls_skipped")),
        })
        return out

    eng.analyze_frame = wrapped_ana

    # 现场取证：包装 _detect_melds，凡新出现副露就逐成员 dump 轨迹物理字段
    orig_detect = TableMemory._detect_melds
    seen_meld_ids = set()

    def wrapped_detect(self, t):
        before = len(self.melds)
        orig_detect(self, t)
        gone_ids = {getattr(g, "track_id", None) for g in getattr(self, "_gone", ())}
        for m in self.melds[before:]:
            mid = int(m["id"])
            if mid in seen_meld_ids:
                continue
            seen_meld_ids.add(mid)
            members = []
            for tid in m.get("track_ids") or []:
                tr = self._tracks.get(tid)
                in_gone = False
                if tr is None:
                    tr = next((g for g in self._gone if g.track_id == tid), None)
                    in_gone = True
                d = _track_snap(tr, self, t) if tr is not None else {"track_id": tid, "missing": True}
                d["in_gone"] = in_gone
                members.append(d)
            ftid = m.get("from_track_id")
            from_tr = None
            if ftid is not None:
                ftr = self._tracks.get(int(ftid))
                fg = False
                if ftr is None:
                    ftr = next((g for g in self._gone if g.track_id == int(ftid)), None)
                    fg = True
                if ftr is not None:
                    from_tr = _track_snap(ftr, self, t)
                    from_tr["in_gone"] = fg
            meld_dumps.append({
                "t": round(float(t), 3), "id": mid, "player": m.get("player"),
                "action": m.get("action"), "tile": m.get("tile"), "tiles": m.get("tiles"),
                "source": m.get("source"), "uncertain": m.get("uncertain"),
                "n_track_ids": len(m.get("track_ids") or []),
                "track_ids": m.get("track_ids"), "from_track_id": ftid,
                "members": members, "from_track": from_tr,
                "boxes": m.get("boxes"),
            })

    TableMemory._detect_melds = wrapped_detect

    snaps = []
    stop = threading.Event()
    last_id = [None]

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
        TableMemory._detect_melds = orig_detect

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

    out = {
        "tag": tag, "t0": t0, "dur": dur, "status": record.auto_status, "error": record.auto_error,
        "env_pace_v2": os.environ.get("MAHJONG_HAND_PACE_V2"),
        "env_hfr": os.environ.get("MAHJONG_HAND_FAST_RECHECK"),
        "env_hrg": os.environ.get("MAHJONG_HAND_RECHECK_GAP"),
        "snaps": snaps, "ana": ana, "meld_dumps": meld_dumps,
    }
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"rt5_{tag}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    sys.stdout.flush(); sys.stderr.flush()
    time.sleep(600)


def _one2one(pred, grows):
    pairs = []
    for i, p in enumerate(pred):
        for j, g in enumerate(grows):
            dd = math.hypot(p["cx"] - g["cx"], p["cy"] - g["cy"])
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


def _churn(snaps):
    """相邻快照 table_history 的 45px 位置消失/改名/逆序对（与 L.eval_frames 同口径）。"""
    prev = None
    rem = ren = inv = 0
    for s in snaps:
        cur = [((r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2, str(r.get("tile") or ""))
               for r in s["table_history"] if r.get("box") and len(r["box"]) >= 4]
        if prev is not None:
            used = set(); pairs = []
            for i, (px, py, pt) in enumerate(prev):
                best, bd = None, 45.0
                for j, (cx, cy, ct) in enumerate(cur):
                    if j in used:
                        continue
                    d = math.hypot(px - cx, py - cy)
                    if d <= bd:
                        bd, best = d, j
                if best is None:
                    rem += 1
                else:
                    used.add(best); pairs.append((i, best))
                    if prev[i][2] != cur[best][2]:
                        ren += 1
            seq = [b for _, b in sorted(pairs)]
            inv += sum(1 for a in range(len(seq)) for b in range(a + 1, len(seq)) if seq[a] > seq[b])
        prev = cur
    return [rem, ren, inv]


def score(raw_p: Path) -> dict:
    import main_rt_deadledger_ab as D
    d = json.loads(raw_p.read_text(encoding="utf-8"))
    seg = (d["t0"], d["t0"] + d["dur"])
    snaps = sorted([s for s in d["snaps"] if s.get("t") is not None], key=lambda x: float(x["t"]))
    ana = d["ana"]
    lags = [max(0.0, float(s["play_t"]) - float(s["t"])) for s in snaps]
    ls = sorted(lags)
    full_gt, _ = D.load_gt_v4((seg[0] - 1, seg[1] + 1))
    full_gt = {k: [{"tile": str(g["tile"]), "cx": float(g["cx"]), "cy": float(g["cy"])} for g in v]
               for k, v in full_gt.items()}
    # 手牌 GT
    gt_h = collections.defaultdict(list)
    for line in (ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl").open(encoding="utf-8-sig"):
        if not line.strip():
            continue
        r = json.loads(line)
        t = float(r["t_ms"]) / 1000.0
        if not (seg[0] - 1 <= t <= seg[1] + 1):
            continue
        if str(r.get("zone")) == "我手牌" and str(r.get("tile") or "") not in ("", "未知"):
            gt_h[int(r["t_ms"])].append(str(r["tile"]))

    fh = fp = fg = fm = 0
    for k, gl in full_gt.items():
        t = k / 1000.0
        if not (seg[0] <= t <= seg[1]):
            continue
        c = [s for s in snaps if abs(float(s["t"]) - t) <= 0.45]
        if not c:
            continue
        s = min(c, key=lambda x: abs(float(x["t"]) - t))
        rows = [{"tile": str(r.get("tile")), "cx": (r["box"][0] + r["box"][2]) / 2, "cy": (r["box"][1] + r["box"][3]) / 2}
                for r in s["table_history"] if r.get("box") and r.get("tile")]
        h, m, p, g = _one2one(rows, gl)
        fh += h; fp += p; fg += g; fm += m

    hp = hr = hg = 0
    for k, gl in gt_h.items():
        t = k / 1000.0
        if not (seg[0] <= t <= seg[1]):
            continue
        c = [s for s in snaps if abs(float(s["t"]) - t) <= 0.45]
        if not c:
            continue
        s = min(c, key=lambda x: abs(float(x["t"]) - t))
        hc, gc = collections.Counter(s["hand_tiles"]), collections.Counter(gl)
        hp += sum(min(v, gc[n]) for n, v in hc.items())
        hr += sum(hc.values()); hg += sum(gc.values())

    fa = [a["ms"] for a in ana if a["fast"]]
    na = [a["ms"] for a in ana if not a["fast"]]
    return {
        "tag": d["tag"], "t0": d["t0"], "dur": d["dur"], "status": d["status"],
        "env_pace_v2": d["env_pace_v2"], "env_hfr": d["env_hfr"], "env_hrg": d["env_hrg"],
        "n_snaps": len(snaps), "fps": round(len(snaps) / d["dur"], 3),
        "fast_ratio": round(sum(1 for s in snaps if s["fast"]) / max(1, len(snaps)), 3),
        "skip_hand_share": round(sum(1 for a in ana if a["skip_hand"]) / max(1, len(ana)), 3),
        "lag_mean": round(statistics.mean(lags), 3) if lags else None,
        "lag_p50": round(ls[min(len(ls) - 1, int(0.5 * len(ls)))], 3) if ls else None,
        "lag_p90": round(ls[min(len(ls) - 1, int(0.9 * len(ls)))], 3) if ls else None,
        "ana_ms_mean": round(statistics.mean([a["ms"] for a in ana]), 1) if ana else None,
        "ana_ms_fast_mean": round(statistics.mean(fa), 1) if fa else None,
        "ana_ms_full_mean": round(statistics.mean(na), 1) if na else None,
        "cls_rows_mean": round(statistics.mean([a["n_cls"] for a in ana]), 2) if ana else None,
        "unowned_full_P": round(fh / max(1, fp), 4), "unowned_full_R": round(fh / max(1, fg), 4),
        "unowned_full_top1": round(fh / max(1, fm), 4),
        "hand_P": round(hp / max(1, hr), 4), "hand_R": round(hp / max(1, hg), 4),
        "churn": _churn(snaps),
        "n_meld_dumps": len(d.get("meld_dumps") or []),
    }


def _run_plan() -> list[tuple]:
    """3 组 × 2 段 × 3 轮，交叉交替（同一组不连跑 3 次），避免热漂移。"""
    groups = [("V0", "0", None), ("V1", "1", None), ("V1G24", "1", "2.4")]
    plan = []
    for rnd in range(3):
        for seg, t0, dur in (("S55", 55.0, 25.0), ("S88", 88.0, 18.0)):
            for gname, v2, gap in groups:
                plan.append((f"{seg}_{gname}_r{rnd+1}", v2, gap, t0, dur))
    return plan


def main():
    plan = _run_plan()
    results = []
    for tag, v2, gap, t0, dur in plan:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["MAHJONG_HAND_PACE_V2"] = v2
        if gap is not None:
            env["MAHJONG_HAND_RECHECK_GAP"] = gap
        else:
            env.pop("MAHJONG_HAND_RECHECK_GAP", None)
        out_file = RAW / f"rt5_{tag}.json"
        out_file.unlink(missing_ok=True)
        code = f"import sys; sys.path.insert(0, r'{LIVE}'); import rt_r5_speed_ab as M; M.run_one('{tag}',{t0},{dur})"
        ts = time.time()
        proc = SP.Popen([sys.executable, "-X", "utf8", "-c", code], env=env,
                        stdout=SP.PIPE, stderr=SP.STDOUT)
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
            proc.kill(); proc.wait(timeout=10)
        sc = score(out_file)
        results.append(sc)
        print(f"{tag} ({time.time()-ts:.1f}s) fps={sc['fps']} lagP90={sc['lag_p90']} "
              f"ana_ms={sc['ana_ms_mean']} hand_P={sc['hand_P']} unowned_P={sc['unowned_full_P']} "
              f"R={sc['unowned_full_R']} churn={sc['churn']}", flush=True)

    # 汇总交叉三轮均值与波动
    agg = {}
    for seg in ("S55", "S88"):
        for gname in ("V0", "V1", "V1G24"):
            rows = [r for r in results if r["tag"].startswith(seg + "_" + gname + "_")]
            stats = {}
            for k in ("fps", "lag_mean", "lag_p90", "ana_ms_mean", "fast_ratio", "skip_hand_share",
                      "hand_P", "hand_R", "unowned_full_P", "unowned_full_R", "unowned_full_top1"):
                vals = [r[k] for r in rows if r.get(k) is not None]
                stats[k] = {"mean": round(statistics.mean(vals), 4) if vals else None,
                            "std": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
                            "rounds": vals}
            agg[f"{seg}_{gname}"] = stats
    (LIVE / "rt_r5_speed_ab_results.json").write_text(
        json.dumps({"per_round": results, "aggregate": agg}, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in agg.items():
        print(f"AGG {k} fps={v['fps']['mean']}±{v['fps']['std']} lagP90={v['lag_p90']['mean']} "
              f"ana_ms={v['ana_ms_mean']['mean']} hand_P={v['hand_P']['mean']} "
              f"unowned_P={v['unowned_full_P']['mean']} R={v['unowned_full_R']['mean']}", flush=True)


if __name__ == "__main__":
    main()
