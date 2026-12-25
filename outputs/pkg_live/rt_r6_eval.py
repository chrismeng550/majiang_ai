# -*- coding: utf-8 -*-
"""RT-R6：副露候补 6s 回链 + tentative 成组 两个窄化候选的 1x 现场 A/B。

运行（Windows，串行，子进程由父进程按组设 RT_R6_CFG 环境变量）：
    .venv/Scripts/python.exe -X utf8 outputs/pkg_live/rt_r6_eval.py
组别（RT_R6_CFG）：BASE / A_W3 / A_KEEP / B_C1 / AB_W3C1，段 t0=88,dur=18（含 95.7s）。
每轮记录：副露侧（条数/member_tentative/from_misses>0/仅2 track_ids碰杠/重复重建）、
牌河侧（消失事件/消失后重现事件/消失时长分布/45px&track_id churn）、精度侧（未归属 P/R、手牌 P/R）。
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
RAW = LIVE / "rt_r6_raw"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E  # noqa: E402
from mahjong.glasses import build_glasses_view, load_ruleset_config  # noqa: E402
from mahjong.live import build_replay_document, build_simulated_document  # noqa: E402
import rt_r6_cand as C  # noqa: E402

CFGS = {
    "BASE":    {},
    "A_W3":    {"pending_window_s": 3.0},
    "A_KEEP":  {"pending_window_s": 6.0, "keep_pending_visible": True},
    "B_C1":    {"min_confirmed_members": 1},
    "AB_W3C1": {"pending_window_s": 3.0, "min_confirmed_members": 1},
}


def _track_snap(tr, mem, t, tent_frames):
    box = list(getattr(tr, "box", []) or [])
    sb = list(getattr(tr, "settled_box", []) or [])
    def _c(b):
        return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0) if len(b) >= 4 else (0.0, 0.0)
    d = math.hypot(_c(box)[0] - _c(sb)[0], _c(box)[1] - _c(sb)[1]) if len(sb) >= 4 else None
    return {
        "track_id": tr.track_id, "tile": str(tr.label or ""),
        "confirmed": bool(getattr(tr, "confirmed", False)),
        "tentative_frames": int(tent_frames.get(tr.track_id, 0)),
        "misses": int(getattr(tr, "misses", 0) or 0),
        "track_state": mem._track_state(tr) if hasattr(mem, "_track_state") else "",
        "state": str(getattr(tr, "state", "") or ""),
        "occluded": bool(getattr(tr, "occluded", False)) or str(getattr(tr, "state", "")) == "occluded",
        "tentative": bool(getattr(tr, "tentative", False)) or str(getattr(tr, "state", "")) == "tentative",
        "hits": int(getattr(tr, "hits", 0) or 0),
        "first_t": round(float(tr.first_t), 3), "last_t": round(float(tr.last_t), 3),
        "cx": round(_c(box)[0], 1), "cy": round(_c(box)[1], 1),
        "box": [round(float(v), 1) for v in box],
        "settled_box": [round(float(v), 1) for v in sb] if sb else None,
        "box_vs_settled_px": round(d, 1) if d is not None else None,
        "meld_zone": str(mem._meld_zone_of(box) or "") if hasattr(mem, "_meld_zone_of") else "",
    }


def run_one(tag: str, cfg_name: str, t0: float, dur: float) -> None:
    from mahjong import live_server as LS
    from mahjong.live_server import LiveAnalysisSession, LiveSessionRecord
    from mahjong.table_memory import TableMemory
    from mahjong.vision_auto import get_vision_engine

    tent_frames = {}
    restore = C.install_candidates(CFGS[cfg_name], tent_frames)

    video = Path(E.VIDEO)
    rules = load_ruleset_config("hainan_mahjong")
    doc = build_replay_document(build_simulated_document(rules, 0.0, 200.0, seed=3), 0.0, 200.0, mode="sync")[0]
    t_start = max(0.0, t0 - 6.0)
    t_end = min(199.0, t0 + dur + 2.0)
    analysis = LiveAnalysisSession(doc, start_time=t_start, end_time=t_end, mode="sync", video_name=video.name)
    record = LiveSessionRecord(
        session_id=f"rt6_{tag}", video_path=str(video), start_time=t_start, end_time=t_end,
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
        ana.append({"fast": bool(kw.get("fast")), "skip_hand": bool(kw.get("skip_hand")),
                    "ms": round(ms, 1), "n_rows": len(out.get("table") or []),
                    "n_cls": sum(1 for r in (out.get("table") or []) if not r.get("cls_skipped"))})
        return out

    eng.analyze_frame = wrapped_ana
    orig_detect = TableMemory._detect_melds
    seen_meld_ids = set()

    def wrapped_detect(self, t):
        before = len(self.melds)
        orig_detect(self, t)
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
                d = _track_snap(tr, self, t, tent_frames) if tr is not None else {"track_id": tid, "missing": True}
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
                    from_tr = _track_snap(ftr, self, t, tent_frames)
                    from_tr["in_gone"] = fg
            meld_dumps.append({
                "t": round(float(t), 3), "id": mid, "player": m.get("player"),
                "action": m.get("action"), "tile": m.get("tile"), "tiles": m.get("tiles"),
                "source": m.get("source"), "uncertain": m.get("uncertain"),
                "n_track_ids": len(m.get("track_ids") or []),
                "track_ids": m.get("track_ids"), "from_track_id": ftid,
                "members": members, "from_track": from_tr, "boxes": m.get("boxes"),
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
        restore()

    for s in snaps:
        auto = {"ok": True, "hand_tiles": s["hand_tiles"], "hand": [],
                "table": s["table"], "table_history": s["table_history"],
                "melds": s["melds"], "turn": s["turn"] or {}}
        try:
            v = build_glasses_view(doc, rules, {}, s["hand_tiles"], float(s["t"] or 0.0), {},
                                   auto_result=auto, owner_enabled=False)
            un = v["rivers"].get("未归属", {}).get("ordered") or []
            s["unowned"] = [str(x.get("tile")) for x in un]
        except Exception:
            s["unowned"] = []

    out = {"tag": tag, "cfg": cfg_name, "t0": t0, "dur": dur,
           "status": record.auto_status, "error": record.auto_error,
           "config": CFGS[cfg_name], "snaps": snaps, "ana": ana, "meld_dumps": meld_dumps}
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"rt6_{tag}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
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


def _river_events(snaps, seg_lo, seg_hi):
    """牌河侧：table_history 按 track_id 的消失事件、消失后重现事件、消失时长分布。"""
    last_seen = {}
    reappear_durs = []
    for s in snaps:
        t = float(s["t"]) if s.get("t") is not None else None
        if t is None:
            continue
        cur = {r.get("track_id"): r for r in s["table_history"] if r.get("track_id") is not None}
        for tid in cur:
            if tid in last_seen and seg_lo <= t <= seg_hi:
                gap = t - last_seen[tid]
                if gap >= 2.0:
                    reappear_durs.append(round(gap, 2))
            last_seen[tid] = t
    bins = collections.Counter()
    for d in reappear_durs:
        if d < 4.0:
            bins["2_4s"] += 1
        elif d <= 7.0:
            bins["4_7s"] += 1
        else:
            bins["gt7s"] += 1
    return {"reappear_count": len(reappear_durs), "bins": dict(bins),
            "durs": reappear_durs, "max_dur": max(reappear_durs) if reappear_durs else 0.0}


def _churn(snaps):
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

    # 副露侧
    md = d.get("meld_dumps") or []
    n_tent = sum(1 for m in md for x in m["members"] if x.get("tentative"))
    n_from_miss = sum(1 for m in md if m.get("from_track") and int(m["from_track"].get("misses") or 0) > 0)
    n_lt3 = sum(1 for m in md if m.get("action") in ("peng", "gang", "ming_gang") and len(m.get("track_ids") or []) < 3)
    # 同一副露重复重建：同 (player, action, tile) 在 6s 内出现次数 - 1
    rebuild = 0
    by_key = collections.defaultdict(list)
    for m in md:
        by_key[(m.get("player"), m.get("action"), m.get("tile"))].append(float(m["t"]))
    for ts in by_key.values():
        ts.sort()
        for i in range(1, len(ts)):
            if ts[i] - ts[i - 1] <= 6.0:
                rebuild += 1

    riv = _river_events(snaps, seg[0], seg[1])
    return {
        "tag": d["tag"], "cfg": d["cfg"], "status": d["status"], "error": d["error"],
        "n_snaps": len(snaps), "fps": round(len(snaps) / d["dur"], 3),
        "ana_ms_mean": round(statistics.mean([a["ms"] for a in ana]), 1) if ana else None,
        "lag_p90": round(ls[min(len(ls) - 1, int(0.9 * len(ls)))], 3) if ls else None,
        "unowned_full_P": round(fh / max(1, fp), 4), "unowned_full_R": round(fh / max(1, fg), 4),
        "hand_P": round(hp / max(1, hr), 4), "hand_R": round(hp / max(1, hg), 4),
        "churn": _churn(snaps),
        "n_melds": len(md), "n_member_tentative": n_tent, "n_from_misses_gt0": n_from_miss,
        "n_peng_gang_lt3": n_lt3, "n_rebuild": rebuild,
        "reappear_count": riv["reappear_count"], "reappear_bins": riv["bins"],
        "reappear_max_dur": riv["max_dur"],
    }


def main():
    # 4 组 × 3 轮交叉（0,A,B,AB 交替）；A=A_W3，B=B_C1，AB=AB_W3C1；另每轮附 A_KEEP 作 A② 参考
    groups = ["BASE", "A_W3", "B_C1", "AB_W3C1"]
    plan = []
    for rnd in range(3):
        for g in groups:
            plan.append((f"{g}_r{rnd+1}", g, 88.0, 18.0))
    # A_KEEP 单独 3 轮（作为 A② 候补期间保留在视图的参考）
    for rnd in range(3):
        plan.append((f"A_KEEP_r{rnd+1}", "A_KEEP", 88.0, 18.0))

    results = []
    for tag, cfg, t0, dur in plan:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["RT_R6_CFG"] = cfg
        out_file = RAW / f"rt6_{tag}.json"
        out_file.unlink(missing_ok=True)
        code = f"import sys; sys.path.insert(0, r'{LIVE}'); import rt_r6_eval as M; M.run_one('{tag}','{cfg}',{t0},{dur})"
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
        print(f"{tag:14s} ({time.time()-ts:.1f}s) fps={sc['fps']} ana={sc['ana_ms_mean']} "
              f"melds={sc['n_melds']} tent={sc['n_member_tentative']} lt3={sc['n_peng_gang_lt3']} "
              f"rebuild={sc['n_rebuild']} reappear={sc['reappear_count']}({sc['reappear_bins']}) "
              f"unowned_P={sc['unowned_full_P']} R={sc['unowned_full_R']} hand_P={sc['hand_P']} churn={sc['churn']}", flush=True)

    (LIVE / "rt_r6_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for g in groups + ["A_KEEP"]:
        rows = [r for r in results if r["cfg"] == g and not (r["ana_ms_mean"] and r["ana_ms_mean"] > 900) and r["fps"] >= 0.9]
        if not rows:
            continue
        def m(k): return round(statistics.mean([r[k] for r in rows]), 4)
        print(f"AGG {g:8s} n={len(rows)} fps={m('fps')} melds={m('n_melds')} tent={m('n_member_tentative')} "
              f"lt3={m('n_peng_gang_lt3')} rebuild={m('n_rebuild')} reappear={m('reappear_count')} "
              f"bins4_7={m('reappear_bins') if False else round(statistics.mean([r['reappear_bins'].get('4_7s',0) for r in rows]),2)} "
              f"unowned_P={m('unowned_full_P')} R={m('unowned_full_R')} hand_P={m('hand_P')} "
              f"churn={[round(statistics.mean([r['churn'][i] for r in rows]),1) for i in range(3)]}", flush=True)


if __name__ == "__main__":
    main()
