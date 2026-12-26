# -*- coding: utf-8 -*-
"""复现用户截图时刻（t≈78s）：账本里有多少张、HUD 实际会显示几张、确认延迟多久。

只读调用生产调度线程 _auto_worker，不改项目代码。
用法：
  python probe_t78.py --ep auto --start 0 --end 78 --tag gpu
  python probe_t78.py --ep cpu  --start 0 --end 78 --tag cpu
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
sys.path.insert(0, str(ROOT))

VIDEO = ROOT / "data" / "uploads" / "麻将素材1.mp4"


class _StubDoc:
    setup = {"dealer": "我"}

    def __init__(self, rules):
        self._rules = rules

    def effective_rules(self):
        return self._rules


def hud_visible(rows):
    """复刻 glasses.py 未归属栏的过滤：只留已确认的牌。"""
    out = []
    for r in rows:
        tile = str(r.get("tile") or "")
        if not tile or tile == "?":
            continue
        if r.get("tentative") and not r.get("confirmed"):
            continue
        if r.get("meld") or r.get("marked") or r.get("predeal") or r.get("claimed"):
            continue
        out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", default="auto", choices=["auto", "cpu"])
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=78.0)
    ap.add_argument("--tag", default="gpu")
    ap.add_argument("--attribute", action="store_true", help="记录账本视图链每一层删掉了哪些轨迹")
    args = ap.parse_args()

    os.environ["MAHJONG_ORT_EP"] = args.ep

    from mahjong.glasses import load_ruleset_config
    from mahjong.live_server import LiveSessionRecord, _auto_worker
    from mahjong.vision_auto import get_vision_engine

    stage_log: list = []
    holder: dict = {"rec": None}
    if args.attribute:
        import mahjong.live_server as LS

        def wrap(name, fn):
            def inner(rows, *a, **kw):
                rows = list(rows or [])
                before = {r.get("track_id"): r for r in rows if isinstance(r, dict)}
                out = fn(rows, *a, **kw)
                after = {r.get("track_id") for r in out if isinstance(r, dict)}
                removed = [tid for tid in before if tid is not None and tid not in after]
                if removed:
                    r0 = holder["rec"]
                    stage_log.append({"stage": name, "wall": round(time.monotonic(), 2),
                                      "t": round(float(getattr(r0, "target_t", 0.0) or 0.0), 2) if r0 else None,
                                      "n_in": len(before), "n_out": len(after),
                                      "removed": sorted(removed),
                                      "rows": [{"track_id": tid,
                                                "tile": str(before[tid].get("tile") or ""),
                                                "box": list(before[tid].get("box") or [])[:4],
                                                "occluded": bool(before[tid].get("occluded")),
                                                "tentative": bool(before[tid].get("tentative")),
                                                "confirmed": bool(before[tid].get("confirmed")),
                                                "misses": before[tid].get("misses"),
                                                "det_conf": before[tid].get("det_conf")}
                                               for tid in sorted(removed)]})
                _rec = holder["rec"]
                _ar = getattr(_rec, "auto_result", None) if _rec is not None else None
                _pool = {}
                if isinstance(_ar, dict):
                    for _key in ("table_history", "table"):
                        for _r in (_ar.get(_key) or []):
                            if isinstance(_r, dict) and _r.get("track_id") is not None:
                                _pool.setdefault(_r["track_id"], _r)
                for _e in stage_log[-1]["rows"]:
                    _src = _pool.get(_e["track_id"], {})
                    for _k in ("det_tile", "det_conf", "cls_tile", "cls_conf", "class_top3",
                               "cls_source", "roi", "quality", "sharpness", "misses", "source", "zone"):
                        if _k in _src:
                            _e[_k] = _src[_k]
                return out
            return inner

        LS._drop_stale_occluded_history = wrap("1_drop_stale_occluded", LS._drop_stale_occluded_history)
        LS.filter_dead_history_rows = wrap("2_dead_ledger_view", LS.filter_dead_history_rows)
        LS._filter_hand_band_history = wrap("3_hand_band", LS._filter_hand_band_history)
        LS.apply_fp_filter = wrap("4_fp_filter", LS.apply_fp_filter)

    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    print(f"[{args.tag}] providers cls={eng._classifier.get_providers()} "
          f"det={type(eng._detector.predictor).__name__}", flush=True)

    learning_dir = tempfile.mkdtemp(prefix="probe_t78_")
    rec = LiveSessionRecord(session_id="probe", video_path=str(VIDEO), start_time=float(args.start),
                            end_time=float(args.end), doc=_StubDoc(rules), mode="doc",
                            video_name=VIDEO.name, analysis=None)
    rec.learning_dir = learning_dir
    rec.target_t = float(args.start)
    rec.auto_enabled = True
    holder["rec"] = rec

    worker = threading.Thread(target=_auto_worker, args=(rec,), daemon=True, name="probe-auto")
    worker.start()
    t_wait = time.monotonic()
    while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic() - t_wait < 120:
        time.sleep(0.1)
    if rec.auto_status != "running":
        shutil.rmtree(learning_dir, ignore_errors=True)
        raise SystemExit(f"识别线程未启动：{rec.auto_status} {rec.auto_error}")

    wall0 = time.monotonic()
    stop_evt = threading.Event()
    tracks: dict = {}
    samples: list = []
    n_results = 0
    seen_keys: set = set()
    hist_count_series: list = []
    dropped_ids: dict = {}
    ever_in_hist: set = set()

    def clock():
        while not stop_evt.is_set():
            ct = args.start + (time.monotonic() - wall0)
            if ct >= args.end:
                rec.target_t = float(args.end)
                break
            rec.target_t = float(ct)
            time.sleep(0.05)

    def sampler():
        nonlocal n_results
        while not stop_evt.is_set():
            with rec.auto_lock:
                res = rec.auto_result
            if isinstance(res, dict):
                rt = float(res.get("t", 0.0))
                key = (round(rt, 2), round(float(res.get("input_t", rt)), 3))
                if key not in seen_keys:
                    seen_keys.add(key)
                    n_results += 1
                    for r in (res.get("table") or []):
                        if not isinstance(r, dict) or r.get("track_id") is None:
                            continue
                        d = tracks.setdefault(r["track_id"], {"first_table": rt, "first_hist": None,
                                                            "tiles": [], "confirmed_at": None,
                                                            "hist_last": None, "hist_spans": []})
                        tile = str(r.get("tile") or "")
                        if not d["tiles"] or d["tiles"][-1] != tile:
                            d["tiles"].append(tile)
                for r in (res.get("table_history") or []):
                    if not isinstance(r, dict):
                        continue
                    tid = r.get("track_id")
                    if tid is None:
                        continue
                    d = tracks.setdefault(tid, {"first_table": None, "first_hist": rt,
                                                "tiles": [], "confirmed_at": None,
                                                "hist_last": rt, "hist_spans": [[rt, rt]]})
                    if d["first_hist"] is None:
                        d["first_hist"] = rt
                    if d["hist_last"] is None:
                        d["hist_last"] = rt
                        d["hist_spans"] = [[rt, rt]]
                    elif rt - d["hist_last"] > 1.0:  # 中途消失过又回来
                        d["hist_spans"].append([rt, rt])
                    d["hist_last"] = rt
                    ever_in_hist.add(tid)
                    if d["confirmed_at"] is None and bool(r.get("confirmed")) and not bool(r.get("tentative")):
                        d["confirmed_at"] = rt
                cur_hist = {r.get("track_id") for r in (res.get("table_history") or [])
                            if isinstance(r, dict) and r.get("track_id") is not None}
                hist_count_series.append([round(rt, 2), len(cur_hist)])
                for tid in ever_in_hist - cur_hist:
                    dropped_ids.setdefault(tid, rt)
                samples.append({"wall": time.monotonic() - wall0, "t": float(res.get("t", 0.0))})
            time.sleep(0.15)

    th_c = threading.Thread(target=clock, daemon=True)
    th_s = threading.Thread(target=sampler, daemon=True)
    th_c.start()
    th_s.start()
    th_c.join(timeout=(args.end - args.start) + 30)
    time.sleep(1.5)  # 让最后一帧结果落定
    stop_evt.set()
    th_s.join(timeout=3)
    rec.auto_stop.set()
    worker.join(timeout=10)

    with rec.auto_lock:
        res = rec.auto_result if isinstance(rec.auto_result, dict) else {}
    hist = [r for r in (res.get("table_history") or []) if isinstance(r, dict)]
    vis = hud_visible(hist)
    table_now = [r for r in (res.get("table") or []) if isinstance(r, dict)]

    conf_delays = [d["confirmed_at"] - d["first_hist"] for d in tracks.values()
                   if d["confirmed_at"] is not None and d["first_hist"] is not None]
    never = [tid for tid, d in tracks.items() if d["confirmed_at"] is None]
    flips = sum(1 for d in tracks.values() if len(d["tiles"]) > 1)
    # 桌面出现 → 进账本（HUD 才会显示）的延迟
    show_delays = [d["first_hist"] - d["first_table"] for d in tracks.values()
                   if d["first_hist"] is not None and d["first_table"] is not None]
    never_in_hist = [tid for tid, d in tracks.items() if d["first_hist"] is None]

    out = {
        "tag": args.tag, "ep": args.ep, "segment": [args.start, args.end],
        "result_t": float(res.get("t", 0.0)), "n_results": n_results,
        "wall_s": round(time.monotonic() - wall0, 1),
        "fps": round(n_results / max(args.end - args.start, 1e-6), 3),
        "table_history_rows": len(hist),
        "hud_visible_rows": len(vis),
        "hidden_by_confirm_gate": len(hist) - len(vis),
        "table_now_rows": len(table_now),
        "confirm_delay_s": {"n": len(conf_delays),
                            "mean": round(statistics.mean(conf_delays), 3) if conf_delays else None,
                            "p50": round(statistics.median(conf_delays), 3) if conf_delays else None,
                            "max": round(max(conf_delays), 3) if conf_delays else None},
        "table_to_hud_delay_s": {"n": len(show_delays),
                                 "mean": round(statistics.mean(show_delays), 3) if show_delays else None,
                                 "p50": round(statistics.median(show_delays), 3) if show_delays else None,
                                 "p90": round(sorted(show_delays)[max(0, int(len(show_delays) * 0.9) - 1)], 3)
                                 if len(show_delays) > 1 else None,
                                 "max": round(max(show_delays), 3) if show_delays else None},
        "never_shown_in_hud": len(never_in_hist),
        "never_confirmed": len(never),
        "hist_peak": max((c for _, c in hist_count_series), default=0),
        "hist_final": hist_count_series[-1][1] if hist_count_series else 0,
        "hist_dropped_after_shown": len(dropped_ids),
        "hist_dropped_ids": {str(k): round(v, 2) for k, v in list(dropped_ids.items())[:20]},
        "hist_count_series_tail": hist_count_series[-12:],
        "track_detail": {
            str(tid): {"first_table": d.get("first_table"), "first_hist": d.get("first_hist"),
                       "confirmed_at": d.get("confirmed_at"), "tiles": d.get("tiles"),
                       "hist_spans": [[round(a, 2), round(b, 2)] for a, b in d.get("hist_spans", [])]}
            for tid, d in tracks.items()
        },
        "name_flips": flips,
        "visible_tiles": [str(r.get("tile")) for r in vis],
        "hidden_tiles": [str(r.get("tile")) for r in hist if r not in vis],
    }
    if args.attribute:
        by_stage: dict = {}
        for e in stage_log:
            s = by_stage.setdefault(e["stage"], {"calls_with_removal": 0, "rows_removed": 0, "ids": set()})
            s["calls_with_removal"] += 1
            s["rows_removed"] += len(e["removed"])
            s["ids"].update(e["removed"])
        out["stage_attribution"] = {
            k: {"calls_with_removal": v["calls_with_removal"], "rows_removed": v["rows_removed"],
                "unique_ids": len(v["ids"]), "ids": sorted(v["ids"])[:40]}
            for k, v in by_stage.items()
        }
        out["stage_events_tail"] = [{k: v for k, v in e.items() if k != "rows"} for e in stage_log[-25:]]

        # 判定被删的行是真牌还是误检（只在有标注覆盖的时刻判定）
        gt_rows: list = []
        gp = ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl"
        if gp.exists():
            for line in gp.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if line:
                    gt_rows.append(json.loads(line))
        gt_times = sorted({round(float(g["t_ms"]) / 1000.0, 2) for g in gt_rows})

        def judge(box, t, pred_tile):
            if not box or len(box) < 4 or t is None:
                return "unknown", None
            near = [x for x in gt_times if abs(x - t) <= 0.6]
            if not near:
                return "unknown", None
            tm = min(near, key=lambda x: abs(x - t))
            cx = (float(box[0]) + float(box[2])) / 2.0
            cy = (float(box[1]) + float(box[3])) / 2.0
            best, bd = None, 45.0
            for g in gt_rows:
                if abs(float(g["t_ms"]) / 1000.0 - tm) > 0.01 or str(g.get("zone")) == "我手牌":
                    continue
                d = ((float(g["cx"]) - cx) ** 2 + (float(g["cy"]) - cy) ** 2) ** 0.5
                if d <= bd:
                    bd, best = d, g
            if best is None:
                return "false_positive", None
            gt_tile = str(best.get("tile"))
            return ("real_same_name" if gt_tile == str(pred_tile) else "real_wrong_name"), gt_tile

        verdict: dict = {}
        samples: list = []
        for e in stage_log:
            sv = verdict.setdefault(e["stage"], {"real_same_name": 0, "real_wrong_name": 0,
                                                 "false_positive": 0, "unknown": 0})
            for r in e["rows"]:
                kind, gt_tile = judge(r["box"], e["t"], r["tile"])
                sv[kind] += 1
                if True:
                    samples.append({**r, "stage": e["stage"], "t": e["t"], "track_id": r["track_id"], "pred_tile": r["tile"], "gt_tile": gt_tile, "verdict": kind})
        out["removal_verdict"] = verdict
        out["removal_samples"] = samples
    dst = Path(r"D://AI-Projects//mahjong_ai_v1//outputs//handoff_1226//C_perception//out") / f"probe_t78_{args.tag}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(learning_dir, ignore_errors=True)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
