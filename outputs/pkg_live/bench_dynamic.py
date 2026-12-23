# -*- coding: utf-8 -*-
"""动态回放基准：按 1x 时钟驱动真实实时识别线程（`_auto_worker`），量化“动态视频里确认慢/满屏待确认”。

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/bench_dynamic.py --tag baseline
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/bench_dynamic.py --tag p0 --segments 40:100,280:320 --speed 1.0

指标（每段）：
  - 有效帧率：识别线程实际产出结果的帧数 / 视频秒数（1x 下 >1 才跟得上）
  - 滞后 lag = 当前播放时间 - 最新结果时间（采样 p50/p90/max）
  - 可见桌面牌数、待确认占比（zone_uncertain 或 zone 为空）、已锁定占比
  - 有标注的时点（|结果 t - 标注 t| <= tol）按 45px 最近邻配对：牌名 Top1、归属确定率
  - 单帧推理耗时（analyze_frame 调用耗时，区分 fast/完整）
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "eval_bench"))
# track 级指标：纯函数库，只读 results_dump + GT，不改采样/调度/旧字段。
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live_audit"))
try:
    from track_metrics_lib import compute_track_metrics, load_owner_gt, compute_owner_metrics
except ImportError:  # 库缺失时基准仍可独立运行，仅新字段标记为不可用
    compute_track_metrics = None
    load_owner_gt = None
    compute_owner_metrics = None

DEFAULT_VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
DEFAULT_LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
DEFAULT_OWNER_GT = ROOT / "outputs" / "pkg_step5" / "owner_events_gt.jsonl"
MATCH_PX = 45.0


class _StubDoc:
    setup = {"dealer": "我"}

    def __init__(self, rules):
        self._rules = rules

    def effective_rules(self):
        return self._rules


def _load_gt(labels_path: Path):
    """按时间聚合标注：{t_ms: [(tile, cx, cy, zone)]}。"""
    by_t: dict[int, list[dict]] = {}
    if not labels_path.exists():
        return by_t
    for line in labels_path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if str(r.get("zone") or "") == "我手牌" or str(r.get("tile") or "") in ("", "未知"):
            continue   # 只拿桌面牌标注比桌面识别结果（手牌另由 hand_tiles 评估）
        by_t.setdefault(int(r["t_ms"]), []).append(r)
    return by_t


def _match_gt(rows, gt_rows):
    """预测行 → GT 最近邻（45px 内）配对。返回 (correct, matched, wrong_pairs, gt_total)。

    matched 是“显示的桌面行里能在标注里找到对应牌”的数量（没配上的行 = 误检/手牌漏进桌面），
    correct 是牌名一致的数量；gt_total 是标注总数（用于算覆盖率 = matched / gt_total）。
    """
    preds = []
    for r in rows:
        b = r.get("box") or [0, 0, 0, 0]
        preds.append(((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0, str(r.get("tile") or "")))
    used = set()
    ok = matched = 0
    wrong = []
    for px, py, pt in preds:
        best, best_d = None, MATCH_PX
        for j, g in enumerate(gt_rows):
            if j in used:
                continue
            d = ((px - float(g["cx"])) ** 2 + (py - float(g["cy"])) ** 2) ** 0.5
            if d <= best_d:
                best, best_d = j, d
        if best is None:
            continue
        used.add(best)
        matched += 1
        gt = str(gt_rows[best]["tile"])
        if pt == gt:
            ok += 1
        else:
            wrong.append((gt, pt))
    return ok, matched, wrong, len(gt_rows)


def run_segment(video: Path, rules, gt: dict, start: float, end: float, speed: float,
                poll_s: float, sample_s: float, timings: list, verbose: bool = False,
                owner_gt: list | None = None) -> dict:
    from mahjong.live_server import LiveSessionRecord, _auto_worker
    from mahjong.vision_auto import get_vision_engine

    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    timings_start = len(timings)

    learning_dir = tempfile.mkdtemp(prefix="bench_dyn_")
    rec = LiveSessionRecord(
        session_id="bench",
        video_path=str(video),
        start_time=float(start),
        end_time=float(end),
        doc=_StubDoc(rules),
        mode="doc",
        video_name=video.name,
        analysis=None,
    )
    rec.learning_dir = learning_dir
    rec.target_t = float(start)
    rec.auto_enabled = True

    # 记录每帧 analyze_frame 耗时（不改变行为）
    orig_analyze = eng.analyze_frame

    def timed_analyze(frame, *a, **kw):
        t0 = time.monotonic()
        out = orig_analyze(frame, *a, **kw)
        timings.append({"dt": time.monotonic() - t0, "fast": bool(kw.get("fast")),
                        "rows": len(out.get("table") or [])})
        return out

    eng.analyze_frame = timed_analyze
    worker = threading.Thread(target=_auto_worker, args=(rec,), daemon=True, name="bench-auto")
    worker.start()
    t_wait = time.monotonic()
    while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic() - t_wait < 120:
        time.sleep(0.1)
    if rec.auto_status != "running":
        eng.analyze_frame = orig_analyze
        shutil.rmtree(learning_dir, ignore_errors=True)
        raise SystemExit(f"识别线程未启动：{rec.auto_status} {rec.auto_error}")

    wall0 = time.monotonic()
    stop_evt = threading.Event()
    samples: list[dict] = []

    def clock():
        last_push = -1e9
        while not stop_evt.is_set():
            now = time.monotonic()
            ct = start + (now - wall0) * speed
            if ct >= end:
                rec.target_t = float(end)
                break
            if now - last_push >= poll_s:
                rec.target_t = float(ct)   # 模拟前端每 poll_s 秒推一次当前播放时间
                last_push = now
            time.sleep(0.02)

    def sampler():
        while not stop_evt.is_set():
            now = time.monotonic()
            ct = min(end, start + (now - wall0) * speed)
            with rec.auto_lock:
                res = rec.auto_result
                snap = None
                if isinstance(res, dict):
                    snap = {
                        "t": float(res.get("t", 0.0)),
                        # 模型实际输入帧时间（暂停探针/密集补帧与显示时间 t 不同）；旧结果无此字段时回退 t
                        "input_t": float(res.get("input_t", res.get("t", 0.0))),
                        "fast": bool(res.get("fast")),
                        "rows": [{
                            "track_id": r.get("track_id"),
                            "tile": str(r.get("tile") or ""),
                            "zone": str(r.get("zone") or ""),
                            "zone_uncertain": bool(r.get("zone_uncertain")),
                            "owner_unknown": bool(r.get("owner_unknown")),
                            "locked": bool(r.get("locked")),
                            "confirmed": bool(r.get("confirmed")),
                            "tentative": bool(r.get("tentative")),
                            "zone_source": str(r.get("zone_source") or ""),
                            "box": list(r.get("box") or []),
                            "det_tile": str(r.get("det_tile") or ""),
                            "det_conf": float(r.get("det_conf") or 0.0),
                            "cls_conf": float(
                                r.get("cls_conf") if r.get("cls_conf") is not None
                                else (r.get("class_conf") or 0.0)
                            ),
                            "source": str(r.get("source") or ""),
                            "hits": int(r.get("hits") or 0),
                            "first_t": float(r.get("first_t") or 0.0),
                            "origin_zone": str(r.get("origin_zone") or ""),
                            "origin_conf": float(r.get("origin_conf") or 0.0),
                            "origin_side": str(r.get("origin_side") or ""),
                            "top3": [str(x.get("tile") or "") + ":" + str(x.get("share") or x.get("p") or "") for x in (r.get("class_top3") or [])[:3]],
                        } for r in (res.get("table") or []) if isinstance(r, dict)],
                        "hand": list(res.get("hand_tiles") or []),
                        "hand_locked": bool(res.get("hand_locked")),
                        "hand_lock": dict(res.get("hand_lock") or {}) if isinstance(res.get("hand_lock"), dict) else {},
                        "hand_evidence": dict(res.get("hand_evidence") or {}) if isinstance(res.get("hand_evidence"), dict) else {},
                        "melds": [{
                            "id": m.get("id"), "t": m.get("t"), "player": str(m.get("player") or ""),
                            "action": str(m.get("action") or ""), "tile": str(m.get("tile") or ""),
                            "tiles": [str(x) for x in (m.get("tiles") or [])],
                            "uncertain": bool(m.get("uncertain")),
                        } for m in (res.get("melds") or []) if isinstance(m, dict)],
                        "history": [{
                            "track_id": r.get("track_id"),
                            "tile": str(r.get("tile") or ""),
                            "zone": str(r.get("zone") or ""),
                            "seq": int(r.get("seq") or 0),
                            "first_t": float(r.get("first_t") or 0.0),
                            "confirmed": bool(r.get("confirmed")),
                            "tentative": bool(r.get("tentative")),
                            "meld": bool(r.get("meld")),
                            "claimed": bool(r.get("claimed")),
                            "box": list(r.get("box") or []),
                        } for r in (res.get("table_history") or []) if isinstance(r, dict)],
                        "tracks": [{
                            "tile": str(r.get("tile") or "?"),
                            "zone": str(r.get("zone") or ""),
                            "zone_source": str(r.get("zone_source") or ""),
                            "zone_uncertain": bool(r.get("zone_uncertain")),
                            "owner_unknown": bool(r.get("owner_unknown")),
                            "tentative": bool(r.get("tentative")),
                            "occluded": bool(r.get("occluded")),
                            "collision": bool(r.get("collision")),
                            "pending_association": bool(r.get("pending_association")),
                            "origin_ambiguous": bool(r.get("origin_ambiguous")),
                            "origin_zone": str(r.get("origin_zone") or ""),
                            "origin_conf": float(r.get("origin_conf") or 0.0),
                            "ev_hand": bool(r.get("ev_hand")),
                            "ev_origin": bool(r.get("ev_origin")),
                            "locked": bool(r.get("locked")),
                            "confirmed": bool(r.get("confirmed")),
                            "predeal": bool(r.get("predeal")),
                            "conflict": bool(r.get("conflict")),
                            "hits": int(r.get("hits") or 0),
                            "misses": int(r.get("misses") or 0),
                            "track_state": str(r.get("track_state") or ""),
                        } for r in (res.get("table_tracks") or []) if isinstance(r, dict)],
                    }
            if snap is not None:
                snap["ct"] = ct
                snap["wall"] = now - wall0
                samples.append(snap)
            time.sleep(sample_s)

    th_c = threading.Thread(target=clock, daemon=True)
    th_s = threading.Thread(target=sampler, daemon=True)
    th_c.start()
    th_s.start()
    th_c.join(timeout=(end - start) / max(speed, 1e-6) + 10)
    stop_evt.set()
    th_s.join(timeout=2)
    rec.auto_stop.set()
    worker.join(timeout=8)
    eng.analyze_frame = orig_analyze
    shutil.rmtree(learning_dir, ignore_errors=True)

    duration = end - start
    # ---- 每个不同结果存一份快照（排查用）----
    results_dump = []
    seen_dump = set()
    for s in samples:
        # 按 (显示时间, 输入帧时间) 去重：暂停探针同一 t 的不同 alt 输入帧不再被吞掉
        key = (round(s["t"], 2), round(s.get("input_t", s["t"]), 3))
        if key in seen_dump:
            continue
        seen_dump.add(key)
        results_dump.append({
            "t": s["t"], "input_t": s.get("input_t", s["t"]),
            "fast": s["fast"], "n_rows": len(s["rows"]),
            "rows": [{"tile": r["tile"], "zone": r["zone"], "unc": r["zone_uncertain"],
                      "tid": r.get("track_id"),
                      "cx": round((r["box"][0] + r["box"][2]) / 2, 1) if len(r["box"]) >= 4 else None,
                      "cy": round((r["box"][1] + r["box"][3]) / 2, 1) if len(r["box"]) >= 4 else None,
                      "det": r.get("det_tile"), "dc": r.get("det_conf"), "cc": r.get("cls_conf"),
                      "src": r.get("source"), "hits": r.get("hits"), "ft": r.get("first_t"),
                      "origin_zone": r.get("origin_zone", ""), "origin_conf": r.get("origin_conf", 0.0),
                      "origin_side": r.get("origin_side", ""),
                      "top3": r.get("top3")}
                     for r in s["rows"]],
            "hand": s.get("hand"),
            "hand_locked": s.get("hand_locked"),
            "hand_lock": s.get("hand_lock") or {},
            "hand_evidence": s.get("hand_evidence") or {},
            "melds": s.get("melds") or [],
            "history": s.get("history") or [],
            "tracks": len(s.get("tracks") or []),
        })
    # ---- 汇总 ----
    lags = [s["ct"] - s["t"] for s in samples]
    # 帧数：结果时间 t 变化次数（按 0.05s 量化去重）
    seen_t = []
    for s in samples:
        if not seen_t or abs(s["t"] - seen_t[-1]) > 0.02:
            seen_t.append(s["t"])
    n_rows = [len(s["rows"]) for s in samples]
    unc = [sum(1 for r in s["rows"] if r["zone_uncertain"] or not r["zone"]) for s in samples]
    own = [sum(1 for r in s["rows"] if r["owner_unknown"]) for s in samples]
    locked = [sum(1 for r in s["rows"] if r["locked"]) for s in samples]
    gt_ok = gt_matched = 0
    zone_certain = zone_total = 0
    gt_total = 0
    pred_rows_total = 0
    wrong_all = []
    from collections import Counter
    src_cnt: Counter = Counter()
    flag_cnt: Counter = Counter()
    track_total = tent = occ = 0
    for s in samples:
        for r in s.get("tracks") or []:
            track_total += 1
            if r["tentative"]:
                tent += 1
                continue
            if r["occluded"]:
                occ += 1
            if r["zone_uncertain"] or not r["zone"]:
                src_cnt[r["zone_source"] or "(empty)"] += 1
                for k in ("collision", "pending_association", "origin_ambiguous", "conflict"):
                    if r[k]:
                        flag_cnt[k] += 1
                if r["ev_hand"]:
                    flag_cnt["ev_hand"] += 1
                if r["ev_origin"]:
                    flag_cnt["ev_origin"] += 1
    for s in samples:
        key = None
        st = s.get("input_t", s["t"])   # 按真实输入帧时间对齐 GT（剥离探针/补帧的时间戳错位）
        for t_ms in gt:
            if abs(t_ms / 1000.0 - st) <= 0.45:
                key = t_ms
                break
        if key is None:
            continue
        ok, m, wrong, gt_n = _match_gt(s["rows"], gt[key])
        gt_ok += ok
        gt_matched += m
        gt_total += gt_n
        pred_rows_total += len(s["rows"])
        wrong_all.extend(wrong[:3])
        zone_total += len(s["rows"])
        zone_certain += sum(1 for r in s["rows"] if r["zone"] and not r["zone_uncertain"])
    seg_timings = timings[timings_start:]
    out = {
        "segment": [start, end], "speed": speed,
        "samples": len(samples),
        "results": len(seen_t),
        "result_fps": round(len(seen_t) / max(duration, 1e-6), 3),
        "lag_p50": round(statistics.median(lags), 2) if lags else None,
        "lag_p90": round(sorted(lags)[int(len(lags) * 0.9)] if lags else 0, 2),
        "lag_max": round(max(lags), 2) if lags else None,
        "lag_over_1_5": round(sum(1 for x in lags if x > 1.5) / max(len(lags), 1), 3),
        "lag_over_3": round(sum(1 for x in lags if x > 3.0) / max(len(lags), 1), 3),
        "rows_mean": round(statistics.mean(n_rows), 2) if n_rows else 0,
        "uncertain_ratio": round(sum(unc) / max(sum(n_rows), 1), 3),
        "owner_unknown_ratio": round(sum(own) / max(sum(n_rows), 1), 3),
        "locked_ratio": round(sum(locked) / max(sum(n_rows), 1), 3),
        "gt_frames_hit": sum(1 for t_ms in gt if any(abs(t_ms / 1000.0 - s.get("input_t", s["t"])) <= 0.45 for s in samples)),
        "gt_matched": gt_matched, "gt_correct": gt_ok,
        "gt_top1": round(gt_ok / gt_matched, 3) if gt_matched else None,
        "gt_total": gt_total,
        "gt_recall": round(gt_matched / gt_total, 3) if gt_total else None,
        "pred_precision": round(gt_matched / pred_rows_total, 3) if pred_rows_total else None,
        "zone_certain_ratio": round(zone_certain / zone_total, 3) if zone_total else None,
        "frame_ms_mean": round(statistics.mean([x["dt"] * 1000 for x in seg_timings]), 0) if seg_timings else None,
        "frame_ms_fast": round(statistics.mean([x["dt"] * 1000 for x in seg_timings if x["fast"]]), 0) if any(x["fast"] for x in seg_timings) else None,
        "frame_ms_full": round(statistics.mean([x["dt"] * 1000 for x in seg_timings if not x["fast"]]), 0) if any(not x["fast"] for x in seg_timings) else None,
        "n_fast": sum(1 for x in seg_timings if x["fast"]), "n_full": sum(1 for x in seg_timings if not x["fast"]),
        "wrong_sample": [list(x) for x in wrong_all[:8]],
        "track_total": track_total,
        "tentative_ratio_tracks": round(tent / max(track_total, 1), 3),
        "occluded_ratio_tracks": round(occ / max(track_total, 1), 3),
        "uncertain_sources": dict(src_cnt.most_common()),
        "uncertain_flags": dict(flag_cnt.most_common()),
        "results_dump": results_dump,
        # 新增（向后兼容）：track 级指标，纯函数、只读快照，不改任何旧字段
        "track_metrics": (compute_track_metrics(gt, results_dump, (start, end), with_cases=False)
                          if compute_track_metrics is not None else {"available": False}),
    }
    # 事件级归属指标（Step 5B）：谁打的牌。无 GT / 库缺失时标不可用，旧字段不变。
    owner = (compute_owner_metrics(owner_gt or [], results_dump, (start, end))
             if compute_owner_metrics is not None else {"available": False})
    out["owner"] = owner
    for k in ("owner_top1", "wrong_owner_rate", "owner_unknown_rate", "certain_rate", "chain_break_count"):
        out[k] = owner.get(k)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run", help="输出文件名后缀")
    ap.add_argument("--video", default=str(DEFAULT_VIDEO))
    ap.add_argument("--labels", default=str(DEFAULT_LABELS))
    ap.add_argument("--segments", default="40:100", help="逗号分隔 start:end（秒）")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--poll", type=float, default=0.9, help="模拟前端推 target_t 的间隔秒")
    ap.add_argument("--sample", type=float, default=0.1)
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "pkg_live"))
    ap.add_argument("--owner-gt", default=str(DEFAULT_OWNER_GT), help="事件级归属真值 jsonl")
    args = ap.parse_args()

    from mahjong.glasses import load_ruleset_config

    rules = load_ruleset_config("hainan_mahjong")
    gt = _load_gt(Path(args.labels))
    owner_gt = load_owner_gt(args.owner_gt) if load_owner_gt is not None else []
    timings: list = []
    segs = []
    for part in args.segments.split(","):
        a, b = part.split(":")
        segs.append((float(a), float(b)))
    results = []
    for a, b in segs:
        r = run_segment(Path(args.video), rules, gt, a, b, args.speed, args.poll, args.sample, timings,
                        owner_gt=owner_gt)
        results.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "results_dump"}, ensure_ascii=False))
    out_path = Path(args.out_dir) / f"bench_{args.tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"tag": args.tag, "segments": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
