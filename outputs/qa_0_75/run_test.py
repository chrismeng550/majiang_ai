# -*- coding: utf-8 -*-
"""0:00~1:15 生产链路测试：准确率（单帧/动态）+ 延迟/FPS。只读评测，不改生产代码。"""
from __future__ import annotations
import csv, json, math, statistics, sys, time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:/AI-Projects/mahjong_ai_v1")
OUT = ROOT / "outputs/qa_0_75"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs/pkg_live"))

import cv2
from mahjong.glasses import load_ruleset_config
from mahjong.vision_auto import get_vision_engine
from mahjong.table_memory import estimate_motion
import eval_dynamic_ab as E

VIDEO = ROOT / "data/uploads/麻将素材1.mp4"
LABELS = ROOT / "outputs/pkg_annot/labels_v4.jsonl"
DUR = 75.0
STEP = 0.3
MATCH_PX = 45.0
TOL_S = 0.45


def pct(vals, p):
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(len(s) * p))], 1) if s else None


def stats(vals):
    return {
        "n": len(vals),
        "mean_ms": round(statistics.mean(vals), 1) if vals else None,
        "median_ms": round(statistics.median(vals), 1) if vals else None,
        "p95_ms": pct(vals, 0.95),
        "max_ms": round(max(vals), 1) if vals else None,
        "min_ms": round(min(vals), 1) if vals else None,
    }


def load_gt():
    by_t = defaultdict(list)
    for line in LABELS.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["t_ms"] / 1000.0 <= DUR:
            by_t[int(r["t_ms"])].append(r)
    return dict(by_t)


def center(b):
    return (float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0


def match_gt(rows, grows, key_pred=lambda r: r.get("tile")):
    """GT 优先最近邻一对一 45px 配对，返回 (pairs[(gt,pred,dist)], used_pred_idx, missed_gt_idx)。"""
    used = set()
    pairs = []
    for gi, g in enumerate(grows):
        gx, gy = float(g["cx"]), float(g["cy"])
        bj, bd = None, MATCH_PX
        for j, r in enumerate(rows):
            if j in used or len(r.get("box") or []) < 4:
                continue
            cx, cy = center(r["box"])
            d = math.hypot(cx - gx, cy - gy)
            if d <= bd:
                bj, bd = j, d
        if bj is not None:
            used.add(bj)
            pairs.append((gi, bj, round(bd, 1)))
    missed = [i for i in range(len(grows)) if i not in {p[0] for p in pairs}]
    fp = [j for j in range(len(rows)) if j not in used]
    return pairs, missed, fp


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    gt = load_gt()
    eng = get_vision_engine()
    tw = time.perf_counter()
    assert eng.warmup(), eng.load_error
    warmup_ms = round((time.perf_counter() - tw) * 1000, 1)
    rules = load_ruleset_config("hainan_mahjong")
    cap = cv2.VideoCapture(str(VIDEO))
    fps_video = cap.get(cv2.CAP_PROP_FPS)

    def grab(t):
        idx = int(round(t * fps_video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        a = time.perf_counter()
        ok, img = cap.read()
        ms = (time.perf_counter() - a) * 1000.0
        return (img if ok else None), ms

    # ---------- 1) 0~75s 每 0.3s 采样：生产完整帧 + fast 帧耗时 ----------
    sample_times = [round(i * STEP, 3) for i in range(int(DUR / STEP) + 1)]
    samples = []
    prev_gray = None
    for i, t in enumerate(sample_times):
        img, dec = grab(t)
        if img is None:
            continue
        a = time.perf_counter()
        full = eng.analyze_frame(img, rules, fast=False, roi=True, cluster_duplicates=True)
        full_ms = (time.perf_counter() - a) * 1000.0
        a = time.perf_counter()
        fast = eng.analyze_frame(img, rules, fast=True, roi=True, cluster_duplicates=True,
                                 table_detect_mode="wide_once")
        fast_ms = (time.perf_counter() - a) * 1000.0
        gray = cv2.cvtColor(cv2.resize(img, (640, max(1, int(round(img.shape[0] * 640.0 / img.shape[1]))))), cv2.COLOR_BGR2GRAY)
        motion = None
        if prev_gray is not None:
            with __import__("contextlib").suppress(Exception):
                motion = estimate_motion(prev_gray, gray, orig_size=(img.shape[1], img.shape[0]))
        prev_gray = gray
        samples.append({
            "t": t, "frame_idx": int(round(t * fps_video)), "motion": motion,
            "decode_ms": round(dec, 1), "full_ms": round(full_ms, 1), "fast_ms": round(fast_ms, 1),
            "hand_tiles": [str(x) for x in (full.get("hand_tiles") or [])],
            "n_hand": len(full.get("hand") or []),
            "table": full.get("table") or [],
        })
        if (i + 1) % 40 == 0:
            print(f"sampling {i+1}/{len(sample_times)} t={t:.1f}s elapsed={time.perf_counter()-t_start:.0f}s", flush=True)

    # 顺序解码耗时（排除 seek 开销，代表播放时的顺序读帧）
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    seq_ms = []
    for k in range(60):
        a = time.perf_counter()
        ok, _ = cap.read()
        if not ok:
            break
        seq_ms.append((time.perf_counter() - a) * 1000.0)
    cap.release()

    # ---------- 2) GT 精确时刻单帧准确率（labels_v4） ----------
    gt_keys = sorted(gt)
    cap = cv2.VideoCapture(str(VIDEO))
    gt_frames = {}
    for k in gt_keys:
        img, dec = grab(k / 1000.0)
        if img is None:
            continue
        a = time.perf_counter()
        res = eng.analyze_frame(img, rules, fast=False, roi=True, cluster_duplicates=True)
        ms = (time.perf_counter() - a) * 1000.0
        gt_frames[k] = {"rows": res.get("table") or [], "hand": res.get("hand") or [],
                        "hand_tiles": res.get("hand_tiles") or [], "decode_ms": round(dec, 1), "full_ms": round(ms, 1),
                        "img": img}
    cap.release()
    print(f"GT frames done: {len(gt_frames)}/{len(gt_keys)} elapsed={time.perf_counter()-t_start:.0f}s", flush=True)

    def acc_report(rows, grows, split_zone=None):
        g = [x for x in grows if str(x.get("zone") or "") != "区域外"]
        if split_zone is not None:
            g = [x for x in g if str(x.get("zone") or "") == split_zone]
        pairs, missed, fp = match_gt(rows, g)
        ok = sum(1 for gi, bj, _ in pairs if str(rows[bj].get("tile") or "") == str(g[gi]["tile"]))
        return {
            "gt": len(g), "matched": len(pairs), "correct": ok,
            "missed": len(missed), "wrong": len(pairs) - ok, "fp": len(fp), "pred_rows": len(rows),
            "all_acc": round(ok / len(g), 4) if g else None,
            "recall45": round(len(pairs) / len(g), 4) if g else None,
            "pair_top1": round(ok / len(pairs), 4) if pairs else None,
            "precision": round(len(pairs) / len(rows), 4) if rows else None,
            "confusions": Counter((str(g[gi]["tile"]), str(rows[bj].get("tile") or ""))
                                  for gi, bj, _ in pairs if str(rows[bj].get("tile") or "") != str(g[gi]["tile"])).most_common(8),
            "miss_tiles": Counter(str(g[gi]["tile"]) for gi in missed).most_common(8),
        }

    # 单帧全量（桌面牌：table rows）；手牌单独按位置从 hand rows 配对
    all_g = [x for k in gt_keys for x in gt[k]]
    all_rows = []
    for k in gt_keys:
        if k in gt_frames:
            all_rows.extend([{**r, "_t": k} for r in gt_frames[k]["rows"]])
    single_table = acc_report(all_rows, all_g)

    # 按帧分别统计手牌（frame 级）
    hand_g = hand_m = hand_ok = hand_fp = hand_pred = 0
    hand_conf = Counter(); hand_miss = Counter()
    for k in gt_keys:
        if k not in gt_frames:
            continue
        g = [x for x in gt[k] if str(x.get("zone") or "") == "我手牌"]
        hrows = gt_frames[k]["hand"]
        pairs, missed, fp = match_gt(hrows, g)
        hand_g += len(g); hand_m += len(pairs); hand_pred += len(hrows); hand_fp += len(fp)
        for gi, bj, _ in pairs:
            if str(hrows[bj].get("tile") or "") == str(g[gi]["tile"]):
                hand_ok += 1
            else:
                hand_conf[(str(g[gi]["tile"]), str(hrows[bj].get("tile") or ""))] += 1
        for gi in missed:
            hand_miss[str(g[gi]["tile"])] += 1
    single_hand = {
        "gt": hand_g, "matched": hand_m, "correct": hand_ok, "missed": hand_g - hand_m,
        "wrong": hand_m - hand_ok, "fp": hand_fp, "pred_rows": hand_pred,
        "all_acc": round(hand_ok / hand_g, 4) if hand_g else None,
        "recall45": round(hand_m / hand_g, 4) if hand_g else None,
        "pair_top1": round(hand_ok / hand_m, 4) if hand_m else None,
        "precision": round(hand_m / hand_pred, 4) if hand_pred else None,
        "confusions": hand_conf.most_common(8), "miss_tiles": hand_miss.most_common(8),
    }

    # 桌面出牌区单项
    single_river = acc_report(all_rows, all_g, "中间出牌区")

    # 按 orient / occluded 分层（GT 标注有的话）
    strat = defaultdict(lambda: [0, 0])
    for k in gt_keys:
        if k not in gt_frames:
            continue
        rows = gt_frames[k]["rows"]
        g = [x for x in gt[k] if str(x.get("zone") or "") != "区域外"]
        pairs, _, _ = match_gt(rows, g)
        ok_idx = {gi for gi, bj, _ in pairs if str(rows[bj].get("tile") or "") == str(g[gi]["tile"])}
        for gi, x in enumerate(g):
            strat[("orient", str(x.get("orient") or "未标"))][1] += 1
            strat[("occluded", str(x.get("occluded") or "未标"))][1] += 1
            if gi in ok_idx:
                strat[("orient", str(x.get("orient") or "未标"))][0] += 1
                strat[("occluded", str(x.get("occluded") or "未标"))][0] += 1
    strat_out = {f"{a}:{b}": {"correct": v[0], "gt": v[1], "acc": round(v[0] / v[1], 4) if v[1] else None}
                 for (a, b), v in sorted(strat.items())}

    # ---------- 3) 动态端到端（0~75s，0.3s 采样 + 生产 TableMemory，ownership=False） ----------
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97, ownership=False)
    dyn_frames = []
    dt_ms = []
    for s in samples:
        t = s["t"]
        motion = s.get("motion")
        rows_in = [dict(r) for r in s["table"]]
        a = time.perf_counter()
        tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=s["hand_tiles"] or None, hand_discard=None)
        dt_ms.append((time.perf_counter() - a) * 1000.0)
        vis = [r for r in tracked if r.get("tile") != "?"
               and (not r.get("tentative") or float(r.get("det_conf") or 0.0) >= 0.30)]
        dyn_frames.append({"t": t, "rows": [{"tile": str(r.get("tile") or ""), "box": list(r.get("box") or []),
                                             "track_id": r.get("track_id")} for r in vis]})
    dyn_rows = [{"_t": fr["t"], **r} for fr in dyn_frames for r in fr["rows"]]
    dyn_table = acc_report(dyn_rows, all_g)
    # 动态手牌（hand_tiles 逐帧输出 vs GT 我手牌：集合级一致率）
    hand_exact = hand_recall = hand_prec = 0
    for k in gt_keys:
        g = [str(x["tile"]) for x in gt[k] if str(x.get("zone") or "") == "我手牌"]
        if not g:
            continue
        fr = min(dyn_frames, key=lambda x: abs(x["t"] - k / 1000.0))
        if abs(fr["t"] - k / 1000.0) > TOL_S:
            continue
        s = min(samples, key=lambda x: abs(x["t"] - k / 1000.0))
        pred = s["hand_tiles"]
        if sorted(pred) == sorted(g):
            hand_exact += 1
        c = Counter(g) & Counter(pred)
        hand_recall += sum(c.values()) / len(g)
        hand_prec += sum(c.values()) / max(1, len(pred))
    dyn_hand = {"frames": len([k for k in gt_keys if any(str(x.get("zone") or "") == "我手牌" for x in gt[k])]),
                "exact_set_frames": hand_exact,
                "mean_tile_recall": round(hand_recall / max(1, len(gt_keys)), 4),
                "mean_tile_precision": round(hand_prec / max(1, len(gt_keys)), 4)}
    # 首次正确延迟（GT 时刻起，动态输出在 45px 内给出正确牌名的首次时间差）
    delays = []
    for k in gt_keys:
        for g in [x for x in gt[k] if str(x.get("zone") or "") != "区域外"]:
            gx, gy, gtl = float(g["cx"]), float(g["cy"]), str(g["tile"])
            first = None
            for fr in dyn_frames:
                if fr["t"] < k / 1000.0 - 1e-6 or fr["t"] - k / 1000.0 > 10.0:
                    continue
                for r in fr["rows"]:
                    if r["tile"] != gtl or len(r["box"]) < 4:
                        continue
                    cx, cy = center(r["box"])
                    if math.hypot(cx - gx, cy - gy) <= MATCH_PX:
                        first = fr["t"] - k / 1000.0
                        break
                if first is not None:
                    break
            if first is not None:
                delays.append(round(first, 3))
    delay_stat = {"n": len(delays), "median_s": round(statistics.median(delays), 3) if delays else None,
                  "mean_s": round(statistics.mean(delays), 3) if delays else None,
                  "p95_s": round(sorted(delays)[int(len(delays) * 0.95)], 3) if delays else None,
                  "max_s": round(max(delays), 3) if delays else None,
                  "within_1s_rate": round(sum(1 for d in delays if d <= 1.0) / len(all_g), 4) if all_g else None}

    # ---------- 4) 0~43s 无 GT 区间：预测数量与疑似误检 ----------
    early = [s for s in samples if s["t"] < 43.0]
    early_cnt = {
        "frames": len(early),
        "mean_table_rows": round(statistics.mean(len(s["table"]) for s in early), 2),
        "max_table_rows": max(len(s["table"]) for s in early),
        "frames_with_table": sum(1 for s in early if len(s["table"]) > 0),
        "mean_hand_rows": round(statistics.mean(s["n_hand"] for s in early), 2),
        "top_tiles": Counter(str(r.get("tile") or "") for s in early for r in s["table"]).most_common(10),
        "samples": [{"t": s["t"], "n_hand": s["n_hand"], "n_table": len(s["table"]),
                     "tiles": [str(r.get("tile") or "") for r in s["table"]]}
                    for s in early if s["t"] in (0.0, 1.0, 3.0, 5.0, 10.0, 20.0, 30.0, 40.0, 42.6)],
    }

    report = {
        "meta": {"video": str(VIDEO), "segment_s": [0, DUR], "sample_step_s": STEP,
                 "gt_file": str(LABELS), "gt_frames": len(gt_keys), "gt_labels": len(all_g),
                 "warmup_ms": warmup_ms, "fps_video": round(fps_video, 3),
                 "elapsed_total_s": round(time.perf_counter() - t_start, 1),
                 "engine": "production analyze_frame(fast=False,roi=True,cluster_duplicates=True)"},
        "speed": {
            "full_analyze": stats([s["full_ms"] for s in samples]),
            "fast_analyze": stats([s["fast_ms"] for s in samples]),
            "seek_decode": stats([s["decode_ms"] for s in samples]),
            "sequential_decode": stats(seq_ms),
            "memory_update": stats(dt_ms),
            "exact_gt_frames_full": stats([gt_frames[k]["full_ms"] for k in gt_keys if k in gt_frames]),
            "exact_gt_frames_decode": stats([gt_frames[k]["decode_ms"] for k in gt_keys if k in gt_frames]),
            "effective_fps_full_only": round(1000.0 / statistics.mean([s["full_ms"] for s in samples]), 3),
            "effective_fps_full_plus_seek_decode": round(1000.0 / statistics.mean([s["full_ms"] + s["decode_ms"] for s in samples]), 3),
            "effective_fps_fast_only": round(1000.0 / statistics.mean([s["fast_ms"] for s in samples]), 3),
            "theoretical_fps_sequential_decode_plus_full": round(1000.0 / (statistics.mean([s["full_ms"] for s in samples]) + statistics.mean(seq_ms)), 3),
        },
        "accuracy": {
            "single_frame_table_all": single_table,
            "single_frame_hand": single_hand,
            "single_frame_river": single_river,
            "single_frame_strat": strat_out,
            "dynamic_table": dyn_table,
            "dynamic_hand": dyn_hand,
            "dynamic_first_correct_delay": delay_stat,
        },
        "early_no_gt": early_cnt,
    }
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "samples.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s", "frame_idx", "decode_ms", "full_ms", "fast_ms", "n_hand", "n_table", "hand_tiles", "table_tiles"])
        for s in samples:
            w.writerow([s["t"], s["frame_idx"], s["decode_ms"], s["full_ms"], s["fast_ms"],
                        s["n_hand"], len(s["table"]), " ".join(s["hand_tiles"]),
                        " ".join(str(r.get("tile") or "") for r in s["table"])])
    print("WROTE", OUT / "report.json", "elapsed", round(time.perf_counter() - t_start, 1), flush=True)
    for k, v in report["accuracy"].items():
        if isinstance(v, dict) and "all_acc" in v:
            print(k, {x: v[x] for x in ("gt", "correct", "missed", "wrong", "fp", "all_acc", "recall45", "pair_top1", "precision")})


if __name__ == "__main__":
    main()
