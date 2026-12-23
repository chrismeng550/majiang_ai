# -*- coding: utf-8 -*-
"""模型 B 综合评估（同口径，只新增文件、不改生产）：

1) 合并框拆分 det_box_split：40–100s（cache_dyn_40_100_s3.pkl）与 280–320s 留出
   （cache_dyn_280_320.pkl），严格复制 analyze_ceiling.py 的选帧与 45px 一对一贪心配对；
   给原始口径 / 去噪口径的 correct/total、recall45、Top1、真实漏检数、误拆/破坏正确行数、
   拆分明细（t、GT、原框、子框）。
2) 手牌感知层 hand_slots：40–120s 采样帧 raw / 过滤后 / 槽位恢复后的张数与牌名准确率，
   输出 model_b_hand_diag.csv；并统计 100–118s 7筒/7条 条筒混淆帧数。
3) HY4 tile_cls_enhance 接入评估：40–100s 与 280–320s 留出的同口径 A/B（原始+去噪）、
   变更行数、被破坏的正确行数、Top 错判变化，以及 280–320s 掉点门控建议。

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_model_b.py
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_model_b.py --hand-only
"""
from __future__ import annotations

import csv
import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

from eval_dynamic_ab import load_gt, MATCH_PX, TOL_S, VIDEO  # noqa: E402
from mahjong.det_box_split import frame_medians, split_axis, split_rows  # noqa: E402
from mahjong.hand_slots import HandSlotTracker  # noqa: E402
from mahjong.tile_cls_enhance import enhance_table_rows  # noqa: E402

DUP_PX = 45.0
TMP = LIVE / "model_b_tmp"
HAND_CACHE = TMP / "hand_cache_40_120.pkl"
DIAG_CSV = LIVE / "model_b_hand_diag.csv"
SUMMARY_JSON = TMP / "eval_model_b_summary.json"

SEGMENTS = [
    ("40_100", (40.0, 100.0), LIVE / "cache_dyn_40_100_s3.pkl"),
    ("280_320", (280.0, 320.0), LIVE / "cache_dyn_280_320.pkl"),
]


def _center(r: dict) -> tuple[float, float]:
    b = r["box"]
    return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)


def _noise_of(g: dict, seen: list[dict]) -> str:
    gx, gy, gtile = float(g["cx"]), float(g["cy"]), str(g["tile"])
    if str(g.get("zone") or "") == "区域外":
        return "区域外"
    if any(str(x.get("tile")) == gtile and
           math.hypot(float(x["cx"]) - gx, float(x["cy"]) - gy) <= DUP_PX for x in seen):
        return "同牌重复"
    return ""


def status_detail(items: list[dict], gt: dict, seg: tuple[float, float]) -> list[dict]:
    """严格复制 analyze_ceiling.py 的选帧 + 45px 一对一贪心配对，逐 GT 给出状态。"""
    detail: list[dict] = []
    for gt_t, grows in sorted(gt.items()):
        gt_s = gt_t / 1000.0
        if not (seg[0] <= gt_s <= seg[1]):
            continue
        best = min(items, key=lambda s: abs(s["t"] - gt_s))
        if abs(best["t"] - gt_s) > TOL_S:
            continue
        rows = best["rows"]
        used: set[int] = set()
        seen: list[dict] = []
        for g in grows:
            gx, gy, gtile = float(g["cx"]), float(g["cy"]), str(g["tile"])
            zone = str(g.get("zone") or "")
            bj, bd = None, MATCH_PX
            for j, r in enumerate(rows):
                if j in used:
                    continue
                cx, cy = _center(r)
                d = math.hypot(cx - gx, cy - gy)
                if d <= bd:
                    bj, bd = j, d
            noise = _noise_of(g, seen)
            seen.append(g)
            pred = str(rows[bj].get("tile") or "") if bj is not None else ""
            status = "ok" if (pred and pred == gtile) else ("wrong" if pred else "miss")
            detail.append({"t": round(gt_s, 3), "frame_t": round(best["t"], 3), "zone": zone,
                           "gt_tile": gtile, "pred_tile": pred, "status": status,
                           "noise": noise, "dist": round(bd, 1), "box": rows[bj]["box"] if bj is not None else None})
            if bj is not None:
                used.add(bj)
    return detail


def pack(detail: list[dict]) -> dict:
    raw = [d for d in detail if not d["noise"]]
    den = [d for d in detail if not d["noise"]]
    def _p(c: Counter) -> dict:
        n, o, w = c["total"], c["ok"], c["wrong"]
        return {"total": n, "ok": o, "wrong": w, "miss": c["miss"],
                "rate": round(o / max(n, 1), 4),
                "recall45": round((o + w) / max(n, 1), 4),
                "top1": round(o / max(o + w, 1), 4)}
    cr = Counter()
    for d in detail:
        cr["total"] += 1
        cr[d["status"]] += 1
    cd = Counter()
    for d in den:
        cd["total"] += 1
        cd[d["status"]] += 1
    return {"raw": _p(cr), "denoised": _p(cd),
            "real_miss": sum(1 for d in detail if d["status"] == "miss" and not d["noise"])}


def ab_metrics(base: list[dict], new: list[dict]) -> dict:
    assert len(base) == len(new)
    damaged = sum(1 for a, b in zip(base, new) if a["status"] == "ok" and b["status"] != "ok")
    gained = sum(1 for a, b in zip(base, new) if a["status"] != "ok" and b["status"] == "ok")
    fixed_wrong = sum(1 for a, b in zip(base, new) if a["status"] == "wrong" and b["status"] == "ok")
    recovered_miss = sum(1 for a, b in zip(base, new) if a["status"] == "miss" and b["status"] == "ok")
    bw = Counter(f"{a['gt_tile']}->{a['pred_tile']}" for a in base if a["status"] == "wrong")
    nw = Counter(f"{b['gt_tile']}->{b['pred_tile']}" for b in new if b["status"] == "wrong")
    return {"damaged_ok": damaged, "gained_ok": gained,
            "fixed_wrong": fixed_wrong, "recovered_miss": recovered_miss,
            "wrong_top_before": [[k, v] for k, v in bw.most_common(8)],
            "wrong_top_after": [[k, v] for k, v in nw.most_common(8)]}


# ------------------------------------------------------------------ Step 1/3: 桌面帧评估
def _make_engine_classifier(eng):
    """用生产分类器的 0/90/180 三方向投票给子框赋牌名。"""
    from mahjong.vision_auto import CLS_ORDER, TABLE_CLS_ROTATIONS, class_to_tile

    def classify(frame, box):
        tensors = eng._table_crop_tensors(frame, {"box": box}, rotations=TABLE_CLS_ROTATIONS)
        if not tensors:
            return "", 0.0
        probs = eng._classify_tensors(tensors)
        votes = Counter()
        confs = {}
        for p in probs:
            idx = int(p.argmax())
            tile = class_to_tile(CLS_ORDER[idx]) if idx < len(CLS_ORDER) else None
            if tile:
                votes[tile] += 1
                confs[tile] = max(confs.get(tile, 0.0), float(p[idx]))
        if not votes:
            return "", 0.0
        tile, _ = votes.most_common(1)[0]
        return tile, confs[tile]

    return classify


def eval_table_segments(eng=None, reader=None) -> dict:
    from mahjong.video import VideoFrameReader
    from mahjong.vision_auto import get_vision_engine

    own_eng = eng is None
    own_reader = reader is None
    eng = eng or get_vision_engine()
    if own_eng:
        assert eng.warmup(), "模型未就绪"
    reader = reader or VideoFrameReader(str(VIDEO))
    gt = load_gt()
    classifier = _make_engine_classifier(eng)
    results = {}
    try:
        for tag, seg, cache in SEGMENTS:
            items = pickle.loads(cache.read_bytes())
            base = status_detail(items, gt, seg)
            # --- det_box_split ---
            split_items = []
            split_events = []
            cached_frames: dict[float, object] = {}
            n_cand_rows = 0
            for s in items:
                rows = s["rows"]
                mw, mh = frame_medians(rows)
                cands = [r for r in rows if split_axis(r, mw, mh)]
                if not cands:
                    split_items.append(s)
                    continue
                n_cand_rows += len(cands)
                t = float(s["t"])
                frame = cached_frames.get(round(t, 2))
                if frame is None:
                    frame = reader.read_at(max(0.0, t))
                    cached_frames[round(t, 2)] = frame
                new_rows, evs = split_rows(rows, frame=frame, classify=classifier)
                for ev in evs:
                    # 找该原框附近的 GT（|dt|<=0.45 的最近 GT 键）用于报告
                    k = min(gt.keys(), key=lambda k: abs(k / 1000.0 - t))
                    px, py = _center({"box": ev["parent_box"]})
                    near_gt = []
                    if abs(k / 1000.0 - t) <= TOL_S:
                        near_gt = [f"{g['tile']}({g.get('zone', '')})" for g in gt.get(k, [])
                                   if abs(px - float(g["cx"])) <= 120 and abs(py - float(g["cy"])) <= 120]
                    split_events.append({"cache_t": round(t, 3), "near_gt": near_gt, **ev})
                ns = dict(s)
                ns["rows"] = new_rows
                split_items.append(ns)
            split_det = status_detail(split_items, gt, seg)
            # --- tile_cls_enhance ---
            enh_items = []
            n_enh_changes = 0
            for s in items:
                nr, ch = enhance_table_rows(s["rows"])
                n_enh_changes += len(ch)
                ns = dict(s)
                ns["rows"] = nr
                enh_items.append(ns)
            enh_det = status_detail(enh_items, gt, seg)
            # --- split + enhance 叠加 ---
            se_items = []
            for s in split_items:
                nr, _ = enhance_table_rows(s["rows"])
                ns = dict(s)
                ns["rows"] = nr
                se_items.append(ns)
            se_det = status_detail(se_items, gt, seg)
            results[tag] = {
                "segment": list(seg), "cache": str(cache), "frames": len(items),
                "baseline": pack(base),
                "split": {"metrics": pack(split_det), "ab": ab_metrics(base, split_det),
                          "cand_rows": n_cand_rows, "frames_read": len(cached_frames),
                          "events": split_events},
                "enhance": {"metrics": pack(enh_det), "ab": ab_metrics(base, enh_det),
                            "row_changes": n_enh_changes},
                "split_plus_enhance": {"metrics": pack(se_det), "ab": ab_metrics(base, se_det)},
            }
    finally:
        if own_reader:
            reader.close()
    return results


# ------------------------------------------------------------------ Step 2: 手牌诊断
def _load_hand_gt() -> dict[int, list[dict]]:
    from collections import defaultdict
    out: dict[int, list[dict]] = defaultdict(list)
    for line in (ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl").read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if str(r.get("zone") or "") == "我手牌" and str(r.get("tile") or "") not in ("", "未知"):
            out[int(r["t_ms"])].append(r)
    return dict(out)


def _build_hand_cache(step: float = 0.8) -> list[dict]:
    """若缓存不存在则现场采样 40–120s 的 analyze_frame 手牌行。"""
    TMP.mkdir(parents=True, exist_ok=True)
    if HAND_CACHE.exists():
        return pickle.loads(HAND_CACHE.read_bytes())
    from mahjong.glasses import load_ruleset_config
    from mahjong.vision_auto import get_vision_engine
    from mahjong.video import VideoFrameReader
    eng = get_vision_engine()
    assert eng.warmup(), "模型未就绪"
    rules = load_ruleset_config("hainan_mahjong")
    reader = VideoFrameReader(str(VIDEO))
    items = []
    t = 40.0
    try:
        while t <= 120.0 + 1e-6:
            frame = reader.read_at(t)
            if frame is None:
                break
            res = eng.analyze_frame(frame, rules, fast=False)
            items.append({"t": round(t, 3), "hand_rows": [dict(r) for r in (res.get("hand") or [])],
                          "frame_h": res.get("frame_h"), "frame_w": res.get("frame_w")})
            t += step
    finally:
        reader.close()
    HAND_CACHE.write_bytes(pickle.dumps(items))
    return items


def _counter_str(c: Counter) -> str:
    return ",".join(f"{k}x{v}" for k, v in sorted(c.items()))


def _match_tiles(gt_rows: list[dict], pred_rows: list[dict], px: float = 45.0) -> tuple[int, int, int]:
    """手牌按 45px 中心一对一配对 → (gt_n, ok, wrong)。"""
    used = set()
    ok = wrong = 0
    for g in gt_rows:
        gx, gy, gtile = float(g["cx"]), float(g["cy"]), str(g["tile"])
        bj, bd = None, px
        for j, r in enumerate(pred_rows):
            if j in used or not r.get("box"):
                continue
            cx, cy = _center(r)
            d = math.hypot(cx - gx, cy - gy)
            if d <= bd:
                bj, bd = j, d
        if bj is not None:
            used.add(bj)
            if str(r_pred := pred_rows[bj].get("tile") or "") == gtile:
                ok += 1
            else:
                wrong += 1
    return len(gt_rows), ok, wrong


def eval_hand() -> dict:
    from mahjong.live_server import _filter_hand_rows

    items = _build_hand_cache()
    gt = _load_hand_gt()
    gt_keys = sorted(gt)
    used_keys: set[int] = set()
    tracker = HandSlotTracker()
    ref = None
    rows_csv: list[dict] = []
    agg = {k: Counter() for k in ("raw", "kept", "slot")}
    confusion = Counter()
    for s in items:
        t = float(s["t"])
        raw = s["hand_rows"]
        kept, _, ref = _filter_hand_rows(raw, ref, frame_h=s.get("frame_h"))
        slotted, info = tracker.update(kept, t)
        # 最近未使用 GT 手牌关键帧（|dt|<=0.45s）
        k = None
        for cand in gt_keys:
            if cand in used_keys:
                continue
            if abs(cand / 1000.0 - t) <= 0.45:
                k = cand
                break
        grows = gt.get(k, []) if k is not None else []
        if k is not None:
            used_keys.add(k)
        gtiles = Counter(str(g["tile"]) for g in grows)
        ctiles = Counter(str(r.get("tile") or "") for r in kept)
        stiles = Counter(str(r.get("tile") or "") for r in slotted)
        r_missing = gtiles - ctiles
        r_wrong = ctiles - gtiles
        s_missing = gtiles - stiles
        s_wrong = stiles - gtiles
        rows_csv.append({
            "t": round(t, 3), "gt_key_t": "" if k is None else round(k / 1000.0, 3),
            "gt_n": len(grows), "raw_n": len(raw), "kept_n": len(kept),
            "missing_tiles": _counter_str(r_missing), "wrong_tiles": _counter_str(r_wrong),
            "slot_n": len(slotted), "slot_fill_n": len(info["filled"]),
            "slot_vote_n": len(info["corrected"]), "slot_changed_n": len(info["changed"]),
            "slot_missing_tiles": _counter_str(s_missing), "slot_wrong_tiles": _counter_str(s_wrong),
        })
        if 100.0 <= t <= 118.0:
            for tile in ("7筒", "7条"):
                confusion[f"kept_{tile}"] += ctiles.get(tile, 0)
                confusion[f"slot_{tile}"] += stiles.get(tile, 0)
        if grows and len(grows) in (10, 13):
            for name, preds in (("raw", raw), ("kept", kept), ("slot", slotted)):
                n, ok, wrong = _match_tiles(grows, preds)
                agg[name]["gt_total"] += n
                agg[name]["ok"] += ok
                agg[name]["wrong"] += wrong
                agg[name]["miss"] += n - ok - wrong
                agg[name]["exact_n"] += int(len(preds) == n)
                agg[name]["frames"] += 1

    with DIAG_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        wr.writeheader()
        wr.writerows(rows_csv)

    acc = {}
    for name, c in agg.items():
        fr = max(1, c["frames"])
        acc[name] = {"frames": fr, "count_exact": round(c["exact_n"] / fr, 4),
                     "tile_rate": round(c["ok"] / max(1, c["gt_total"]), 4),
                     "recall45": round((c["ok"] + c["wrong"]) / max(1, c["gt_total"]), 4),
                     "top1": round(c["ok"] / max(1, c["ok"] + c["wrong"]), 4),
                     "ok": c["ok"], "gt_total": c["gt_total"]}
    # 漏检/误分类 Top 5（按 kept 相对 GT）
    miss_tile, wrong_tile = Counter(), Counter()
    for row in rows_csv:
        for item in row["missing_tiles"].split(","):
            if "x" in item:
                tname, cnt = item.rsplit("x", 1)
                miss_tile[tname] += int(cnt)
        for item in row["wrong_tiles"].split(","):
            if "x" in item:
                tname, cnt = item.rsplit("x", 1)
                wrong_tile[tname] += int(cnt)
    return {"frames": len(items), "gt_keys_matched": len(used_keys),
            "accuracy": acc, "miss_tile_top": miss_tile.most_common(8),
            "wrong_tile_top": wrong_tile.most_common(8),
            "confusion_100_118": dict(confusion)}


def main() -> None:
    hand_only = "--hand-only" in sys.argv
    out = {"hand": eval_hand()}
    if not hand_only:
        out["table"] = eval_table_segments()
    TMP.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
