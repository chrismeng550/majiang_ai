# -*- coding: utf-8 -*-
"""模型 B 第三轮综合评估（检测召回 + 分类鲁棒；同口径，只新增文件）。

口径严格复制 analyze_ceiling.py：GT 排除 我手牌 与空/未知；每个 GT 键取 |dt|<=0.45s
最近缓存帧；45px 一对一贪心配对。去噪口径剔 zone==区域外 与同 GT 键内同牌名<=45px
重复标注（40–100s 分母 323；280–320s 无噪声，分母 97）。

输出：
  outputs/pkg_live/model_b3_miss_diag.csv         漏检逐条归因
  outputs/pkg_live/model_b3_tmp/eval_model_b3_summary.json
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
from mahjong.cls_rule_v3 import soft_vote_frame  # noqa: E402
from mahjong.det_guided_v3 import guide_dets, median_tile_size  # noqa: E402
from mahjong.tile_cls_enhance import enhance_table_rows  # noqa: E402

TMP = LIVE / "model_b3_tmp"
MISS_CSV = LIVE / "model_b3_miss_diag.csv"
SUMMARY = TMP / "eval_model_b3_summary.json"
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
           math.hypot(float(x["cx"]) - gx, float(x["cy"]) - gy) <= 45.0 for x in seen):
        return "同牌重复"
    return ""


def status_detail(rows_of_frame, gt: dict, seg: tuple[float, float]) -> list[dict]:
    """rows_of_frame(t) -> (t, rows)；按 analyze_ceiling.py 选帧 + 45px 一对一贪心。"""
    detail: list[dict] = []
    for gt_t, grows in sorted(gt.items()):
        gt_s = gt_t / 1000.0
        if not (seg[0] <= gt_s <= seg[1]):
            continue
        t, rows = rows_of_frame(gt_s)
        if abs(t - gt_s) > TOL_S:
            continue
        used: set[int] = set()
        seen: list[dict] = []
        for g in grows:
            gx, gy, gtile = float(g["cx"]), float(g["cy"]), str(g["tile"])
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
            detail.append({"t": round(gt_s, 3), "gt_tile": gtile, "pred_tile": pred,
                           "status": status, "noise": noise, "dist": round(bd, 1)})
            if bj is not None:
                used.add(bj)
    return detail


def pack(detail: list[dict]) -> dict:
    def _p(c: Counter) -> dict:
        n, o, w = c["total"], c["ok"], c["wrong"]
        return {"total": n, "ok": o, "wrong": w, "miss": c["miss"],
                "rate": round(o / max(n, 1), 4),
                "recall45": round((o + w) / max(n, 1), 4),
                "top1": round(o / max(o + w, 1), 4)}
    cr, cd = Counter(), Counter()
    for d in detail:
        cr["total"] += 1
        cr[d["status"]] += 1
        if not d["noise"]:
            cd["total"] += 1
            cd[d["status"]] += 1
    return {"raw": _p(cr), "denoised": _p(cd),
            "real_miss": sum(1 for d in detail if d["status"] == "miss" and not d["noise"])}


def ab(base: list[dict], new: list[dict]) -> dict:
    damaged = sum(1 for a, b in zip(base, new) if a["status"] == "ok" and b["status"] != "ok")
    gained = sum(1 for a, b in zip(base, new) if a["status"] != "ok" and b["status"] == "ok")
    return {"damaged_ok": damaged, "gained_ok": gained,
            "fixed_wrong": sum(1 for a, b in zip(base, new) if a["status"] == "wrong" and b["status"] == "ok"),
            "recovered_miss": sum(1 for a, b in zip(base, new) if a["status"] == "miss" and b["status"] == "ok")}


def _nearest_frame(items: list[dict], t: float) -> dict:
    return min(items, key=lambda s: abs(float(s["t"]) - t))


def _miss_rows(items: list[dict], gt: dict, seg: tuple[float, float]) -> list[dict]:
    out: list[dict] = []
    for gt_t, grows in sorted(gt.items()):
        gt_s = gt_t / 1000.0
        if not (seg[0] <= gt_s <= seg[1]):
            continue
        best = _nearest_frame(items, gt_s)
        if abs(float(best["t"]) - gt_s) > TOL_S:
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
            is_out = zone == "区域外"
            is_dup = (not is_out) and any(
                str(x.get("tile")) == gtile and
                math.hypot(float(x["cx"]) - gx, float(x["cy"]) - gy) <= 45.0 for x in seen)
            seen.append(g)
            if bj is not None:
                used.add(bj)
                continue
            if is_out or is_dup:
                continue
            out.append({"t": gt_s, "frame_t": float(best["t"]), "gt": gtile, "zone": zone,
                        "gx": gx, "gy": gy, "dist45": bd})
    return out


def _classify_miss(g: dict, det_diag: list[dict], frame_shape) -> tuple[str, float | None, str]:
    gx, gy, gtile = g["gx"], g["gy"], g["gt"]
    near: list[tuple[float, dict, float, float]] = []
    for d in det_diag:
        b = d["box"]
        cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
        dist = math.hypot(cx - gx, cy - gy)
        bw, bh = b[2] - b[0], b[3] - b[1]
        if dist <= 90:
            near.append((dist, d, bw, bh))
    near.sort(key=lambda x: x[0])
    if not near:
        return "no_box", None, ""
    kept = [x for x in near if x[1]["status"] == "kept"]
    dup = [x for x in near if x[1]["status"] == "duplicate"]
    rej = [x for x in near if x[1]["status"] == "rejected"]
    if kept:
        kd, krec, kw, kh = kept[0]
        if str(krec.get("tile")) == gtile and kd > 45:
            return "offset_or_occupied", round(kd, 1), str(krec.get("tile") or "")
        if str(krec.get("tile")) != gtile:
            if dup:
                return "nms_or_dedupe_swallowed", round(dup[0][0], 1), str(dup[0][1].get("tile") or "")
            if rej and rej[0][1].get("reject_reason") in ("low_conf", "not_tile_face", "tile_back"):
                return "low_conf_filtered", round(rej[0][0], 1), str(rej[0][1].get("tile") or "")
            if kw / max(kh, 1) >= 1.5 or kw >= 130:
                return "merged_box", round(kd, 1), str(krec.get("tile") or "")
            return "offset_or_occupied", round(kd, 1), str(krec.get("tile") or "")
    if dup:
        return "nms_or_dedupe_swallowed", round(dup[0][0], 1), str(dup[0][1].get("tile") or "")
    if rej:
        rr = rej[0][1].get("reject_reason")
        if rr in ("low_conf", "not_tile_face", "tile_back") and (
                near[0][2] / max(near[0][3], 1) >= 1.5 or near[0][2] >= 130):
            return "merged_box", round(rej[0][0], 1), str(rej[0][1].get("tile") or "")
        return "low_conf_filtered", round(rej[0][0], 1), str(rej[0][1].get("tile") or "")
    return "wrong_label_not_miss", round(near[0][0], 1), str(near[0][1].get("tile") or "")


def step1_miss_diag(eng, reader, gt) -> tuple[list[dict], dict]:
    from mahjong.glasses import load_ruleset_config
    rules = load_ruleset_config("hainan_mahjong")
    all_rows: list[dict] = []
    summary = {}
    for tag, seg, cache in SEGMENTS:
        items = pickle.loads(cache.read_bytes())
        miss = _miss_rows(items, gt, seg)
        diag_cache: dict[float, tuple[list[dict], tuple[int, ...], int]] = {}
        for ft in sorted({round(m["frame_t"], 2) for m in miss}):
            frame = reader.read_at(max(0.0, ft))
            res = eng.analyze_frame(frame, rules, fast=False, debug=True)
            diag_cache[ft] = (res["det_diag"], frame.shape, res["n_dets"])
        cat = Counter()
        for m in miss:
            dd, shape, ndets = diag_cache[round(m["frame_t"], 2)]
            kind, dist, near_tile = _classify_miss(m, dd, shape)
            cat[kind] += 1
            all_rows.append({"seg": tag, "t": round(m["t"], 3), "frame_t": round(m["frame_t"], 2),
                             "gt": m["gt"], "zone": m["zone"], "gx": round(m["gx"]), "gy": round(m["gy"]),
                             "kind": kind, "dist": "" if dist is None else dist,
                             "near_tile": near_tile, "n_dets": ndets})
        summary[tag] = {"miss_total": len(miss), "categories": dict(cat)}
    with MISS_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        wr.writeheader()
        wr.writerows(all_rows)
    return all_rows, summary


def _make_engine_classifier(eng):
    from mahjong.vision_auto import CLS_ORDER, TABLE_CLS_ROTATIONS, class_to_tile

    def classify(frame, box):
        if frame is None:
            return "", 0.0
        tensors = eng._table_crop_tensors(frame, {"box": box}, rotations=TABLE_CLS_ROTATIONS)
        if not tensors:
            return "", 0.0
        probs = eng._classify_tensors(tensors)
        votes: Counter = Counter()
        confs: dict[str, float] = {}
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


def step2_track_guided(eng, reader, gt) -> dict:
    """上一帧轨迹框引导补检 A/B（按 GT 命中帧评估）。"""
    classifier = _make_engine_classifier(eng)
    out = {}
    for tag, seg, cache in SEGMENTS:
        items = pickle.loads(cache.read_bytes())
        base = status_detail(lambda t, _i=items: (float(_nearest_frame(_i, t)["t"]), _nearest_frame(_i, t)["rows"]), gt, seg)
        # 构造每帧补检后的行（按缓存索引顺序取上一帧 prev_boxes）
        guided_by_idx: dict[int, list[dict]] = {}
        events = 0
        for i, s in enumerate(items):
            if i == 0:
                guided_by_idx[i] = s["rows"]
                continue
            prev = items[i - 1]["rows"]
            if abs(float(items[i]["t"]) - float(items[i - 1]["t"])) > 1.0:
                guided_by_idx[i] = s["rows"]
                continue
            frame = reader.read_at(max(0.0, float(s["t"])))
            new_rows, ev = guide_dets(prev, s["rows"], classifier, frame=frame,
                                       min_conf=0.55, match_dist=0.55, dup_dist=0.45)
            guided_by_idx[i] = new_rows
            events += len(ev)
        def rows_of(t, _items=items, _g=guided_by_idx):
            idx = min(range(len(_items)), key=lambda i: abs(float(_items[i]["t"]) - t))
            return float(_items[idx]["t"]), _g[idx]
        new = status_detail(rows_of, gt, seg)
        out[tag] = {"metrics": pack(new), "ab": ab(base, new), "guided_events": events,
                    "frames": len(items)}
    return out


def step2_roi_multiscale(eng, reader, gt) -> dict:
    """ROI 多尺度（0.8×/1.2× 相对 TABLE_ROI）对漏检的召回增益（纯测量，不改生产）。"""
    from mahjong.glasses import load_ruleset_config
    from mahjong.vision_auto import _table_roi_box, TABLE_ROI
    rules = load_ruleset_config("hainan_mahjong")
    out = {}
    for tag, seg, cache in SEGMENTS:
        items = pickle.loads(cache.read_bytes())
        miss = _miss_rows(items, gt, seg)
        recovered = 0
        per_scale = Counter()
        for m in miss:
            frame = reader.read_at(max(0.0, m["frame_t"]))
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = _table_roi_box(w, h) or (int(TABLE_ROI[0]*w), int(TABLE_ROI[1]*h),
                                                       int(TABLE_ROI[2]*w), int(TABLE_ROI[3]*h))
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            rw, rh = x2 - x1, y2 - y1
            got = False
            for sc in (0.8, 1.2):
                sx1 = max(0, int(round(cx - 0.5 * rw * sc)))
                sy1 = max(0, int(round(cy - 0.5 * rh * sc)))
                sx2 = min(w, int(round(cx + 0.5 * rw * sc)))
                sy2 = min(h, int(round(cy + 0.5 * rh * sc)))
                if sx2 - sx1 < 160 or sy2 - sy1 < 80:
                    continue
                dets = eng._detect(frame[sy1:sy2, sx1:sx2])
                for d in dets:
                    b = d["box"]
                    bx = (b[0] + b[2]) / 2.0 + sx1
                    by = (b[1] + b[3]) / 2.0 + sy1
                    if math.hypot(bx - m["gx"], by - m["gy"]) <= 45:
                        got = True
                        per_scale[sc] += 1
                        break
            recovered += int(got)
        out[tag] = {"miss_total": len(miss), "recovered_by_roi_scale": recovered,
                    "by_scale": dict(per_scale)}
    return out


def step3_soft_vote(gt) -> dict:
    out = {}
    for tag, seg, cache in SEGMENTS:
        items = pickle.loads(cache.read_bytes())
        base = status_detail(lambda t, _i=items: (float(_nearest_frame(_i, t)["t"]), _nearest_frame(_i, t)["rows"]), gt, seg)
        soft_by_idx = {}
        changes = 0
        for i, s in enumerate(items):
            nr, ch = soft_vote_frame(s["rows"], items, float(s["t"]))
            soft_by_idx[i] = nr
            changes += len(ch)
        def rows_of(t, _items=items, _s=soft_by_idx):
            idx = min(range(len(_items)), key=lambda i: abs(float(_items[i]["t"]) - t))
            return float(_items[idx]["t"]), _s[idx]
        new = status_detail(rows_of, gt, seg)
        out[tag] = {"metrics": pack(new), "ab": ab(base, new), "changes": changes}
    return out


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    from mahjong.vision_auto import get_vision_engine
    from mahjong.video import VideoFrameReader
    eng = get_vision_engine()
    assert eng.warmup(), eng.load_error
    gt = load_gt()
    reader = VideoFrameReader(str(VIDEO))
    try:
        summary = {"baseline": {}, "step1_miss": {}, "step2_track_guided": {},
                   "step2_roi_multiscale": {}, "step3_soft_vote": {}}
        for tag, seg, cache in SEGMENTS:
            items = pickle.loads(cache.read_bytes())
            summary["baseline"][tag] = pack(status_detail(lambda t, _i=items: (float(_nearest_frame(_i, t)["t"]), _nearest_frame(_i, t)["rows"]), gt, seg))
            summary["baseline"][tag]["enhance"] = pack(status_detail(
                lambda t, _i=items: (float(_nearest_frame(_i, t)["t"]), enhance_table_rows(_nearest_frame(_i, t)["rows"])[0]), gt, seg))
        _, s1 = step1_miss_diag(eng, reader, gt)
        summary["step1_miss"] = s1
        summary["step2_track_guided"] = step2_track_guided(eng, reader, gt)
        summary["step2_roi_multiscale"] = step2_roi_multiscale(eng, reader, gt)
        summary["step3_soft_vote"] = step3_soft_vote(gt)
    finally:
        reader.close()
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
