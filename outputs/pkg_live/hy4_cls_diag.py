# -*- coding: utf-8 -*-
"""HY4 单帧感知层错例诊断（口径与 analyze_ceiling.py 完全一致）。

GT: load_gt()（排除 我手牌 与空/未知）；每个 GT 键取 |dt|<=0.45s 最近缓存帧；
45px 一对一贪心配对（按 GT 顺序，取最近未用行，d<=45）。

输出：
  outputs/pkg_live/hy4_cls_diag.csv          逐 GT 明细
  outputs/pkg_live/hy4_cls_diag_summary.json 汇总（分层/混淆/漏检分类/去噪/Top3）
  outputs/pkg_live/hy4_crops/                错判与真实漏检的牌桌裁剪图（带 t 与 GT 牌名）

用法: .venv/Scripts/python.exe -X utf8 outputs/pkg_live/hy4_cls_diag.py 40:100 outputs/pkg_live/cache_dyn_40_100_s3.pkl
"""
from __future__ import annotations

import csv
import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from eval_dynamic_ab import load_gt, MATCH_PX, TOL_S, VIDEO  # noqa: E402

LIVE = Path(__file__).resolve().parent
CROPS = LIVE / "hy4_crops"
CSV_OUT = LIVE / "hy4_cls_diag.csv"
SUM_OUT = LIVE / "hy4_cls_diag_summary.json"
DUP_PX = 45.0
CROP_W, CROP_H = 400, 300


def tile_group(tile: str) -> str:
    if tile.endswith("万"):
        return "万"
    if tile.endswith("筒"):
        return "筒"
    if tile.endswith("条"):
        return "条"
    return "字"


def _center(r: dict) -> tuple[float, float]:
    b = r["box"]
    return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)


def _classify_miss(g: dict, rows: list[dict]) -> str:
    """真实漏检细分（基于该帧的候选行几何）：
      no_box            : 90px 内无任何候选框
      empty_or_q_tile   : 90px 内有框但牌名为空/未知/?
      merged_or_nms     : 90px 内有宽扁合并框（w/h>=1.5 或 w>=130）或候选被阈值/NMS吞并
      offset_or_occupied: 90px 内有正常框但中心>45px 或已被其它 GT 占用
    """
    gx, gy = float(g["cx"]), float(g["cy"])
    near = []
    for r in rows:
        cx, cy = _center(r)
        d = math.hypot(cx - gx, cy - gy)
        if d <= 90.0:
            near.append((d, r))
    if not near:
        return "no_box"
    near.sort(key=lambda x: x[0])
    for d, r in near:
        t = str(r.get("tile") or "")
        if t in ("", "?", "未知", "unknown"):
            return "empty_or_q_tile"
    for d, r in near:
        b = r["box"]
        w, h = float(b[2]) - float(b[0]), float(b[3]) - float(b[1])
        if (h > 0 and w / h >= 1.5) or w >= 130:
            return "merged_or_nms"
    return "offset_or_occupied"


def _save_crop(reader, t_s: float, g: dict, rows: list[dict], status: str,
               pred: dict | None, dist: float) -> None:
    """保存以 GT 为中心的牌桌裁剪图，画 GT 圈与预测框便于人眼复核。"""
    frame = reader.read_at(max(0.0, t_s))
    if frame is None:
        return
    h, w = frame.shape[:2]
    gx, gy = float(g["cx"]), float(g["cy"])
    x0 = max(0, int(round(gx - CROP_W / 2)))
    y0 = max(0, int(round(gy - CROP_H / 2)))
    x1, y1 = min(w, x0 + CROP_W), min(h, y0 + CROP_H)
    x0, y0 = max(0, x1 - CROP_W), max(0, y1 - CROP_H)
    crop = frame[y0:y1, x0:x1].copy()
    cv2.circle(crop, (int(round(gx - x0)), int(round(gy - y0))), 12, (0, 255, 0), 2)
    if pred is not None:
        b = pred["box"]
        cv2.rectangle(crop, (int(round(float(b[0]) - x0)), int(round(float(b[1]) - y0))),
                      (int(round(float(b[2]) - x0)), int(round(float(b[3]) - y0))),
                      (0, 0, 255), 2)
    label = f"{status} GT:{g['tile']} pred:{str((pred or {}).get('tile') or '')} d:{dist:.0f}"
    cv2.putText(crop, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    t_ms = int(round(t_s * 1000))
    safe_tile = "".join(c for c in str(g["tile"]) if c not in '\\/:*?"<>|')
    fn = f"{status}_{t_ms}ms_GT{safe_tile}.jpg"
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if ok:
        buf.tofile(str(CROPS / fn))


def main() -> None:
    seg = tuple(float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "40:100").split(":"))
    cache = Path(sys.argv[2]) if len(sys.argv) > 2 else (LIVE / "cache_dyn_40_100_s3.pkl")
    items = pickle.loads(cache.read_bytes())
    gt = load_gt()
    CROPS.mkdir(parents=True, exist_ok=True)

    detail: list[dict] = []
    frames = 0
    for gt_t, grows in sorted(gt.items()):
        gt_s = gt_t / 1000.0
        if not (seg[0] <= gt_s <= seg[1]):
            continue
        best = min(items, key=lambda s: abs(s["t"] - gt_s))
        if abs(best["t"] - gt_s) > TOL_S:
            continue
        frames += 1
        rows = best["rows"]
        used: set[int] = set()
        seen_in_key: list[dict] = []
        frame_idx = items.index(best)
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
            pred = rows[bj] if bj is not None else None
            pred_tile = str(pred.get("tile") or "") if pred is not None else ""
            conf = float(pred.get("conf") or 0.0) if pred is not None else None
            box = pred.get("box") if pred is not None else None
            status = "ok" if (pred is not None and pred_tile == gtile) else ("wrong" if pred is not None else "miss")
            # 噪声标记：区域外 / 同 GT 键内同牌名 <=45px 重复标注
            is_out = zone == "区域外"
            is_dup = (not is_out) and any(
                str(x.get("tile")) == gtile and
                math.hypot(float(x["cx"]) - gx, float(x["cy"]) - gy) <= DUP_PX
                for x in seen_in_key
            )
            seen_in_key.append(g)
            noise = "区域外" if is_out else ("同牌重复" if is_dup else "")
            top3 = []
            top3_hit = None
            if pred is not None:
                top3 = pred.get("class_top3") or []
                if top3:
                    top3_hit = any(str(x.get("tile")) == gtile for x in top3)
            drec = {
                "t": gt_s, "t_ms": gt_t, "zone": zone, "gt_tile": gtile,
                "pred_tile": pred_tile, "conf": "" if conf is None else round(conf, 4),
                "dist_px": "" if bd == MATCH_PX and pred is None else round(bd, 1),
                "box": "" if box is None else json.dumps([round(float(v), 1) for v in box]),
                "frame_idx": frame_idx, "frame_t": best["t"], "match_status": status,
                "noise": noise, "tile_group": tile_group(gtile),
                "det_tile": str(pred.get("det_tile") or "") if pred else "",
                "det_conf": pred.get("det_conf") if pred else "",
                "cls_conf": pred.get("cls_conf") if pred else "",
                "cls_source": str(pred.get("cls_source") or "") if pred else "",
                "top3": json.dumps(top3, ensure_ascii=False),
                "top3_hit": "" if top3_hit is None else str(top3_hit),
                "miss_kind": "" if status != "miss" or noise else _classify_miss(g, rows),
            }
            detail.append(drec)
            if bj is not None:
                used.add(bj)

    # 只对错判/真实漏检读帧裁剪
    from mahjong.video import VideoFrameReader
    reader_or_none = VideoFrameReader(str(VIDEO))
    try:
        for d in detail:
            if d["match_status"] == "wrong":
                rows = items[d["frame_idx"]]["rows"]
                g = {"cx": 0, "cy": 0, "tile": d["gt_tile"]}
                # 从 CSV 行还原 GT 中心用于裁剪
                grows = load_gt()[d["t_ms"]]
                gm = next((x for x in grows if str(x.get("tile")) == d["gt_tile"]), grows[0])
                pred = {"tile": d["pred_tile"], "box": json.loads(d["box"])} if d["box"] else None
                _save_crop(reader_or_none, d["frame_t"], gm, rows, "wrong", pred, float(d["dist_px"]))
            elif d["match_status"] == "miss" and not d["noise"]:
                grows = load_gt()[d["t_ms"]]
                gm = next((x for x in grows if str(x.get("tile")) == d["gt_tile"]), grows[0])
                rows = items[d["frame_idx"]]["rows"]
                _save_crop(reader_or_none, d["frame_t"], gm, rows, "miss", None, float(d["dist_px"] or 999))
    finally:
        reader_or_none.close()

    with CSV_OUT.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(detail[0].keys()))
        wr.writeheader()
        wr.writerows(detail)

    total = len(detail)
    ok = sum(1 for d in detail if d["match_status"] == "ok")
    wrong = sum(1 for d in detail if d["match_status"] == "wrong")
    miss = sum(1 for d in detail if d["match_status"] == "miss")
    denoise = [d for d in detail if not d["noise"]]
    d_ok = sum(1 for d in denoise if d["match_status"] == "ok")
    d_wrong = sum(1 for d in denoise if d["match_status"] == "wrong")
    d_miss = sum(1 for d in denoise if d["match_status"] == "miss")

    def stratum(key: str) -> dict:
        out = {}
        for val in sorted({d[key] for d in detail}):
            sub = [d for d in detail if d[key] == val]
            o = sum(1 for d in sub if d["match_status"] == "ok")
            w = sum(1 for d in sub if d["match_status"] == "wrong")
            n = len(sub)
            out[val] = {"total": n, "ok": o, "wrong": w, "miss": n - o - w,
                        "rate": round(o / n, 4) if n else None,
                        "recall": round((o + w) / n, 4) if n else None,
                        "top1": round(o / (o + w), 4) if (o + w) else None}
        return out

    conf_top = Counter(f"{d['gt_tile']}->{d['pred_tile']}" for d in detail if d["match_status"] == "wrong")
    conf_ex = {}
    for d in detail:
        if d["match_status"] == "wrong":
            conf_ex.setdefault(f"{d['gt_tile']}->{d['pred_tile']}", d["t"])
    wrong_top3 = [d for d in detail if d["match_status"] == "wrong" and d["top3_hit"] == "True"]
    top3_all = [d for d in detail if d["match_status"] == "wrong" and d["top3_hit"] != ""]
    summary = {
        "frames": frames, "segment": list(seg), "cache": str(cache),
        "stat": {"total": total, "ok": ok, "wrong": wrong, "miss": miss},
        "rate": round(ok / max(total, 1), 4),
        "recall45": round((ok + wrong) / max(total, 1), 4),
        "top1": round(ok / max(ok + wrong, 1), 4),
        "denoised": {
            "rule": "剔除 zone==区域外 与 同GT键内同牌名<=45px重复标注",
            "removed_out": sum(1 for d in detail if d["noise"] == "区域外"),
            "removed_dup": sum(1 for d in detail if d["noise"] == "同牌重复"),
            "denominator": len(denoise), "ok": d_ok, "wrong": d_wrong, "miss": d_miss,
            "rate": round(d_ok / max(len(denoise), 1), 4),
            "recall45": round((d_ok + d_wrong) / max(len(denoise), 1), 4),
            "top1": round(d_ok / max(d_ok + d_wrong, 1), 4),
        },
        "miss_breakdown": {
            "区域外": sum(1 for d in detail if d["noise"] == "区域外"),
            "同牌重复": sum(1 for d in detail if d["noise"] == "同牌重复"),
            "真实漏检": d_miss,
            "真实漏检细分": dict(Counter(d["miss_kind"] for d in detail if d["match_status"] == "miss" and not d["noise"])),
        },
        "by_tile_group": stratum("tile_group"),
        "by_zone": stratum("zone"),
        "confusion_top15": [{"pair": k, "count": n, "example_t": conf_ex[k]}
                            for k, n in conf_top.most_common(15)],
        "top3": {
            "wrong_total": wrong, "with_top3_field": len(top3_all),
            "wrong_but_top3_hit": len(wrong_top3),
            "ratio": round(len(wrong_top3) / max(len(top3_all), 1), 4),
        },
        "crops": len(list(CROPS.glob("*.jpg"))),
    }
    SUM_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
