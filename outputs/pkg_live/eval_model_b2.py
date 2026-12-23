# -*- coding: utf-8 -*-
"""模型 B 第二轮综合评估（字牌混淆诊断 + cls_rule_v2 A/B，同口径，只新增文件）。

口径严格复制 analyze_ceiling.py：GT 排除 我手牌 与空/未知；每个 GT 键取 |dt|<=0.45s
最近缓存帧；45px 一对一贪心配对。去噪口径 = 剔 zone==区域外 与同 GT 键内同牌名<=45px
重复标注（40–100s 分母 323；280–320s 无噪声，分母 97）。

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_model_b2.py
输出：
  outputs/pkg_live/model_b2_cls_diag.csv
  outputs/pkg_live/model_b2_tmp/eval_model_b2_summary.json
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

from eval_dynamic_ab import load_gt, MATCH_PX, TOL_S  # noqa: E402
from mahjong.cls_rule_v2 import apply_v2_rows, replace_near_duplicate_rows  # noqa: E402
from mahjong.tile_cls_enhance import enhance_table_rows  # noqa: E402

HONORS = {"东风", "南风", "西风", "北风", "红中", "发财", "白板"}
TMP = LIVE / "model_b2_tmp"
DIAG_CSV = LIVE / "model_b2_cls_diag.csv"
SUMMARY = TMP / "eval_model_b2_summary.json"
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


def status_detail(items: list[dict], gt: dict, seg: tuple[float, float]) -> list[dict]:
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
            rec = {"t": round(gt_s, 3), "frame_t": round(best["t"], 3), "zone": str(g.get("zone") or ""),
                   "gt_tile": gtile, "pred_tile": pred, "status": status, "noise": noise,
                   "dist": round(bd, 1), "box": rows[bj]["box"] if bj is not None else None}
            if bj is not None:
                rec["row"] = rows[bj]
            else:
                rec["row"] = None
            detail.append(rec)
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
    bw = Counter(f"{a['gt_tile']}->{a['pred_tile']}" for a in base if a["status"] == "wrong")
    nw = Counter(f"{b['gt_tile']}->{b['pred_tile']}" for b in new if b["status"] == "wrong")
    return {"damaged_ok": damaged, "gained_ok": gained,
            "wrong_before": [[k, v] for k, v in bw.most_common(10)],
            "wrong_after": [[k, v] for k, v in nw.most_common(10)]}


def _apply_variant(items: list[dict], variant: str) -> tuple[list[dict], int]:
    out, changes = [], 0
    for s in items:
        rows = s["rows"]
        if variant == "baseline":
            pass
        elif variant == "enhance":
            rows, ch = enhance_table_rows(rows)
            changes += len(ch)
        elif variant == "v2_only":
            rows, ch = apply_v2_rows(rows)
            changes += len(ch)
        elif variant == "enhance_v2":
            rows, ch1 = enhance_table_rows(rows)
            rows, ch2 = apply_v2_rows(rows)
            changes += len(ch1) + len(ch2)
        elif variant == "enhance_v2_exp":
            rows, ch1 = enhance_table_rows(rows)
            rows, ch2 = apply_v2_rows(rows, enable_experimental=True)
            changes += len(ch1) + len(ch2)
        elif variant == "enhance_v2_exp_dup":
            rows, ch1 = enhance_table_rows(rows)
            rows, ch2 = apply_v2_rows(rows, enable_experimental=True)
            rows, ch3 = replace_near_duplicate_rows(rows)
            changes += len(ch1) + len(ch2) + len(ch3)
        else:
            raise ValueError(variant)
        ns = dict(s)
        ns["rows"] = rows
        out.append(ns)
    return out, changes


def cls_diag_csv(items: list[dict], gt: dict, seg: tuple[float, float]) -> list[dict]:
    """逐 GT 配对行输出 det/cls/GT 混淆诊断（含字牌与数牌，标 is_honor）。"""
    detail = status_detail(items, gt, seg)
    rows_out = []
    for d in detail:
        r = d["row"] or {}
        t3 = r.get("class_top3") or []
        det = str(r.get("det_tile") or "")
        cls = str(r.get("cls_tile") or "")
        gtile = d["gt_tile"]
        det_ok, cls_ok = det == gtile, cls == gtile
        if det_ok and cls_ok:
            cat = "det_ok_cls_ok"
        elif not det_ok and cls_ok:
            cat = "det_bad_cls_ok"
        elif det_ok and not cls_ok:
            cat = "det_ok_cls_bad"
        else:
            cat = "det_bad_cls_bad" if d["status"] == "wrong" else "miss_no_box"
        rows_out.append({
            "t": d["t"], "gt": gtile, "zone": d["zone"], "is_honor": gtile in HONORS,
            "det": det, "cls": cls, "final": d["pred_tile"],
            "det_conf": "" if not r else round(float(r.get("det_conf") or 0), 3),
            "cls_conf": "" if not r else round(float(r.get("cls_conf") or 0), 3),
            "top3": json.dumps([{"tile": x.get("tile"), "p": x.get("p")} for x in t3], ensure_ascii=False),
            "结果类别": cat + ("_final_wrong" if d["status"] == "wrong" else ""),
            "status": d["status"], "noise": d["noise"], "dist": d["dist"],
            "box": "" if d["box"] is None else json.dumps([round(v, 1) for v in d["box"]]),
        })
    return rows_out


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    gt = load_gt()
    summary = {"segments": {}, "cls_diag": {}}
    for tag, seg, cache in SEGMENTS:
        items = pickle.loads(cache.read_bytes())
        variants = {}
        for v in ("baseline", "enhance", "v2_only", "enhance_v2", "enhance_v2_exp", "enhance_v2_exp_dup"):
            vi, ch = _apply_variant(items, v)
            det = status_detail(vi, gt, seg)
            variants[v] = {"metrics": pack(det), "changes": ch, "ab_vs_baseline": ab(status_detail(items, gt, seg), det)}
        summary["segments"][tag] = {"segment": list(seg), "cache": str(cache),
                                    "frames": len(items), "variants": variants}
        if tag == "40_100":
            diag = cls_diag_csv(items, gt, seg)
            summary["cls_diag"] = {
                "matched_rows": len(diag),
                "honor_rows": sum(1 for d in diag if d["is_honor"]),
                "honor_categories": dict(Counter(d["结果类别"] for d in diag if d["is_honor"])),
                "honor_final_wrong_pairs": [[f"{k[0]}->{k[1]}", v] for k, v in
                                            Counter((d["gt"], d["final"]) for d in diag
                                                    if d["is_honor"] and d["status"] == "wrong").most_common()],
                "all_final_wrong_pairs": [[f"{k[0]}->{k[1]}", v] for k, v in
                                          Counter((d["gt"], d["final"]) for d in diag
                                                  if d["status"] == "wrong").most_common()],
                "det_cls_honor_confusion": [[f"{k[0]}->{k[1]}", v] for k, v in
                                            Counter((d["gt"], d["det"]) for d in diag
                                                    if d["is_honor"] and d["det"] != d["gt"]).most_common(15)],
                "cls_honor_confusion": [[f"{k[0]}->{k[1]}", v] for k, v in
                                        Counter((d["gt"], d["cls"]) for d in diag
                                                if d["is_honor"] and d["cls"] != d["gt"]).most_common(15)],
                "cls_conf_by_honor": {g: round(sorted(float(d["cls_conf"]) for d in diag
                                                      if d["is_honor"] and d["gt"] == g and d["cls_conf"] != "")[max(0, sum(1 for d in diag if d["is_honor"] and d["gt"] == g) // 2)], 3)
                                      for g in sorted(HONORS) if any(d["is_honor"] and d["gt"] == g for d in diag)},
                "det_conf_by_honor": {g: round(sorted(float(d["det_conf"]) for d in diag
                                                      if d["is_honor"] and d["gt"] == g and d["det_conf"] != "")[max(0, sum(1 for d in diag if d["is_honor"] and d["gt"] == g) // 2)], 3)
                                      for g in sorted(HONORS) if any(d["is_honor"] and d["gt"] == g for d in diag)},
            }
            with DIAG_CSV.open("w", encoding="utf-8-sig", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(diag[0].keys()))
                wr.writeheader()
                wr.writerows(diag)
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
