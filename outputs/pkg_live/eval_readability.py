# -*- coding: utf-8 -*-
"""第 4 步评测：牌背误认率、正面误拒率、立起正面牌识别率、可辨正面 Top1 与覆盖率。

输入：main_readability_labels.jsonl（标签，label_source 明示）+ readability_candidates.json。
模型输出：对每个目标所在的原始帧重新跑当前 vision_auto 的 strict=False / strict=True，
按「目标 GT 中心 ± 目标半宽内最近模型行」判定是否被输出为具体牌名（避免只看预筛候选漏掉上下文）。

指标定义（分母清晰）：
  - 牌背误认率 = gt_vis_state=='back' 的目标中，被模型在输出里给了具体 34 类牌名（且非 UNKNOWN）的比例；
    另报「其中被原 tile_back/face 过滤拦截的」与「strict 模式额外拦截的」人数，便于理解拦截层贡献。
  - 牌背拦截率 = 1 - 牌背误认率。
  - 正面误拒率 = gt_readable=True 目标中，strict=True 时未输出具体牌名的比例。
  - 可辨正面 Top1（配对/覆盖两种都报）与识别覆盖率：gt_readable=True 且 gt_tile 为具体 34 类牌名的目标，
    覆盖率 = 模型输出具体牌名的比例；输出后 Top1 = 覆盖且判对 / 覆盖；全目标正确率 = 判对 / 全部可辨目标。
  - 立起正面牌识别率：gt_vis_state=='upright_front' 的样本（有则算，0 则写未测），报覆盖率与判对率。
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E
from mahjong.glasses import load_ruleset_config
from mahjong.vision_auto import get_vision_engine
from mahjong.video import VideoFrameReader

LABELS_JSONL = LIVE / "main_readability_labels.jsonl"
CANDS_JSON = LIVE / "main_readability_candidates.json"
OUT_JSON = LIVE / "main_readability_eval.json"


def main():
    labels = [json.loads(line) for line in LABELS_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    cands = {c["id"]: c for c in json.loads(CANDS_JSON.read_text(encoding="utf-8"))}
    eng = get_vision_engine()
    assert eng.warmup()
    rules = load_ruleset_config("hainan_mahjong")
    reader = VideoFrameReader(str(E.VIDEO))

    # 按时间分组，每帧只跑一次 strict=False / strict=True / withhold_plain_white=True
    times = sorted({round(float(cands[l["id"]]["t"]), 2) for l in labels if l["id"] in cands})
    cache: dict[float, tuple[list[dict], list[dict], list[dict]]] = {}
    try:
        for t in times:
            fr = reader.read_at(t)
            r0 = eng.analyze_frame(fr, rules, fast=False, roi=True, debug=False, strict_readability=False)
            r1 = eng.analyze_frame(fr, rules, fast=False, roi=True, debug=False, strict_readability=True)
            r2 = eng.analyze_frame(fr, rules, fast=False, roi=True, debug=False, withhold_plain_white=True)
            cache[t] = (r0.get("table") or [], r1.get("table") or [], r2.get("table") or [])
    finally:
        reader.close()

    recs = []
    for l in labels:
        if l["id"] not in cands:
            continue
        c = cands[l["id"]]
        t = round(float(c["t"]), 2)
        r0_all, r1_all, r2_all = cache[t]
        if "cx" in l:
            # 对照组：锚定人工 GT 牌中心（45px 内最近行）
            gx, gy = float(l["cx"]), float(l["cy"])
            def pick(rows):
                best, bd = None, 45.0
                for r in rows:
                    bx = r["box"]
                    d = math.hypot((bx[0] + bx[2]) / 2 - gx, (bx[1] + bx[3]) / 2 - gy)
                    if d <= bd:
                        best, bd = r, d
                return best
        else:
            # 其它组：模型行必须与目标原始检测框重叠（IoU>=0.08 或中心偏移<=20px 且尺寸相近），不把邻牌算到本目标头上
            tb = c["box"]
            tcx, tcy = (tb[0] + tb[2]) / 2.0, (tb[1] + tb[3]) / 2.0
            ta = max(1.0, (tb[2] - tb[0]) * (tb[3] - tb[1]))
            def pick(rows):
                best, bs = None, 0.0
                for r in rows:
                    bx = r["box"]
                    iou = max(0.0, min(bx[2], tb[2]) - max(bx[0], tb[0])) * max(0.0, min(bx[3], tb[3]) - max(bx[1], tb[1]))
                    ba = max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))
                    iou = iou / max(1.0, ta + ba - iou)
                    d = math.hypot((bx[0] + bx[2]) / 2 - tcx, (bx[1] + bx[3]) / 2 - tcy)
                    ra = min(ta, ba) / max(ta, ba)
                    if iou >= 0.08 or (d <= 20.0 and ra >= 0.45):
                        score = iou - 0.002 * d
                        if score > bs:
                            best, bs = r, score
                return best
        best0 = pick(r0_all)
        best1 = pick(r1_all)
        best2 = pick(r2_all)
        def _name(b):
            return str(b["tile"]) if b and str(b.get("tile")) not in ("", "UNKNOWN", "?") else None
        out0, out1, out2 = _name(best0), _name(best1), _name(best2)
        vis = best0.get("vis_state") if best0 else None
        recs.append({
            "id": l["id"], "group": l.get("group") or c["group"], "t": t,
            "gt_vis_state": l.get("gt_vis_state"), "gt_readable": bool(l.get("gt_readable")),
            "gt_tile": l.get("gt_tile"), "label_source": l.get("label_source"),
            "out_base": out0, "out_strict": out1, "out_ww": out2, "model_vis_state": vis,
            "blocked_by_filter": (l.get("reject_reason") or "") in ("tile_back", "not_tile_face") if c.get("group") != "control_front" else False,
        })

    HONOR_NUM = {"东风", "南风", "西风", "北风", "红中", "发财", "白板"}
    def is_tile_name(s):
        if not s:
            return False
        return (s in HONOR_NUM) or (len(s) == 2 and s[0] in "123456789" and s[1] in "万筒条")

    # 牌背：用「输出了合法 34 类牌名」判定误认（UNKNOWN / None 不算具体牌名）
    backs = [r for r in recs if r["gt_vis_state"] == "back"]
    n_back = len(backs)
    back_wrong_base = sum(1 for r in backs if is_tile_name(r["out_base"]))
    back_wrong_strict = sum(1 for r in backs if is_tile_name(r["out_strict"]))
    back_wrong_ww = sum(1 for r in backs if is_tile_name(r["out_ww"]))
    back_pre_filtered = sum(1 for r in backs if r["out_base"] is None)

    sides = [r for r in recs if r["gt_vis_state"] == "side"]
    n_side = len(sides)
    side_wrong_base = sum(1 for r in sides if is_tile_name(r["out_base"]))
    side_wrong_strict = sum(1 for r in sides if is_tile_name(r["out_strict"]))
    side_wrong_ww = sum(1 for r in sides if is_tile_name(r["out_ww"]))
    side_entered_base = sum(1 for r in sides if r["out_base"] is not None)
    side_white_base = sum(1 for r in sides if r["out_base"] == "白板")

    # vis_state 混淆矩阵（GT 七态 -> 基础模式 table 中的 model vis_state；被前置过滤拦截记 no_match_in_table）
    conf_mat: dict[str, dict[str, int]] = {}
    for r in recs:
        gt_s = str(r["gt_vis_state"])
        pr_s = str(r["model_vis_state"] or "no_match_in_table")
        conf_mat.setdefault(gt_s, {})
        conf_mat[gt_s][pr_s] = conf_mat[gt_s].get(pr_s, 0) + 1

    pos = [r for r in recs if r["gt_readable"]]
    pos_n = len(pos)
    pos_out_base = sum(1 for r in pos if r["out_base"] is not None)
    pos_out_strict = sum(1 for r in pos if r["out_strict"] is not None)
    pos_out_ww = sum(1 for r in pos if r["out_ww"] is not None)

    gt_known = [r for r in recs if r["gt_readable"] and is_tile_name(r.get("gt_tile"))]
    k_n = len(gt_known)
    k_cov_base = sum(1 for r in gt_known if r["out_base"] is not None)
    k_cov_strict = sum(1 for r in gt_known if r["out_strict"] is not None)
    k_cov_ww = sum(1 for r in gt_known if r["out_ww"] is not None)
    k_ok_base = sum(1 for r in gt_known if r["out_base"] == r["gt_tile"])
    k_ok_strict = sum(1 for r in gt_known if r["out_strict"] == r["gt_tile"])
    k_ok_ww = sum(1 for r in gt_known if r["out_ww"] == r["gt_tile"])

    uprights = [r for r in recs if r["gt_vis_state"] == "upright_front"]
    u_n = len(uprights)
    u_cov_base = sum(1 for r in uprights if r["out_base"] is not None)
    u_ok_base = sum(1 for r in uprights if is_tile_name(r.get("gt_tile")) and r["out_base"] == r["gt_tile"])

    out = {
        "label_source": labels[0].get("label_source") if labels else None,
        "n_labels": len(recs),
        "gt_vis_counts": dict(Counter(r["gt_vis_state"] for r in recs)),
        "back": {
            "n_back_gt": n_back,
            "base_false_recog_n": back_wrong_base, "base_false_recog_rate": round(back_wrong_base / n_back, 4) if n_back else None,
            "strict_false_recog_n": back_wrong_strict, "strict_false_recog_rate": round(back_wrong_strict / n_back, 4) if n_back else None,
            "ww_false_recog_n": back_wrong_ww, "ww_false_recog_rate": round(back_wrong_ww / n_back, 4) if n_back else None,
            "already_blocked_by_existing_filter": back_pre_filtered,
        },
        "side": {
            "n_side_gt": n_side,
            "base_false_recog_n": side_wrong_base, "base_false_recog_rate": round(side_wrong_base / n_side, 4) if n_side else None,
            "base_white_false_n": side_white_base,
            "base_entered_table_n": side_entered_base,
            "base_named_given_entered": round(side_wrong_base / side_entered_base, 4) if side_entered_base else None,
            "strict_false_recog_n": side_wrong_strict, "strict_false_recog_rate": round(side_wrong_strict / n_side, 4) if n_side else None,
            "ww_false_recog_n": side_wrong_ww, "ww_false_recog_rate": round(side_wrong_ww / n_side, 4) if n_side else None,
        },
        "vis_state_confusion_all": conf_mat,
        "readable_positive": {
            "n": pos_n,
            "base_out_rate": round(pos_out_base / pos_n, 4) if pos_n else None,
            "strict_out_rate": round(pos_out_strict / pos_n, 4) if pos_n else None,
            "ww_out_rate": round(pos_out_ww / pos_n, 4) if pos_n else None,
            "strict_false_reject_rate": round(1.0 - (pos_out_strict / pos_n), 4) if pos_n else None,
            "ww_false_reject_rate": round(1.0 - (pos_out_ww / pos_n), 4) if pos_n else None,
        },
        "front_top1_and_coverage": {
            "n_gt_known": k_n,
            "base_coverage": round(k_cov_base / k_n, 4) if k_n else None,
            "strict_coverage": round(k_cov_strict / k_n, 4) if k_n else None,
            "ww_coverage": round(k_cov_ww / k_n, 4) if k_n else None,
            "base_correct_all": round(k_ok_base / k_n, 4) if k_n else None,
            "strict_correct_all": round(k_ok_strict / k_n, 4) if k_n else None,
            "ww_correct_all": round(k_ok_ww / k_n, 4) if k_n else None,
            "base_top1_given_output": round(k_ok_base / k_cov_base, 4) if k_cov_base else None,
            "strict_top1_given_output": round(k_ok_strict / k_cov_strict, 4) if k_cov_strict else None,
        },
        "upright_front": {
            "n_samples": u_n,
            "coverage": round(u_cov_base / u_n, 4) if u_n else None,
            "recognize_rate_all": round(u_ok_base / u_n, 4) if u_n else None,
            "note": "样本不足未测" if u_n == 0 else "",
        },
        "records": recs,
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "records"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
