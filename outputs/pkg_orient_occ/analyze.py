#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F1 朝向/遮挡错例拆解（离线只读分析，不跑任何识别推理）。

输入（只读）:
  outputs/eval_bench/labels.jsonl              294 条人工标注（59 帧）
  outputs/eval_bench/dump/labeled.jsonl        59 帧诊断 dump（table+hand，含 rot_probs / class_top3）
  outputs/eval_bench/dump/labeled.meta.json    cls_tiles 34 类顺序、table_cls_rotations 顺序
  outputs/eval_bench/frames/<frame>            原始帧（1920×1080）
  outputs/eval_bench/score.py                  配对口径（match_labels_preds，45px 最近邻）

输出（只写 outputs/pkg_orient_occ/）:
  errors.csv              全部非正确行：配对错误 72 + 漏检 49 = 121 行
  rotation_ceiling.csv    桌面错例（table 行）的 4 方向旋转天花板逐条明细（63 行）
  rotation_summary.csv    旋转天花板按朝向分组汇总
  occlusion_cases.csv     occluded=部分 的 9 条逐条拆解
  aspect_stats.csv        错例 / 全体桌面框的宽高比分布（横条框比例）
  root_cause_layers.csv   错例按根因分层（互斥 + 非互斥）
  crops/                  斜/倒 错例裁剪放大 3 倍（文件名含 frame/真值/预测/朝向）
  crops/index.csv         裁剪索引
  report.md               结论文档

运行:
  .venv/Scripts/python.exe -X utf8 outputs/pkg_orient_occ/analyze.py
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVAL_DIR = ROOT / "outputs" / "eval_bench"
DUMP_DIR = EVAL_DIR / "dump"
FRAMES_DIR = EVAL_DIR / "frames"

sys.dont_write_bytecode = True   # 不在共享目录 outputs/eval_bench/ 留下 __pycache__
sys.path.insert(0, str(EVAL_DIR))
import score as score_mod  # noqa: E402  仅用其配对口径与读文件函数，不写共享文件

# 与 mahjong/vision_auto.py 的 _refine_table_rows 保持一致的阈值（仅用于“重演现行投票为什么没选对”）
TABLE_TRUST_CONF = 0.65
TABLE_CLS_MIN = 0.30
TABLE_CLS_ACCEPT = 0.55
TABLE_CLS_STRONG = 0.80
LOW_RES_BOX_H = 40.0     # 题目定义的“低分辨率”：box 高 < 40px
WIDE_ASPECT = 1.5        # 题目定义的“横条框”：宽高比 > 1.5

ORIENTS = ["正", "横", "斜", "倒"]


def load_inputs():
    labels = score_mod.read_jsonl(EVAL_DIR / "labels.jsonl")
    with (DUMP_DIR / "labeled.jsonl").open("r", encoding="utf-8") as fh:
        dump = [json.loads(line) for line in fh if line.strip()]
    meta = json.loads((DUMP_DIR / "labeled.meta.json").read_text(encoding="utf-8"))
    cls_tiles: List[str] = list(meta["cls_tiles"])
    rotations: List[int] = list(meta.get("table_cls_rotations") or [0, 90, 180, 270])
    return labels, dump, cls_tiles, rotations


def build_preds(dump: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """把 dump 的 table+hand 行转成 score.py 口径的 preds（中心 = box 中心）。"""
    preds: List[Dict[str, Any]] = []
    for fr in dump:
        frame = fr["frame"]
        t_ms = fr.get("t_ms")
        for r in fr.get("table") or []:
            b = r["box"]
            preds.append({
                "frame": frame, "t_ms": t_ms, "method": "table",
                "tile_pred": r.get("tile"), "score": r.get("conf"),
                "cx": (b[0] + b[2]) / 2.0, "cy": (b[1] + b[3]) / 2.0,
                "box": list(b),
                "det_tile": r.get("det_tile"), "det_conf": r.get("det_conf"),
                "cls_tile": r.get("cls_tile"), "cls_conf": r.get("cls_conf"),
                "cls_source": r.get("cls_source"),
                "class_top3": r.get("class_top3") or [],
                "rot_probs": r.get("rot_probs"),
                "zone_pred": r.get("zone"),
            })
        for r in fr.get("hand") or []:
            b = r["box"]
            preds.append({
                "frame": frame, "t_ms": t_ms, "method": "hand",
                "tile_pred": r.get("tile"), "score": r.get("conf"),
                "cx": (b[0] + b[2]) / 2.0, "cy": (b[1] + b[3]) / 2.0,
                "box": list(b),
                "probs": r.get("probs"),
            })
    return preds


def frame_median_box(dump_by_frame: Dict[str, Dict[str, Any]], frame: str, zone: Optional[str] = None) -> tuple[float, float]:
    """同帧中位框宽高：按区域选来源（我手牌→hand 行；其余→table 行；缺则回退全部行）。"""
    fr = dump_by_frame.get(frame) or {}
    rows: List[Dict[str, Any]] = []
    if zone == "我手牌":
        rows = list(fr.get("hand") or [])
    if not rows:
        rows = list(fr.get("table") or [])
    if not rows:
        rows = list(fr.get("table") or []) + list(fr.get("hand") or [])
    ws, hs = [], []
    for r in rows:
        b = r.get("box") or []
        if len(b) == 4:
            ws.append(float(b[2] - b[0]))
            hs.append(float(b[3] - b[1]))
    if not ws:
        return 110.0, 80.0
    return float(statistics.median(ws)), float(statistics.median(hs))


def top3_text(top3: Sequence[Dict[str, Any]]) -> str:
    return "|".join(f"{x.get('tile')}:{float(x.get('p') or 0.0):.3f}" for x in (top3 or [])[:3])


def analyze_rotation(row: Dict[str, Any], truth: str, cls_tiles: Sequence[str], rotations: Sequence[int]) -> Dict[str, Any]:
    """重演 _refine_table_rows 的 4 方向投票，找出“为什么没选对”。"""
    rp_raw = row.get("rot_probs")
    if not rp_raw:
        return {}
    rp = np.asarray(rp_raw, dtype=float)
    n_dir = int(rp.shape[0])
    dir_tiles = [cls_tiles[int(np.argmax(rp[k]))] for k in range(n_dir)]
    dir_confs = [float(rp[k].max()) for k in range(n_dir)]
    votes = Counter(dir_tiles)
    top_tile, top_votes = votes.most_common(1)[0]
    top_conf = max(dir_confs[k] for k in range(n_dir) if dir_tiles[k] == top_tile)
    det_conf = float(row.get("det_conf") or 0.0)
    det_tile = str(row.get("det_tile") or "")
    trusted = det_conf >= TABLE_TRUST_CONF
    if trusted:
        accept = top_votes >= n_dir and top_conf >= TABLE_CLS_STRONG
    else:
        accept = (top_votes >= 3 and top_conf >= TABLE_CLS_MIN) or (top_votes >= 2 and top_conf >= TABLE_CLS_ACCEPT)
    prod_decision = top_tile if accept else det_tile

    hit_dirs = [k for k in range(n_dir) if dir_tiles[k] == truth]
    any_hit = bool(hit_dirs)
    best_hit_dir = max(hit_dirs, key=lambda k: dir_confs[k]) if hit_dirs else -1
    best_hit_conf = dir_confs[best_hit_dir] if hit_dirs else 0.0

    avg = rp.mean(axis=0)
    avg_tile = cls_tiles[int(np.argmax(avg))]
    avg_conf = float(avg.max())
    avg_hit = avg_tile == truth

    truth_votes = int(votes.get(truth, 0))
    if not any_hit:
        reason = "no_direction_hits"
    elif top_tile == truth:
        if accept:
            reason = "trusted_det_kept_prod_would_fix"
        else:
            reason = "truth_top_blocked"
    else:
        reason = "vote_dispersion"

    explain = {
        "no_direction_hits": "4 个方向 argmax 都不是真值：分类器本身认错，旋转投票修不了",
        "vote_dispersion": f"真值只拿到 {truth_votes} 票（最高票 {top_tile} {top_votes} 票）：票数分散",
        "truth_top_blocked": f"真值是最高票（{top_votes} 票）但最高 conf={top_conf:.2f} 未过门槛（trusted={trusted}）",
        "trusted_det_kept_prod_would_fix": "生产口径四方向一致高置信可改对；dump 是 debug 口径，trusted 保留检测标签所以记成错",
    }[reason]

    out: Dict[str, Any] = {
        "n_dirs": n_dir,
        "trusted": int(trusted),
        "top_vote_tile": top_tile, "top_vote_count": top_votes, "top_vote_conf": round(top_conf, 3),
        "prod_accept": int(accept), "prod_decision_tile": prod_decision,
        "truth_votes": truth_votes,
        "any_dir_hit": int(any_hit),
        "hit_dirs": ",".join(str(k) for k in hit_dirs),
        "best_hit_dir": best_hit_dir,
        "best_hit_angle": int(rotations[best_hit_dir]) if best_hit_dir >= 0 and best_hit_dir < len(rotations) else "",
        "best_hit_conf": round(best_hit_conf, 3),
        "avg_tile": avg_tile, "avg_conf": round(avg_conf, 3), "avg_hit": int(avg_hit),
        "vote_reason": reason, "vote_reason_text": explain,
    }
    for k in range(4):
        out[f"dir{k}_tile"] = dir_tiles[k] if k < n_dir else ""
        out[f"dir{k}_conf"] = round(dir_confs[k], 3) if k < n_dir else ""
    return out


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def md_table(headers: Sequence[Any], rows: Sequence[Sequence[Any]]) -> List[str]:
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return out


def pct(a: float, b: float) -> str:
    return f"{a / b * 100:.1f}%" if b else "—"


def crop_and_save(frame_name: str, box: Sequence[float], out_path: Path, scale: int = 3) -> bool:
    """从 frames/ 裁 box 区域放大 3 倍保存（兼容中文路径）。"""
    import cv2
    src = FRAMES_DIR / frame_name
    if not src.exists():
        return False
    img = cv2.imdecode(np.fromfile(str(src), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return False
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in box[:4]]
    x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return False
    crop = img[y1:y2, x1:x2]
    big = cv2.resize(crop, ((x2 - x1) * scale, (y2 - y1) * scale), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", big)
    if not ok:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(out_path))
    return True


def safe_name(s: str) -> str:
    return str(s).replace("/", "_").replace("\\", "_").replace(":", "_").replace("*", "_").replace("?", "_").replace('"', "_").replace("<", "_").replace(">", "_").replace("|", "_").strip()


def main() -> int:
    labels, dump, cls_tiles, rotations = load_inputs()
    dump_by_frame = {fr["frame"]: fr for fr in dump}
    preds = build_preds(dump)

    matched, missed, false_pos = score_mod.match_labels_preds(labels, preds)
    matched_by_label = {i: (j, d) for i, j, d in matched}
    missed_set = set(missed)
    hit_labels = {i for i, j, _ in matched if labels[i].get("tile") == preds[j].get("tile_pred")}
    wrong_matched = [(i, j, d) for i, j, d in matched if labels[i].get("tile") != preds[j].get("tile_pred")]

    # ---------------- 1) errors.csv：全部非正确行（72 配对错 + 49 漏检 = 121） ----------------
    error_rows: List[Dict[str, Any]] = []
    rot_by_label: Dict[int, Dict[str, Any]] = {}
    for i, (j, d) in sorted(matched_by_label.items()):
        L, P = labels[i], preds[j]
        truth = str(L.get("tile") or "")
        pred_tile = str(P.get("tile_pred") or "")
        is_hit = truth == pred_tile
        if is_hit:
            continue
        b = P["box"]
        w, h = b[2] - b[0], b[3] - b[1]
        top3 = P.get("class_top3") or []
        top3_tiles = [str(x.get("tile")) for x in top3]
        rot = {}
        if P["method"] == "table":
            rot = analyze_rotation({**P, "det_conf": P.get("det_conf")}, truth, cls_tiles, rotations)
            rot_by_label[i] = rot
        rec: Dict[str, Any] = {
            "frame": L["frame"], "t_ms": L.get("t_ms"), "scene": score_mod.scene_of(L["frame"]),
            "label_index": i,
            "tile": truth, "orient": L.get("orient"), "occluded": L.get("occluded"), "zone": L.get("zone"),
            "cx": L.get("cx"), "cy": L.get("cy"),
            "matched": 1, "missed": 0, "hit": 0,
            "source": P["method"],
            "pred_tile": pred_tile, "pred_conf": P.get("score"),
            "det_tile": P.get("det_tile") or "", "det_conf": P.get("det_conf") if P.get("det_conf") is not None else "",
            "cls_tile": P.get("cls_tile") or "", "cls_conf": P.get("cls_conf") if P.get("cls_conf") is not None else "",
            "cls_source": P.get("cls_source") or "",
            "class_top3": top3_text(top3),
            "truth_in_top3": (1 if truth in top3_tiles else 0) if P["method"] == "table" else "",
            "box_x1": round(b[0], 1), "box_y1": round(b[1], 1), "box_x2": round(b[2], 1), "box_y2": round(b[3], 1),
            "box_w": round(w, 1), "box_h": round(h, 1), "box_aspect": round(w / h, 3) if h else "",
            "dist_px": round(d, 1),
            "rot_any_hit": rot.get("any_dir_hit", ""),
            "rot_best_dir": rot.get("best_hit_dir", ""),
            "rot_best_conf": rot.get("best_hit_conf", ""),
            "rot_avg_hit": rot.get("avg_hit", ""),
            "vote_reason": rot.get("vote_reason", ""),
        }
        error_rows.append(rec)

    for i in sorted(missed_set):
        L = labels[i]
        error_rows.append({
            "frame": L["frame"], "t_ms": L.get("t_ms"), "scene": score_mod.scene_of(L["frame"]),
            "label_index": i,
            "tile": L.get("tile"), "orient": L.get("orient"), "occluded": L.get("occluded"), "zone": L.get("zone"),
            "cx": L.get("cx"), "cy": L.get("cy"),
            "matched": 0, "missed": 1, "hit": 0,
            "source": "", "pred_tile": "", "pred_conf": "", "det_tile": "", "det_conf": "", "cls_tile": "", "cls_conf": "",
            "cls_source": "", "class_top3": "", "truth_in_top3": "",
            "box_x1": "", "box_y1": "", "box_x2": "", "box_y2": "", "box_w": "", "box_h": "", "box_aspect": "",
            "dist_px": "", "rot_any_hit": "", "rot_best_dir": "", "rot_best_conf": "", "rot_avg_hit": "", "vote_reason": "",
        })
    error_rows.sort(key=lambda r: (str(r["frame"]), int(r.get("t_ms") or 0), int(r["label_index"])))

    # ---------------- 2) rotation_ceiling.csv + rotation_summary.csv ----------------
    rot_rows: List[Dict[str, Any]] = []
    for i, j, d in sorted(wrong_matched, key=lambda x: (labels[x[0]]["frame"], int(labels[x[0]].get("t_ms") or 0), x[0])):
        if preds[j]["method"] != "table":
            continue
        L, P = labels[i], preds[j]
        rot = rot_by_label.get(i)
        if not rot:
            continue
        row = {
            "frame": L["frame"], "t_ms": L.get("t_ms"), "label_index": i,
            "tile": L["tile"], "orient": L.get("orient"), "occluded": L.get("occluded"), "zone": L.get("zone"),
            "pred_tile": P.get("tile_pred"), "pred_conf": P.get("score"),
            "det_tile": P.get("det_tile") or "", "det_conf": P.get("det_conf"),
            "cls_tile": P.get("cls_tile") or "", "cls_conf": P.get("cls_conf"),
            "cls_source": P.get("cls_source") or "",
            "class_top3": top3_text(P.get("class_top3") or []),
            **{k: rot.get(k, "") for k in (
                "n_dirs", "trusted", "top_vote_tile", "top_vote_count", "top_vote_conf",
                "prod_accept", "prod_decision_tile", "truth_votes", "any_dir_hit", "hit_dirs",
                "best_hit_dir", "best_hit_angle", "best_hit_conf", "avg_tile", "avg_conf", "avg_hit",
                "vote_reason", "vote_reason_text",
                "dir0_tile", "dir0_conf", "dir1_tile", "dir1_conf", "dir2_tile", "dir2_conf", "dir3_tile", "dir3_conf",
            )},
        }
        rot_rows.append(row)

    groups: List[tuple[str, List[Dict[str, Any]]]] = []
    for o in ORIENTS:
        groups.append((o, [r for r in rot_rows if r["orient"] == o]))
    groups.append(("斜倒合计", [r for r in rot_rows if r["orient"] in ("斜", "倒")]))
    groups.append(("全部", rot_rows))

    rot_summary: List[Dict[str, Any]] = []
    for name, rows in groups:
        n = len(rows)
        any_hit = sum(int(r["any_dir_hit"]) for r in rows)
        avg_hit = sum(int(r["avg_hit"]) for r in rows)
        reasons = Counter(str(r["vote_reason"]) for r in rows)
        rot_summary.append({
            "group": name, "n_wrong_table": n,
            "any_dir_hit_n": any_hit, "any_dir_hit_pct": round(any_hit / n * 100, 1) if n else 0.0,
            "avg_hit_n": avg_hit, "avg_hit_pct": round(avg_hit / n * 100, 1) if n else 0.0,
            "no_direction_hits": reasons.get("no_direction_hits", 0),
            "vote_dispersion": reasons.get("vote_dispersion", 0),
            "truth_top_blocked": reasons.get("truth_top_blocked", 0),
            "trusted_det_kept_prod_would_fix": reasons.get("trusted_det_kept_prod_would_fix", 0),
            "trusted_n": sum(int(r["trusted"]) for r in rows),
            "truth_has_vote_n": sum(1 for r in rows if int(r["truth_votes"]) > 0),
        })

    # ---------------- 3) occlusion_cases.csv：occluded=部分 9 条 ----------------
    occ_rows: List[Dict[str, Any]] = []
    for i, L in enumerate(labels):
        if L.get("occluded") != "部分":
            continue
        frame = L["frame"]
        med_w, med_h = frame_median_box(dump_by_frame, frame, L.get("zone"))
        if i in matched_by_label:
            j, d = matched_by_label[i]
            P = preds[j]
            b = P["box"]
            w, h = b[2] - b[0], b[3] - b[1]
            top3 = P.get("class_top3") or []
            top3_tiles = [str(x.get("tile")) for x in top3]
            truth_in_top3 = (1 if L["tile"] in top3_tiles else 0) if P["method"] == "table" else ""
            hit = P["tile_pred"] == L["tile"]
            if P["method"] == "table":
                covers = "是" if (h < 0.75 * med_h or w < 0.75 * med_w) else "否"
            else:
                covers = "无法判断(手牌框)"
            blocked = "" if hit else str(P["tile_pred"])
            conclusion = (
                f"{'命中' if hit else '错判为' + str(P['tile_pred'])}（{P['method']}，conf={float(P.get('score') or 0):.2f}）；"
                f"框 {w:.0f}×{h:.0f} vs 同帧同类框中位 {med_w:.0f}×{med_h:.0f}（高比 {h / med_h:.2f}）→ 只框到部分牌面: {covers}；"
                f"真值在 class_top3: {'是' if truth_in_top3 == 1 else ('否' if truth_in_top3 == 0 else '手牌无 top3')}"
            )
            occ_rows.append({
                "frame": frame, "t_ms": L.get("t_ms"), "tile": L["tile"], "orient": L.get("orient"), "zone": L.get("zone"),
                "cx": L.get("cx"), "cy": L.get("cy"), "matched": 1, "hit": int(hit), "source": P["method"],
                "pred_tile": P.get("tile_pred"), "pred_conf": P.get("score"),
                "det_tile": P.get("det_tile") or "", "det_conf": P.get("det_conf") if P.get("det_conf") is not None else "",
                "cls_tile": P.get("cls_tile") or "", "cls_conf": P.get("cls_conf") if P.get("cls_conf") is not None else "",
                "class_top3": top3_text(top3), "truth_in_top3": truth_in_top3,
                "box_w": round(w, 1), "box_h": round(h, 1),
                "frame_med_w": round(med_w, 1), "frame_med_h": round(med_h, 1),
                "box_h_ratio": round(h / med_h, 3) if med_h else "",
                "box_w_ratio": round(w / med_w, 3) if med_w else "",
                "box_covers_partial": covers,
                "blocked_wrong_tile_if_unknown": blocked,
                "conclusion": conclusion,
            })
        else:
            occ_rows.append({
                "frame": frame, "t_ms": L.get("t_ms"), "tile": L["tile"], "orient": L.get("orient"), "zone": L.get("zone"),
                "cx": L.get("cx"), "cy": L.get("cy"), "matched": 0, "hit": 0, "source": "",
                "pred_tile": "", "pred_conf": "", "det_tile": "", "det_conf": "", "cls_tile": "", "cls_conf": "",
                "class_top3": "", "truth_in_top3": "",
                "box_w": "", "box_h": "", "frame_med_w": round(med_w, 1), "frame_med_h": round(med_h, 1),
                "box_h_ratio": "", "box_w_ratio": "", "box_covers_partial": "无框(漏检)",
                "blocked_wrong_tile_if_unknown": "",
                "conclusion": f"漏检：画面里没有 45px 内的预测框（同帧同类框中位 {med_w:.0f}×{med_h:.0f}），模型完全没检出",
            })

    # ---------------- 4) aspect_stats.csv：宽高比分布 ----------------
    def aspect_stats(name: str, boxes: Sequence[Sequence[float]]) -> Dict[str, Any]:
        asp = sorted(((b[2] - b[0]) / (b[3] - b[1])) for b in boxes if b[3] > b[1])
        n = len(asp)
        if not n:
            return {"group": name, "n": 0}
        gt = sum(1 for x in asp if x > WIDE_ASPECT)
        lt = sum(1 for x in asp if x < 1.0 / WIDE_ASPECT)
        q = lambda p: round(float(np.percentile(asp, p)), 3)  # noqa: E731
        return {
            "group": name, "n": n,
            "median_aspect": round(statistics.median(asp), 3),
            "p25_aspect": q(25), "p75_aspect": q(75),
            "min_aspect": round(min(asp), 3), "max_aspect": round(max(asp), 3),
            "aspect_gt_1.5": gt, "aspect_gt_1.5_pct": round(gt / n * 100, 1),
            "aspect_lt_0.67": lt, "aspect_lt_0.67_pct": round(lt / n * 100, 1),
        }

    all_table_boxes = [r["box"] for fr in dump for r in (fr.get("table") or [])]
    all_hand_boxes = [r["box"] for fr in dump for r in (fr.get("hand") or [])]
    correct_table_boxes = [preds[j]["box"] for i, j, _ in matched
                           if preds[j]["method"] == "table" and labels[i]["tile"] == preds[j]["tile_pred"]]
    wrong_table_boxes = [preds[j]["box"] for i, j, _ in wrong_matched if preds[j]["method"] == "table"]
    wrong_hand_boxes = [preds[j]["box"] for i, j, _ in wrong_matched if preds[j]["method"] == "hand"]
    aspect_rows = [
        aspect_stats("全部桌面框(table)", all_table_boxes),
        aspect_stats("全部手牌框(hand)", all_hand_boxes),
        aspect_stats("配对正确桌面框", correct_table_boxes),
        aspect_stats("配对错误桌面框", wrong_table_boxes),
        aspect_stats("配对错误手牌框", wrong_hand_boxes),
    ]
    for o in ORIENTS:
        aspect_rows.append(aspect_stats(f"配对错误-{o}",
                                        [preds[j]["box"] for i, j, _ in wrong_matched if labels[i]["orient"] == o]))
    # 错例 box 高分布（低分辨率）
    err_heights = [preds[j]["box"][3] - preds[j]["box"][1] for i, j, _ in wrong_matched]
    height_rows = []
    for o in ORIENTS:
        hs = [preds[j]["box"][3] - preds[j]["box"][1] for i, j, _ in wrong_matched if labels[i]["orient"] == o]
        if hs:
            height_rows.append({
                "group": f"配对错误-{o}", "n": len(hs), "median_box_h": round(statistics.median(hs), 1),
                "box_h_lt_40": sum(1 for h in hs if h < LOW_RES_BOX_H),
                "box_h_lt_40_pct": round(sum(1 for h in hs if h < LOW_RES_BOX_H) / len(hs) * 100, 1),
            })

    # ---------------- 5) 根因分层 ----------------
    def exclusive_layer(rec: Dict[str, Any]) -> str:
        if rec.get("occluded") == "部分":
            return "遮挡(部分)"
        if int(rec.get("missed") or 0) == 1:
            return "漏检(无框)"
        if rec.get("source") == "table":
            if float(rec.get("box_h") or 0) < LOW_RES_BOX_H:
                return "低分辨率(box高<40px)"
            if int(rec.get("rot_any_hit") or 0) == 1:
                return "方向可修(任一方向命中)"
            return "方向不可修(4方向均错)"
        if rec.get("source") == "hand":
            return "手牌分类错(无旋转概率)"
        return "其他"

    for rec in error_rows:
        rec["root_cause_layer"] = exclusive_layer(rec)
    layer_counter = Counter(rec["root_cause_layer"] for rec in error_rows)
    layer_order = ["遮挡(部分)", "漏检(无框)", "低分辨率(box高<40px)", "方向可修(任一方向命中)",
                   "方向不可修(4方向均错)", "手牌分类错(无旋转概率)", "其他"]
    total_err = len(error_rows)
    layer_rows = [{
        "layer_type": "exclusive", "layer": name, "count": layer_counter.get(name, 0),
        "share_pct": round(layer_counter.get(name, 0) / total_err * 100, 1) if total_err else 0.0,
        "note": "互斥分层：按 遮挡→漏检→低分辨率→方向可修→方向不可修→手牌 的优先级归一层",
    } for name in layer_order]
    # 非互斥（符合条件即计）
    non_excl = [
        ("遮挡(部分)", sum(1 for r in error_rows if r.get("occluded") == "部分")),
        ("漏检(无框)", sum(1 for r in error_rows if int(r.get("missed") or 0) == 1)),
        ("有框(box高<40px)", sum(1 for r in error_rows if r.get("box_h") not in ("", None) and float(r["box_h"]) < LOW_RES_BOX_H)),
        ("有框(横条框 aspect>1.5)", sum(1 for r in error_rows if r.get("box_aspect") not in ("", None) and float(r["box_aspect"]) > WIDE_ASPECT)),
        ("桌面牌-方向可修(任一方向命中)", sum(1 for r in error_rows if r.get("source") == "table" and int(r.get("rot_any_hit") or 0) == 1)),
        ("桌面牌-方向不可修(4方向均错)", sum(1 for r in error_rows if r.get("source") == "table" and int(r.get("rot_any_hit") or 0) == 0)),
        ("桌面牌-4方向平均概率命中", sum(1 for r in error_rows if r.get("source") == "table" and int(r.get("rot_avg_hit") or 0) == 1)),
        ("手牌错(无 rot_probs)", sum(1 for r in error_rows if r.get("source") == "hand")),
    ]
    for name, cnt in non_excl:
        layer_rows.append({
            "layer_type": "non_exclusive", "layer": name, "count": cnt,
            "share_pct": round(cnt / total_err * 100, 1) if total_err else 0.0,
            "note": "非互斥：一条错例可能同时满足多个条件",
        })

    # ---------------- 6) crops：斜/倒 错例 ----------------
    crops_dir = HERE / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    crop_index: List[Dict[str, Any]] = []
    for rec in error_rows:
        if rec.get("orient") not in ("斜", "倒"):
            continue
        frame = rec["frame"]
        stem = Path(frame).stem
        if int(rec.get("missed") or 0) == 1:
            med_w, med_h = frame_median_box(dump_by_frame, frame, rec.get("zone"))
            cx, cy = float(rec["cx"]), float(rec["cy"])
            box = [cx - med_w / 2, cy - med_h / 2, cx + med_w / 2, cy + med_h / 2]
            crop_src = "label_center+same_frame_median_size"
            pred_name = "miss"
        else:
            box = [float(rec["box_x1"]), float(rec["box_y1"]), float(rec["box_x2"]), float(rec["box_y2"])]
            crop_src = "pred_box"
            pred_name = str(rec.get("pred_tile") or "")
        fname = (f"{safe_name(stem)}__true-{safe_name(rec['tile'])}__pred-{safe_name(pred_name)}"
                 f"__{safe_name(rec['orient'])}__{int(rec.get('missed') or 0)}_{int(rec['label_index']):03d}.png")
        out_path = crops_dir / fname
        ok = crop_and_save(frame, box, out_path, scale=3)
        crop_index.append({
            "file": f"crops/{fname}", "frame": frame, "t_ms": rec.get("t_ms"), "true_tile": rec["tile"],
            "orient": rec["orient"], "occluded": rec.get("occluded"), "pred_tile": pred_name,
            "missed": int(rec.get("missed") or 0), "box": [round(v, 1) for v in box],
            "crop_src": crop_src, "scale": 3, "saved": int(ok),
        })

    # ---------------- 7) 写 CSV ----------------
    error_fields = [
        "frame", "t_ms", "scene", "label_index", "tile", "orient", "occluded", "zone", "cx", "cy",
        "matched", "missed", "hit", "source", "pred_tile", "pred_conf", "det_tile", "det_conf",
        "cls_tile", "cls_conf", "cls_source", "class_top3", "truth_in_top3",
        "box_x1", "box_y1", "box_x2", "box_y2", "box_w", "box_h", "box_aspect", "dist_px",
        "rot_any_hit", "rot_best_dir", "rot_best_conf", "rot_avg_hit", "vote_reason", "root_cause_layer",
    ]
    write_csv(HERE / "errors.csv", error_rows, error_fields)

    rot_fields = [
        "frame", "t_ms", "label_index", "tile", "orient", "occluded", "zone", "pred_tile", "pred_conf",
        "det_tile", "det_conf", "cls_tile", "cls_conf", "cls_source", "class_top3",
        "n_dirs", "trusted", "top_vote_tile", "top_vote_count", "top_vote_conf",
        "prod_accept", "prod_decision_tile", "truth_votes", "any_dir_hit", "hit_dirs",
        "best_hit_dir", "best_hit_angle", "best_hit_conf", "avg_tile", "avg_conf", "avg_hit",
        "vote_reason", "vote_reason_text",
        "dir0_tile", "dir0_conf", "dir1_tile", "dir1_conf", "dir2_tile", "dir2_conf", "dir3_tile", "dir3_conf",
    ]
    write_csv(HERE / "rotation_ceiling.csv", rot_rows, rot_fields)
    write_csv(HERE / "rotation_summary.csv", rot_summary, [
        "group", "n_wrong_table", "any_dir_hit_n", "any_dir_hit_pct", "avg_hit_n", "avg_hit_pct",
        "no_direction_hits", "vote_dispersion", "truth_top_blocked", "trusted_det_kept_prod_would_fix",
        "trusted_n", "truth_has_vote_n",
    ])
    write_csv(HERE / "occlusion_cases.csv", occ_rows, [
        "frame", "t_ms", "tile", "orient", "zone", "cx", "cy", "matched", "hit", "source",
        "pred_tile", "pred_conf", "det_tile", "det_conf", "cls_tile", "cls_conf", "class_top3", "truth_in_top3",
        "box_w", "box_h", "frame_med_w", "frame_med_h", "box_h_ratio", "box_w_ratio", "box_covers_partial",
        "blocked_wrong_tile_if_unknown", "conclusion",
    ])
    write_csv(HERE / "aspect_stats.csv", aspect_rows, [
        "group", "n", "median_aspect", "p25_aspect", "p75_aspect", "min_aspect", "max_aspect",
        "aspect_gt_1.5", "aspect_gt_1.5_pct", "aspect_lt_0.67", "aspect_lt_0.67_pct",
    ])
    write_csv(HERE / "aspect_height.csv", height_rows, ["group", "n", "median_box_h", "box_h_lt_40", "box_h_lt_40_pct"])
    write_csv(HERE / "root_cause_layers.csv", layer_rows, ["layer_type", "layer", "count", "share_pct", "note"])
    write_csv(HERE / "crops" / "index.csv", crop_index, [
        "file", "frame", "t_ms", "true_tile", "orient", "occluded", "pred_tile", "missed", "box", "crop_src", "scale", "saved",
    ])

    # ---------------- 8) report.md ----------------
    lines: List[str] = []
    lines.append("# F1 朝向/遮挡错例拆解报告")
    lines.append("")
    lines.append("- 数据：`outputs/eval_bench/labels.jsonl`（294 条 / 59 帧）+ `outputs/eval_bench/dump/labeled.jsonl`（59 帧诊断 dump，`debug=True` 口径）")
    lines.append("- 配对：`score.py` 同帧中心最近邻 ≤45px；配对 245 中错 72 + 漏检 49 = **121 条错例**（`errors.csv`）")
    lines.append("- 复算：`.venv/Scripts/python.exe -X utf8 outputs/pkg_orient_occ/analyze.py`（只读共享数据，只写本目录）")
    lines.append("")

    # ① 朝向 × 结果
    lines.append("## ① 朝向 × 命中/漏检")
    lines.append("")
    tbl = []
    for o in ORIENTS:
        idxs = [i for i, L in enumerate(labels) if L.get("orient") == o]
        n = len(idxs)
        hit = sum(1 for i in idxs if i in hit_labels)
        wrong = sum(1 for i, j, _ in wrong_matched if i in set(idxs))
        miss = sum(1 for i in idxs if i in missed_set)
        tbl.append([o, n, hit, wrong, miss, pct(hit, n), pct(miss, n)])
    n_all = len(labels)
    hit_all = len(hit_labels)
    tbl.append(["合计", n_all, hit_all, len(wrong_matched), len(missed_set), pct(hit_all, n_all), pct(len(missed_set), n_all)])
    lines.extend(md_table(["朝向", "labels", "命中", "配对错", "漏检", "Top1", "漏检率"], tbl))
    lines.append("")
    lines.append("来源：`errors.csv`（orient/missed 列）与配对结果。漏检 49 条里 横 10、斜 6、倒 4（占斜/倒合计 10/33 = 30.3%），"
                 "斜/倒的“没认出”里约三成是根本没框。")
    lines.append("")

    # ② 旋转天花板
    lines.append("## ② 旋转天花板量化（table 错例 63 条，均有 rot_probs）")
    lines.append("")
    lines.append("说明：`rot_probs` 为 4 行 × 34 维分类概率，顺序 = " + "/".join(f"{r}°" for r in rotations) +
                 "（`labeled.meta.json` 的 `table_cls_rotations`）。只统计配对错误且来源为 table 的 63 条（hand 行无 rot_probs；漏检无框无法评估）。")
    lines.append("")
    lines.append("| 分组 | 桌面错例 | 任一方向 argmax 命中 | 旋转可修上限 | 4方向平均概率 argmax 命中 | 平均概率上限 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in rot_summary:
        lines.append(f"| {r['group']} | {r['n_wrong_table']} | {r['any_dir_hit_n']} | {r['any_dir_hit_pct']:.1f}% | "
                     f"{r['avg_hit_n']} | {r['avg_hit_pct']:.1f}% |")
    lines.append("")
    lines.append("来源：`rotation_ceiling.csv` / `rotation_summary.csv`。")
    lines.append("")
    lines.append("### 现行 4 方向投票为什么没选对（按朝向）")
    lines.append("")
    lines.append("| 分组 | 4方向都不对(分类器错) | 票数分散(真值在少数票) | 真值最高票但被门槛拦 | 生产可改对但debug保留trusted |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in rot_summary:
        lines.append(f"| {r['group']} | {r['no_direction_hits']} | {r['vote_dispersion']} | {r['truth_top_blocked']} | {r['trusted_det_kept_prod_would_fix']} |")
    lines.append("")
    lines.append("口径说明：按 `vision_auto._refine_table_rows` 的阈值重演（trusted=det_conf≥0.65 需 4 方向一致且 conf≥0.80 才改判；"
                 "否则 3 方向一致≥0.30 或 2 方向一致≥0.55 采纳分类票）。`trusted_det_kept_prod_would_fix` 指生产口径能改对、"
                 "但 dump 是 debug 口径（trusted 一律保留检测标签）所以记为错。")
    lines.append("")
    r_all = rot_summary[-1]
    r_xd = next(r for r in rot_summary if r["group"] == "斜倒合计")
    lines.append(f"**结论**：整体旋转可修上限 **{r_all['any_dir_hit_pct']:.1f}%（{r_all['any_dir_hit_n']}/{r_all['n_wrong_table']}）**，"
                 f"斜/倒合计 **{r_xd['any_dir_hit_pct']:.1f}%（{r_xd['any_dir_hit_n']}/{r_xd['n_wrong_table']}）**；"
                 f"“4 方向平均概率后 argmax 命中”整体 {r_all['avg_hit_pct']:.1f}%（{r_all['avg_hit_n']}/{r_all['n_wrong_table']}）、"
                 f"斜/倒 {r_xd['avg_hit_pct']:.1f}%（{r_xd['avg_hit_n']}/{r_xd['n_wrong_table']}）。"
                 "注意：dump 的 table 行是 `debug=True` 口径——trusted（det_conf≥0.65）的检测标签不会被分类复核改写；"
                 "63 条桌面错例里 trusted 占 " + str(r_all["trusted_n"]) + " 条，这是“西风→南风/北风”这类高置信检测错判得以保留的直接原因。")
    lines.append("")

    # ③ 遮挡 9 条
    lines.append("## ③ 遮挡（occluded=部分）9 条逐条结论")
    lines.append("")
    lines.append("| # | 帧 | 真值/朝向/区域 | 结果 | 预测 | det 标签 | 真值在 class_top3 | 框(w×h) vs 同帧同类框中位 | 结论 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for k, r in enumerate(occ_rows, 1):
        res = "漏检" if int(r["matched"]) == 0 else ("命中" if int(r["hit"]) == 1 else "错判")
        pred = f"{r['pred_tile']} ({float(r['pred_conf'] or 0):.2f})" if r["pred_tile"] else "—"
        det = f"{r['det_tile']} ({float(r['det_conf'] or 0):.2f})" if r["det_tile"] else "—"
        t3 = {1: "是", 0: "否"}.get(r["truth_in_top3"], "—")
        box = f"{r['box_w']}×{r['box_h']} vs {r['frame_med_w']}×{r['frame_med_h']}" if r["box_w"] != "" else f"无框 vs {r['frame_med_w']}×{r['frame_med_h']}"
        lines.append(f"| {k} | {Path(r['frame']).stem} | {r['tile']}/{r['orient']}/{r['zone']} | {res} | {pred} | {det} | {t3} | {box} | {r['conclusion']} |")
    lines.append("")
    occ_matched = [r for r in occ_rows if int(r["matched"]) == 1]
    occ_hit = [r for r in occ_matched if int(r["hit"]) == 1]
    occ_wrong = [r for r in occ_matched if int(r["hit"]) == 0]
    blocked = [str(r["pred_tile"]) for r in occ_wrong]
    lines.append(f"**汇总**：9 条遮挡里漏检 {9 - len(occ_matched)} 条、配对 {len(occ_matched)} 条（命中 {len(occ_hit)}、错判 {len(occ_wrong)}）。"
                 f"3 条桌面错判的框高只有同帧中位框高的 0.52~0.63（只框到半张牌），且真值均**不在** class_top3。"
                 f"“低置信/遮挡时输出未知而不是硬猜”对 Top1 的挽回为 **0 条**（错→未知在 score.py 口径下仍不算对），"
                 f"但能阻止 {len(blocked)} 个错误牌名进入记牌器：{'、'.join(blocked)}。")
    lines.append("")

    # ④ 根因分层
    lines.append("## ④ 错例根因分层（121 条）")
    lines.append("")
    lines.append("### 互斥分层（按 遮挡→漏检→低分辨率→方向可修→方向不可修→手牌 优先级，每条错例只归一层）")
    lines.append("")
    lines.extend(md_table(["根因层", "条数", "占比"], [
        [r["layer"], r["count"], f"{r['share_pct']:.1f}%"] for r in layer_rows if r["layer_type"] == "exclusive"
    ]))
    lines.append("")
    lines.append("注：`occluded=部分` 标注共 9 条，其中 1 条（f0191 我手牌 5条，hand 预测命中）不在错例表内；"
                 "错例里的遮挡行是 8 条（5 漏检 + 3 错判）。互斥表按 121 条错例计。")
    lines.append("")
    lines.append("### 非互斥计数（符合条件即计，一条可命中多项）")
    lines.append("")
    lines.extend(md_table(["条件", "条数", "占 121 条"], [
        [r["layer"], r["count"], f"{r['share_pct']:.1f}%"] for r in layer_rows if r["layer_type"] == "non_exclusive"
    ]))
    lines.append("")
    lines.append("来源：`root_cause_layers.csv`；低分辨率阈值 = box 高 < 40px；横条框 = 宽高比 > 1.5。")
    lines.append("")

    # 裁剪/宽高比
    lines.append("### 裁剪与宽高比检查（crops/ + aspect_stats.csv）")
    lines.append("")
    lines.extend(md_table(["分组", "框数", "宽高比中位", "aspect>1.5", "占比", "aspect<0.67"], [
        [r["group"], r["n"], r.get("median_aspect", "—"),
         r.get("aspect_gt_1.5", "—"), f"{r.get('aspect_gt_1.5_pct', 0):.1f}%" if r.get("n") else "—",
         r.get("aspect_lt_0.67", "—")] for r in aspect_rows
    ]))
    lines.append("")
    lines.append("**注意**：桌面牌框 80.7% 都是宽高比 >1.5 的横条框（透视下桌面平放的牌本来就宽大于高，正确牌也有 82.1%），"
                 "所以“横条框比例”不能单独当作“横竖颠倒”的错因；真正说明裁剪问题的是：错例里框高 <40px 的低分辨率框占 "
                 f"{sum(1 for r in error_rows if r.get('box_h') not in ('', None) and float(r['box_h']) < LOW_RES_BOX_H)}/72 有框错例"
                 f"（其中斜 5/10、横 1/5、正 5/54），以及遮挡 3 条框高只有同帧中位的一半左右。"
                 "斜/倒错例的裁剪图（放大 3 倍）见 `crops/`，索引 `crops/index.csv`（文件名含帧名、真值、预测、朝向；"
                 "漏检条目的框是按标注中心 + 同帧中位框尺寸估算的，索引里 `crop_src=label_center+same_frame_median_size`）。")
    lines.append("")

    # ⑤ 建议
    lines.append("## ⑤ 给主模型的 3 条可执行建议（按预期收益排序）")
    lines.append("")
    trusted_rows = [r for r in rot_rows if int(r["trusted"]) == 1]
    trusted_any = sum(int(r["any_dir_hit"]) for r in trusted_rows)
    xf_rows = [r for r in rot_rows if r["tile"] == "西风" and r["pred_tile"] == "南风"]
    xf_no_hit = sum(1 for r in xf_rows if r["vote_reason"] == "no_direction_hits")
    xf_disp = sum(1 for r in xf_rows if r["vote_reason"] == "vote_dispersion")
    s1 = (f"**1) 优先处理高置信检测标签的类偏置（西风→南风/北风 等），而不是继续加旋转 TTA**：桌面 63 条错例里 trusted"
          f"（det_conf≥0.65）{r_all['trusted_n']} 条，其中 4 方向分类票能把真值救回来的只有 {trusted_any} 条；"
          f"最大混淆“西风→南风”在桌面错例里有 {len(xf_rows)} 条（trusted {sum(1 for r in xf_rows if int(r['trusted']) == 1)} 条），"
          f"其中 {xf_no_hit} 条 4 个方向 argmax 都不是西风（真值 0 票），{xf_disp} 条真值只拿 1 票、最高票常是 2万/3万。"
          "这不是旋转或投票规则能修的，属于分类器类偏置：建议做类先验/偏置校准或补西风样本，"
          "同时生产口径对 trusted 的改判门槛可评估放宽（例如 3 方向一致即可复核）。详见 `rotation_ceiling.csv` 的 `trusted`/`top_vote_*`/`vote_reason` 列。")
    s2 = (f"**2) 旋转可修上限整体只有 {r_all['any_dir_hit_pct']:.1f}%（斜/倒 {r_xd['any_dir_hit_pct']:.1f}%），"
          "且“4 方向平均概率”上限更低（整体 "
          f"{r_all['avg_hit_pct']:.1f}%）：单靠 4 向 TTA 投票修不了斜/倒——斜 10 条错例里 5 条 4 个方向 argmax 都不是真值。"
          "若要提升斜/倒，需要的是旋转增广训练/更多斜倒样本（或先把方向转正再分类的显式方向估计），"
          "而不是继续在现有分类器上叠投票规则；同时斜/倒有 10/33 是漏检（根本没框），检测召回同样要补。")
    s3 = ("**3) 低分辨率与遮挡框：输出“未知”而不是硬猜，并优先补检测/裁剪**：72 条有框错例里 box 高 <40px 的低分辨率框有 "
          f"{sum(1 for r in error_rows if r.get('box_h') not in ('', None) and float(r['box_h']) < LOW_RES_BOX_H)} 条"
          "（斜/倒占 5/13），遮挡 3 条桌面错判的框高只有同帧中位的一半且真值不在 class_top3。"
          "建议对 box 高 <40px 或遮挡的框走“低置信→未知/待确认”分支（阻止 1条/东风/2条 这类错误牌名进记牌器），"
          "并在裁剪前做方向校正/超分或补检，而不是把横条框直接 stretch 喂分类器。")
    lines.append(s1)
    lines.append("")
    lines.append(s2)
    lines.append("")
    lines.append(s3)
    lines.append("")

    lines.append("## 局限")
    lines.append("")
    lines.append("- dump 为 `debug=True` 口径：trusted 行保留检测标签、分类复核不生效；因此“现行 4 方向投票为什么没选对”里同时给了 debug 口径与生产口径重演结果（`rotation_ceiling.csv` 的 `prod_decision_tile` 列）。")
    lines.append("- `hand` 行没有 `rot_probs`，不参与旋转天花板；漏检无框，不参与旋转/宽高比统计。")
    lines.append("- 宽高比 >1.5 在本数据里是桌面平放牌的常态（正确牌 82.1% 也是横条框），不能直接当“横竖颠倒”的错因。")
    lines.append("- `pts` 全为 null，漏检的斜/倒裁剪框是按标注中心 + 同帧中位框尺寸估算的。")
    lines.append("")

    (HERE / "report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"errors.csv: {len(error_rows)} rows (matched wrong {len(wrong_matched)} + missed {len(missed_set)})")
    print(f"rotation_ceiling.csv: {len(rot_rows)} rows")
    for r in rot_summary:
        print(f"  [{r['group']}] n={r['n_wrong_table']} any_dir_hit={r['any_dir_hit_n']} ({r['any_dir_hit_pct']}%) "
              f"avg_hit={r['avg_hit_n']} ({r['avg_hit_pct']}%) reasons={ {k: r[k] for k in ('no_direction_hits','vote_dispersion','truth_top_blocked','trusted_det_kept_prod_would_fix')} }")
    print(f"occlusion_cases.csv: {len(occ_rows)} rows")
    print(f"crops: {sum(1 for c in crop_index if c['saved'])}/{len(crop_index)} saved")
    print("layers:", dict(layer_counter))
    print("report:", HERE / "report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
