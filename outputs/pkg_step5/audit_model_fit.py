# -*- coding: utf-8 -*-
"""R6 模型真实视频适配度审计（方案 B-5 / 交付物4）：

对全部人工标注帧（labels_v3 + batch3）跑当前 D-FINE 检测 + 34 类分类，产出：
  1) 检测 P/R（牌河 GT 45px 一对一匹配）
  2) 分类 Top1（oracle 裁片：GT 中心直接喂分类器，剥离检测漏检）
  3) 分牌类准确率 + 混淆对
  4) 遮挡/朝向分层
  5) 牌背/侧面误认率：待开局帧（无出牌）上系统输出的“牌名”即幽灵
输出 outputs/pkg_step5/model_fit_audit.json + model_fit_audit.md
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
sys.path.insert(0, str(ROOT))

from mahjong.glasses import load_ruleset_config  # noqa: E402
from mahjong.video import VideoFrameReader  # noqa: E402
from mahjong.vision_auto import get_vision_engine, _CLASS_TO_TILE  # noqa: E402
from mahjong.tiles import BASIC_TILE_NAMES  # noqa: E402

VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
AN = ROOT / "outputs" / "pkg_annot"
MATCH_PX = 45.0


def load(p):
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def main():
    rows = load(AN / "labels_v3.jsonl") + load(AN / "review" / "batch3_labels.jsonl")
    by_frame: dict[str, list] = defaultdict(list)
    for r in rows:
        by_frame[str(r.get("frame"))].append(r)
    frames = []
    for name, items in sorted(by_frame.items()):
        t = int(items[0]["t_ms"]) / 1000.0
        frames.append((name, t, items))
    print("frames:", len(frames))

    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    reader = VideoFrameReader(str(VIDEO))

    det_tp = det_fn = det_fp = 0
    fp_labels = Counter()
    fp_zone = Counter()
    cls_ok = cls_n = 0
    per_cls = defaultdict(lambda: [0, 0])  # tile -> [ok, total]
    confusion = Counter()
    by_occ = {"否": [0, 0], "是": [0, 0]}
    by_orient = defaultdict(lambda: [0, 0])
    ghost_frames = 0
    ghost_rows = 0
    ghost_top = Counter()

    for name, t, items in frames:
        f = reader.read_at(t)
        if f is None:
            continue
        res = eng.analyze_frame(f, rules, fast=False)
        dets = [d for d in (res.get("table") or []) if not d.get("non_tile")]
        gt = [g for g in items if g.get("zone") == "中间出牌区" and str(g.get("tile")) in BASIC_TILE_NAMES]
        # 1) 检测 P/R（一对一贪心 45px）
        used = set()
        for g in gt:
            best, bd = None, MATCH_PX
            for i, d in enumerate(dets):
                if i in used:
                    continue
                dcx = (d["box"][0] + d["box"][2]) / 2
                dcy = (d["box"][1] + d["box"][3]) / 2
                dd = ((dcx - float(g["cx"])) ** 2 + (dcy - float(g["cy"])) ** 2) ** 0.5
                if dd <= bd:
                    best, bd = i, dd
            if best is None:
                det_fn += 1
            else:
                used.add(best)
                det_tp += 1
        for i, d in enumerate(dets):
            if i not in used:
                det_fp += 1
                fp_labels[str(d.get("tile"))] += 1
                dcx = (d["box"][0] + d["box"][2]) / 2
                dcy = (d["box"][1] + d["box"][3]) / 2
                h2, w2 = f.shape[:2]
                if dcy < 0.30 * h2:
                    fp_zone["上方牌墙/边"] += 1
                elif dcx < 0.18 * w2 or dcx > 0.82 * w2:
                    fp_zone["左右牌墙/边"] += 1
                elif dcy > 0.62 * h2:
                    fp_zone["下方(手牌/副露)"] += 1
                else:
                    fp_zone["中央牌河(重复/粘连)"] += 1
        # 2) 分类 oracle（GT 中心裁片直接喂分类器）
        boxes, gts = [], []
        for g in gt:
            cx, cy = float(g["cx"]), float(g["cy"])
            boxes.append([cx - 45, cy - 30, cx + 45, cy + 30])
            gts.append(g)
        if boxes:
            raw = eng._classify_crops(f, boxes)
            for (rn, _p), g in zip(raw, gts):
                pred = str(_CLASS_TO_TILE.get(rn, rn))
                gt_t = str(g["tile"])
                cls_n += 1
                ok = pred == gt_t
                cls_ok += int(ok)
                per_cls[gt_t][1] += 1
                per_cls[gt_t][0] += int(ok)
                oc = str(g.get("occluded") or "否")
                if oc in by_occ:
                    by_occ[oc][1] += 1
                    by_occ[oc][0] += int(ok)
                ori = str(g.get("orient") or "?")
                by_orient[ori][1] += 1
                by_orient[ori][0] += int(ok)
                if not ok:
                    confusion[(gt_t, pred)] += 1
        # 5) 待开局幽灵（t<46 无出牌；t>320 跳过）
        if t < 46.0:
            ghost_frames += 1
            ghost_rows += len(dets)
            for d in dets:
                ghost_top[str(d.get("tile"))] += 1

    reader.close()
    out = {
        "frames": len(frames),
        "detection": {
            "tp": det_tp, "fn": det_fn, "fp": det_fp,
            "precision": round(det_tp / max(1, det_tp + det_fp), 4),
            "recall": round(det_tp / max(1, det_tp + det_fn), 4),
            "fp_labels": dict(fp_labels.most_common(10)),
            "fp_zone": dict(fp_zone.most_common()),
        },
        "classification_oracle": {
            "n": cls_n, "top1": round(cls_ok / max(1, cls_n), 4),
            "by_occluded": {k: {"n": v[1], "top1": round(v[0] / v[1], 4) if v[1] else None} for k, v in by_occ.items()},
            "by_orient": {k: {"n": v[1], "top1": round(v[0] / v[1], 4) if v[1] else None} for k, v in by_orient.items()},
            "per_class": {t: {"n": v[1], "top1": round(v[0] / v[1], 4)} for t, v in
                          sorted(per_cls.items(), key=lambda kv: -kv[1][1])},
            "confusion_top": [{"gt": a, "pred": b, "n": c} for (a, b), c in confusion.most_common(15)],
        },
        "predeal_ghosts": {
            "frames": ghost_frames, "rows": ghost_rows,
            "per_frame": round(ghost_rows / max(1, ghost_frames), 3),
            "top": dict(ghost_top.most_common(8)),
        },
    }
    (ROOT / "outputs/pkg_step5/model_fit_audit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    d = out["detection"]; c = out["classification_oracle"]
    lines = [
        "# 模型真实视频适配度审计（R6）", "",
        f"- 标注帧：{out['frames']}",
        f"- **检测**：P={d['precision']} R={d['recall']}（TP{d['tp']}/FP{d['fp']}/FN{d['fn']}，45px 一对一）",
        f"- **分类 oracle Top1**：{c['top1']}（n={c['n']}，GT 中心裁片直接喂分类器，剥离检测因素）",
        f"- 遮挡分层：{c['by_occluded']}",
        f"- 朝向分层：{c['by_orient']}",
        f"- 待开局幽灵：{out['predeal_ghosts']['frames']} 帧共 {out['predeal_ghosts']['rows']} 个牌名输出"
        f"（每帧 {out['predeal_ghosts']['per_frame']}），top={out['predeal_ghosts']['top']}",
        "", "## 混淆 Top15", *[f"- {x['gt']}→{x['pred']}: {x['n']}" for x in c["confusion_top"]],
        "", "## 分类每类 Top1", *[f"- {t}: {v['top1']} (n={v['n']})" for t, v in c["per_class"].items()],
    ]
    (ROOT / "outputs/pkg_step5/model_fit_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False)[:1600])


if __name__ == "__main__":
    main()
