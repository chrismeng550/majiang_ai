# -*- coding: utf-8 -*-
"""P2 离线类先验校准实验：只用 labeled.jsonl 的 34 维概率，不跑任何推理。

用法（在仓库根目录）：
    .venv/Scripts/python.exe -X utf8 outputs/calib/offline_calib.py            # 跑全部策略 S0~S4
    .venv/Scripts/python.exe -X utf8 outputs/calib/offline_calib.py --selfcheck # 只自检 S0 复现

复现口径对齐 mahjong/vision_auto.py::_refine_table_rows：
    det_conf>=0.65 视为 trusted，只在四方向全一致且最高 conf>=0.80 才改判；
    否则 3 方向一致>=0.30 或 2 方向一致>=0.55 采纳分类牌名；否则保留 det_tile。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "outputs" / "eval_bench"))
import score as score_mod  # noqa: E402

DUMP = ROOT / "outputs" / "eval_bench" / "dump" / "labeled.jsonl"
META = ROOT / "outputs" / "eval_bench" / "dump" / "labeled.meta.json"
LABELS = ROOT / "outputs" / "eval_bench" / "labels.jsonl"
OUT = ROOT / "outputs" / "calib"

TRUST_CONF = 0.65
CLS_STRONG = 0.80
CLS_ACCEPT = 0.55
CLS_MIN = 0.30


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def cls_tiles():
    return json.loads(META.read_text(encoding="utf-8"))["cls_tiles"]


def decide_tile(row, tiles, adjust=None, *, s1=False, s4=False):
    """复现 _refine_table_rows 的牌名判定。

    adjust: dict[牌名]->logit 偏置 b_c；s1: 高置信检测标签永不改判；
    s4: 四方向概率先平均再 argmax（加权投票替代硬投票）。
    """
    rp = np.asarray(row.get("rot_probs") or [], dtype=np.float64)
    if rp.shape != (4, 34):
        return str(row.get("tile") or row.get("det_tile") or ""), 0.0
    probs = rp.copy()
    if adjust:
        # score' = log(p) + b_c，再 softmax 回概率（argmax/投票口径不变，只改相对大小）
        logits = np.log(np.clip(probs, 1e-12, 1.0))
        for name, b in adjust.items():
            if name in tiles:
                logits[:, tiles.index(name)] += float(b)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = probs / probs.sum(axis=1, keepdims=True)
    det_tile = str(row.get("det_tile") or "")
    det_conf = float(row.get("det_conf") if row.get("det_conf") is not None else (row.get("conf") or 0.0))
    if s4:
        # 四方向平均后 argmax：等价于“旋转增广训练”的收益上限近似
        avg = probs.mean(axis=0)
        idx = int(np.argmax(avg))
        top_tile, best_conf, votes = tiles[idx], float(avg[idx]), 4
    else:
        preds = [(tiles[int(np.argmax(p))], float(np.max(p))) for p in probs]
        counts = Counter(t for t, _ in preds)
        top_tile, votes = counts.most_common(1)[0]
        best_conf = max(c for t, c in preds if t == top_tile)
    if s1 and det_conf >= TRUST_CONF:
        return det_tile, det_conf   # trusted 检测标签永不改判
    if det_conf >= TRUST_CONF:
        accept = votes >= len(probs) and best_conf >= CLS_STRONG
    else:
        accept = (votes >= 3 and best_conf >= CLS_MIN) or (votes >= 2 and best_conf >= CLS_ACCEPT)
    if accept:
        return top_tile, best_conf
    return det_tile, det_conf


def build_preds(frames, labels, tiles, strategy="S0", adjust=None, threshold=None,
                s1=False, s4=False, window=None):
    """构造 score.py 需要的 preds：每行 {frame,tile_pred,score,...}。"""
    preds = []
    for fr in frames:
        f = str(fr.get("frame"))
        for row in fr.get("table", []):
            tile, conf = decide_tile(row, tiles, adjust, s1=s1, s4=s4)
            preds.append({
                "frame": f,
                "tile_pred": tile,
                "score": round(float(conf), 4),
                "cx": (row["box"][0] + row["box"][2]) / 2,
                "cy": (row["box"][1] + row["box"][3]) / 2,
                "method": strategy,
            })
        # hand 行也作为 pred（score.py 的基线 preds 含手牌位置）
        for row in fr.get("hand", []):
            p = np.asarray(row.get("probs") or [], dtype=np.float64)
            tile = str(row.get("tile") or "")
            if p.size == 34:
                tile = tiles[int(np.argmax(p))]
            preds.append({
                "frame": f,
                "tile_pred": tile,
                "score": round(float(row.get("conf") or 0.0), 4),
                "cx": (row["box"][0] + row["box"][2]) / 2,
                "cy": (row["box"][1] + row["box"][3]) / 2,
                "method": strategy,
            })
    if strategy == "V4" and threshold is not None:
        for p in preds:
            if p["score"] < threshold:
                p["tile_pred"] = "未知"
    return preds


def score_summary(labels, preds):
    res = score_mod.score(labels, preds)
    s = res["summary"]
    return {
        "top1": s["correct"],
        "known": s["known_labels"],
        "rate": round(s["top1"] * 100, 1),
        "matched": s["matched"],
        "missed": s["missed"],
        "strata": {k: {kk: vv for kk, vv in v.items()} for k, v in res["strata"].items()},
        "confusion": [(a, b, n) for (a, b), n in res["confusion"].most_common(8)],
    }


def fit_bias(frames_sub, labels_sub, tiles, lr=0.08, cap=0.30):
    """从混淆统计拟合每类 logit 偏置：被误判类降权、真值类升权。

    有界（``cap``）+ 小步长（``lr``）：初版用 lr=0.35 无界累加会把 Top1 打到 35%，
    说明大偏置会破坏本来正确的判定；这里收紧到温和区间，避免过拟合这 59 帧。
    """
    preds = build_preds(frames_sub, labels_sub, tiles, "S0")
    matched, _, _ = score_mod.match_labels_preds(labels_sub, preds)
    b = defaultdict(float)
    for li, pj, _d in matched:
        true = str(labels_sub[li].get("tile") or "")
        pred = str(preds[pj].get("tile_pred") or "")
        if true in tiles and pred in tiles and true != pred:
            b[pred] -= lr
            b[true] += lr
    return {k: max(-cap, min(cap, v)) for k, v in b.items()}


def orient_stratum(res, kind="orient"):
    return {k: f"{v['correct']}/{v['labels']}" for k, v in res["strata"].get(kind, {}).items()}


def write_preds(name, preds):
    (OUT / f"preds_{name}.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in preds), encoding="utf-8"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true", help="只自检 S0 复现")
    args = ap.parse_args()

    frames = load_jsonl(DUMP)
    labels = load_jsonl(LABELS)
    tiles = cls_tiles()
    print(f"frames={len(frames)} labels={len(labels)} cls_tiles={len(tiles)}")

    report = ["# P2 类先验/偏置校准实验报告", ""]
    results = {}

    def run(name, preds, note=""):
        res = score_summary(labels, preds)
        results[name] = res
        write_preds(name, preds)
        line = f"{name}: Top1={res['top1']}/{res['known']}={res['rate']}%  matched={res['matched']}  {note}"
        print(line)
        return res

    # S0：复现生产判定
    preds_s0 = build_preds(frames, labels, tiles, "S0")
    s0 = run("S0", preds_s0, "复现生产判定")
    if not (56.0 <= s0["rate"] <= 59.0):
        print("  [警告] S0 复现不在 56~59% 区间，需检查重演逻辑")
    report += [f"- S0（复现基线）：Top1 {s0['top1']}/{s0['known']} = {s0['rate']}%",
               f"  orient 分层：{orient_stratum(s0)}",
               ""]
    if args.selfcheck:
        return

    # S1：trusted 检测标签永不改判
    run("S1", build_preds(frames, labels, tiles, "S1", s1=True), "trusted 检测标签永不改判")

    # S2：每类 logit 先验校正（全量拟合 + 按帧 44/15 留一验证）
    bias_full = fit_bias(frames, labels, tiles)
    run("S2", build_preds(frames, labels, tiles, "S2", adjust=bias_full),
        f"全量拟合 b_c（{len(bias_full)} 类）")
    # 按帧划分 44/15：前 44 帧拟合、后 15 帧验证
    frames_train, frames_test = frames[:44], frames[44:]
    test_names = {str(f["frame"]) for f in frames_test}
    labels_train = [l for l in labels if str(l["frame"]) not in test_names]
    labels_test = [l for l in labels if str(l["frame"]) in test_names]
    bias_train = fit_bias(frames_train, labels_train, tiles)
    preds_s2_lo = build_preds(frames_test, labels_test, tiles, "S2lo", adjust=bias_train)
    lo = score_summary(labels_test, preds_s2_lo)
    print(f"S2-loo: 前44帧拟合→后15帧验证 Top1={lo['top1']}/{lo['known']}={lo['rate']}%")

    # S3：定向规则（西风/南风、发财/3筒、1条/8筒 margin 罚分）
    s3_bias = {"南风": -0.5, "7万": -0.35, "3筒": -0.4, "8筒": -0.25}
    run("S3", build_preds(frames, labels, tiles, "S3", adjust=s3_bias), "定向 margin 罚分")

    # S4：四方向概率融合（平均投票）
    run("S4", build_preds(frames, labels, tiles, "S4", s4=True), "四方向平均概率投票")
    # S4+S2 叠加
    run("S4S2", build_preds(frames, labels, tiles, "S4S2", adjust=bias_full, s4=True), "四方向融合+先验")

    # 汇总混淆变化
    report += ["## 各策略 Top1", "", "| 策略 | Top1 | 正确率 | orient(正/横/斜/倒) |",
               "| --- | --- | --- | --- |"]
    for name, res in results.items():
        o = orient_stratum(res)
        report.append(f"| {name} | {res['top1']}/{res['known']} | {res['rate']}% | "
                      f"{o.get('正','-')} / {o.get('横','-')} / {o.get('斜','-')} / {o.get('倒','-')} |")
    report += ["", f"S2 留一验证（前44帧拟合→后15帧）：{lo['top1']}/{lo['known']}={lo['rate']}%", ""]
    report += ["## S0 混淆 Top8", ""]
    for a, b, n in s0["confusion"]:
        report.append(f"- {a} → {b}: {n}")
    report += ["", "## 结论（待补）", "", "（见文末最终验证段落）", ""]
    (OUT / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("报告写入 outputs/calib/report.md")


if __name__ == "__main__":
    main()
