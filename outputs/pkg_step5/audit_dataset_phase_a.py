# -*- coding: utf-8 -*-
"""R6 Phase A 数据集审计（只读）：统计现有标注的每类样本数、可见性/遮挡/朝向分布、
场景覆盖，并给出"按整场牌局切分"的可行性——为 95% 目标判断数据是否够。

输出 outputs/pkg_step5/phase_a_dataset_audit.md
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
AN = ROOT / "outputs" / "pkg_annot"
SOURCES = {
    "labels_v3": AN / "labels_v3.jsonl",
    "batch1": AN / "review" / "batch1_labels.jsonl",
    "batch2": AN / "review" / "batch2_labels.jsonl",
    "batch3": AN / "review" / "batch3_labels.jsonl",
}
SUITS = ["万", "筒", "条"]
from mahjong.tiles import BASIC_TILE_NAMES as ALL34  # 项目权威 34 类名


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
    rows = []
    for name, p in SOURCES.items():
        for r in load(p):
            r["_src"] = name
            rows.append(r)
    # 按 (frame, tile, cx, cy) 去重
    seen = set()
    uniq = []
    for r in rows:
        k = (r.get("frame"), str(r.get("tile")), round(float(r.get("cx", 0)) / 10),
             round(float(r.get("cy", 0)) / 10))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)

    tile_cnt = Counter(str(r.get("tile")) for r in uniq if r.get("zone") in ("中间出牌区", "我手牌"))
    zone_cnt = Counter(str(r.get("zone")) for r in uniq)
    occ_cnt = Counter(str(r.get("occluded")) for r in uniq)
    orient_cnt = Counter(str(r.get("orient")) for r in uniq)
    src_frames = defaultdict(set)
    for r in uniq:
        src_frames[r["_src"]].add(r.get("frame"))

    lines = ["# Phase A 数据集审计\n",
             f"- 合并去重样本行：**{len(uniq)}**（源：labels_v3 + batch1/2/3）",
             f"- 覆盖帧数：{ {k: len(v) for k, v in src_frames.items()} }",
             f"- zone 分布：{dict(zone_cnt)}",
             f"- occluded 分布：{dict(occ_cnt)}",
             f"- orient 分布：{dict(orient_cnt)}", ""]

    # 34 类覆盖
    missing = [t for t in ALL34 if tile_cnt.get(t, 0) == 0]
    thin = [(t, tile_cnt[t]) for t in ALL34 if 0 < tile_cnt.get(t, 0) < 10]
    lines.append("## 34 类样本覆盖（牌河+手牌，去重行）")
    lines.append(f"- 有样本类数：{sum(1 for t in ALL34 if tile_cnt.get(t, 0) > 0)}/34")
    lines.append(f"- **零样本类（{len(missing)}）**：{missing}")
    lines.append(f"- **稀薄类 <10 样本（{len(thin)}）**：{thin}")
    lines.append("")
    lines.append("## 每类样本数（降序）")
    for t, c in tile_cnt.most_common():
        lines.append(f"- {t}: {c}")
    lines.append("")
    lines.append("## 关键结论（对 95% 目标）")
    lines.append("- 仅 **1 段真实视频**：方案“按整段视频切分训练/验证/测试”不可行；"
                 "只能按“整场牌局/时间块”切分，且测试集与训练集来自同一摄像头/桌/光照 → "
                 "**泛化上限受限**，95% 只能在“同分布”意义下验收。")
    lines.append("- 现有标注缺 **可见性类别**（TILE_BACK/SIDE/MULTI/NON_TILE）与 **四角点**："
                 "labels 的 pts 多为 null、occluded 只有 是/否 → 需按 Phase A schema 补标。")
    lines.append("- 需新增标注：牌背/侧面/多牌粘连/非牌目标样本（visibility 包已生成 200 张待填）。")

    out = ROOT / "outputs" / "pkg_step5" / "phase_a_dataset_audit.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", out)
    print(f"uniq={len(uniq)} missing34={len(missing)} thin34={len(thin)}")
    print("missing:", missing)
    print("thin:", thin)


if __name__ == "__main__":
    main()
