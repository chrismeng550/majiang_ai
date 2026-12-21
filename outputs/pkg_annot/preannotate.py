# -*- coding: utf-8 -*-
"""扩标注集：把未标注帧的生产识别结果整理成“预标注”，供标注工具导入后逐条采纳/否决/改牌名。

用法：
  # 1) 对未标注帧跑单帧生产识别 dump（约 2s/帧，261 帧约 9 分钟；默认已用探针分类头）
  .venv/Scripts/python.exe -X utf8 scripts/eval_dump.py dump \
      --frames "$(tr '\n' ',' < outputs/pkg_annot/unlabeled_frames.txt | sed 's/,$//')" \
      --out outputs/pkg_annot/dump_unlabeled.jsonl
  # 2) 生成预标注 + 统计
  .venv/Scripts/python.exe -X utf8 outputs/pkg_annot/preannotate.py --dump outputs/pkg_annot/dump_unlabeled.jsonl

产物：
  preannot_batch1.jsonl   预标注（label_tool「导入预标注」可直接用）
  preannot_summary.md     覆盖帧数/行数/置信分层/牌名与场景分布/复核建议
  unlabeled_frames.txt    261 个未标注帧清单（每行一个文件名）
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVAL = ROOT / "outputs" / "eval_bench"
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import score as score_mod  # noqa: E402
from eval_temporal_vote import prod_table_tile  # noqa: E402

TIER_HIGH, TIER_MID = 0.75, 0.40


def load_jsonl(p: Path):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except Exception:
        return str(p)


def tier_of(score: float) -> str:
    if score >= TIER_HIGH:
        return "high"
    if score >= TIER_MID:
        return "mid"
    return "low"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=Path, default=HERE / "dump_unlabeled.jsonl")
    ap.add_argument("--out", default="preannot_batch1.jsonl")
    args = ap.parse_args()
    if not args.dump.exists():
        raise SystemExit(f"缺少 dump：{args.dump}（先跑 eval_dump.py dump，见脚本头注释）")

    meta = json.loads(args.dump.with_suffix(".meta.json").read_text(encoding="utf-8"))
    tiles = [str(t) for t in meta["cls_tiles"]]
    dump = load_jsonl(args.dump)
    labels = load_jsonl(EVAL / "labels.jsonl")
    labeled_frames = {str(r["frame"]) for r in labels}
    man = {r["filename"]: r for r in csv.DictReader(open(EVAL / "manifest.csv", encoding="utf-8-sig"))}

    rows = []
    per_frame = Counter()
    tiers = Counter()
    for fr in dump:
        f = str(fr["frame"])
        if f in labeled_frames:
            continue
        t_ms = fr.get("t_ms", 0)
        recs = []
        for r in fr.get("table") or []:
            b = r.get("box") or []
            if len(b) != 4:
                continue
            tile, conf = prod_table_tile(r, tiles)
            tile = str(tile or "")
            if not tile:
                continue
            recs.append({"frame": f, "t_ms": t_ms, "cx": round((b[0] + b[2]) / 2, 1), "cy": round((b[1] + b[3]) / 2, 1),
                         "tile_pred": tile, "score": round(float(conf), 3), "zone": str(r.get("zone") or ""),
                         "method": "table"})
        for r in fr.get("hand") or []:
            b = r.get("box") or []
            if len(b) != 4:
                continue
            tile = str(r.get("tile") or "")
            if not tile:
                continue
            recs.append({"frame": f, "t_ms": t_ms, "cx": round((b[0] + b[2]) / 2, 1), "cy": round((b[1] + b[3]) / 2, 1),
                         "tile_pred": tile, "score": round(float(r.get("conf") or 0.0), 3), "zone": "我手牌",
                         "method": "hand"})
        recs.sort(key=lambda r: (r["cy"], r["cx"]))
        for r in recs:
            r["tier"] = tier_of(r["score"])
            tiers[r["tier"]] += 1
            rows.append(r)
        per_frame[f] = len(recs)

    with open(HERE / args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 统计
    frames_seen = len(per_frame)
    unlabeled = [l.strip() for l in (HERE / "unlabeled_frames.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    empty_frames = [f for f in unlabeled if per_frame.get(f, 0) == 0]
    scene_of = lambda f: str(man.get(f, {}).get("场景类别") or "")
    by_scene = defaultdict(lambda: [0, 0, 0])  # frames, rows, high
    for f, n in per_frame.items():
        s = scene_of(f)
        by_scene[s][0] += 1
        by_scene[s][1] += n
        by_scene[s][2] += sum(1 for r in rows if r["frame"] == f and r["tier"] == "high")
    lines = [
        "# 扩标注集预标注（第 1 批）", "",
        f"- 输入 dump：`{_rel(args.dump)}`（{len(dump)} 帧）；未标注帧清单 {len(unlabeled)} 帧。",
        f"- 预标注输出：`{args.out}` **{len(rows)} 行**，覆盖 **{frames_seen}/{len(unlabeled)} 帧**；0 行的帧 {len(empty_frames)} 个"
        + (f"（{', '.join(empty_frames[:10])}{'…' if len(empty_frames) > 10 else ''}）" if empty_frames else "") + "。",
        f"- 置信分层：high(≥{TIER_HIGH}) **{tiers['high']}**、mid({TIER_MID}~{TIER_HIGH}) **{tiers['mid']}**、low(<{TIER_MID}) **{tiers['low']}**"
        f"（high 占比 {tiers['high']/max(1,len(rows))*100:.1f}%）。",
        f"- 平均每帧 {len(rows)/max(1,frames_seen):.1f} 行；来源：桌面 {sum(1 for r in rows if r['method']=='table')} / 手牌 {sum(1 for r in rows if r['method']=='hand')}。", "",
        "## 按场景", "", "| 场景 | 帧数 | 预标注行 | high 行 |", "|---|---:|---:|---:|",
    ]
    for s, (nf, nr, nh) in sorted(by_scene.items(), key=lambda x: -x[1][0]):
        lines.append(f"| {s} | {nf} | {nr} | {nh} |")
    lines += ["", "## 牌名分布 Top12", ""]
    for t, n in Counter(r["tile_pred"] for r in rows).most_common(12):
        lines.append(f"- {t}: {n}")
    lines += ["", "## 区域分布", ""]
    for t, n in Counter(r["zone"] for r in rows).most_common():
        lines.append(f"- {t}: {n}")
    lines += [
        "", "## 复核建议（给标注人）", "",
        "1. 打开 `outputs/eval_bench/label_tool/index.html`，选择 `outputs/eval_bench/frames/` 文件夹。",
        f"2. 点「导入预标注」选择 `outputs/pkg_annot/{args.out}`；浅灰圆点即预标注：左键采纳、右键/× 否决、点右侧列表可改牌名后采纳。",
        "3. 优先处理 **high** 行（左键快速采纳）；mid/low 行逐条看，错就否决或改牌名；漏检的牌手动点空白处补标。",
        "4. 只处理你选定的帧即可（未处理帧不会写入导出）；导出 labels.jsonl 后用 `merge_labels.py` 合并。",
        "5. 预标注来自单帧生产识别（当前含探针分类头），单帧 Top1 约 72%→更高；**预标注只作提示，真值以人工复核为准**。",
        "", "## 复算", "",
        "```bash",
        "# 1) 重新生成 dump（约 2s/帧）",
        "python scripts/eval_dump.py dump --frames \"$(tr '\\n' ',' < outputs/pkg_annot/unlabeled_frames.txt | sed 's/,$//')\" --out outputs/pkg_annot/dump_unlabeled.jsonl",
        "# 2) 生成预标注与统计",
        "python outputs/pkg_annot/preannotate.py --dump outputs/pkg_annot/dump_unlabeled.jsonl",
        "```",
    ]
    (HERE / "preannot_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"preannot rows={len(rows)} frames={frames_seen}/{len(unlabeled)} tiers={dict(tiers)} empty_frames={len(empty_frames)}")


if __name__ == "__main__":
    main()
