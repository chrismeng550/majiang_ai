# -*- coding: utf-8 -*-
"""生成给人工复核的标注批次：只拷选定帧 + 对应预标注子集，标注工具里只会看到这些帧。

261 个未标注帧里只有 177 张唯一图（同图不同文件名只留一张）；且 43~180s 的未标注帧大多和
已有 59 帧标注（43~97s 很密）时间只差 0.1~0.5s。所以按“信息增量”分批：

- batch1_holdout（先标，留出验证集）：300~312s 全新时间段 7 张 + 开局 0~4s 8 张 = 15 帧。
  与现有 59 帧（43~180s）时间不重叠 → 真正没见过的帧，用来做诚实留出验证。
- batch2_train（扩训练集第 1 批）：43~180s 唯一帧里按得分挑 34 帧，任意两帧间隔 >= 1.0s（去冗余）。
- batch3_train（扩训练集第 2 批，可选）：剩下 43~180s 唯一帧里按得分挑 19 帧，与已选帧间隔 >= 0.5s。

得分 = 3×预标注里混淆类（南风/西风/北风/3筒/3条/8条/4条）条数 + 2×非 high 分层条数 + 预标注总条数。

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_annot/build_review_batches.py
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVAL = ROOT / "outputs" / "eval_bench"
FRAMES = EVAL / "frames"
REVIEW = HERE / "review"

CONFUSABLE = {"南风", "西风", "北风", "3筒", "3条", "8条", "4条"}
EARLY_FRAMES = [
    "f0001_0000000ms_normal.jpg", "f0003_0001000ms_normal.jpg", "f0004_0001028ms_meld.jpg",
    "f0006_0001568ms_meld.jpg", "f0007_0001849ms_rot.jpg", "f0010_0002314ms_meld.jpg",
    "f0016_0003328ms_meld.jpg", "f0021_0004095ms_meld.jpg",
]
N_BATCH2 = 34
N_BATCH3 = 19


def md5_of(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def load_jsonl(p: Path):
    return [json.loads(x) for x in p.read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def main():
    man = {r["filename"]: r for r in csv.DictReader(open(EVAL / "manifest.csv", encoding="utf-8-sig"))}
    unlabeled = [l.strip() for l in (HERE / "unlabeled_frames.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    pre = collections.defaultdict(list)
    for r in load_jsonl(HERE / "preannot_batch1.jsonl"):
        pre[r["frame"]].append(r)

    # 同一张图（md5 相同）只保留文件名最小的那张
    groups = collections.defaultdict(list)
    for f in unlabeled:
        groups[md5_of(FRAMES / f)].append(f)
    uniq = sorted(min(v) for v in groups.values())
    t_of = lambda f: int(man[f]["t_ms"])
    scene_of = lambda f: man[f]["场景类别"]

    # ---- batch1：300s 新时段 + 开局早盘 ----
    hold = sorted([f for f in uniq if t_of(f) >= 180000], key=lambda f: (t_of(f), f))
    hold += [f for f in EARLY_FRAMES if f in uniq and f not in hold]

    # ---- batch2/3：43~180s 唯一帧，按得分贪心 + 时间间隔去冗余 ----
    mid = [f for f in uniq if 43271 <= t_of(f) < 180000]

    def score(f: str) -> tuple:
        ps = pre.get(f, [])
        c = sum(1 for p in ps if p["tile_pred"] in CONFUSABLE)
        low = sum(1 for p in ps if p["tier"] != "high")
        return (3 * c + 2 * low + len(ps), len(ps))

    ranked = sorted(mid, key=lambda f: (score(f), -t_of(f)), reverse=True)

    def pick(ranked_pool, n, gap_ms, already):
        out = list(already)
        for f in ranked_pool:
            if len(out) - len(already) >= n:
                break
            if all(abs(t_of(f) - t_of(s)) >= gap_ms for s in out):
                out.append(f)
        return out[len(already):]

    b2 = pick(ranked, N_BATCH2, 1000, [])
    b3 = pick(ranked, N_BATCH3, 500, b2)
    b2.sort(key=lambda f: (t_of(f), f))
    b3.sort(key=lambda f: (t_of(f), f))

    batches = {"batch1_holdout": hold, "batch2_train": b2, "batch3_train": b3}

    # ---- 写目录 ----
    if REVIEW.exists():
        shutil.rmtree(REVIEW)
    rows_manifest = []
    summary = ["# 复核批次（人工标注用）", "",
               "> 由 `build_review_batches.py` 生成；每批只含选定的帧副本 + 该批预标注子集。", ""]
    for name, frames in batches.items():
        d = REVIEW / name
        (d / "frames").mkdir(parents=True)
        (d / "frames.txt").write_text("\n".join(frames) + "\n", encoding="utf-8")
        with open(d / "preannot.jsonl", "w", encoding="utf-8") as fh:
            for f in frames:
                for r in pre.get(f, []):
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        for f in frames:
            shutil.copy2(FRAMES / f, d / "frames" / f)
            ps = pre.get(f, [])
            rows_manifest.append({
                "batch": name, "frame": f, "t_ms": t_of(f), "scene": scene_of(f),
                "n_pre": len(ps), "n_high": sum(1 for p in ps if p["tier"] == "high"),
                "n_confusable": sum(1 for p in ps if p["tile_pred"] in CONFUSABLE),
            })
        ps_all = [p for f in frames for p in pre.get(f, [])]
        summary += [
            f"## {name}：{len(frames)} 帧 / {len(ps_all)} 行预标注"
            f"（high {sum(1 for p in ps_all if p['tier'] == 'high')}，"
            f"mid/low {sum(1 for p in ps_all if p['tier'] != 'high')}）",
            "",
            f"- 目录：`outputs/pkg_annot/review/{name}/`（`frames/`、`preannot.jsonl`、`frames.txt`）",
            f"- 时间范围：{min(t_of(f) for f in frames)} ~ {max(t_of(f) for f in frames)} ms",
            f"- 场景：" + "、".join(f"{k} {v}" for k, v in collections.Counter(scene_of(f) for f in frames).most_common()),
            "",
        ]
    with open(REVIEW / "manifest.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_manifest[0].keys()))
        w.writeheader()
        w.writerows(rows_manifest)
    (REVIEW / "SUMMARY.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    for name, frames in batches.items():
        print(f"{name}: {len(frames)} 帧 / {sum(len(pre.get(f, [])) for f in frames)} 行")
        for f in frames:
            print("  ", f, f"{t_of(f)}ms", scene_of(f), f"pre={len(pre.get(f, []))}")


if __name__ == "__main__":
    main()
