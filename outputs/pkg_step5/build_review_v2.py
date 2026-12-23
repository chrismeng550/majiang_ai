# -*- coding: utf-8 -*-
"""R7-HY-A 任务4：把 dump_v2_sample.jsonl 转成 review 包（供用户标注）。

参考 outputs/pkg_annot/build_review_batches.py 的目录结构：
  outputs/pkg_step5/review_v2/
    frames/          抽帧图副本
    preannot.jsonl   预标注（保留原 tile 字段，并补 tile_pred 供 label_tool 导入）
    frames.txt       帧清单（每行一个文件名）
    manifest.csv / SUMMARY.md

所有 tile / tile_pred 均为模型预填，仅作提示，人工确认为准。
"""
from __future__ import annotations

import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "pkg_step5"
DUMP = OUT / "dump_v2_sample.jsonl"
MANIFEST = OUT / "dump_v2_manifest.csv"
FRAMES_SRC = OUT / "dump_v2_frames"
REVIEW = OUT / "review_v2"


def load_jsonl(p: Path):
    return [json.loads(x) for x in p.read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def main() -> None:
    rows = load_jsonl(DUMP)
    by_frame = defaultdict(list)
    for r in rows:
        by_frame[str(r["frame"])].append(r)
    # 全部抽帧（含 0 预测的帧）来自 manifest；与 build_review_batches.py 一致
    man_src = list(csv.DictReader(open(MANIFEST, encoding="utf-8-sig"))) if MANIFEST.exists() else []
    frames = [m["frame"] for m in man_src] if man_src else sorted(by_frame.keys())
    t_of = {m["frame"]: int(m["t_ms"]) for m in man_src}
    if REVIEW.exists():
        shutil.rmtree(REVIEW)
    (REVIEW / "frames").mkdir(parents=True)

    pre_rows = []
    manifest = []
    for f in frames:
        src = FRAMES_SRC / f
        if not src.exists():
            print("missing frame:", src)
            continue
        shutil.copy2(src, REVIEW / "frames" / f)
        for r in by_frame.get(f, []):
            pr = dict(r)
            pr["tile_pred"] = r.get("tile") or ""
            pr["score"] = None
            pr["method"] = "table"
            pr["tier"] = "prefill"
            pre_rows.append(pr)
        manifest.append({
            "frame": f, "t_ms": t_of.get(f, by_frame[f][0].get("t_ms", 0) if by_frame.get(f) else 0),
            "n_pre": len(by_frame.get(f, [])),
            "n_river": sum(1 for r in by_frame.get(f, []) if r.get("zone") == "中间出牌区"),
        })
    (REVIEW / "frames.txt").write_text("\n".join(m["frame"] for m in manifest) + "\n", encoding="utf-8")
    with (REVIEW / "preannot.jsonl").open("w", encoding="utf-8") as fh:
        for r in pre_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (REVIEW / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["frame", "t_ms", "n_pre", "n_river"])
        w.writeheader()
        w.writerows(manifest)

    cnt = Counter(r.get("tile") or "" for r in pre_rows)
    thin = ["6万", "4条", "1万", "4筒", "6条"]
    summary = [
        "# review_v2 复核包（素材2 预标注，人工确认为准）", "",
        f"- 帧数：**{len(manifest)}**（来自 `dump_v2_sample.jsonl`，抽帧图在 `frames/`）",
        f"- 预标注行数：**{len(pre_rows)}**（`preannot.jsonl`，tile/tile_pred 均为模型预填，仅作提示）",
        f"- 覆盖 34 类：**{sum(1 for t in cnt if t)}/34**",
        f"- 稀薄类命中：" + "、".join(f"{t} {cnt[t]}" for t in thin),
        "- 目录：`frames/`、`preannot.jsonl`、`frames.txt`、`manifest.csv`",
        "", "## 每类预填张数（降序）", "",
    ]
    for t, n in cnt.most_common():
        summary.append(f"- {t}: {n}")
    (REVIEW / "SUMMARY.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"review_v2 frames={len(manifest)} preannot={len(pre_rows)} classes={sum(1 for t in cnt if t)}/34")
    print("thin_hits:", {t: cnt[t] for t in thin})


if __name__ == "__main__":
    main()
