# -*- coding: utf-8 -*-
"""把标注工具导出的 labels.jsonl 合并进现有评测标注，生成扩展后的 labels_v2.jsonl。

规则：
- 以 frame 为单位：reviewed 里出现过的帧，用 reviewed 的行整体替换 base 中该帧的行；未出现的帧保留 base 原行；
- 校验字段与牌名（34 类或“未知”）、坐标范围（1920×1080）、frame 是否在 frames 目录存在；
- 输出合并报告（新增帧/行数、场景/牌名/朝向/区域分布、异常行）。

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_annot/merge_labels.py \
      --reviewed path/to/exported_labels.jsonl --out outputs/pkg_annot/labels_v2.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVAL = ROOT / "outputs" / "eval_bench"
FRAMES = EVAL / "frames"
BASE = EVAL / "labels.jsonl"
sys.path.insert(0, str(ROOT))
from mahjong.vision_auto import CLS_ORDER, class_to_tile  # noqa: E402

VALID_TILES = {class_to_tile(c) for c in CLS_ORDER if class_to_tile(c)} | {"未知"}
FIELDS = ["frame", "t_ms", "tile", "cx", "cy", "pts", "zone", "occluded", "orient"]


def load_jsonl(p: Path):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--reviewed", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "labels_v2.jsonl")
    ap.add_argument("--report", type=Path, default=HERE / "merge_report.md")
    args = ap.parse_args()

    base = load_jsonl(args.base)
    rev = load_jsonl(args.reviewed)
    base_frames = {r["frame"] for r in base}
    rev_by_frame = defaultdict(list)
    bad = []
    for i, r in enumerate(rev):
        f = str(r.get("frame") or "")
        tile = str(r.get("tile") or "")
        ok = True
        if not f or not (FRAMES / f).exists():
            ok = False; bad.append((i, "frame 不存在", f))
        if tile not in VALID_TILES:
            ok = False; bad.append((i, "牌名非法", tile))
        try:
            cx, cy = float(r.get("cx")), float(r.get("cy"))
            if not (0 <= cx <= 1920 and 0 <= cy <= 1080):
                ok = False; bad.append((i, "坐标越界", f"{cx},{cy}"))
        except Exception:
            ok = False; bad.append((i, "坐标非数字", f"{r.get('cx')},{r.get('cy')}"))
        if ok:
            rev_by_frame[f].append(r)

    merged = [r for r in base if r["frame"] not in rev_by_frame]
    for f in sorted(rev_by_frame):
        merged.extend(rev_by_frame[f])
    merged.sort(key=lambda r: (int(r.get("t_ms") or 0), str(r["frame"]), float(r.get("cy") or 0), float(r.get("cx") or 0)))
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in merged:
            fh.write(json.dumps({k: r.get(k) for k in FIELDS}, ensure_ascii=False) + "\n")

    new_frames = sorted(set(rev_by_frame) - base_frames)
    old_frames_updated = sorted(set(rev_by_frame) & base_frames)
    man = {r["filename"]: r for r in __import__("csv").DictReader(open(EVAL / "manifest.csv", encoding="utf-8-sig"))}
    scene_of = lambda f: str(man.get(f, {}).get("场景类别") or "")
    lines = [
        "# 标注合并报告", "",
        f"- base：`{_rel(args.base)}` {len(base)} 行 / {len(base_frames)} 帧",
        f"- reviewed：`{args.reviewed}` {len(rev)} 行 / {len(rev_by_frame)} 帧（其中新帧 {len(new_frames)}、覆盖旧帧 {len(old_frames_updated)}）",
        f"- 合并后：`{_rel(args.out)}` **{len(merged)} 行 / {len({r['frame'] for r in merged})} 帧**",
        f"- 异常行 {len(bad)} 条" + ("：" + "；".join(f"#{i} {why} {v}" for i, why, v in bad[:10]) if bad else ""), "",
        "## 新增帧场景分布", "",
        "| 场景 | 新增帧 | 行数 |", "|---|---:|---:|",
    ]
    cnt = Counter(scene_of(f) for f in new_frames)
    rows_by = Counter(r["frame"] for r in merged if r["frame"] in set(new_frames))
    for s, n in sorted(cnt.items(), key=lambda x: -x[1]):
        lines.append(f"| {s} | {n} | {sum(rows_by[f] for f in new_frames if scene_of(f) == s)} |")
    lines += ["", "## 合并后牌名分布 Top12", ""]
    for t, n in Counter(r["tile"] for r in merged).most_common(12):
        lines.append(f"- {t}: {n}")
    lines += ["", "## 合并后朝向 / 区域", ""]
    for key in ("orient", "zone", "occluded"):
        lines.append(f"- {key}：" + "、".join(f"{k} {v}" for k, v in Counter(r.get(key) for r in merged).most_common()))
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"merged rows={len(merged)} frames={len({r['frame'] for r in merged})} new_frames={len(new_frames)} bad={len(bad)}")


if __name__ == "__main__":
    main()
