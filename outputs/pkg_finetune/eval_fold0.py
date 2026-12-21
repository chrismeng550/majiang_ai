# -*- coding: utf-8 -*-
"""留出 fold0（15 帧 / 43 条标注）的干净对比：探针头（仅用 fold1-3 训练） vs 原分类器。

两份 dump 由 eval_dump.py 生成（同一批帧 × 5 偏移，仅 MAHJONG_CLS_MODEL 不同）：
  dump_fold0_base.jsonl   原分类器
  dump_fold0_probe.jsonl  探针头（head_weights_trainfold.npz，未见过 fold0）

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/eval_fold0.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVAL = ROOT / "outputs" / "eval_bench"
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import score as score_mod  # noqa: E402
from eval_temporal_vote import prod_table_tile  # noqa: E402


def load_jsonl(p: Path):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def preds_from_dump(dump, tiles):
    out = []
    for fr in dump:
        if str(fr.get("offset_ms")) not in ("0", "0.0"):
            continue
        for r in fr.get("table") or []:
            b = r["box"]
            tile, conf = prod_table_tile(r, tiles)
            out.append({"frame": fr["frame"], "tile_pred": tile, "score": conf,
                        "cx": (b[0] + b[2]) / 2.0, "cy": (b[1] + b[3]) / 2.0, "method": "table"})
        for r in fr.get("hand") or []:
            b = r["box"]
            out.append({"frame": fr["frame"], "tile_pred": str(r.get("tile") or ""),
                        "score": float(r.get("conf") or 0.0),
                        "cx": (b[0] + b[2]) / 2.0, "cy": (b[1] + b[3]) / 2.0, "method": "hand"})
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dump", default="dump_fold0_base.jsonl")
    ap.add_argument("--probe-dump", default="dump_fold0_probe.jsonl")
    ap.add_argument("--out-json", default="eval_fold0.json")
    args = ap.parse_args()
    labels = load_jsonl(EVAL / "labels.jsonl")
    rows = list(csv.DictReader(open(HERE / "rows.csv", encoding="utf-8-sig")))
    fold0_frames = {r["frame"] for r in rows if r["fold"] == "0"}
    lab0 = [r for r in labels if r["frame"] in fold0_frames]
    print(f"fold0 frames={len(fold0_frames)} labels={len(lab0)}")

    out = {"n_labels": len(lab0)}
    preds_by = {}
    for name, fn in (("base", args.base_dump), ("probe", args.probe_dump)):
        p = HERE / fn
        if not p.exists():
            print("缺少", p)
            return
        meta = json.loads(p.with_suffix(".meta.json").read_text(encoding="utf-8"))
        tiles = [str(t) for t in meta["cls_tiles"]]
        dump = load_jsonl(p)
        preds = preds_from_dump(dump, tiles)
        res = score_mod.score(lab0, preds)
        s = res["summary"]
        out[name] = {"correct": s["correct"], "known": s["known_labels"], "top1": round(s["top1"] * 100, 1),
                     "matched": s["matched"], "missed": s["missed"]}
        print(f"[{name}] Top1={s['correct']}/{s['known_labels']} = {s['top1']*100:.1f}%  matched={s['matched']} missed={s['missed']}")
        for kind in ("orient", "zone"):
            print(f"   {kind}: " + "  ".join(f"{k} {v['correct']}/{v['labels']}" for k, v in res["strata"][kind].items()))
        preds_by[name] = preds

    # 逐条对比（按 label 匹配）
    def tile_map(preds):
        m, _, _ = score_mod.match_labels_preds(lab0, preds)
        return {li: preds[pj]["tile_pred"] for li, pj, _ in m}

    mb, mp = tile_map(preds_by["base"]), tile_map(preds_by["probe"])
    fixed, broken = [], []
    for i, lab in enumerate(lab0):
        t = lab["tile"]
        b, p = mb.get(i, ""), mp.get(i, "")
        if b != t and p == t:
            fixed.append((lab["frame"], t, lab["orient"], lab["zone"], b, p))
        elif b == t and p != t:
            broken.append((lab["frame"], t, lab["orient"], lab["zone"], b, p))
    print(f"fold0 修好 {len(fixed)} 条 / 改坏 {len(broken)} 条")
    for x in fixed:
        print("  +", x)
    for x in broken:
        print("  -", x)
    out["fixed"] = fixed; out["broken"] = broken
    (HERE / args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written", args.out_json)


if __name__ == "__main__":
    main()
