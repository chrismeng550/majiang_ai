# -*- coding: utf-8 -*-
"""快速迭代用：对指定帧跑生产识别（debug=True），报告这些帧标注的配对/漏检/错判。

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_detect/eval_frames.py --frames f0061_0056648ms_occ.jpg,f0064_0057250ms_occ.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVAL = ROOT / "outputs" / "eval_bench"
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(ROOT))

import score as score_mod  # noqa: E402
from mahjong.glasses import load_ruleset_config  # noqa: E402
from mahjong.vision_auto import get_vision_engine  # noqa: E402


def imread_u(p: Path):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, help="逗号分隔的帧文件名；all=全部 59 帧")
    ap.add_argument("--detail", action="store_true", help="对每条漏检/错判打印附近的预测框")
    ap.add_argument("--labels", default=str(EVAL / "labels.jsonl"), help="标注文件（默认 eval_bench/labels.jsonl）")
    ap.add_argument("--out-json", default=None, help="把汇总结果写到这个 json 文件")
    args = ap.parse_args()
    labels = [json.loads(l) for l in open(args.labels, encoding="utf-8-sig") if l.strip()]
    frames = sorted({r["frame"] for r in labels})
    if args.frames != "all":
        frames = [f.strip() for f in args.frames.split(",") if f.strip()]
    lab = [r for r in labels if r["frame"] in set(frames)]

    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    preds = []
    t0 = time.time()
    for f in frames:
        img = imread_u(EVAL / "frames" / f)
        res = eng.analyze_frame(img, rules)
        for r in res.get("table") or []:
            b = r["box"]
            preds.append({"frame": f, "tile_pred": str(r.get("tile") or ""), "cx": (b[0] + b[2]) / 2,
                          "cy": (b[1] + b[3]) / 2, "method": "table"})
        for r in res.get("hand") or []:
            b = r["box"]
            preds.append({"frame": f, "tile_pred": str(r.get("tile") or ""), "cx": (b[0] + b[2]) / 2,
                          "cy": (b[1] + b[3]) / 2, "method": "hand"})
    elapsed = time.time() - t0
    matched, missed, _ = score_mod.match_labels_preds(lab, preds)
    ok = sum(1 for li, pj, _ in matched if preds[pj]["tile_pred"] == lab[li]["tile"])
    wrong = [(lab[li], preds[pj]["tile_pred"]) for li, pj, _ in matched if preds[pj]["tile_pred"] != lab[li]["tile"]]
    print(f"frames={len(frames)} labels={len(lab)} matched={len(matched)} missed={len(missed)} correct={ok} "
          f"top1={ok/len(lab)*100:.1f}% time={elapsed:.1f}s ({elapsed/len(frames):.2f}s/帧)")
    for i in missed:
        l = lab[i]
        print(f"  MISS {l['frame']} {l['tile']} {l['orient']} {l['zone']} ({l['cx']},{l['cy']})")
    for l, p in wrong:
        print(f"  WRONG {l['frame']} {l['tile']} -> {p} {l['orient']} {l['zone']}")
    if args.out_json:
        import os
        Path(args.out_json).write_text(json.dumps({
            "frames": len(frames), "labels": len(lab), "matched": len(matched), "missed": len(missed),
            "correct": ok, "wrong": len(wrong), "top1": ok / len(lab) if lab else 0.0,
            "elapsed_s": round(elapsed, 1), "labels_file": str(args.labels),
            "cls_model": os.environ.get("MAHJONG_CLS_MODEL", ""),
            "wrong_pairs": [[l["frame"], l["tile"], p, l["orient"], l["zone"]] for l, p in wrong],
        }, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.detail:
        for i in missed:
            l = lab[i]
            near = [q for q in preds if q["frame"] == l["frame"]
                    and abs(q["cx"] - l["cx"]) < 160 and abs(q["cy"] - l["cy"]) < 110]
            print(f"  NEAR MISS {l['frame']} {l['tile']} ({l['cx']},{l['cy']}): "
                  + ("; ".join(f"{q['tile_pred']}@{q['cx']:.0f},{q['cy']:.0f}/{q['method']}" for q in near) or "(无)"))


if __name__ == "__main__":
    main()
