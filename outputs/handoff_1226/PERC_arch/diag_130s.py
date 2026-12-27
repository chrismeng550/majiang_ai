"""只读取证：2:10 附近中央骰子盘误检与单牌计数（不改代码/模型）。"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2

from mahjong import vision_auto as va
from mahjong.glasses import load_ruleset_config

TIMES = (125.0, 128.0, 130.0, 132.0, 135.0)
DICE = (790, 364, 972, 433)  # 历史注释中的骰子盘框


def _in_dice(box, dice=DICE):
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    ix1, iy1 = max(x1, dice[0]), max(y1, dice[1])
    ix2, iy2 = min(x2, dice[2]), min(y2, dice[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1.0, (x2 - x1) * (y2 - y1))
    return inter / area


def main():
    cap = cv2.VideoCapture(str(ROOT / "data/uploads/麻将素材1.mp4"))
    eng = va.get_vision_engine()
    rules = load_ruleset_config("hainan_mahjong")
    out = {"times": [], "tile_counts": Counter(), "dice_hits": []}
    try:
        for t in TIMES:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok:
                continue
            res = eng.analyze_frame(frame, rules, fast=False)
            rows = res.get("table", [])
            counts = Counter(r.get("tile") for r in rows)
            out["tile_counts"].update(counts)
            dice_rows = [{"tile": r.get("tile"), "conf": r.get("conf"), "box": r.get("box"),
                          "overlap": round(_in_dice(r.get("box")), 3), "face_score": r.get("face_score"),
                          "sharpness": r.get("sharpness")}
                         for r in rows if _in_dice(r.get("box")) > 0.3]
            out["dice_hits"].extend([{"t": t, **r} for r in dice_rows])
            out["times"].append({"t": t, "n_table": len(rows), "counts": dict(counts),
                                 "rejected": res.get("table_rejected")})
            print("t=", t, "table=", len(rows), "counts=", dict(counts), "dice_hits=", len(dice_rows))
    finally:
        cap.release()
    out["tile_counts"] = dict(out["tile_counts"])
    p = ROOT / "outputs/handoff_1226/PERC_arch/diag_130s.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", p)


if __name__ == "__main__":
    main()
