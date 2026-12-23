# -*- coding: utf-8 -*-
"""R4 手牌裁片审计：对指定时刻抽当前帧手牌行，逐张输出分类 Top3 与置信度。

用法: .venv/Scripts/python.exe -X utf8 outputs/pkg_step5/audit_hand_crops.py --times 66,67,68,69,70
输出: stdout 表格（供直接存档），零判定逻辑、零改码。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
HAND_GT = {
    "1筒", "2筒", "5筒", "5筒", "2万", "2万", "4万", "7万", "8万", "8万", "5条", "白板", "7筒",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--times", default="66,67,68,69,70")
    args = ap.parse_args()
    times = [float(x) for x in args.times.split(",")]

    from mahjong.glasses import load_ruleset_config
    from mahjong.video import VideoFrameReader
    from mahjong.vision_auto import get_vision_engine

    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    reader = VideoFrameReader(str(VIDEO))
    try:
        for t in times:
            frame = reader.read_at(t)
            if frame is None:
                print(f"t={t}: 读帧失败")
                continue
            res = eng.analyze_frame(frame, rules, fast=False)
            rows = res.get("hand") or []
            print(f"\n== t={t}s 手牌行 {len(rows)} 张（用户真值 13 张含 7筒，无发财）==")
            print(f"{'idx':>3} {'box(x1,y1,x2,y2)':>26} {'tile':>6} {'conf':>6}  top3")
            for i, r in enumerate(rows):
                b = [round(float(v), 1) for v in (r.get("box") or [0, 0, 0, 0])]
                top3 = r.get("class_top3") or r.get("top3") or []
                t3 = " | ".join(
                    f"{x.get('tile')}:{x.get('p', x.get('share', x.get('conf', 0)))}"
                    for x in top3[:3] if isinstance(x, dict))
                flag = "" if str(r.get("tile")) != "发财" else "  <-- 发财(错)"
                print(f"{i:>3} {str(b):>26} {str(r.get('tile')):>6} "
                      f"{round(float(r.get('conf') or 0), 3):>6}  {t3}{flag}")
    finally:
        reader.close()


if __name__ == "__main__":
    main()
