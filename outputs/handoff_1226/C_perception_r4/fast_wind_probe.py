# -*- coding: utf-8 -*-
"""Task B 感知侧确定性验证：在 58-62s 帧上用 analyze_frame(fast=True) 触发单方向 fast 路径，
候选B关→看是否复现"北风"，候选B开→多方向复核是否改回"西风"。GPU，拿 safe_lock。"""
from __future__ import annotations
import os, sys, json
from pathlib import Path
ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "mahjong"))
sys.path.insert(0, str(ROOT / "outputs/handoff_1226"))
from safe_lock import safe_lock  # noqa
OUT = ROOT / "outputs/handoff_1226/C_perception_r4"

WEST = (970, 368)  # 西风框中心（缓存 59.2-60.7 box≈[926,342,1015,394]）
TS = [58.6, 59.2, 59.5, 59.8, 60.1, 60.4, 60.7, 61.0]

def main():
    from mahjong.glasses import load_ruleset_config
    from mahjong.video import VideoFrameReader
    from mahjong.vision_auto import get_vision_engine
    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine(); assert eng.warmup(), eng.load_error
    print("providers:", eng._classifier.get_providers())
    vr = VideoFrameReader(str(ROOT / "data/uploads/麻将素材1.mp4"))
    frames = {t: vr.read_at(t) for t in TS}
    vr.close()

    def near_west(rows):
        out = []
        for r in rows:
            b = r.get("box") or []
            if len(b) < 4: continue
            cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
            if abs(cx-WEST[0]) <= 70 and abs(cy-WEST[1]) <= 55:
                out.append({"tile": r.get("tile"), "det_tile": r.get("det_tile"),
                            "conf": r.get("conf"), "cls_source": r.get("cls_source"),
                            "box": [round(float(v)) for v in b]})
        return out

    res = {"providers": list(eng._classifier.get_providers()), "frames": {}}
    for t, f in frames.items():
        if f is None: continue
        os.environ["MAHJONG_FAST_WIND_FULL"] = "0"
        off = near_west(eng.analyze_frame(f, rules, fast=True, roi=True, cluster_duplicates=True).get("table") or [])
        os.environ["MAHJONG_FAST_WIND_FULL"] = "1"
        on = near_west(eng.analyze_frame(f, rules, fast=True, roi=True, cluster_duplicates=True).get("table") or [])
        res["frames"][str(t)] = {"off": off, "on": on}
        print(f"t={t}: 候选B关→{[x['tile'] for x in off]}  候选B开→{[x['tile'] for x in on]}")
    os.environ.pop("MAHJONG_FAST_WIND_FULL", None)
    (OUT / "fast_wind_probe.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote fast_wind_probe.json")

if __name__ == "__main__":
    with safe_lock("C_perc_r4_fastwind", 1800):
        main()
