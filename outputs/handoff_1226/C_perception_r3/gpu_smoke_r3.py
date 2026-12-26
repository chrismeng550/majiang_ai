# -*- coding: utf-8 -*-
"""GPU 集成冒烟：真实 analyze_frame 上候选A生效（默认开时去掉骰子盘白板行），providers 含 CUDA。"""
from __future__ import annotations
import os, sys
from pathlib import Path
ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "mahjong"))
sys.path.insert(0, str(ROOT / "outputs/handoff_1226"))
from safe_lock import safe_lock  # noqa


def main():
    from mahjong.glasses import load_ruleset_config
    from mahjong.video import VideoFrameReader
    from mahjong.vision_auto import get_vision_engine
    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine(); assert eng.warmup(), eng.load_error
    prov = eng._classifier.get_providers(); print("providers:", prov)
    assert "CUDAExecutionProvider" in prov
    vr = VideoFrameReader(str(ROOT / "data/uploads/麻将素材1.mp4"))
    frame = vr.read_at(54.4); vr.close()

    def whites():
        r = eng.analyze_frame(frame, rules, fast=False, roi=True, cluster_duplicates=True)
        tbl = r.get("table") or []
        wb = [x for x in tbl if str(x.get("tile") or "") == "白板"]
        dice = [x for x in wb if float(x.get("det_conf") or 1) < 0.25 and float(x.get("face_score") or 1) < 0.40]
        return len(wb), len(dice), [round(float(x.get("det_conf") or 0), 3) for x in wb]

    os.environ["MAHJONG_WHITE_FIX"] = "0"
    off = whites()
    os.environ["MAHJONG_WHITE_FIX"] = "1"
    on = whites()
    os.environ.pop("MAHJONG_WHITE_FIX", None)
    print(f"门关: 白板行={off[0]} 骰子盘FP={off[1]} det_confs={off[2]}")
    print(f"门开: 白板行={on[0]} 骰子盘FP={on[1]} det_confs={on[2]}")
    assert on[1] == 0, "候选A开时应无低det低face白板FP"
    assert off[1] >= on[1]
    print("SMOKE OK: 候选A在真实 analyze_frame 生效，providers 含 CUDA")


if __name__ == "__main__":
    with safe_lock("C_perc_r3_smoke", 1800):
        main()
