# -*- coding: utf-8 -*-
"""GPU 集成冒烟：确认门在真实 analyze_frame 里生效（providers 含 CUDA、门开时丢行、保留行带 tile_gate_p）。"""
from __future__ import annotations
import os, sys
from pathlib import Path
ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "mahjong"))
sys.path.insert(0, str(ROOT / "outputs/handoff_1226"))
from safe_lock import safe_lock  # noqa: E402

from mahjong.glasses import load_ruleset_config  # noqa: E402
from mahjong.video import VideoFrameReader  # noqa: E402
from mahjong.vision_auto import get_vision_engine  # noqa: E402

VIDEO = ROOT / "data/uploads/麻将素材1.mp4"
rules = load_ruleset_config("hainan_mahjong")
eng = get_vision_engine()
assert eng.warmup(), eng.load_error
prov = eng._classifier.get_providers()
print("classifier providers:", prov)
assert "CUDAExecutionProvider" in prov, "GPU 红线：分类器应在 CUDA"

vr = VideoFrameReader(str(VIDEO))
frames = [(t, vr.read_at(t)) for t in (50.0, 65.0, 90.0)]
vr.close()

with safe_lock("C_perc_r2_smoke", 1800):
    os.environ["MAHJONG_TILE_GATE"] = "0"
    off = []
    for t, f in frames:
        r = eng.analyze_frame(f, rules, fast=False, roi=True, cluster_duplicates=True)
        off.append(len(r.get("table") or []))
    os.environ["MAHJONG_TILE_GATE"] = "1"
    os.environ["MAHJONG_TILE_GATE_THR"] = "0.4"
    on = []
    tagged = 0
    for t, f in frames:
        r = eng.analyze_frame(f, rules, fast=False, roi=True, cluster_duplicates=True)
        rows = r.get("table") or []
        on.append(len(rows))
        tagged += sum(1 for x in rows if "tile_gate_p" in x)
    os.environ["MAHJONG_TILE_GATE"] = "0"

print("gate OFF table rows:", off, "sum", sum(off))
print("gate ON  table rows:", on, "sum", sum(on), "tagged(tile_gate_p):", tagged)
assert sum(on) <= sum(off), "门开不应比关时保留更多行"
assert tagged == sum(on), "保留行应带 tile_gate_p"
print("SMOKE OK: 门在 analyze_frame 生效，providers 含 CUDA")
