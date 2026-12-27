# -*- coding: utf-8 -*-
"""RT_arch 步骤三装配：从 live_server.py.bak 逐字提取候选区间，生成 mahjong/live_helpers.py。

只拼接原行区间（含 docstring/注释），顶部加模块说明与必要 import；
不做任何格式化/改名/优化。
"""
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
SRC = ROOT / "mahjong/live_server.py"
lines = SRC.read_text(encoding="utf-8").splitlines(keepends=True)

def grab(a: int, b: int) -> str:
    return "".join(lines[a - 1:b])

HEADER = '''# -*- coding: utf-8 -*-
"""mahjong 运行时解耦（RT_arch 步骤三）：live_server 的无共享状态常量与纯函数层。

本模块只做“搬家”：以下符号原样来自 mahjong/live_server.py（函数体逐字未改），
mahjong/live_server.py 通过 ``from .live_helpers import ...`` 显式 re-export，
保证 ``from mahjong.live_server import <任一符号>`` 的既有路径、名称、参数、返回值零变化。

包含：
- 常量：KEYFRAME_ROI、HAND_V2_MIN_CONF、HAND_V2_BAND_Y_FRAC、HAND_V2_BAND_CY_TOL、
  HAND_V2_BAND_H_RANGE、HAND_V2_BAND_W_RANGE；
- 纯函数：_compute_fast、_desk_small_gray、_desk_diff、_parse_box_safe、_q_float、
  _filter_hand_band_history、_drop_stale_occluded_history、_hand_band_ref、_filter_hand_rows。

不包含（后续步骤单独处理）：LiveSessionRecord、HandEvidenceTracker、_auto_worker、HTTP 路由。
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

try:  # 与 video.py / live_server.py 一致：OpenCV 延迟/可选导入
    import cv2  # type: ignore
except Exception:  # pragma: no cover - 取决于本机环境
    cv2 = None  # type: ignore

'''

BLOCKS = [
    (169, 169, "KEYFRAME_ROI"),
    (152, 158, "_compute_fast"),
    (216, 232, "_desk_small_gray"),
    (235, 242, "_desk_diff"),
    (245, 255, "_parse_box_safe"),
    (258, 268, "_q_float"),
    (546, 550, "HAND_V2_* 常量(546-550)"),
    (710, 729, "_filter_hand_band_history"),
    (776, 786, "_drop_stale_occluded_history"),
    (789, 813, "_hand_band_ref"),
    (816, 925, "_filter_hand_rows"),
]

parts = [HEADER]
for a, b, tag in BLOCKS:
    seg = grab(a, b).rstrip("\n")
    parts.append("\n\n" + seg + "\n")
    print(f"extracted {tag}: lines {a}-{b}, {len(seg.splitlines())} 行")

out = ROOT / "mahjong/live_helpers.py"
out.write_text("".join(parts), encoding="utf-8")
print("wrote", out, len("".join(parts).splitlines()), "lines")
