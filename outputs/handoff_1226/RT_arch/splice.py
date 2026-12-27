# -*- coding: utf-8 -*-
"""RT_arch 步骤三拼接：live_server.py 删除已搬定义 + 插入 live_helpers re-export import。"""
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
TARGET = ROOT / "mahjong/live_server.py"
lines = TARGET.read_text(encoding="utf-8").splitlines(keepends=True)

def blank(i: int) -> bool:   # 1-based
    return lines[i - 1].strip() == ""

# 边界校验：每个删除区间应为 [定义起, 定义止+2空行]（或常量行本身）
checks = {
    152: "_compute_fast", 159: None, 160: None,
    216: "_desk_small_gray", 233: None, 234: None,
    235: "_desk_diff", 243: None, 244: None,
    245: "_parse_box_safe", 256: None, 257: None,
    258: "_q_float", 269: None, 270: None,
    710: "_filter_hand_band_history", 730: None, 731: None,
    776: "_drop_stale_occluded_history", 787: None, 788: None,
    789: "_hand_band_ref", 814: None, 815: None,
    816: "_filter_hand_rows", 926: None, 927: None,
}
for i, name in checks.items():
    if name is not None:
        assert lines[i - 1].startswith(f"def {name}("), (i, lines[i - 1][:60])
    else:
        assert blank(i), (i, repr(lines[i - 1]))
assert lines[168].startswith("KEYFRAME_ROI = ")
for i in range(546, 551):
    assert lines[i - 1].startswith("HAND_V2_"), (i, lines[i - 1][:40])

SPANS = [(776, 927), (710, 731), (546, 550), (216, 270), (169, 169), (152, 160)]
for a, b in SPANS:      # 自底向上删，行号不失效
    del lines[a - 1:b]

IMPORT_BLOCK = (
    "\n"
    "# RT_arch 步骤三：无共享状态的常量/纯函数已搬至 live_helpers.py；此处 re-export，\n"
    "# 保证 `from mahjong.live_server import ...` 的全部既有路径、函数名、参数、返回值不变。\n"
    "from .live_helpers import (  # noqa: F401\n"
    "    KEYFRAME_ROI,\n"
    "    HAND_V2_MIN_CONF,\n"
    "    HAND_V2_BAND_Y_FRAC,\n"
    "    HAND_V2_BAND_CY_TOL,\n"
    "    HAND_V2_BAND_H_RANGE,\n"
    "    HAND_V2_BAND_W_RANGE,\n"
    "    _compute_fast,\n"
    "    _desk_small_gray,\n"
    "    _desk_diff,\n"
    "    _parse_box_safe,\n"
    "    _q_float,\n"
    "    _filter_hand_band_history,\n"
    "    _drop_stale_occluded_history,\n"
    "    _hand_band_ref,\n"
    "    _filter_hand_rows,\n"
    ")\n"
)

anchor = None
for i, ln in enumerate(lines):
    if ln.startswith("from .flags import ("):
        j = i
        while not lines[j].rstrip().endswith(")"):
            j += 1
        anchor = j + 1
        break
assert anchor, "flags import 锚点未找到"
lines[anchor:anchor] = [IMPORT_BLOCK]

out = "".join(lines)
compile(out, str(TARGET), "exec")
TARGET.write_text(out, encoding="utf-8")
print("spliced ok; 新行数", out.count("\n"))
