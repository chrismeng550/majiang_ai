"""PERC_arch：从 vision_auto.py.bak_before_analyze 逐字提取 analyze_frame 阶段方法（只运行一次）。"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
bak = (ROOT / "outputs/handoff_1226/PERC_arch/vision_auto.py.bak_before_analyze").read_text(encoding="utf-8")
lines = bak.splitlines()
tree = ast.parse(bak)
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVision")
af = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "analyze_frame")
det_box = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_det_box_split")

# 阶段方法定义：(方法名, 起止行(1-indexed inclusive), 参数列表, 返回语句)
STAGES = [
    ("_stage_hand_rows", (551, 639),
     "self, frame, dets, allowed, skip_hand, hand_boxes_hint",
     "return hand_rows, hand_tiles, repaired, band_src, rescued_ids"),
    ("_stage_table_dets", (647, 746),
     "self, frame, dets, allowed, h, w, hand_band, fast, roi, wide_once, roi_only",
     "return table_dets"),
    ("_stage_table_filter", (747, 850),
     "self, frame, table_dets, dets, rescued_ids, wide_once, roi_only, skip_hand, debug, h, w, "
     "band_src, hand_band, rejected, debug_dets",
     "return table_rows"),
    ("_stage_table_refine", (851, 891),
     "self, frame, table_rows, allowed, known_boxes, debug, fast, cluster_duplicates, "
     "cls_cascade, use_perspective_crop",
     "return None"),
    ("_stage_table_finalize", (892, 984),
     "self, frame, table_rows, allowed, table_dets, rejected, debug_dets, debug, "
     "withhold_plain_white, withhold_ghost_white, strict_readability",
     "return table_rows, table_withheld, by_zone, det_diag"),
    ("_assemble_result", (986, 1007),
     "self, hand_rows, hand_tiles, repaired, skip_hand, table_rows, by_zone, dets, rejected, "
     "w, h, strict_readability, debug, table_withheld, det_diag",
     "return out"),
]

HEADER = '''"""感知层 analyze_frame 阶段编排 Mixin（PERC_arch 第七步）。

从 mahjong/vision_auto.GlassesVision.analyze_frame 按原有连续阶段块逐字提取为私有方法；
主类 analyze_frame 仅保留入口设置、原有早退分支与按序阶段调用，计算顺序/阈值/self 写入次序不变。
共享常量与辅助在 Mixin 定义之后从 vision_auto 单一来源导入，叶子模块不回指 vision_auto。
"""
from __future__ import annotations

import os
from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np


class GlassesVisionAnalyzeMixin:
    """analyze_frame 的连续阶段方法集合；不定义 __init__，共享宿主实例状态。"""

'''

FOOTER = '''# 共享常量/辅助由 vision_auto 单一来源提供；放在 Mixin 之后导入，正反向导入均无循环。
from mahjong.vision_auto import (  # noqa: E402
    CLS_ORDER,
    HAND_BAND_OVERLAP,
    HAND_CLS_MIN,
    HAND_TTA_CONF,
    TABLE_CLS_ROTATIONS,
    TABLE_FACE_MIN,
    TABLE_MAX_AREA_FRAC,
    TABLE_MIN_CONF,
    TABLE_NMS_IOU,
    TABLE_SAME_LABEL_IOU,
    _apply_tile_gate,
    _box_in_known,
    _crop_quality,
    _dedupe_rows,
    _fast_new_cls_enabled,
    _fast_wind_full_enabled,
    _hand_back_gate_enabled,
    _hand_back_reject,
    _hand_band_overlap,
    _in_hand_band,
    _iou,
    _looks_like_tile_back,
    _meld_roi_boxes,
    _meld_roi_enabled,
    _partition_fast_rows,
    _roi_redetect_cfg,
    _roi_redetect_enabled,
    _roi_redetect_subboxes,
    _split_merged_enabled,
    _table_roi_box,
    _tile_gate_enabled,
    _white_fix_enabled,
    _white_fixture_reject,
    _wide_table_roi_box,
    class_to_tile,
    classify_visibility,
    tile_face_fraction,
    withhold_ghost_white_rows,
    zone_of_box,
)
'''

parts = [HEADER.rstrip("\n")]
orig_body = [n for n in af.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
for name, (a, b), params, ret in STAGES:
    block = "\n".join(lines[a - 1:b]).rstrip("\n")
    method = f"    def {name}(\n        {params},\n    ) -> Any:\n{block}\n        {ret}"
    parts.append(method)
    # 逐字校验：方法体语句 AST 与原块语句完全一致
    dedented = "\n".join(l[4:] if l.startswith("    ") else l for l in method.splitlines())
    mnode = ast.parse(dedented).body[0]
    expected = [s for s in af.body if s.lineno >= a and s.end_lineno <= b]
    got = mnode.body[:-1]
    assert len(got) == len(expected), (name, len(got), len(expected))
    for g, e in zip(got, expected):
        assert ast.dump(g, include_attributes=False) == ast.dump(e, include_attributes=False), (name, g.lineno, e.lineno)
    print("VERBATIM OK", name, f"{a}-{b}", len(expected), "stmts")

# _det_box_split 逐字并入
ds = "\n".join(lines[det_box.lineno - 1:det_box.end_lineno]).rstrip("\n")
parts.append(ds)
wrapped = "class _Wrap:\n" + ds + "\n"
assert ast.dump(ast.parse(wrapped).body[0].body[0], include_attributes=False) == ast.dump(det_box, include_attributes=False)
print("VERBATIM OK _det_box_split", det_box.lineno, det_box.end_lineno)

parts.append(FOOTER.rstrip("\n"))
text = "\n\n\n".join(parts) + "\n"
out = ROOT / "mahjong/vision_analyze.py"
out.write_text(text, encoding="utf-8")
print("WROTE", out, "lines=", len(text.splitlines()))
