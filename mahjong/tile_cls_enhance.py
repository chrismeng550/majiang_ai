# -*- coding: utf-8 -*-
"""HY4 单帧感知层增强：低置信检测框 / 字牌歧义框的分类 Top3 复核（纯函数）。

背景（见 outputs/pkg_live/hy4_cls_diag.csv 与 report_hy4_cls.md）：
  vision_auto._refine_table_rows 在 det_conf 低且四方向投票未达门槛时保留 det_tile，
  但 debug 信息 class_top3 / cls_conf 已记录；部分错判的 class_top3[0] 正是 GT。

本模块只依赖行字典，不修改任何现有模块，也不原地修改输入行：
  - Rule A（字牌优先）：低 det_conf + 分类 Top1 为字牌 + 检测为数牌 + 分类置信度明显更高
    → 采用分类 Top1（修复「西风→9万」类低置信检测误标）。
  - Rule B（同组高置信覆盖）：分类 Top1 置信度高且明显高于 det_conf、且与检测牌同组
    → 采用分类 Top1（修复「9万→5万」「北风→东风」类投票门槛过保守）。

规则不读时间戳、不针对具体牌例硬编码；无 class_top3 时直通（旧缓存零回归）。
"""
from __future__ import annotations

import copy
from typing import Any

HONOR_CLS_MIN = 0.35
LOW_DET_CONF = 0.35
STRONG_CLS_MIN = 0.70
STRONG_CLS_MARGIN = 0.10
HIGH_CLS_CAP = 0.90  # 分类器极端自信却与检测跨组 → 多为混框/噪声，不做字牌覆盖
WEST_TILES = {"东", "南", "西", "北", "中", "发", "白"}


def tile_group(tile: str) -> str:
    """万 / 筒 / 条 / 字；未知返回空串。"""
    t = str(tile or "")
    if t.endswith("万"):
        return "万"
    if t.endswith("筒"):
        return "筒"
    if t.endswith("条"):
        return "条"
    if t and (t[0] in WEST_TILES or t in ("东风", "南风", "西风", "北风", "红中", "发财", "白板")):
        return "字"
    return ""


def _cls_top1(row: dict[str, Any]) -> tuple[str, float]:
    top3 = row.get("class_top3") or []
    if not top3 or not isinstance(top3[0], dict):
        return "", 0.0
    return str(top3[0].get("tile") or ""), float(top3[0].get("p") or 0.0)


def _det_conf(row: dict[str, Any]) -> float:
    v = row.get("det_conf")
    if v is None:
        v = row.get("conf")
    return float(v or 0.0)


def enhance_row(
    row: dict[str, Any],
    *,
    low_det_conf: float = LOW_DET_CONF,
    honor_cls_conf: float = HONOR_CLS_MIN,
    strong_cls_conf: float = STRONG_CLS_MIN,
    strong_margin: float = STRONG_CLS_MARGIN,
    high_cls_cap: float = HIGH_CLS_CAP,
) -> tuple[dict[str, Any], str]:
    """返回 (新行, 规则名或空串)。不修改入参。"""
    out = copy.deepcopy(row)
    top1, c1 = _cls_top1(row)
    if not top1:
        return out, ""
    final = str(row.get("tile") or "")
    det = str(row.get("det_tile") or final or "")
    dc = _det_conf(row)
    if top1 == final or top1 == det:
        return out, ""
    g_top, g_det = tile_group(top1), tile_group(det)
    if not g_top or not g_det:
        return out, ""

    rule = ""
    if (dc < low_det_conf and g_top == "字" and g_det != "字"
            and honor_cls_conf <= c1 <= high_cls_cap and c1 >= 2.0 * max(dc, 1e-6)):
        rule = "hy4_honor_cls_honor_han"
    elif c1 >= strong_cls_conf and (c1 - dc) >= strong_margin and g_top == g_det:
        rule = "hy4_same_group_cls_override"
    if not rule:
        return out, ""
    out["tile"] = top1
    out["conf"] = round(c1, 3)
    out["cls_source"] = rule
    return out, rule


def enhance_table_rows(rows: list[dict[str, Any]], **kwargs) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """对一帧的桌面行做增强，返回 (新行列表, 变更记录)。"""
    new_rows, changes = [], []
    for i, r in enumerate(rows or []):
        nr, rule = enhance_row(r, **kwargs)
        if rule:
            changes.append({
                "row_idx": i, "rule": rule,
                "old_tile": str(r.get("tile") or ""), "new_tile": str(nr.get("tile") or ""),
                "det_tile": str(r.get("det_tile") or ""),
                "det_conf": _det_conf(r), "cls_conf": _cls_top1(r)[1],
            })
        new_rows.append(nr)
    return new_rows, changes
