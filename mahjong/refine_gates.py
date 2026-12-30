# -*- coding: utf-8 -*-
"""RT 第十六轮 C1 候选：桌面复核层"高置信免复核"门控（mahjong/refine_gates.py）。

语义（口径钉死记录见 outputs/handoff_1390/RT/count_probe.py）：
  `_stage_table_refine`（vision_analyze.py）在 known_boxes 跳过之后，剩余 todo 行全部送
  `_refine_table_rows` 做四方向分类复核（cls）。其中检测置信度足够高（det_conf >= 阈值）
  且检测标签不是字牌（风/中发白——实测 cls 对字牌改判最多，见 40_100_s3 的
  9 行 南风→西风 cls_vote 纠正）的行，检测标签在历轮评测里从未被 cls 改判出净收益
  （100_145 段高置信非字牌全部 det==终值），可以直接用检测标签、跳过 cls
  省每行 ~10 ms 的四方向 ONNX。

默认关：``MAHJONG_REFINE_SKIP_HIGHCONF=0``（flags.py FLAG_DEFAULTS 登记）。
阈值 env 可调：``MAHJONG_REFINE_SKIP_CONF``（默认 "0.85"——离线双口径扫描最优点：
0.85 与 0.90 均 P/R/Top1/顺序零退化，0.85 可跳行数约为 0.90 的 8 倍；0.80 churn
removed/renamed 上升判 FAIL）；
字牌豁免 env：``MAHJONG_REFINE_SKIP_WIND_EXEMPT``（默认开 "1"，0 回退为全牌名适用）。

只新增模块、不动既有开关默认值、不动过滤链顺序；关闭时 `_should_skip` 返回 False，
`filter_highconf_rows` 原样返回 (rows, [])，行为与不启用逐字节一致。
"""
from __future__ import annotations

import os
from typing import Any

# 字牌集合：cls 复核对风向/中发白的纠正率最高（南风→西风案例全部在 det>=0.90 区间），
# 默认豁免这些标签的免复核，只跳数牌。
WIND_LIKE_TILES = frozenset({"东风", "南风", "西风", "北风", "红中", "发财", "白板"})

_TRUE_WORDS = ("1", "true", "yes", "on")


def _flag_on(name: str, default: str) -> bool:
    raw = str(os.environ.get(name, default) or default).strip().lower()
    return raw not in ("0", "false", "off", "no", "")


def refine_skip_highconf_enabled() -> bool:
    """C1 总开关：桌面复核层高置信免复核（默认关 MAHJONG_REFINE_SKIP_HIGHCONF=0）。"""
    return _flag_on("MAHJONG_REFINE_SKIP_HIGHCONF", "0")


def refine_skip_conf() -> float:
    """免复核检测置信度阈值（MAHJONG_REFINE_SKIP_CONF，默认 0.85，下限 0.50 上限 0.99）。"""
    try:
        v = float(os.environ.get("MAHJONG_REFINE_SKIP_CONF", "0.85") or 0.85)
    except ValueError:
        return 0.85
    return max(0.50, min(0.99, v))


def refine_skip_wind_exempt() -> bool:
    """字牌豁免（MAHJONG_REFINE_SKIP_WIND_EXEMPT，默认开）。"""
    return _flag_on("MAHJONG_REFINE_SKIP_WIND_EXEMPT", "1")


def should_skip_refine(row: dict[str, Any]) -> bool:
    """单行是否满足"高置信免复核"：开关开 + det_conf 达阈值 + 非字牌（豁免开时）。"""
    if not refine_skip_highconf_enabled():
        return False
    dc = row.get("det_conf")
    if dc is None:
        dc = row.get("conf")
    try:
        conf = float(dc)
    except (TypeError, ValueError):
        return False
    if conf < refine_skip_conf():
        return False
    if refine_skip_wind_exempt():
        label = str(row.get("det_tile") or row.get("tile") or "")
        if label in WIND_LIKE_TILES:
            return False
    return True


def filter_highconf_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """把 rows 拆成 (todo, highconf_skipped)。关闭时原样 (rows, [])——逐字节等价不启用。

    被拆出的行打 ``highconf_skipped=True`` 诊断标记（与 known 分支的 ``cls_skipped`` 平行，
    不进入任何门控逻辑，仅遥测/排查用）。
    """
    if not refine_skip_highconf_enabled() or not rows:
        return rows, []
    todo: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for r in rows:
        if should_skip_refine(r):
            r["highconf_skipped"] = True
            skipped.append(r)
        else:
            todo.append(r)
    return todo, skipped
