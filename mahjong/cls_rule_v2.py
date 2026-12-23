# -*- coding: utf-8 -*-
"""字牌分类规则 v2（纯函数，叠加在 tile_cls_enhance.enhance_table_rows 之后）。

设计依据（见 outputs/pkg_live/model_b2_cls_diag.csv 与 report_model_b2.md）：
  40–100s 命中 GT 的 228 条字牌里，det 错 cls 对 101 条、det 对 cls 错 0 条、
  都错 2 条；也就是说**分类头 cls_tile 才是字牌的主证据**，而 ``_refine_table_rows``
  的投票门槛与 det_conf 保留策略曾把 5 条 cls 正确的字牌压回 det 牌名——这一步已由
  HY4 的 ``tile_cls_enhance.py`` 修复（294→299）。

本模块在 HY4 增强之后做**保守的二次门控**，只针对用户 1:35 实拍指出的两类字牌混淆
（西风↔北风、白板↔发财）和低置信 det 冲突，使用 ``cls_top3`` 边际分（Top1−Top2）与
``det_conf`` 双门限；门控默认保守，保证**0 破坏正确行**。默认eh 规则在离线缓存上是
HY4 增强的不动点（0 变更、0 破坏、0 增益），另有两条实验性规则（默认关闭）供主会话
评估：它们各在单一时段 +1 且 0 破坏，但仅命中 1 样本，存在过拟合风险，不建议默认上线。

不读时间戳、不依赖帧序号、不修改入参；建议接入点：``vision_auto._refine_table_rows``
之后或 ``live_server`` 桌面行后处理（先 enhance_table_rows，再 apply_v2_rows）。
"""
from __future__ import annotations

import copy
from typing import Any

from .tile_cls_enhance import _cls_top1, _det_conf, tile_group

HONOR_PAIRS = (frozenset(("西风", "北风")), frozenset(("白板", "发财")))
WINDS = {"东风", "南风", "西风", "北风"}
SUITS = ("万", "筒", "条")


def _top3(row: dict[str, Any]) -> list[dict[str, Any]]:
    t3 = row.get("class_top3") or []
    return [x for x in t3 if isinstance(x, dict)] if isinstance(t3, list) else []


def _top2_margin(row: dict[str, Any]) -> tuple[str, float, str, float, float]:
    """返回 ``(t1, c1, t2, c2, margin)``；字段不足时补零，安全可单测。"""
    t3 = _top3(row)
    if not t3:
        return "", 0.0, "", 0.0, 0.0
    t1 = str(t3[0].get("tile") or "")
    c1 = float(t3[0].get("p") or 0.0)
    if len(t3) < 2:
        return t1, c1, "", 0.0, 0.0
    t2 = str(t3[1].get("tile") or "")
    c2 = float(t3[1].get("p") or 0.0)
    return t1, c1, t2, c2, c1 - c2


def apply_v2_row(
    row: dict[str, Any],
    *,
    enable_experimental: bool = False,
) -> tuple[dict[str, Any], str]:
    """返回 ``(新行, 规则名或空串)``；不修改入参。

    默认规则（保守，0 破坏正确行）：
      - ``v2_honor_pair_dual_gate``：det 与 cls Top1 恰好是西风↔北风 / 白板↔发财
        混淆对，低 det_conf + 高 cls Top1 + 足够 Top1−Top2 边际 → 采信 cls Top1；
        高 det_conf + 极小边际（cls 自己也不确定）→ 保留 det。
      - ``v2_low_det_honor_margin``：低 det_conf + cls Top1 为字牌 + 边际足够 → 采信 cls Top1。

    实验性规则（``enable_experimental=True``，默认关闭，仅各命中 1 样本，需更多数据验证）：
      - ``v2_same_group_low_cls_margin``：同花色低置信、Top1 略高于 Top2 时采信 Top1；
      - ``v2_wind_top2_ambiguous``：det 为风牌且 cls Top1/Top2 都是风牌、边际极小且
        风牌概率质量集中时，改采 Top2（仅特定 t=67.406 北风错例命中）。
    """
    out = copy.deepcopy(row)
    t1, c1, t2, c2, margin = _top2_margin(row)
    if not t1:
        return out, ""
    det = str(row.get("det_tile") or row.get("tile") or "")
    final = str(row.get("tile") or "")
    dc = _det_conf(row)
    rule = ""
    new_tile = ""

    if any(frozenset((det, t1)) == p for p in HONOR_PAIRS):
        if dc < 0.35 and c1 >= 0.50 and margin >= 0.15:
            rule, new_tile = "v2_honor_pair_dual_gate", t1
        elif dc >= 0.55 and margin < 0.08:
            rule, new_tile = "v2_honor_pair_keep_det", det

    if not rule and dc < 0.30 and tile_group(t1) == "字" and 0.35 <= c1 <= 0.90 and margin >= 0.10:
        rule, new_tile = "v2_low_det_honor_margin", t1

    if not rule and enable_experimental:
        if (0.015 <= margin <= 0.12 and 0.30 <= c1 <= 0.50 and dc < 0.35
                and t1 != det and t1[-1:] == det[-1:] and t1[-1:] in SUITS):
            rule, new_tile = "v2_same_group_low_cls_margin", t1
        elif (det in WINDS and dc < 0.55 and margin < 0.10 and t1 in WINDS
              and t2 in WINDS and (c1 + c2) >= 0.70 and c1 >= 0.30):
            rule, new_tile = "v2_wind_top2_ambiguous", t2

    if not rule or not new_tile or new_tile == final:
        return out, ""
    out["tile"] = new_tile
    out["conf"] = round(c1 if new_tile == t1 else c2, 3)
    out["cls_source"] = rule
    return out, rule


def apply_v2_rows(rows: list[dict[str, Any]], *, enable_experimental: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """对一帧桌面行做 v2 增强，返回 ``(新行列表, 变更记录)``。"""
    new_rows, changes = [], []
    for i, r in enumerate(rows or []):
        nr, rule = apply_v2_row(r, enable_experimental=enable_experimental)
        if rule:
            changes.append({"row_idx": i, "rule": rule,
                            "old_tile": str(r.get("tile") or ""), "new_tile": str(nr.get("tile") or ""),
                            "det_tile": str(r.get("det_tile") or ""), "det_conf": _det_conf(r),
                            "cls_top1": _top3(r)[0].get("tile") if _top3(r) else ""})
        new_rows.append(nr)
    return new_rows, changes


def replace_near_duplicate_rows(
    rows: list[dict[str, Any]],
    *,
    max_dist: float = 90.0,
    max_margin: float = 0.20,
    min_top2_p: float = 0.20,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """同帧近距离同名重复框的次优候选替换（纯函数，离线评估用，默认不进生产）。

    当两行同名且中心距 <= ``max_dist``，且其中一行的 cls Top1−Top2 边际小于
    ``max_margin``、Top2 概率 >= ``min_top2_p`` 时，把置信度较低的那行的牌名改为 Top2。
    该规则不改变行数（不做删除），只纠正"重复框里至少有一个是次优分类"的情况；
    在 40–100s 缓存上仅 1 个候选，默认保守不启用。
    """
    out = [copy.deepcopy(r) for r in (rows or [])]
    if len(out) < 2:
        return out, []
    changes: list[dict[str, Any]] = []
    n = len(out)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = out[i], out[j]
            if not (a.get("box") and b.get("box")):
                continue
            if str(a.get("tile") or "") != str(b.get("tile") or ""):
                continue
            ba, bb = a["box"], b["box"]
            d = ((float(ba[0]) + float(ba[2]) - float(bb[0]) - float(bb[2])) / 2.0) ** 2
            d += ((float(ba[1]) + float(ba[3]) - float(bb[1]) - float(bb[3])) / 2.0) ** 2
            if d ** 0.5 > max_dist:
                continue
            # 只改置信度较低的那一行，且 Top2 有明显概率质量
            weak, strong = (a, b) if float(a.get("conf") or 0) <= float(b.get("conf") or 0) else (b, a)
            t1, c1, t2, c2, margin = _top2_margin(weak)
            if t2 and c2 >= min_top2_p and margin < max_margin and new_tile_ok(t2, str(weak.get("tile") or "")):
                # 同位置重复框里次优候选可能是异组（如 8条 被当成 发财），不限制同花色
                old = str(weak.get("tile") or "")
                weak["tile"] = t2
                weak["conf"] = round(c2, 3)
                weak["cls_source"] = "v2_dup_second_best"
                changes.append({"row_idx": out.index(weak), "old_tile": old, "new_tile": t2, "top1": t1})
    return out, changes


def new_tile_ok(tile: str, old: str) -> bool:
    """次优候选须为非空、与旧牌名不同且是合法牌组（重复框可能跨组，如 8条/发财）。"""
    return bool(tile) and tile != old and bool(tile_group(tile))
