# -*- coding: utf-8 -*-
"""死牌「漏召回补救」视图层补入准入门（D2-R2，2026-12-25）。

背景（实测漏斗，稀疏缓存 cache_dyn_40_100.pkl）：
    无记忆原始输入行按位置过滤 R = 0.8899
    TableMemory.history_rows()      R = 0.6391（P 0.4895）
    当前生产默认视图（死牌视图 + FP 过滤后） R = 0.6514（P 0.7717）
即真牌大量被 `TableMemory` 自身的 `_history()/_chain()/副本上限/位置去重/挂起` 逻辑挡在账本外，
这正是用户所说「第 2 张之后打得快就识别不出、第 3 张起半天不出来」的核心来源。

本模块只做一件事：**在视图出口，把被「冤枉」漏掉的真牌轨迹按证据门槛补回来**。

设计约束（写死在代码里，违反其中任何一条就会重演上一轮 sticky 的失败）：
  1. 纯函数：不接触 `TableMemory` 实例、不改任何源码、不修改传入对象（一律浅拷贝）。
  2. 只补不删不改名：`view_rows` 里已有的条目原样保留（顺序、牌名都不动），补入项一律**追加尾部**，
     因此本模块自身不会引入新的顺序逆序（order_inversions 增量恒为 0）。
  3. 位置不重复：候选框中心与任一已有行（含本帧已补入的）中心距 ≤ `dedup_px` 直接放弃。
  4. 遵守 4 张副本硬约束：补入后同一牌名总数不超过 `copies_limit`。
  5. 证据门槛：牌名非空非 `?`、`hits ≥ min_hits`、票占比 `share ≥ min_share`、
     置信 `max(class_conf, det_conf, conf) ≥ min_conf`、连续漏检 `misses ≤ max_misses`、
     可选「最后一次观测距今 ≤ max_age_s」；身份可疑（`claimed/hidden/retracted/predeal/副露候补`）
     默认一律不补（可用 `allow_*` 显式放开做实验，但默认关）。
  6. 用户行最高优先：候选里 `user_fixed=True` 的行本来就应在视图里，这里不重复补、也不覆盖它。
  7. `enabled=False` 原样返回 `view_rows` 的浅拷贝（一键回退，零副作用）。
  8. 不写死「时间戳/帧号/坐标 → 牌名」；所有判定只用几何、票数、置信度、帧数与时间差。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

__all__ = ["recover_missing_dead_rows", "infer_gate"]

_TENTATIVE = "tentative"


def _center(box: Any) -> tuple[float, float] | None:
    try:
        if box is None or len(box) < 4:
            return None
        return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)
    except (TypeError, ValueError):
        return None


def infer_gate(c: Mapping[str, Any]) -> str:
    """把内部轨迹的字段翻译成漏口编号（调用方也可直接给候选打 `gate` 字段，优先用它）。"""
    if c.get("gate"):
        return str(c["gate"])
    if c.get("claimed") or c.get("hidden") or c.get("retracted"):
        return "h_flag"
    if c.get("pending_association"):
        return "c_pending"
    if c.get("predeal"):
        return "e_predeal"
    if c.get("meld_id") is not None or str(c.get("zone_source") or "") == "meld_zone":
        return "d_meld"
    if (not c.get("in_history")) or (not c.get("confirmed")) or str(c.get("state") or "") == _TENTATIVE:
        return "b_unconfirmed"
    if c.get("copies_drop"):
        return "g_copies"
    if c.get("dedup_drop"):
        return "f_dedup"
    if c.get("in_hr") and not c.get("in_view"):
        return "i_view"
    if c.get("in_view"):
        return "in_view"
    return "y_other"


def _tile_of(c: Mapping[str, Any]) -> str:
    return str(c.get("tile") or c.get("label") or "")


def _conf_of(c: Mapping[str, Any]) -> float:
    """牌名证据置信：**优先分类置信**（补进来的是一张要长期挂在牌河里的死牌，牌名必须可信），
    分类置信缺失（<=0）时才退回检测置信、再退回通用 conf。
    不用 max()，否则低分类置信会被高检测置信掩盖。"""
    for k in ("class_conf", "det_conf", "conf"):
        try:
            v = float(c.get(k) or 0.0)
        except (TypeError, ValueError):
            continue
        if v > 0.0:
            return v
    return 0.0


def recover_missing_dead_rows(
    view_rows: Sequence[Mapping[str, Any]],
    mem_candidates: Sequence[Mapping[str, Any]],
    *,
    enabled: bool = True,
    allow_gates: Sequence[str] = ("b_unconfirmed", "c_pending", "f_dedup", "g_copies", "i_view"),
    min_hits: int = 2,
    min_share: float = 0.6,
    min_conf: float = 0.5,
    max_misses: int = 6,
    max_age_s: float | None = None,
    dedup_px: float = 45.0,
    copies_limit: int = 4,
    now_t: float | None = None,
    allow_predeal: bool = False,
    allow_meld: bool = False,
    mark_key: str = "rescued",
) -> list[dict[str, Any]]:
    """把被冤枉漏掉的真牌轨迹补进视图输出（只追加、不删除、不改名）。

    参数
    ----
    view_rows
        当前视图链输出的行（生产 `table_history`），元素至少含 `tile/box`，可含 `track_id/seq`。
    mem_candidates
        由调用方从 memory 内部轨迹整理的候选 dict，字段见模块 docstring 与设计约束；
        至少要能定身份（`track_id`）与位置（`box`），并带 `hits/share/置信/misses/状态` 等证据。
    其余为门槛参数；默认值即离线网格推荐配置（见 report_d2_recall_rescue.md）。

    返回
    ----
    新列表：`view_rows` 的浅拷贝（顺序不变）+ 追加在尾部的补入行（带 `rescued=True` 与 `rescue_gate`）。
    """
    out: list[dict[str, Any]] = [dict(r) for r in (view_rows or ())]
    if not enabled:
        return out

    occupied: list[tuple[float, float]] = []
    for r in out:
        c = _center(r.get("box"))
        if c is not None:
            occupied.append(c)
    tile_count: dict[str, int] = {}
    for r in out:
        t = str(r.get("tile") or "")
        if t and t != "?":
            tile_count[t] = tile_count.get(t, 0) + 1

    gates = set(allow_gates or ())
    if not gates:
        return out

    # 候选排序：证据强（hits 多、share 高、刚观测过）的先补，保证同位置竞争时留下最可信的一条
    def _rank(c: Mapping[str, Any]) -> tuple:
        try:
            last = float(c.get("last_t") if c.get("last_t") is not None else c.get("first_t") or 0.0)
        except (TypeError, ValueError):
            last = 0.0
        return (-int(c.get("hits") or 0), -float(c.get("share") or 0.0), -last)

    for c in sorted(mem_candidates or (), key=_rank):
        if not isinstance(c, Mapping):
            continue
        tile = _tile_of(c)
        if not tile or tile == "?":
            continue
        if c.get("user_fixed"):
            continue                                  # 用户行由视图链自己负责，不在此重复补
        if c.get("claimed") or c.get("hidden") or c.get("retracted"):
            continue                                  # 已被认领/忽略/撤销：不复活
        gate = infer_gate(c)
        if gate not in gates:
            continue
        if gate == "e_predeal" and not allow_predeal:
            continue
        if gate == "d_meld" and not allow_meld:
            continue
        try:
            hits = int(c.get("hits") or 0)
            misses = int(c.get("misses") or 0)
            share = float(c.get("share") or 0.0)
            conf = _conf_of(c)
        except (TypeError, ValueError):
            continue
        if hits < int(min_hits) or share < float(min_share):
            continue
        if conf < float(min_conf):
            continue
        if misses > int(max_misses):
            continue
        box = c.get("box")
        cc = _center(box)
        if cc is None:
            continue
        if max_age_s is not None and now_t is not None:
            try:
                last = float(c.get("last_t") if c.get("last_t") is not None else c.get("first_t") or now_t)
            except (TypeError, ValueError):
                last = now_t
            if float(now_t) - last > float(max_age_s):
                continue                              # 太久没再观测到，不硬拉回牌河
        if any(abs(cc[0] - p[0]) <= dedup_px and abs(cc[1] - p[1]) <= dedup_px for p in occupied):
            continue                                  # 该位置已有行（含本帧刚补入的）→ 绝不重复
        if tile_count.get(tile, 0) >= int(copies_limit):
            continue                                  # 4 张副本硬约束
        row = {
            "tile": tile,
            "box": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
            "track_id": c.get("track_id"),
            "seq": c.get("seq"),
            "first_t": c.get("first_t"),
            mark_key: True,
            "rescue_gate": gate,
        }
        out.append(row)
        occupied.append(cc)
        tile_count[tile] = tile_count.get(tile, 0) + 1
    return out
