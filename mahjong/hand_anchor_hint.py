# -*- coding: utf-8 -*-
"""hand 出牌锚归属解耦（主线第十五轮审阅通过，方案①）。

背景
----
live_server.py:1051 现状把 hand_discard 当“牌名提示”默认关（MAHJONG_HAND_DISCARD_LABEL_HINT=0），
连带把归属证据一起短路：`_hand_hint` 永不设 → `zone_source` 永不为 "hand" → hand 强锚 0 触发
（离线 A/B：归属锚全注入后稠密 0.571→0.689、稀疏 0.500→0.756，槽率仅 4.9%/8.3%）。

方案①（本模块，按审阅裁决执行）
--------------------------------
- **归属常开**：live_server 始终把 `hs.get("discard")` 喂给 TableMemory.update 的 hand_discard，
  触发 `_hand_hint` → `_hint_active` → hand 强锚（_anchored/_turn_certain/_next_turn 重锚），
  与牌名开关无关。
- **牌名门控**：新增开关 MAHJONG_HAND_LABEL_HINT（默认 0）只门控“用 discard 牌名改写/锚定牌名”
  的部分——即 table_memory.py:552-556 的 label 写入。默认关时**归属照喂，牌名不写**（铁律：不剧透）。

为什么用实例级包装而不是改 table_memory.py
-------------------------------------------
`update`/`_decide` 是 AST 守卫钉死的方法体（test_table_arch_guards.py STAY），不能改。
本模块用**实例级包装 memory.update**：传入的 hand_discard 照常触发归属强锚；
enabled=False 时在 update 返回后**回滚 label_source=="hand" 的 label 写入**（牌名抹掉、归属保留）。
- 归属保留：`_decide` 已写 `tr.zone_source="hand"`、`tr.ev_hand=True`、`_anchored=True`、重锚轮转计数；
- 牌名不剧透：label 回滚为 None，牌名仍走正常识别锁名，绝不在未翻亮时提前写牌名。

用法
----
    from mahjong.hand_anchor_hint import install_hand_anchor_hint
    install_hand_anchor_hint(memory, enabled=_env_flag("MAHJONG_HAND_LABEL_HINT", "0"))

注意
----
- 幂等：同一实例重复安装只包装一次（挂 `_hand_anchor_hint_installed` 标记）。
- 只回滚 label_source=="hand" 的轨迹（该来源只由 table_memory.py:555 的 discard 提示写入，
  正常识别写 "det"/"cls"/"refresh" 等，不会被误伤）。
- 不改任何判定语义；零副作用；默认关闭时与旧行为逐帧等价（只是 discard 归属喂锚被打开）。
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence


def install_hand_anchor_hint(
    memory: Any,
    *,
    enabled: bool,
) -> Any:
    """安装 hand 出牌锚归属解耦包装到 TableMemory 实例。

    ``enabled=True``：discard 牌名可写（等价旧 MAHJONG_HAND_DISCARD_LABEL_HINT=1 的牌名提示行为）。
    ``enabled=False``（默认）：归属照喂，牌名回滚（无剧透）。

    返回 memory（幂等）。不改类定义，只覆盖实例 update 属性。
    """
    if getattr(memory, "_hand_anchor_hint_installed", False):
        return memory
    memory._hand_anchor_hint_installed = True
    memory._hand_anchor_hint_enabled = bool(enabled)
    orig_update = memory.update

    def _update(
        t: float,
        rows: Sequence[Mapping[str, Any]],
        *,
        motion: Any = None,
        fast: bool = False,
        hand_tiles: Sequence[str] = (),
        hand_discard: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        out = orig_update(
            t, rows, motion=motion, fast=fast,
            hand_tiles=hand_tiles, hand_discard=hand_discard,
        )
        if not memory._hand_anchor_hint_enabled:
            # discard 归属已喂锚（_hint_active/强锚），但牌名不许剧透：
            # 回滚由 discard 提示写入的 label（label_source=="hand" 是 discard 提示专属来源，
            # 正常识别写 det/cls/refresh 等，不误伤）。注意 _decide 会在"确认帧"消费上帧的
            # _hand_hint 写 label（此时 hand_discard 参数可能已是 None），因此必须无条件扫全量；
            # 回滚后重建返回值（update 返回的 rows 快照在 orig_update 内已生成，含旧 label）。
            for tr in list(getattr(memory, "_tracks", {}).values()) + list(getattr(memory, "_gone", []) or []):
                if getattr(tr, "label_source", "") == "hand":
                    tr.label = None
                    tr.label_source = ""
            try:
                out = memory.rows()
            except Exception:
                pass
        return out

    memory.update = _update
    return memory
