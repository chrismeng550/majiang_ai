# -*- coding: utf-8 -*-
"""flags 登记守卫（新1 第四轮方案B，一条守卫；只读断言，零生产语义）。

两条断言：
1. mahjong/ 生产代码消费的 MAHJONG_* 键，未登记 flags.py 且不在豁免清单的
   必须为空（新开关漏登记即红，拦截 RT1710 行丢失类事故）；
2. 豁免清单无腐烂：清单内键不得已登记（冗余项报警），且清单键必须在代码中
   仍有消费（僵尸项报警）。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.check_flags_registry import (  # noqa: E402
    LEGACY_BOOL_EXEMPT,
    PARAM_EXEMPT,
    PLACEHOLDER_EXEMPT,
    RESERVED_FLAGS,
    _consumed_keys,
    _registered_keys,
    check,
)


def test_no_unregistered_switch_keys():
    """消费键必须全部已登记或在豁免清单内（新开关漏登记即 FAIL）。"""
    result = check()
    assert result["ok"], (
        f"未登记开关: {result['violations']}；僵尸登记键: {result['zombies_unclassified']}——"
        f"按纪律先登记 mahjong/flags.py（只加自己行+git diff 存证）再交付")
    # 豁免/白名单规模锚定：变更必须显式改本数字并注明理由（防静默扩豁免）
    assert len(PARAM_EXEMPT) == 22, f"参数豁免清单 {len(PARAM_EXEMPT)} != 22，清单变更须评审"
    assert len(LEGACY_BOOL_EXEMPT) == 0, f"历史开关豁免清单 {len(LEGACY_BOOL_EXEMPT)} != 0（第六轮已全部补登记），新增豁免须评审"
    assert len(PLACEHOLDER_EXEMPT) == 0, f"占位白名单 {len(PLACEHOLDER_EXEMPT)} != 0（EVAL×2 已删除），新增占位须评审"
    assert len(RESERVED_FLAGS) == 1, f"预留白名单 {len(RESERVED_FLAGS)} != 1，清单变更须评审"
    # v2 僵尸方向：登记但零消费的键必须全部落在占位/预留白名单内
    assert result["zombies_unclassified"] == [], (
        f"存在未分类僵尸登记键（登记但零消费且不在白名单）: {result['zombies_unclassified']}")


def test_exempt_list_no_rot():
    """豁免清单防腐：不得含已登记键（冗余），且键在代码中仍有消费（非僵尸）。"""
    registered = _registered_keys()
    consumed = _consumed_keys()
    for name, exempt in (("PARAM_EXEMPT", PARAM_EXEMPT), ("LEGACY_BOOL_EXEMPT", LEGACY_BOOL_EXEMPT)):
        for key in exempt:
            assert key not in registered, f"{name} 中 {key} 已登记 flags.py——请从豁免清单移除（冗余）"
            assert key in consumed, f"{name} 中 {key} 在 mahjong/ 已无消费——请从豁免清单移除（僵尸项）"
