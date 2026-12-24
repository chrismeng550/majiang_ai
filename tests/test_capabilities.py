# -*- coding: utf-8 -*-
"""能力/等级权益地基单测：验证按等级开放的权限硬顶与现有 TableMemory 参数兼容。"""
from __future__ import annotations

import inspect
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.capabilities import (  # noqa: E402
    Capability, Tier, build_runtime_config, resolve_tier,
)
from mahjong.table_memory import TableMemory  # noqa: E402


def test_resolve_tier_by_name_level_and_tag():
    assert resolve_tier("intermediate") == Tier.INTERMEDIATE
    assert resolve_tier(user_level=1) == Tier.BASIC
    assert resolve_tier(user_level=2) == Tier.INTERMEDIATE
    assert resolve_tier(user_level=3) == Tier.ADVANCED
    assert resolve_tier(user_tag="admin") == Tier.ADMIN
    assert resolve_tier() == Tier.BASIC   # 缺省保守不越权


def test_basic_tier_has_recognition_hand_and_melds():
    c = build_runtime_config(Tier.BASIC)
    assert c.has(Capability.DYNAMIC_TILES)
    assert c.has(Capability.OWN_HAND)
    assert c.has(Capability.MELDS)
    assert not c.has(Capability.PLAYER_OWNERSHIP)
    assert c.to_table_memory_kwargs()["ownership"] is False


def test_basic_tier_cannot_be_bypassed_by_env_or_ui_request():
    # 初级版用户改环境变量、或模拟点击 HUD 按钮：都不能开启归属
    c_env = build_runtime_config(Tier.BASIC, env={"MAHJONG_OWNER_ENABLED": "1"})
    assert c_env.hud_owner_enabled() is False
    assert c_env.owner_toggle_allowed() is False
    c_btn = build_runtime_config(Tier.BASIC, owner_requested=True, env={})
    assert c_btn.to_table_memory_kwargs()["ownership"] is False


def test_intermediate_tier_entitles_owner_but_respects_user_toggle():
    # 中级版有归属权益，但默认出厂是关（保留现有 HUD 默认关习惯），用户打开后才真正生效
    c_default = build_runtime_config(Tier.INTERMEDIATE, env={})
    assert c_default.has(Capability.PLAYER_OWNERSHIP)
    assert c_default.owner_toggle_allowed() is True
    assert c_default.to_table_memory_kwargs()["ownership"] is False

    c_on = build_runtime_config(Tier.INTERMEDIATE, owner_requested=True, env={})
    assert c_on.hud_owner_enabled() is True
    assert c_on.to_table_memory_kwargs()["ownership"] is True

    # 高级/内部同理
    assert build_runtime_config(Tier.ADMIN, owner_requested=True).to_table_memory_kwargs()["ownership"] is True


def test_bridge_kwargs_exist_in_table_memory_signature():
    params = inspect.signature(TableMemory.__init__).parameters
    for t in Tier:
        kwargs = build_runtime_config(t, owner_requested=True).to_table_memory_kwargs()
        for k in kwargs:
            assert k in params, f"{k} 不在 TableMemory.__init__ 参数中"
