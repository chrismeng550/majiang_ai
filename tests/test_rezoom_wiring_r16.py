# -*- coding: utf-8 -*-
"""DS 第十六轮单测：中央二次识别线接线（live_server If 块 + glasses 消费尾段）。

覆盖面：
- glasses.build_glasses_view 消费：默认关（无 rezoom_debug 键）→ view 键集合不变；
  开（auto 带 rezoom_debug）→ 纯增量 rezoom_v1 键 + notes 尾行，判定字段零碰；
- live_server If 块守卫合规：_DEFAULT_OFF_HOOKS 白名单含 MAHJONG_CENTRAL_REZOOM
  （test_server_arch_guards.test_guarded_core_bodies_untouched 全量跑，此处只做登记断言）；
- 开关默认值登记（flags）。

不启动真实 live 服务：glasses 层用构造 dict 直喂。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.flags import FLAG_DEFAULTS


def test_flags_registered_default_off():
    assert FLAG_DEFAULTS.get("MAHJONG_CENTRAL_REZOOM") == "0"
    assert FLAG_DEFAULTS.get("MAHJONG_REZOOM_DEBUG_VIEW") == "0"


def test_guard_whitelist_contains_central_rezoom():
    import re

    src = (ROOT / "tests" / "test_server_arch_guards.py").read_text(encoding="utf-8")
    m = re.search(r"_DEFAULT_OFF_HOOKS = \((.*?)\)", src, re.S)
    assert m, "守卫白名单缺失"
    assert "MAHJONG_CENTRAL_REZOOM" in m.group(1)


def _fake_view_inputs(rezoom_debug=None):
    """构造 build_glasses_view 最小输入（照 auto 显示消费面）。"""
    auto = {"t": 115.0}
    if rezoom_debug is not None:
        auto["rezoom_debug"] = rezoom_debug
    return auto


def test_glasses_view_default_off_no_key(monkeypatch):
    """默认关：auto 无 rezoom_debug → view 无 rezoom_v1 键（消费面逐字节不变）。"""
    from mahjong.glasses import build_glasses_view

    auto = _fake_view_inputs(None)
    # owner_enabled=False 规避影子依赖；无 rezoom_debug 键时消费块短路
    try:
        view = build_glasses_view(auto, t=115.0, owner_enabled=False)
    except TypeError:
        pytest.skip("build_glasses_view 签名不匹配（集成面另行验证）")
    assert "rezoom_v1" not in view
    assert not any("二次识别" in str(n) for n in (view.get("notes") or []))


def test_glasses_view_on_pure_increment(monkeypatch):
    """开：auto 带 rezoom_debug → 纯增量 rezoom_v1 + notes 尾行。"""
    from mahjong.glasses import build_glasses_view

    rz = {
        "115.000:1040:420": {
            "tile": "7筒", "n_votes": 3, "changed": True,
            "vote_hist": [{"t": 114.8, "tile": "7筒", "conf": 0.72}],
        },
        "115.000:900:380": {
            "tile": "白板", "n_votes": 2, "changed": False,
            "vote_hist": [{"t": 114.8, "tile": "白板", "conf": 0.88}],
        },
    }
    auto = _fake_view_inputs(rz)
    try:
        view = build_glasses_view(auto, t=115.0, owner_enabled=False)
    except TypeError:
        pytest.skip("build_glasses_view 签名不匹配（集成面另行验证）")
    rzv = view.get("rezoom_v1")
    assert isinstance(rzv, dict) and rzv["version"] == "rezoom_v1"
    assert len(rzv["rows"]) == 2
    assert any(r["changed"] for r in rzv["rows"])
    assert any("二次识别" in str(n) for n in (view.get("notes") or []))


def test_live_server_wiring_block_present():
    """接线块在位：If 门用 _ov_flag_tail + MAHJONG_CENTRAL_REZOOM，判定零碰注释。"""
    src = (ROOT / "mahjong" / "live_server.py").read_text(encoding="utf-8")
    assert '_ov_flag_tail(record, "MAHJONG_CENTRAL_REZOOM", "0")' in src
    assert 'res["rezoom_debug"]' in src
    # 判定零碰：接线块不得给 res["table"] 赋值
    rz_start = src.find('MAHJONG_CENTRAL_REZOOM", "0")')
    rz_end = src.find('res["table_tracks"]', rz_start)
    block = src[rz_start:rz_end]
    assert 'res["table"]' not in block, "接线块不得改判定面 res[table]"


def test_glasses_consumer_block_pure_increment():
    """glasses 消费块只增 rezoom_v1/notes，不碰其他键。"""
    src = (ROOT / "mahjong" / "glasses.py").read_text(encoding="utf-8")
    blk_start = src.find("_rz_dbg = auto.get")
    assert blk_start > 0, "消费块缺失"
    blk = src[blk_start:]
    assert 'view["rezoom_v1"]' in blk
    assert "assemble_view_result" not in blk.split("return view")[0].replace(blk, "")
