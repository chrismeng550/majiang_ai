# -*- coding: utf-8 -*-
"""P1 关联参数候选纯函数合成单测（不读缓存/GT/模型，默认关零副作用）。"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "outputs" / "mainline_1228"))

import P1_assoc_candidate as C  # noqa: E402


def test_default_disabled_returns_empty():
    assert C.make_assoc_overrides(occlude_after=2, assoc_margin=0.1, lock_min_hits=3) == {}
    assert C.candidate_from_profile("occl2_lowfps") == {}
    assert C.candidate_from_profile("off", enabled=True) == {}


def test_make_assoc_overrides_values_and_validation():
    ov = C.make_assoc_overrides(occlude_after=3, assoc_margin=0.15, lock_min_hits=2, enabled=True)
    assert ov == {"occlude_after": 3, "assoc_margin": 0.15, "lock_min_hits": 2}
    assert isinstance(ov["occlude_after"], int)
    assert isinstance(ov["assoc_margin"], float)
    with pytest.raises(ValueError):
        C.make_assoc_overrides(occlude_after=0, enabled=True)
    with pytest.raises(ValueError):
        C.make_assoc_overrides(assoc_margin=-0.1, enabled=True)
    with pytest.raises(KeyError):
        C.candidate_from_profile("not_a_profile", enabled=True)


def test_apply_overrides_noop_by_default_and_instance_only():
    mem = SimpleNamespace(occlude_after=4, assoc_margin=0.2, lock_min_hits=2, label="5万")
    # 默认不开启：实例属性完全不变
    out = C.apply_assoc_overrides(mem, {"occlude_after": 2}, enabled=False)
    assert out is mem
    assert mem.occlude_after == 4
    # enabled=True：只改实例，不影响新建的另一个实例
    mem2 = SimpleNamespace(occlude_after=4, assoc_margin=0.2)
    C.apply_assoc_overrides(mem, {"occlude_after": 2, "assoc_margin": 0.1}, enabled=True)
    assert mem.occlude_after == 2 and mem.assoc_margin == 0.1
    assert mem2.occlude_after == 4 and mem2.assoc_margin == 0.2
    # 非白名单键拒绝
    with pytest.raises(ValueError):
        C.apply_assoc_overrides(mem, {"label": "9筒"}, enabled=True)
    assert mem.label == "5万"  # 牌名绝不被参数函数改动


def test_profile_copy_is_independent():
    a = C.candidate_from_profile("occl3_lowfps", enabled=True)
    assert a == {"occlude_after": 3}
    a["occlude_after"] = 99
    b = C.candidate_from_profile("occl3_lowfps", enabled=True)
    assert b["occlude_after"] == 3  # 修改返回值不污染模块预设
