# -*- coding: utf-8 -*-
"""RT 第十二轮：MAHJONG_OCCLUDED_KEEP（双冻结 occluded 行视图保留）单测。

原 ``filter_dead_history_rows`` 被 DEAD_arch AST 守卫逐字钉死，候选用独立新函数
``filter_dead_history_rows_keep``（任务书"或新函数包装"路径）+ live_server 模块绑定
按 worker 线程 TLS 分流。

覆盖口径：
  1. 原函数逐字原行为（守卫补一层行为冒烟）；
  2. keep 函数：双冻结行（track_state=='occluded' 且 locked 且 settled 且有名）保留且带
     occluded_kept=True；非冻结 occluded（未 locked / 未 settled）仍隐藏；无名仍隐藏；
  3. TLS 分流：_install_occluded_keep 后本 worker 线程走 keep、其他线程/关闭后走原函数；
  4. 传入行对象不被修改（纯视图出口，返回新列表浅拷贝）。
"""
from __future__ import annotations

import threading

import pytest

from mahjong.dead_ledger import (
    _install_occluded_keep, filter_dead_history_rows, filter_dead_history_rows_keep,
)


def _frozen(tile: str = "5万") -> dict:
    return {"tile": tile, "box": [100.0, 100.0, 140.0, 130.0],
            "track_state": "occluded", "locked": True, "settled": True}


def _rows() -> list[dict]:
    return [
        _frozen("5万"),
        {"tile": "?", "box": [200.0, 100.0, 240.0, 130.0],
         "track_state": "occluded", "locked": True, "settled": True},
        {"tile": "7条", "box": [300.0, 100.0, 340.0, 130.0],
         "track_state": "occluded", "locked": False, "settled": False},
        {"tile": "", "box": [350.0, 100.0, 390.0, 130.0],
         "track_state": "occluded", "locked": True, "settled": True},
        {"tile": "9筒", "box": [400.0, 100.0, 440.0, 130.0],
         "track_state": "active", "locked": True, "settled": True},
    ]


# ---------------------------------------------------------------- 原函数（守卫钉死）
def test_original_default_behavior_unchanged():
    out = filter_dead_history_rows(_rows(), hide_occluded=True)
    assert [r["tile"] for r in out] == ["9筒"]
    assert all("occluded_kept" not in r for r in out)


def test_original_signature_has_no_keep_param():
    import inspect
    params = list(inspect.signature(filter_dead_history_rows).parameters)
    assert params == ["hist_rows", "hide_occluded", "hide_unnamed"]


# ---------------------------------------------------------------- keep 函数
def test_frozen_occluded_kept_with_flag():
    out = filter_dead_history_rows_keep(_rows(), hide_occluded=True)
    tiles = [r["tile"] for r in out]
    assert tiles == ["5万", "9筒"]           # 双冻结 5万 保留，无名/?/非冻结仍隐藏
    kept = next(r for r in out if r["tile"] == "5万")
    assert kept["occluded_kept"] is True
    active = next(r for r in out if r["tile"] == "9筒")
    assert "occluded_kept" not in active     # 非 occluded 行不加标记


def test_unfrozen_occluded_still_hidden():
    out = filter_dead_history_rows_keep(_rows(), hide_occluded=True)
    assert "7条" not in [r["tile"] for r in out]


def test_unnamed_frozen_still_hidden():
    out = filter_dead_history_rows_keep(_rows(), hide_occluded=True)
    assert "?" not in [r["tile"] for r in out] and "" not in [r["tile"] for r in out]


def test_hide_occluded_false_original_semantics():
    # hide_occluded=False：occluded 行本来就不隐藏，keep 函数也不加标记；''/'?' 仍被 hide_unnamed 隐藏
    out = filter_dead_history_rows_keep(_rows(), hide_occluded=False)
    assert len(out) == 3
    assert all("occluded_kept" not in r for r in out)
    out2 = filter_dead_history_rows_keep(_rows(), hide_occluded=False, hide_unnamed=False)
    assert len(out2) == 5
    assert all("occluded_kept" not in r for r in out2)


# ---------------------------------------------------------------- TLS 分流
def test_tls_install_routes_same_thread_only():
    import mahjong.live_server as LS
    orig = LS.__dict__.get("_occluded_keep_orig") or LS.filter_dead_history_rows
    _install_occluded_keep(enabled=True)
    try:
        assert LS.filter_dead_history_rows is not orig      # 模块绑定已替换
        out = LS.filter_dead_history_rows(_rows(), hide_occluded=True)   # 生产语义：经 live_server 门面
        assert [r["tile"] for r in out] == ["5万", "9筒"]   # 本线程 TLS 生效
        other: dict[str, list[str]] = {}
        t = threading.Thread(target=lambda: other.setdefault(
            "tiles", [r["tile"] for r in LS.filter_dead_history_rows(_rows(), hide_occluded=True)]))
        t.start()
        t.join()
        assert other["tiles"] == ["9筒"]                    # 其他线程不受影响（逐字原行为）
    finally:
        _install_occluded_keep(enabled=False)
        import mahjong.live_server as LS2
        assert LS2.filter_dead_history_rows is orig         # 关闭后还原绑定（守卫身份不变）
    assert [r["tile"] for r in LS.filter_dead_history_rows(_rows(), hide_occluded=True)] == ["9筒"]


def test_tls_off_returns_original():
    _install_occluded_keep(enabled=False)
    out = filter_dead_history_rows(_rows(), hide_occluded=True)
    assert [r["tile"] for r in out] == ["9筒"]


# ---------------------------------------------------------------- 纯视图出口
def test_input_rows_not_mutated():
    rows = _rows()
    snapshot = [dict(r) for r in rows]
    filter_dead_history_rows_keep(rows, hide_occluded=True)
    assert rows == snapshot
    assert all("occluded_kept" not in r for r in rows)


def test_malformed_rows_pass_through_safely():
    assert filter_dead_history_rows_keep([None, {"tile": "9筒"}], hide_occluded=True) == [
        {"tile": "9筒"}]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
