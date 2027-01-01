# -*- coding: utf-8 -*-
"""DS 修复轮 R3：矩阵 #14 undo/event_delete 处置用例。

选型：方案 3+（维持现状 hand_lock 不回滚 + 默认关门控的 v2 tracker 同步 reset）。
量化依据（outputs/handoff_1400/DS/r3_undo_quant.py）：
- undo discard：v2 视图比 hand_lock 多一张 → 下一帧产 1 条假 draw，worker apply_draw
  把 hand_lock 补回（1 帧收敛），假 draw 不进 hand_discard 锚（只吃 discard）——危害有界；
- undo draw：v2 current 多一张 undo 前加的牌 → 下一帧 confirming/occlusion 拖延链
  （≥1.2s state_reset 断档）或凑满 confirm 产假 discard 污染 hand 锚——真风险；
- reset 后（开关开）：undo draw 场景 v2 立即对齐 hand_lock，下一帧直接 stable（无拖延无假锚）。

口径：undo 事件删除的是 doc.events（牌局事件面），hand_lock 张数不回滚是维持现状语义；
本用例验证的是"undo 后证据链 v2 tracker 的对齐行为"（开/关两态），不改 hand_lock 语义。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.tm_hand_lock import HandLock
from mahjong.live_hand_evidence import HandEvidenceTracker

HAND14 = ["1筒", "2筒", "3筒", "4筒", "5筒", "6筒", "7筒", "8筒", "9筒",
          "1万", "2万", "3万", "北风"]

FLAG = "MAHJONG_HAND_V2_UNDO_SYNC"


def _rows(tiles):
    return [{"tile": t, "box": [100.0 + 50.0 * i, 600.0, 150.0 + 50.0 * i, 670.0],
             "conf": 0.9} for i, t in enumerate(tiles)]


def _stable(tr: HandEvidenceTracker, t0: float = 10.0, n: int = 5) -> None:
    for k in range(n):
        tr.update(t0 + k * 0.3, _rows(HAND14), observe=True, frame_h=720.0)


@pytest.fixture()
def flag_on(monkeypatch):
    monkeypatch.setenv(FLAG, "1")


@pytest.fixture()
def flag_off(monkeypatch):
    monkeypatch.setenv(FLAG, "0")


def _undo_sync(record_like, player: str, action: str) -> None:
    """与生产 _undo_sync_trackers 同款动作（route 内联逻辑的单元级重演）。

    经 mahjong.live_routes（facade）导入触发循环初始化，故先 import live_server
    解开依赖链再取子模块符号——与 tests/test_ds_f3_route_integration.py 同款绕法。
    """
    import mahjong.live_server  # noqa: F401  先初始化依赖链
    from mahjong import live_routes_post_events as PE
    PE._undo_sync_trackers(record_like, player, action)


class _RecordLike:
    """最小 record 替身：hand_lock / hand_tracker 两字段。"""

    def __init__(self, hl: HandLock, ht: HandEvidenceTracker):
        self.hand_lock = hl
        self.hand_tracker = ht


def test_undo_draw_off_keeps_old_behavior():
    """默认关：undo 本家 draw 后 v2 不 reset——下一帧进入 confirming/occlusion 拖延链（旧行为）。"""
    hl, tr = HandLock(), HandEvidenceTracker()
    hl.reset(HAND14, locked=True)
    _stable(tr)
    # HUD 录入 draw（缺口 C/D 同款，开关开）→ 三载体对齐 14 张
    hl.apply_draw(22.0, "8万")
    tr.reset(hl.tiles)
    assert len(hl.tiles) == 14 and len(tr.current) == 14
    # undo draw：事件删除；开关关 → _undo_sync_trackers no-op（v2 仍 14 张）
    rec = _RecordLike(hl, tr)
    _undo_sync(rec, "我", "draw")
    assert len(tr.current) == 14, "默认关时 v2 不得被 undo 同步动作改动"
    # 下一帧看到真实 13 张（8万 不在）：v2 走非稳定路径（旧行为：confirming/state_reset 链）
    r = tr.update(23.0, _rows(HAND14), observe=True, frame_h=720.0)
    assert r.get("reason") != "stable", "默认关：视图差未对齐，应进非稳定拖延链"
    # 旧行为下该场景最终 state_reset（本例 13 张 vs full_n=14 不产假 discard，但断档 ≥1.2s）


def test_undo_draw_on_resets_tracker(flag_on):
    """开关开：undo 本家 draw 后 v2 reset 到 hand_lock 当前视图——下一帧直接收敛。"""
    hl, tr = HandLock(), HandEvidenceTracker()
    hl.reset(HAND14, locked=True)
    _stable(tr)
    hl.apply_draw(22.0, "8万")
    tr.reset(hl.tiles)
    # undo draw：hand_lock 回滚一张（生产语义：undo 的就是刚录的 draw；此处手工回滚模拟
    # "undo 后用户已手动改牌/或 worker 已收敛后的 hand_lock 现状"），v2 由钩子同步
    hl.tiles.remove("8万")
    rec = _RecordLike(hl, tr)
    _undo_sync(rec, "我", "draw")
    assert len(tr.current) == 13, "开关开：v2 应 reset 到 hand_lock 当前视图"
    assert set(tr.current) == set(hl.tiles)
    # reset 清了 v2 状态：下一帧 13 张需重新凑基线（12>=min_hand=10 可 init）
    r = tr.update(23.0, _rows(HAND14), observe=True, frame_h=720.0)
    assert r.get("reason") in ("stable", "init"), (
        "开关开：undo draw 后下一帧直接收敛（无 confirming 拖延链、无假 discard）")
    assert not r.get("discard"), "不得产出假 discard（discard 才进 hand 锚）"


def test_undo_discard_on_resets_tracker(flag_on):
    """开关开：undo 本家 discard 后 v2 reset——消除假 draw 残留的 confirming 拖延。"""
    hl, tr = HandLock(), HandEvidenceTracker()
    hl.reset(HAND14, locked=True)
    _stable(tr)
    # HUD 录入 discard 北风（hand_lock 13→12，v2 同步）
    hl.apply_discard(12.0, "北风")
    tr.reset(hl.tiles)
    # undo discard：doc 事件删除，hand_lock 维持 12 张（现状语义：不回滚）
    rec = _RecordLike(hl, tr)
    _undo_sync(rec, "我", "discard")
    assert len(tr.current) == 12 and set(tr.current) == set(hl.tiles)
    # v2 与 hand_lock 一致：下一帧真实 13 张（北风还在手里）→ v2 假 draw 一条（有界危害，
    # worker apply_draw 后 hand_lock 回到 13 = 真实，收敛）
    r = tr.update(13.0, _rows(HAND14), observe=True, frame_h=720.0)
    assert r.get("added") == ["北风"], "undo discard 后假 draw（北风回补）是有界危害，方向固定"
    assert not r.get("discard"), "不得产出假 discard（discard 才进 hand 锚）"


def test_undo_non_own_hand_is_noop():
    """非本家事件（下家/对家/上家）或非 discard/draw 动作：undo 同步 no-op（两态一致）。"""
    hl, tr = HandLock(), HandEvidenceTracker()
    hl.reset(HAND14, locked=True)
    _stable(tr)
    view_before = list(tr.current)
    for player, action in [("下家", "discard"), ("对家", "peng"), ("我", "peng"), ("", "discard")]:
        rec = _RecordLike(hl, tr)
        _undo_sync(rec, player, action)
        assert len(tr.current) == len(view_before), f"{player}/{action} 不得触发 reset"


def test_undo_sync_no_hand_lock_rollback(flag_on):
    """方案边界：_undo_sync_trackers 永不回滚 hand_lock（维持现状语义，盲回滚破坏后续状态）。"""
    hl, tr = HandLock(), HandEvidenceTracker()
    hl.reset(HAND14, locked=True)
    _stable(tr)
    tiles_before = list(hl.tiles)
    rec = _RecordLike(hl, tr)
    _undo_sync(rec, "我", "discard")
    assert hl.tiles == tiles_before, "hand_lock 必须维持现状（方案 3+ 边界）"
    assert hl.locked
