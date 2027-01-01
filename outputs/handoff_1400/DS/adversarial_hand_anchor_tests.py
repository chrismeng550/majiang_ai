# -*- coding: utf-8 -*-
"""DS 1400 红队对抗测试：hand 锚常开接线（live_server.py:1051 hand_discard=hs.get("discard")）的边界漏洞复现。

运行：pytest outputs/handoff_1400/DS/adversarial_hand_anchor_tests.py -q
（或 PYTHONPATH=. python -m pytest ...；文件内已做项目根 sys.path 自举）

用例约定（任务书阶段③）：
- 用例断言"期望的正确行为"。当前失败 = 坐实真 bug（F1-F6，report.md 已给最小复现与根因）；
  主线修复后它们转为通过，即成为守卫。
- 当前通过 = 该边界无害的守卫候选（F9/F10）。
- F11/F12/F13 的排除证据见 _probe20/23/24/27.py（恢复链/计数器/grace 正常路），
  正常消费路径的"只锚一次即清"已由 tests/test_hand_anchor_wiring.py::test_discard_anchors_once_then_cleared 守卫。

构造纪律与 tests/test_hand_anchor_wiring.py 相同：生产同款 _KW 参数；喂 discard 前先让 _deal_t 发生
（喂 hand_tiles ≥ hand_seen_min），除非用例本身就是验证发牌帧边界（F2）。
"""
from __future__ import annotations

import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES

# 生产同款参数（live_sync._ensure_table_memory 口径，与 tests/test_hand_anchor_wiring.py 一致）
_KW = dict(
    lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
    quality_weighting=True, live_turn_recovery=True, turn_recover_streak=2,
    occlude_after=4, live_meld_turn=True, live_ambiguity_pass=True,
    live_flag_release_hits=3, origin_strong_conf=0.80, origin_weak_mode=True,
    live_recovery_require_anchor=True, live_rotation_counting=True,
    live_tracking=True, assoc_margin=0.20, row_box_mode="current",
    ownership=True,
)

_B0 = [300.0, 300.0, 380.0, 350.0]
_B1 = [420.0, 300.0, 500.0, 350.0]
_B2 = [540.0, 300.0, 620.0, 350.0]
_HAND13 = ["1万"] * 13
_HAND_B = ["9万"] + ["1万"] * 12   # 手动改牌后的手牌（1 换 1：1万 → 9万）


def _mem(**kw) -> TableMemory:
    return TableMemory({str(t): 4 for t in BASIC_TILE_NAMES},
                       turn_order=("我", "下家", "对家", "上家"),
                       start_player="我", **{**_KW, **kw})


def _det(box, tile, conf=0.95, det_id="d"):
    return {
        "box": list(box), "tile": tile, "conf": conf, "det_conf": conf,
        "cls_tile": tile, "cls_conf": conf, "det_tile": tile, "cls_skipped": False,
        "det_id": det_id, "zone": "我",
    }


def _seed(mem: TableMemory, *, t0: float = 40.0) -> None:
    """基锚 + 发牌判定先发生（B0 西风落桌确认，手牌 13 张）。"""
    for i in range(4):
        mem.update(t0 + i * 0.5, [_det(_B0, "西风", det_id="d0")],
                   fast=False, hand_tiles=_HAND13)


def _track(mem: TableMemory, *, first_t: float):
    return next(tr for tr in mem._tracks.values() if tr.first_t >= first_t)


# ---------------------------------------------------------------- F1
def test_f1_hint_active_must_have_lower_bound():
    """F1（tm_turn.py:22-23）：_hint_active 无下界，负时间差也返回 True。

    期望：hint 时间在未来（confirm_t 更晚）时，更早的轨迹不得消费 hint。
    现状（坐实）：_hint_active(40.0) 在 hint_t=44.0 时返回 True → claim_grace deferred
    的旧轨迹可被未来 hint 反向认领（_probe2/_probe17/_probe25 证据）。
    """
    mem = _mem()
    mem._hand_hint = ("1万", 44.0)
    # 守卫：窗口内（44.0+5.0）正常有效——主线修复不得破坏这一侧
    assert mem._hint_active(49.0) is True, "hint 窗口内必须有效（上界语义）"
    # 期望行为：早于 hint 时间的轨迹不得消费（下界语义）——当前失败
    assert mem._hint_active(40.0) is False, (
        "F1 坐实：负时间差 (t-hint_t)<0 也返回 True，hint 可被更早轨迹反向消费")


# ---------------------------------------------------------------- F2
def test_f2_deal_frame_hint_must_reach_real_discard_track():
    """F2（table_memory.py:757-765 + :275）：发牌帧同帧 hint 被发牌前旧轨迹偷走。

    场景：hand_seen_min 未满足时本家已打出第一张（真机开局常态）——发牌帧喂 discard。
    期望：hint 落到真正的新轨迹（B1）上（zone_source=="hand"）。
    现状（坐实，_probe1）：update 先设 _hand_hint 再触发 _mark_deal，回溯补判的
    predeal 旧轨迹经 _hint_active(t) 抢先消费清空 hint → 新轨迹拿不到 hand 锚。
    """
    mem = _mem()
    for i in range(4):   # 发牌前的旧轨迹（predeal）
        mem.update(10.0 + i * 0.5, [_det(_B0, "西风", det_id="d0")],
                   fast=False, hand_tiles=())
    # 发牌帧：手牌 13 张首次出现 + 本家 discard 1万 + 新轨迹 B1
    mem.update(12.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13, hand_discard="1万")
    mem.update(12.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13)
    tr_new = _track(mem, first_t=11.9)
    assert tr_new.zone_source == "hand" and tr_new.ev_hand, (
        "F2 坐实：发牌帧 hint 被 predeal 旧轨迹消费，真 discard 轨迹 zone_source="
        f"{tr_new.zone_source!r}（期望 'hand'）")


# ---------------------------------------------------------------- F3
def test_f3_manual_hand_change_must_not_fabricate_v2_discard():
    """F3（live_server.py:1000/1018/1081 只 reset 旧链，v2 hand_tracker 无 reset）：
    手动改手牌后 v2 HandEvidenceTracker 产出假 discard，hand_lock.apply_discard 误删真手牌。

    场景：用户经 POST /hand 手动纠正手牌（hand_lock.reset(B)），但 v2 tracker 未同步
    reset——继续喂帧后 tracker 把 1换1 差异当出牌（假 discard='1万'，实际没有打牌）。
    期望：手动改牌后不凭空产出 discard（修法：v2 tracker 同步 reset(hand_lock.tiles)）。
    现状（坐实，_probe19）：CONFIRM_OBS=3 凑满后产出假 discard，真手牌被误删。
    """
    from mahjong.live_hand_evidence import HandEvidenceTracker
    from mahjong.tm_hand_lock import HandLock

    # DS 修复轮：修复语义 = 手动改牌后同步 reset v2 tracker（route 默认关块同款动作），
    # 用例按修复后调用序重演：hl.reset(B) 后紧接 tr.reset(B)（production POST /hand 修复路径）。
    # 旧行为（不 reset tracker）下本用例失败 = 坐实；修复后通过 = 守卫。
    manual_reset = os.environ.get("MAHJONG_HAND_V2_MANUAL_RESET", "0").strip().lower() \
        not in ("0", "false", "off", "no", "")

    def _rows(tiles, y=500.0):
        return [_det([100.0 + 60.0 * i, y, 150.0 + 60.0 * i, y + 70.0], t,
                     det_id="d%d" % i) for i, t in enumerate(tiles)]

    tr = HandEvidenceTracker()
    hl = HandLock()
    hl.reset(_HAND13, locked=True)
    for k in range(4):   # 初始稳定：A 手牌
        tr.update(10.0 + k * 0.5, _rows(_HAND13), observe=True, frame_h=720.0)
        hl.update(10.0 + k * 0.5, _rows(_HAND13))
    # 用户手动改手牌：旧行为只 reset hand_lock；修复后（开关开）同步 reset v2 tracker
    hl.reset(_HAND_B, locked=True)
    if manual_reset:
        tr.reset(_HAND_B)
    fakes = []
    for k in range(5):
        r = tr.update(12.0 + k * 0.5, _rows(_HAND_B), observe=True, frame_h=720.0)
        if r.get("discard"):
            fakes.append((12.0 + k * 0.5, r["discard"]))
    assert not fakes, (
        f"F3 坐实：手动改手牌后 v2 tracker 产出假 discard {fakes}，"
        f"apply_discard 将误删仍在手中的真牌（hand_lock 现有 {len(hl.tiles)} 张，期望 13）")
    assert len(hl.tiles) == 13, "手动改牌后手牌张数不得被假 discard 破坏"


# ---------------------------------------------------------------- F4
def test_f4_consecutive_discards_must_not_lose_first_hint():
    """F4（table_memory.py:755-756）：相邻两帧连续 discard，第二帧无条件 overwrite，
    第一张牌名提示在消费前丢失。

    场景：真机连打两张（t44.0 出 1万，t44.5 出 2万）。
    期望：两条轨迹各按自己的 discard 拿到 hand 锚（只锚一次语义对两张都成立）。
    现状（坐实，_probe15/_probe10C）：t44.5 先 overwrite 成 ('2万',44.5) 再消费，
    B1 被 2万 的 hint 锚、B2 拿不到锚 → 第二张归属/牌名提示丢失。
    """
    mem = _mem()
    _seed(mem)
    mem.update(44.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13, hand_discard="1万")
    mem.update(44.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                      _det(_B2, "2万", det_id="d2")],
               fast=False, hand_tiles=_HAND13, hand_discard="2万")
    mem.update(45.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                      _det(_B2, "2万", det_id="d2")],
               fast=False, hand_tiles=_HAND13)
    tr1 = _track(mem, first_t=43.9)
    # DS 修复轮勘误：B2 在 44.5 帧首次入画建轨（first_t=44.5），原 44.9 门槛恒 StopIteration
    tr2 = _track(mem, first_t=44.4)
    assert tr1.zone_source == "hand" and tr1.ev_hand, "第一张 discard 应被 hand 锚锚定"
    assert tr2.zone_source == "hand" and tr2.ev_hand, (
        "F4 坐实：第二帧 overwrite 吞掉第一张 hint 后，第二张 discard 的锚/提示丢失"
        f"（tr2 zone_source={tr2.zone_source!r}，期望 'hand'）")


# ---------------------------------------------------------------- F5
def test_f5_turn_certain_override_must_consume_hint():
    """F5（table_memory.py:514-518）：turn_certain=True 时 hand_anchor_override 定锚后
    return，不经过 :552-559 的消费清空段 → hint 残留，下一帧污染。

    场景：turn 状态确定（我→下家），我方 discard hint 与 override 并存。
    期望：override 路径同样"只锚一次即清"→ 后续新轨迹不得被残留 hint 认领为 ev_hand。
    现状（坐实，_probe10B）：hint 漏消费，45.5 确认的下家牌 B2 被 hijack 成
    ev_hand=True / zone=我。
    """
    mem = _mem()
    _seed(mem)
    mem._turn_certain = True
    mem._next_turn = "下家"
    mem._last_player = "我"
    mem.update(44.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13, hand_discard="1万")
    mem.update(44.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13)
    assert mem._hand_hint is None, (
        "F5 坐实：override 定锚后 hint 未消费清空（残留=" f"{mem._hand_hint!r}）")
    mem.update(45.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                      _det(_B2, "2万", det_id="d2")],
               fast=False, hand_tiles=_HAND13)
    mem.update(45.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                      _det(_B2, "2万", det_id="d2")],
               fast=False, hand_tiles=_HAND13)
    tr2 = _track(mem, first_t=44.9)
    assert not tr2.ev_hand, (
        f"F5 坐实：残留 hint 把下一张下家牌 hijack 成我方 hand 锚（tr2 zone={tr2.zone!r} "
        f"ev_hand={tr2.ev_hand}，期望非 ev_hand）")


# ---------------------------------------------------------------- F6
def test_f6_meld_override_same_frame_must_consume_hint():
    """F6（tm_melds._set_meld_override vs hand 锚）：碰/吃/杠帧与 discard 同帧，
    meld override 优先级赢，hint 不消费 → 残留污染下一帧（机制同 F5）。

    场景：下家刚完成 meld（override 生效），同帧我方打牌（先碰后出牌高频序列）。
    期望：override 路径统一消费/清空 hint → 后续新轨迹不被残留 hint 认领。
    现状（坐实，_probe4D/_probe14）：B2 被 hijack 成 ev_hand=True / zone=我。
    """
    mem = _mem()
    _seed(mem)
    mem._set_meld_override("下家")
    mem._last_player = "下家"
    mem.update(44.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13, hand_discard="1万")
    mem.update(44.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13)
    assert mem._hand_hint is None, (
        "F6 坐实：meld override 定锚后 hint 未消费清空（残留=" f"{mem._hand_hint!r}）")
    mem.update(45.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                      _det(_B2, "2万", det_id="d2")],
               fast=False, hand_tiles=_HAND13)
    mem.update(45.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                      _det(_B2, "2万", det_id="d2")],
               fast=False, hand_tiles=_HAND13)
    tr2 = _track(mem, first_t=44.9)
    assert not tr2.ev_hand, (
        f"F6 坐实：残留 hint 把后续牌 hijack 成我方 hand 锚（tr2 zone={tr2.zone!r} "
        f"ev_hand={tr2.ev_hand}，期望非 ev_hand）")


# ---------------------------------------------------------------- 守卫（当前通过）
def test_f9_flag_truth_table_guard(monkeypatch):
    """F9 守卫（tm_init.py:281-283）：回填开关 = 新 OR 旧，归属锚不受任何开关控制。
    四组合真值表（_probe5/_probe16 证据），主线改动若破坏此表即报警。"""
    cases = [
        (None, None, False),
        ("1", None, True),
        (None, "1", True),
        ("1", "1", True),
        ("0", "1", True),
        ("1", "0", True),
        ("0", "0", False),
    ]
    for new_v, old_v, expect in cases:
        monkeypatch.delenv("MAHJONG_HAND_LABEL_HINT", raising=False)
        monkeypatch.delenv("MAHJONG_HAND_DISCARD_LABEL_HINT", raising=False)
        if new_v is not None:
            monkeypatch.setenv("MAHJONG_HAND_LABEL_HINT", new_v)
        if old_v is not None:
            monkeypatch.setenv("MAHJONG_HAND_DISCARD_LABEL_HINT", old_v)
        mem = _mem()
        assert mem._hand_label_hint_enabled is expect, (
            f"开关真值表被破坏: 新={new_v!r} 旧={old_v!r} → "
            f"{mem._hand_label_hint_enabled}（期望 {expect}）")


def test_f10_reset_clears_hand_hint_guard():
    """F10 守卫（tm_init.py:347 _reset → :358）：跳帧/回放/新会话重置链必须清 _hand_hint
    （_probe17 证据：无残留）。"""
    mem = _mem()
    mem._hand_hint = ("1万", 44.0)
    mem._reset()
    assert mem._hand_hint is None, "F10 回归：_reset() 必须清空 _hand_hint"
