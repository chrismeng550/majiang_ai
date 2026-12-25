# -*- coding: utf-8 -*-
"""死牌消失迟滞视图防闪烁器单测（D2）。

覆盖任务要求：宽限期内恢复不闪没、超期真删、牌名跟随当前输入不被锁死、新条目只追加尾部、
enabled=False 直通、人工行不锁名、同位置易主不叠成两条、无 track_id 时的身份退化的键、不改输入对象等。
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.dead_exit_hysteresis import DeadExitHysteresis  # noqa: E402


def row(tid, tile, cx, cy, w=80, h=55, seq=None, conf=0.9, **kw):
    r = {"tile": tile, "box": [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0],
         "track_id": tid, "conf": conf, "seq": seq if seq is not None else tid}
    r.update(kw)
    return r


def tiles(rows):
    return [r["tile"] for r in rows]


def test_enabled_false_is_passthrough():
    h = DeadExitHysteresis(exit_grace_s=1.0, enabled=False)
    src = [row(1, "西风", 100, 400), row(2, "北风", 200, 400)]
    out = h.step(1.0, src)
    assert tiles(out) == ["西风", "北风"]
    assert out is not src and out[0] is not src[0]      # 浅拷贝，不改原对象
    out2 = h.step(2.0, [])
    assert out2 == []                                   # 关闭时不做任何保活
    assert h.stats()["held"] == 0


def test_missing_within_grace_is_held_and_no_flicker():
    h = DeadExitHysteresis(exit_grace_s=0.6)
    h.step(1.0, [row(1, "发财", 100, 400)])
    out = h.step(1.3, [])                               # 本帧完全缺失
    assert tiles(out) == ["发财"]
    assert out[0]["held"] is True and out[0]["track_id"] == 1
    again = h.step(1.5, [row(1, "发财", 102, 401)])     # 宽限期内回来：不闪没、顺序不变
    assert tiles(again) == ["发财"]
    assert "held" not in again[0]


def test_grace_exceeded_truly_removes():
    h = DeadExitHysteresis(exit_grace_s=0.45)
    h.step(1.0, [row(1, "发财", 100, 400)])
    assert tiles(h.step(1.3, [])) == ["发财"]
    assert h.step(1.6, []) == []                        # 超过宽限期 → 摘除
    st = h.stats()
    assert st["removed_after_grace"] == 1


def test_tile_always_follows_current_input_not_locked():
    h = DeadExitHysteresis(exit_grace_s=0.6)
    h.step(1.0, [row(7, "西风", 300, 400)])
    out = h.step(1.3, [row(7, "白板", 300, 400)])       # 同 track_id 换了牌名 → 必须跟随
    assert tiles(out) == ["白板"]
    # 再缺失一次：保活的是「最后一次观测到的牌名」，而不是最初锁定的名字
    held = h.step(1.5, [])
    assert tiles(held) == ["白板"]


def test_user_fixed_row_name_not_locked_either():
    h = DeadExitHysteresis(exit_grace_s=0.6)
    h.step(1.0, [row(9, "红中", 500, 400, user=True, source="user")])
    out = h.step(1.3, [row(9, "1条", 500, 400, user=True, source="user")])
    assert tiles(out) == ["1条"]
    assert out[0]["user"] is True and out[0]["source"] == "user"   # 其它字段原样透出


def test_output_follows_input_order_and_new_entries_at_tail():
    """顺序契约：视图链给定的顺序为准（生产按 seq 升序），新条目自然排在尾部，本模块不擅自重排。"""
    h = DeadExitHysteresis(exit_grace_s=0.6)
    h.step(1.0, [row(1, "东风", 100, 400, seq=1), row(2, "南风", 180, 400, seq=2)])
    out = h.step(1.3, [row(1, "东风", 100, 400, seq=1), row(2, "南风", 180, 400, seq=2),
                       row(3, "西风", 60, 400, seq=3)])
    assert tiles(out) == ["东风", "南风", "西风"]


def test_held_row_keeps_its_previous_slot_and_never_jumps_ahead():
    """保活项必须留在上一次的位置，不能插到后面的既有条目或新条目前面。"""
    h = DeadExitHysteresis(exit_grace_s=0.6)
    h.step(1.0, [row(1, "发财", 100, 400, seq=1), row(2, "红中", 180, 400, seq=2)])
    # 发财（原第 0 位）本帧缺失被保活 → 仍应在第 0 位；新牌西风 seq 更大排尾部
    out = h.step(1.3, [row(2, "红中", 180, 400, seq=2), row(3, "西风", 260, 400, seq=3)])
    assert tiles(out) == ["发财", "红中", "西风"]
    assert out[0]["held"] is True and out[0]["track_id"] == 1


def test_held_item_does_not_jump_ahead_of_new_entries():
    h = DeadExitHysteresis(exit_grace_s=0.6)
    h.step(1.0, [row(1, "发财", 100, 400)])
    h.step(1.2, [row(1, "发财", 100, 400), row(2, "红中", 200, 400)])
    out = h.step(1.4, [row(3, "白板", 300, 400)])       # 1 缺失被保活，2 缺失保活，3 新进
    got = sorted(tiles(out))
    assert "发财" in got and "红中" in got and "白板" in got
    assert tiles(out) == ["发财", "红中", "白板"]         # 保活项留在原位，新条目在尾部


def test_handover_same_position_no_duplicate_rows():
    h = DeadExitHysteresis(exit_grace_s=1.0, handover_px=45.0)
    h.step(1.0, [row(5, "北风", 400, 400)])
    # 旧身份 5 本帧缺失，但同一位置出现了另一个身份 6 → 旧条目退位，不能叠成两条
    out = h.step(1.2, [row(6, "北风", 402, 401)])
    assert len(out) == 1
    assert out[0]["track_id"] == 6
    assert h.stats()["handover_retired"] == 1


def test_enter_min_frames_two_delays_new_entry_only():
    h = DeadExitHysteresis(exit_grace_s=0.5, enter_min_frames=2)
    assert h.step(1.0, [row(1, "西风", 100, 400)]) == []          # 首帧新牌先不进（副作用）
    out = h.step(1.3, [row(1, "西风", 100, 400)])
    assert tiles(out) == ["西风"]
    # 已入列条目后续缺失仍按宽限期保活
    assert tiles(h.step(1.5, [])) == ["西风"]
    assert h.stats()["enter_delayed"] >= 1


def test_identity_falls_back_to_seq_then_position():
    h = DeadExitHysteresis(exit_grace_s=0.6)
    r1 = {"tile": "9万", "box": [100, 400, 180, 455], "track_id": None, "seq": 21}
    r2 = {"tile": "9筒", "box": [700, 400, 780, 455], "track_id": None, "seq": None}
    h.step(1.0, [r1, r2])
    out = h.step(1.2, [dict(r1, tile="9万"), dict(r2, tile="9条")])
    d = {r["tile"] for r in out}
    assert "9万" in d and "9条" in d                     # 按 seq / 按位置都能认回身份并跟随新牌名


def test_untraceable_rows_pass_through_at_tail():
    h = DeadExitHysteresis(exit_grace_s=0.5)
    h.step(1.0, [row(1, "发财", 100, 400)])
    weird = {"tile": "1筒"}                               # 既无 track_id/seq 也无 box
    out = h.step(1.2, [row(1, "发财", 100, 400), weird])
    assert tiles(out) == ["发财", "1筒"]                  # 不吞数据，排在最后
    assert h.stats()["untracked_rows"] == 1


def test_input_rows_are_not_mutated():
    h = DeadExitHysteresis(exit_grace_s=0.6)
    src = [row(3, "白板", 200, 400)]
    snap = {"tile": src[0]["tile"], "box": list(src[0]["box"]), "keys": sorted(src[0].keys())}
    h.step(1.0, src)
    h.step(1.2, src)
    assert src[0]["tile"] == snap["tile"] and src[0]["box"] == snap["box"]
    assert sorted(src[0].keys()) == snap["keys"]          # 不加 __order__/held 等临时键


def test_time_rollback_clears_state():
    h = DeadExitHysteresis(exit_grace_s=0.8)
    h.step(10.0, [row(1, "西风", 100, 400)])
    out = h.step(9.0, [])                                 # 时间倒退：不拿旧保活糊新画面
    assert out == []
    assert len(h._items) == 0


def test_hold_min_hits_skips_single_frame_ghosts():
    """单帧出现的幽灵行不该被保活（否则把误检钉在牌河里）。"""
    h = DeadExitHysteresis(exit_grace_s=1.0, hold_min_hits=2)
    h.step(1.0, [row(8, "白板", 400, 400)])            # 只观测 1 帧
    assert h.step(1.3, []) == []                        # 不保活，直接摘除
    h2 = DeadExitHysteresis(exit_grace_s=1.0, hold_min_hits=2)
    h2.step(1.0, [row(8, "白板", 400, 400)])
    h2.step(1.2, [row(8, "白板", 400, 400)])            # 连续 2 帧，成为可信条目
    out = h2.step(1.5, [])
    assert tiles(out) == ["白板"] and out[0]["held"] is True


def test_hold_states_whitelist():
    """只保活指定状态的行；状态不在白名单（如 occluded 外推行）时不保活。"""
    h = DeadExitHysteresis(exit_grace_s=1.0, hold_states=("active",))
    h.step(1.0, [row(4, "北风", 300, 400, track_state="occluded")])
    assert h.step(1.3, []) == []
    h2 = DeadExitHysteresis(exit_grace_s=1.0, hold_states=("active",))
    h2.step(1.0, [row(4, "北风", 300, 400, track_state="active")])
    out = h2.step(1.3, [])
    assert tiles(out) == ["北风"] and out[0]["held"] is True


def test_zero_grace_reproduces_baseline_behaviour():
    h = DeadExitHysteresis(exit_grace_s=0.0)
    h.step(1.0, [row(1, "发财", 100, 400)])
    assert h.step(1.05, []) == []                         # 无宽限 → 与不过滤一致（只在完全同刻保留）


def test_zero_grace_is_bit_for_bit_equal_to_input_order():
    """grace=0 时必须与视图链输出逐位一致（不重排、不加字段），否则等于偷偷改了生产顺序。"""
    h = DeadExitHysteresis(exit_grace_s=0.0)
    a = [row(1, "发财", 100, 400, seq=1), row(2, "红中", 180, 400, seq=2)]
    assert h.step(1.0, a) == a
    b = [row(2, "红中", 180, 400, seq=2), row(3, "西风", 260, 400, seq=3)]
    assert h.step(1.3, b) == b
    assert all("held" not in r for r in h.step(1.6, b))
    assert h.stats()["held"] == 0
