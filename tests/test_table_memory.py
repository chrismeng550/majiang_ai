# -*- coding: utf-8 -*-
"""牌桌记忆（跟踪 / 确认后才归属 / 轮转规则 / 标记锚点 / 撤回误检 / 规则纠错）测试。"""
import numpy as np
import pytest

from mahjong.learning import (
    apply_corrections_to_auto,
    lookup_track_fix,
    record_table_correction,
)
from mahjong.table_memory import HandStabilizer, TableMemory, estimate_motion, _small_gray, warp_box
from mahjong.tiles import BASIC_TILE_NAMES

COPIES = {tile: 4 for tile in BASIC_TILE_NAMES}


def _det(tile, x, y=300, w=80, h=110, zone="对家", conf=0.9, **extra):
    row = {"tile": tile, "conf": conf, "box": [x, y, x + w, y + h], "zone": zone}
    row.update(extra)
    return row


def out_tile(out):
    return out[0]["tile"]


def _mem(**kwargs):
    kwargs.setdefault("turn_order", ("我", "下家", "对家", "上家"))
    kwargs.setdefault("start_player", "我")
    return TableMemory(COPIES, **kwargs)


HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]   # 已发牌的本家手牌


def _upd(mem, t, rows, **kw):
    """喂一帧；默认本家手牌已经识别到（= 已经发牌），只有开局测试显式传空手牌。"""
    kw.setdefault("hand_tiles", HAND)
    return mem.update(t, rows, **kw)


def _place(mem, rows, t0, **kw):
    """把 ``rows`` 喂两帧（第 1 帧 tentative，第 2 帧确认上桌），返回第 2 帧的结果。"""
    _upd(mem, t0, rows, **kw)
    return _upd(mem, t0 + 1.0, rows, **kw)


def _zones(mem):
    return [(r["zone"], r["zone_uncertain"]) for r in mem.rows()]


# ---------------------------------------------------------------------------
# 归属：按轮转规则，不按画面区域
# ---------------------------------------------------------------------------

def test_first_discard_is_only_a_guess_until_user_confirms():
    """系统不知道谁是庄家：第一张牌只给画面区域的猜测并标“待确认”，不会当成确定结论。"""
    mem = _mem()
    rows = [_det("5万", 100, zone="上家")]   # 画面区域给的猜测
    out = _place(mem, rows, 1.0)
    first = out[0]
    assert first["confirmed"] is True
    assert first["zone"] == "上家" and first["zone_uncertain"] is True and first["zone_source"] == "det"
    summary = mem.summary()
    assert summary["turn_certain"] is False and summary["last_placed"]["certain"] is False

    # 没人确认时，后面的牌也只是顺着这条“猜出来的链条”排，全部标待确认
    rows.append(_det("6条", 400, zone="上家"))
    out = _place(mem, rows, 3.0)
    assert [(r["zone"], r["zone_uncertain"]) for r in out] == [("上家", True), ("我", True)]

    # 用户点一下“第一张是我打的”：后面的牌按逆时针重排，变成确定
    mem.confirm(first["track_id"], zone="我")
    assert [(r["zone"], r["zone_uncertain"], r["zone_source"]) for r in mem.rows()] == [
        ("我", False, "user"), ("下家", False, "turn"),
    ]
    assert mem.summary()["next_player"] == "对家"


def test_turn_order_never_lets_the_same_player_discard_twice():
    """庄家先出、逆时针轮转：我 → 下家 → 对家 → 上家 → 我，同一个人不可能连出两张。"""
    mem = _mem()
    tiles = ["5万", "6条", "3筒", "9万", "东风"]
    rows, out = [], []
    for i, tile in enumerate(tiles):
        rows.append(_det(tile, 100 + 300 * i, zone="对家"))   # 画面区域全给同一个错误猜测
        out = _place(mem, rows, 1.0 + 2 * i)
        if i == 0:
            mem.confirm(out[0]["track_id"], zone="我")          # 第一张：用户点一下“我”（庄家先出）
    assert [r["zone"] for r in out] == ["我", "下家", "对家", "上家", "我"]
    assert all(r["zone_uncertain"] is False for r in out)
    assert all(r["zone_source"] in ("user", "turn") for r in out)
    assert mem.summary()["next_player"] == "下家"


def test_correcting_one_tile_rederives_all_following_ones():
    """改了一张牌是谁打的：后面的牌自动按新顺序重排，不用逐张纠正。"""
    mem = _mem()
    tiles = ["5万", "6条", "3筒", "9万"]
    rows = [_det(t, 100 + 300 * i, zone="对家") for i, t in enumerate(tiles)]
    out = []
    for i in range(4):
        out = _place(mem, rows[: i + 1], 1.0 + 2 * i)
    mem.confirm(out[0]["track_id"], zone="我")
    assert [r["zone"] for r in mem.rows()] == ["我", "下家", "对家", "上家"]

    # 第二张其实是对家打的（下家那张没被识别到）：只改这一张，后面的自动跟着变
    mem.confirm(out[1]["track_id"], zone="对家")
    assert [r["zone"] for r in mem.rows()] == ["我", "对家", "上家", "我"]
    assert mem.summary()["next_player"] == "下家"


def test_hand_discard_evidence_beats_a_guessed_chain():
    """本家手牌刚好少了一张、同时桌上出现新牌 → 是我打的；比“猜出来的轮转链条”可靠。"""
    mem = _mem()
    rows = [_det("5万", 100, zone="上家")]
    _place(mem, rows, 1.0)
    rows.append(_det("6条", 400))
    _upd(mem, 3.0, rows, hand_discard="6条")
    out = _upd(mem, 4.0, rows, hand_discard="6条")
    mine = [r for r in out if r["tile"] == "6条"][0]
    assert mine["zone"] == "我" and mine["zone_uncertain"] is False and mine["zone_source"] == "hand"
    assert mem.summary()["next_player"] == "下家"


def test_hand_signal_is_ignored_when_it_breaks_a_certain_turn():
    """轮转本身可靠时，手牌识别抖动给出的“我又出牌了”不采信（没人能连出两张）。"""
    mem = _mem()
    out = _place(mem, [_det("5万", 100)], 1.0)
    mem.confirm(out[0]["track_id"], zone="我")
    rows = [_det("5万", 100), _det("6条", 400)]
    _upd(mem, 3.0, rows, hand_discard="6条")
    out = _upd(mem, 4.0, rows, hand_discard="6条")
    nxt = [r for r in out if r["tile"] == "6条"][0]
    assert nxt["zone"] == "下家" and nxt["zone_source"] == "turn" and nxt["zone_uncertain"] is False


def test_claimed_discard_makes_the_next_tile_uncertain():
    """上一张弃牌被吃/碰拿走：出牌的是吃碰的人，系统不知道是谁 → 按规则猜并标待确认。"""
    mem = _mem()
    out = _place(mem, [_det("5万", 100)], 1.0)
    mem.confirm(out[0]["track_id"], zone="上家")
    # 上家那张从画面里消失（连续两帧看不到 = 被吃碰杠拿走）
    _upd(mem, 3.0, [])
    _upd(mem, 4.0, [])
    rows = [_det("6条", 400)]
    out = _place(mem, rows, 5.0)
    assert out[0]["zone"] == ""          # 先等两帧，看上一张是不是只是被手挡住
    _upd(mem, 7.0, rows)
    out = _upd(mem, 8.0, rows)
    # 谁吃碰的不知道：先按“上一位（上家）的下家”= 我 猜，但标待确认，不当成定论
    assert out[0]["zone"] == "我" and out[0]["zone_uncertain"] is True and out[0]["zone_source"] == "claim"
    assert mem.summary()["turn_certain"] is False
    # 用户点一下是谁碰的：这张成为新的锚点
    mem.confirm(out[0]["track_id"], zone="对家")
    assert mem.summary()["next_player"] == "上家" and mem.summary()["turn_certain"] is True


# ---------------------------------------------------------------------------
# 误检：确认后马上消失的撤回；用户忽略过的不再冒出来
# ---------------------------------------------------------------------------

def test_short_lived_false_positive_is_retracted():
    """筹码堆/骰子盘被当成牌：出现两帧就被“确认”，但几帧后消失 → 判为误检撤回，不挂在轮转链条里。"""
    mem = _mem()
    out = _place(mem, [_det("1万", 100)], 1.0)
    assert out[0]["confirmed"] is True and out[0]["zone_uncertain"] is True
    for i in range(4):                      # 马上就没了
        out = _upd(mem, 3.0 + i, [])
    assert out == []
    assert any("误检" in f["reason"] for f in mem.fixes)
    assert [r for r in mem.summary()["fixes"] if "误检" in r["reason"]]
    # 撤回之后：下一张真牌的归属拿不准，标待确认（而不是顺着错的链条往下排）
    out = _place(mem, [_det("2万", 400)], 8.0)
    assert out[0]["zone_uncertain"] is True and out[0]["zone_source"] == "det"


def test_real_tile_taken_by_a_claim_is_not_retracted():
    """在桌上待够了时间才不见的牌是被吃碰拿走，不是误检。"""
    mem = _mem()
    _place(mem, [_det("1万", 100)], 1.0)
    for i in range(12):                     # 在桌上待了 12 秒
        _upd(mem, 2.0 + i, [_det("1万", 100)])
    for i in range(4):
        _upd(mem, 14.0 + i, [])
    assert not any("误检" in f["reason"] for f in mem.fixes)


def test_opening_false_positives_before_hand_is_seen_are_not_counted():
    """开局前几秒筹码被当成牌：还没发牌（没识别到本家手牌），不可能有人出牌 → 不计数、不问用户、不推进轮转。"""
    mem = _mem()
    chip = _det("9筒", 100, zone="上家")                           # 画面区域给的猜测是“上家”
    out = _place(mem, [chip], 2.0, hand_tiles=[])                 # 画面里还没有手牌
    assert out[0]["confirmed"] is True and out[0]["predeal"] is True
    assert out[0]["zone"] == "" and out[0]["zone_uncertain"] is False
    assert mem.counted_tiles() == [] and mem.summary()["predeal"] == 1
    assert mem.summary()["hand_seen"] is False
    assert mem.summary()["next_player"] is None and mem.summary()["last_player"] is None   # 轮转没被筹码推动

    # 筹码在桌上待多久都不会“变成牌”：待了 30 秒之后仍然不计数（不是只挡开头几秒）
    for i in range(6):
        out = _upd(mem, 7.0 + 5 * i, [chip], hand_tiles=[])
    assert out[0]["predeal"] is True and mem.counted_tiles() == []

    # 识别到手牌（发牌）：筹码已经在桌上待了很久 → 固定为“开局就有”，仍然不算牌、不进牌河顺序
    out = _upd(mem, 38.0, [chip])
    assert out[0]["predeal"] is True and out[0]["zone"] == ""
    assert mem.counted_tiles() == [] and mem.summary()["hand_seen"] is True
    assert mem.summary()["next_player"] is None

    # 发牌后的第一张真牌才是第一张出牌（待确认），轮转从它开始，没有筹码占位
    tile = _det("5万", 600, zone="上家")
    out = _place(mem, [chip, tile], 40.0)
    assert [(r["tile"], r["predeal"], r["zone_uncertain"]) for r in out] == [
        ("9筒", True, False), ("5万", False, True),
    ]
    assert mem.counted_tiles() == ["5万"]
    mem.confirm(out[1]["track_id"], zone="我")                    # 用户点一下“我”
    assert [(r["zone"], r["zone_uncertain"]) for r in mem.rows()] == [("", False), ("我", False)]
    assert mem.summary()["next_player"] == "下家" and mem.summary()["turn_certain"] is True
    nxt = _place(mem, [chip, tile, _det("6条", 900)], 42.0)
    assert nxt[-1]["zone"] == "下家" and nxt[-1]["zone_uncertain"] is False


def test_tiles_seen_right_before_the_hand_is_recognized_are_not_marked_predeal():
    """跳转后头一两帧手牌还没认出来：这几秒里上桌的牌照常算牌，不会因为手牌晚认出一帧就被当成筹码。"""
    mem = _mem()
    rows = [_det("5万", 100), _det("6条", 400)]
    out = _place(mem, rows, 10.0, hand_tiles=[])
    assert [r["predeal"] for r in out] == [True, True]             # 没发牌时先都不算
    out = _place(mem, rows, 12.0)                                  # 两秒后手牌认出来了
    assert [r["predeal"] for r in out] == [False, False] and mem.counted_tiles() == ["5万", "6条"]


def test_user_discard_mark_implies_the_deal_when_the_hand_is_never_recognized():
    """手牌一直识别不到：用户记了一条出牌就说明已经发牌，之后的牌照常记。

    之前就在桌上的东西不悄悄丢掉（手牌识别不到时，桌上的可能是跳转过来的一整条牌河），
    而是进“待确认”让用户点一下是谁打的（筹码就点“不是牌”）。
    """
    mem = _mem()
    chip = _det("9筒", 100, zone="对家")
    _place(mem, [chip], 2.0, hand_tiles=[])
    for i in range(4):
        _upd(mem, 4.0 + i, [chip], hand_tiles=[])
    assert mem.user_marked_discard(9.0) is True
    assert mem.user_marked_discard(12.0) is False                  # 已经认出发牌了
    out = _place(mem, [chip, _det("5万", 600)], 10.0, hand_tiles=[])
    assert [(r["tile"], r["predeal"], r["zone_uncertain"]) for r in out] == [
        ("9筒", False, True), ("5万", False, True),
    ]
    assert mem.summary()["hand_seen"] is True and mem.summary()["turn_certain"] is False
    mem.confirm(out[0]["track_id"], hide=True)                     # 用户：这摞筹码不是牌
    assert mem.counted_tiles() == ["5万"] and len(mem.rows()) == 1


def test_small_hand_after_melds_also_counts_as_the_deal():
    """副露多的手牌只剩四五张：连续几帧都认到手牌同样算已经发牌，不能因为不到 6 张就一直不记牌。"""
    mem = _mem()
    chip = _det("9筒", 100)
    _place(mem, [chip], 2.0, hand_tiles=[])
    small = ["1万", "5条", "白板", "红中"]
    for i in range(2):
        out = _upd(mem, 10.0 + i, [chip], hand_tiles=small)
        assert out[0]["predeal"] is True and mem.summary()["hand_seen"] is False   # 才认到两帧，再等一帧
    out = _upd(mem, 12.0, [chip], hand_tiles=small)
    assert mem.summary()["hand_seen"] is True
    assert out[0]["predeal"] is True                               # 筹码在发牌前就在桌上：固定为“开局就有”
    out = _place(mem, [chip, _det("5万", 600)], 14.0, hand_tiles=small)
    assert [r["predeal"] for r in out] == [True, False] and mem.counted_tiles() == ["5万"]

    # 单帧冒出一两张“手牌”是噪声，中间断过就要重新数
    mem = _mem()
    _place(mem, [chip], 2.0, hand_tiles=[])
    _upd(mem, 5.0, [chip], hand_tiles=["1万"])
    _upd(mem, 6.0, [chip], hand_tiles=[])
    _upd(mem, 7.0, [chip], hand_tiles=["1万"])
    _upd(mem, 8.0, [chip], hand_tiles=["1万"])
    assert mem.summary()["hand_seen"] is False
    _upd(mem, 9.0, [chip], hand_tiles=["1万"])
    assert mem.summary()["hand_seen"] is True


def test_persistent_predeal_track_survives_until_the_deal():
    """筹码在发牌前被手挡住很久也不删：发牌时它还在（首次出现时间早），才会被固定为“开局就有”。"""
    mem = _mem()
    chip = _det("9筒", 100)
    _place(mem, [chip], 2.0, hand_tiles=[])
    for i in range(4):                                             # 多看几帧：确实是桌上的东西
        _upd(mem, 3.0 + i, [chip], hand_tiles=[])
    for i in range(50):                                            # 被挡住 50 帧（普通轨迹 45 帧就删了）
        _upd(mem, 10.0 + i, [], hand_tiles=[])
    out = _upd(mem, 61.0, [chip])                                  # 发牌时它又被看到
    assert out[0]["predeal"] is True and mem.counted_tiles() == []
    out = _place(mem, [chip, _det("5万", 600)], 63.0)
    assert [r["predeal"] for r in out] == [True, False] and mem.counted_tiles() == ["5万"]


def test_predeal_track_survives_being_missed_and_absorbs_its_detection_again():
    """筹码被手挡住很久也不会被删：再被看到时还是那条“开局就有”的轨迹，不会变成一张新牌算到某人头上。"""
    mem = _mem()
    chip = _det("9筒", 100)
    _place(mem, [chip], 2.0, hand_tiles=[])
    for i in range(4):
        _upd(mem, 10.0 + 5 * i, [chip], hand_tiles=[])
    _upd(mem, 32.0, [chip])                                        # 发牌：筹码固定为“开局就有”
    for i in range(50):                                            # 被挡住 50 帧（普通轨迹 20/45 帧就删了）
        _upd(mem, 33.0 + i, [])
    assert mem.summary()["predeal"] == 1
    out = _place(mem, [chip, _det("5万", 600)], 88.0)
    assert [(r["tile"], r["predeal"]) for r in out] == [("9筒", True), ("5万", False)]
    assert len(mem.rows()) == 2 and mem.counted_tiles() == ["5万"]
    assert out[1]["zone_uncertain"] is True                        # 这张真牌是第一张出牌，不是“某人的下一张”


def test_predeal_things_stay_out_of_the_discard_chain():
    """筹码不参与“谁打的”推断：不触发 4 张规则、不会被出牌标记认领；用户亲自确认过的除外。"""
    mem = _mem()
    chips = [_det("9筒", 100), _det("9筒", 300), _det("9筒", 500)]
    _place(mem, chips, 2.0, hand_tiles=[])
    for i in range(3):
        _upd(mem, 10.0 + 5 * i, chips, hand_tiles=[])
    hand = ["9筒", "1万", "2万", "3万", "4万", "5万", "6万", "7万", "8万", "9万", "1筒", "2筒", "3筒"]
    real = _det("9筒", 900)
    out = _place(mem, chips + [real], 30.0, hand_tiles=hand)
    assert mem.counted_tiles() == ["9筒"]
    assert not any("最多" in f["reason"] for f in mem.fixes)
    assert out[-1]["conflict"] is False

    mem = _mem()
    out = _place(mem, [_det("西风", 100)], 2.0, hand_tiles=[])
    assert mem.sync_marks([("m1", "我", "西风", 3.0)]) is False    # 这条出牌标记不会绑到筹码上
    assert mem.rows()[0]["marked"] is False and mem.counted_tiles() == []

    # 用户亲自把“开局就有”的东西认成一张牌：照用户说的算，并成为轮转锚点
    mem.confirm(out[0]["track_id"], zone="我")
    assert mem.rows()[0]["predeal"] is False and mem.counted_tiles() == ["西风"]
    assert mem.summary()["next_player"] == "下家"
    mem.revert()                                                   # 撤销纠正：又回到“不算牌”
    assert mem.rows()[0]["predeal"] is True and mem.counted_tiles() == []


def test_wrong_motion_estimate_does_not_break_tracking():
    """运动估计被挥动的手带偏（整桌轨迹被“搬走”）：真牌仍按运动前的位置对上原轨迹，不会变成新牌。"""
    mem = _mem()
    out = _place(mem, [_det("5万", 100), _det("6条", 400)], 1.0)
    ids = [r["track_id"] for r in out]
    motion = np.array([[1.0, 0.0, 120.0], [0.0, 1.0, 30.0], [0.0, 0.0, 1.0]])   # 平移 120px（1.5 张牌）
    out = _upd(mem, 3.0, [_det("5万", 100), _det("6条", 400)], motion=motion)
    assert sorted(r["track_id"] for r in out) == ids and len(out) == 2
    # 这一帧没看到 6条：它的位置退回运动前（漏一帧仍保留），下一帧按原位就能接上、不新建
    out = _upd(mem, 4.0, [_det("5万", 100)], motion=motion)
    assert sorted(r["track_id"] for r in out) == ids
    out = _upd(mem, 5.0, [_det("5万", 100), _det("6条", 400)])
    assert sorted(r["track_id"] for r in out) == ids and len(out) == 2


def test_user_marked_or_long_seen_tiles_are_never_retracted():
    mem = _mem()
    first, second = _place(mem, [_det("5万", 100), _det("6条", 400)], 1.0)
    mem.sync_marks([("m1", "我", "5万", 1.5)])
    for i in range(6):                      # 6条 不再被看到
        out = _upd(mem, 3.0 + i, [_det("5万", 100)])
    assert [r["tile"] for r in out] == ["5万"]
    tid_a, tid_b = first["track_id"], second["track_id"]
    assert mem.get(tid_b).retracted is True        # 只看过两帧就不见：按误检撤回
    for i in range(5):                      # 5万 也连续几帧看不到：它是用户标记过的，不能当误检撤回
        _upd(mem, 9.0 + i, [])
    assert mem.get(tid_a).retracted is False

    mem = _mem()
    _place(mem, [_det("5万", 100), _det("6条", 400)], 1.0)
    for i in range(4):                      # 两张牌都连续看了 6 帧
        out = _upd(mem, 3.0 + i, [_det("5万", 100), _det("6条", 400)])
    tid_b = [r["track_id"] for r in out if r["tile"] == "6条"][0]
    for i in range(5):                      # 6条 被手挡住 / 被吃碰拿走
        _upd(mem, 7.0 + i, [_det("5万", 100)])
    assert mem.get(tid_b).retracted is False


def test_hidden_track_keeps_absorbing_detections_at_the_same_spot():
    """用户点过“忽略”的误检：同一位置之后再被检测到也被吸收，不用反复点。"""
    mem = _mem()
    out = _place(mem, [_det("1万", 100)], 1.0)
    info = mem.confirm(out[0]["track_id"], hide=True)
    assert info is not None and info["kind"] == "track_hide"
    for i in range(3):
        out = _upd(mem, 3.0 + i, [_det("1万", 104)])
        assert out == []
    assert mem.counted_tiles() == []
    assert mem.summary()["auto_ignored"] == 0


def test_non_tile_rows_are_dropped_unless_a_confirmed_tile_is_there():
    """像用户忽略过的误检（负样本）直接不进牌桌；但已确认是真牌的位置不受影响。"""
    mem = _mem()
    assert _upd(mem, 1.0, [_det("1万", 100, non_tile=True)]) == []
    assert mem.summary()["auto_ignored"] == 1
    assert mem.auto_ignores[0]["tile"] == "1万"
    out = _place(mem, [_det("2万", 400)], 2.0)
    assert len(out) == 1
    # 同一个位置被负样本规则误伤：这张牌已经确认是真的，照常跟踪
    out = _upd(mem, 4.0, [_det("2万", 404, non_tile=True)])
    assert len(out) == 1 and out[0]["tile"] == "2万"


# ---------------------------------------------------------------------------
# 用户标记 = 轮转锚点
# ---------------------------------------------------------------------------

def test_marks_anchor_the_turn_and_unbind_when_deleted():
    mem = _mem()
    tiles = ["5万", "6条", "3筒"]
    rows = [_det(t, 100 + 300 * i) for i, t in enumerate(tiles)]
    out = []
    for i in range(3):
        out = _place(mem, rows[: i + 1], 1.0 + 2 * i)
    assert all(r["zone_uncertain"] for r in out)
    # 用户以前记过“我 打 5万”（比如学习库里回放的标记）：绑到桌上那张 5万，后面的牌按轮转重排
    assert mem.sync_marks([("m1", "我", "5万", 2.5)]) is True
    assert [(r["zone"], r["zone_uncertain"], r["zone_source"], r["marked"]) for r in mem.rows()] == [
        ("我", False, "mark", True), ("下家", False, "turn", False), ("对家", False, "turn", False),
    ]
    assert mem.summary()["next_player"] == "上家"
    # 没有变化的同步不重排
    assert mem.sync_marks([("m1", "我", "5万", 2.5)]) is False
    # 标记被删除：那张牌恢复自动判定（待确认），后面的跟着重排
    assert mem.sync_marks([]) is True
    out = mem.rows()
    assert all(r["zone_uncertain"] for r in out) and not any(r["marked"] for r in out)
    assert out[0]["zone_source"] == "det"


def test_mark_binds_to_the_nearest_tile_with_that_name():
    mem = _mem()
    rows = [_det("北风", 100), _det("北风", 400)]
    _place(mem, rows[:1], 1.0)
    _place(mem, rows, 10.0)
    assert mem.sync_marks([("m1", "上家", "北风", 11.0)]) is True
    assert [(r["zone"], r["marked"]) for r in mem.rows()] == [("对家", False), ("上家", True)]


def test_mark_arriving_before_the_tile_is_confirmed_still_binds():
    """先有标记、后看到牌（回放 / 跳转后重新识别）：牌一确认上桌就绑上。"""
    mem = _mem()
    assert mem.sync_marks([("m1", "我", "5万", 1.5)]) is False   # 桌上还没有牌
    out = _place(mem, [_det("5万", 100)], 1.0)
    assert mem.sync_marks([("m1", "我", "5万", 1.5)]) is True
    assert out and mem.rows()[0]["zone"] == "我" and mem.rows()[0]["marked"] is True
    assert mem.summary()["next_player"] == "下家"


def test_renaming_a_tile_does_not_confirm_its_attribution():
    """只改牌名、没选是谁打的：归属仍是“待确认”，不能因为改了牌名就把猜测坐实。"""
    mem = _mem()
    out = _place(mem, [_det("5万", 100)], 1.0)
    assert out[0]["zone_uncertain"] is True
    mem.confirm(out[0]["track_id"], tile="东风")
    row = mem.rows()[0]
    assert row["tile"] == "东风" and row["zone_uncertain"] is True and row["corrected"] is True
    assert mem.summary()["turn_certain"] is False
    mem.confirm(out[0]["track_id"], zone="我")
    row = mem.rows()[0]
    assert row["zone"] == "我" and row["zone_uncertain"] is False and mem.summary()["turn_certain"] is True


# ---------------------------------------------------------------------------
# 跟踪：同一张牌不能变成两张
# ---------------------------------------------------------------------------

def test_locked_track_is_not_relabelled_or_reassigned():
    mem = _mem()
    _upd(mem, 1.0, [_det("5万", 100, conf=0.9)])
    out = _upd(mem, 2.0, [_det("5万", 100, conf=0.9)])
    assert out[0]["locked"] is True and out[0]["tile"] == "5万"
    zone_before = out[0]["zone"]
    # 后续帧模型改口成 6万、区域也变了：已锁定的牌名和归属都不能再变
    for i in range(3):
        out = _upd(mem, 3.0 + i, [_det("6万", 100, zone="下家", conf=0.95)])
        assert out[0]["tile"] == "5万"
        assert out[0]["zone"] == zone_before
        assert out[0]["track_id"] == 1
        assert len(out) == 1


def test_occlusion_keeps_track_and_no_duplicate_on_return():
    mem = _mem()
    _upd(mem, 1.0, [_det("3条", 100)])
    out = _upd(mem, 2.0, [_det("3条", 100)])
    assert out[0]["tile"] == "3条" and out[0]["locked"] is True
    tid = out[0]["track_id"]
    # 被手挡住：漏检 1 帧仍显示；连续 2 帧算遮挡不显示，但记忆还在（记牌仍计入）
    assert len(_upd(mem, 3.0, [])) == 1
    assert _upd(mem, 4.0, []) == []
    assert "3条" in mem.counted_tiles()
    # 重新出现：恢复原轨迹，不新建
    out = _upd(mem, 5.0, [_det("3条", 100)])
    assert len(out) == 1 and out[0]["track_id"] == tid and out[0]["tile"] == "3条"
    assert len(mem.rows()) == 1


def test_same_tile_with_a_new_box_is_not_a_second_discard():
    """同一张牌的检测框跳到旁边（0.9 张牌以内）：是换框，不是新打出的一张。"""
    mem = _mem()
    out = _place(mem, [_det("5万", 100)], 1.0)
    tid = out[0]["track_id"]
    mem.confirm(tid, zone="我")
    for i in range(2):
        out = _upd(mem, 3.0 + i, [_det("5万", 170)])
    assert len(out) == 1 and out[0]["track_id"] == tid and out[0]["zone"] == "我"


def test_two_tiles_seen_together_are_split_into_two_tracks():
    """旁边的框如果连续几帧和原框同时出现，那确实是两张牌：拆开。"""
    mem = _mem()
    out = _place(mem, [_det("5万", 100)], 1.0)
    tid = out[0]["track_id"]
    _upd(mem, 3.0, [_det("6条", 150)])                     # 只看到旁边那个框：先当作换框嫌疑
    for i in range(3):
        out = _upd(mem, 4.0 + i, [_det("5万", 100), _det("6条", 150)])
    assert len(out) == 2
    assert [r["track_id"] for r in out] == [tid, tid + 1]
    assert sorted(r["tile"] for r in out) == ["5万", "6条"]


def test_overlapping_duplicate_boxes_merge_into_one_track():
    mem = _mem()
    _upd(mem, 1.0, [_det("5万", 100)])
    out = _upd(mem, 2.0, [_det("5万", 100), _det("5万", 108)])
    assert len(out) == 1
    out = _upd(mem, 3.0, [_det("5万", 100), _det("5万", 108)])
    assert len(out) == 1 and out[0]["locked"] is True


def test_fallback_lock_stops_label_flicker():
    mem = _mem()
    # 模型对同一张牌反复改口（5万/6万 交替）：票数够了按最高票锁定，之后不再变化
    for i in range(4):
        out = _upd(mem, 1.0 + i, [_det("5万" if i % 2 == 0 else "6万", 100, conf=0.5)])
    assert out[0]["locked"] is True
    locked_tile = out[0]["tile"]
    for i in range(3):
        out = _upd(mem, 5.0 + i, [_det("6万" if locked_tile == "5万" else "5万", 100, conf=0.9)])
        assert out[0]["tile"] == locked_tile


def test_copies_rule_relabels_weakest_track():
    mem = _mem()
    rows_t1 = [_det("5万", 100, conf=0.5)] + [_det("5万", 400 + 300 * i, conf=1.0) for i in range(4)]
    _upd(mem, 1.0, rows_t1)
    rows_t2 = [_det("6万", 100, conf=0.5)] + [_det("5万", 400 + 300 * i, conf=1.0) for i in range(4)]
    out = _upd(mem, 2.0, rows_t2)
    fixed = [r for r in out if r["tile"] == "6万"]
    assert len(fixed) == 1
    assert fixed[0]["source"] == "rule"
    assert mem.fixes and "5万" in mem.fixes[-1]["reason"]
    # 其余四张 5万 保持
    assert sum(1 for r in out if r["tile"] == "5万") == 4


def test_estimate_motion_returns_original_coordinates():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(7)
    base = np.zeros((720, 1280, 3), dtype=np.uint8)
    # 画一张有丰富角点的纹理图（随机圆 + 方块 + 文字）
    for _ in range(160):
        x, y = int(rng.integers(0, 1280)), int(rng.integers(0, 720))
        color = tuple(int(v) for v in rng.integers(80, 255, 3))
        cv2.circle(base, (x, y), int(rng.integers(4, 14)), color, -1)
    for x in range(0, 1280, 160):
        cv2.line(base, (x, 0), (x, 720), (200, 200, 200), 1)
    cv2.putText(base, "MAHJONG 123", (400, 400), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 3)
    dx, dy = 36, 18
    shifted = np.roll(np.roll(base, dx, axis=1), dy, axis=0)
    g1 = _small_gray(base, 640)
    g2 = _small_gray(shifted, 640)
    motion = estimate_motion(g1, g2, orig_size=(1280, 720))
    assert motion is not None and motion.shape == (3, 3)
    moved = warp_box([400, 300, 480, 410], motion)
    assert moved is not None
    cx0, cy0 = (400 + 480) / 2.0, (300 + 410) / 2.0
    cx1, cy1 = (moved[0] + moved[2]) / 2.0, (moved[1] + moved[3]) / 2.0
    assert abs((cx1 - cx0) - dx) < 12
    assert abs((cy1 - cy0) - dy) < 12


# ---------------------------------------------------------------------------
# 本家手牌稳定器
# ---------------------------------------------------------------------------

def test_hand_stabilizer_holds_occlusion_and_reports_change():
    stab = HandStabilizer()
    out = stab.update(1.0, ["1万", "2万", "3万", "4万"])
    assert out["tiles"] == ["1万", "2万", "3万", "4万"] and not out["held"]
    # 变短只出现一帧：先保留（可能是手指遮挡）
    held = stab.update(2.0, ["1万", "2万", "3万"])
    assert held["held"] is True and held["tiles"] == ["1万", "2万", "3万", "4万"]
    # 连续两帧一致：确认少了 4万
    changed = stab.update(3.0, ["1万", "2万", "3万"])
    assert changed["removed"] == ["4万"] and changed["held"] is False
    # 变长立即接受（摸牌）
    grown = stab.update(4.0, ["1万", "2万", "3万", "5万"])
    assert grown["added"] == ["5万"] and not grown["held"]


def test_hand_stabilizer_discard_signal_needs_a_stable_full_hand():
    stab = HandStabilizer()
    hand = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒"]
    stab.update(1.0, hand)
    stab.update(2.0, hand)
    stab.update(3.0, hand)
    # 打出一张：先看到 12 张（第一帧先保留），下一帧一致 → 确认，discard = 打出的那张
    held = stab.update(4.0, hand[:-1])
    assert held["held"] is True and held["discard"] is None
    out = stab.update(5.0, hand[:-1])
    assert out["discard"] == "3筒" and out["removed"] == ["3筒"] and not out["held"]
    # 多看到一张（遮挡解除/识别抖动）不是出牌
    out = stab.update(6.0, hand)
    assert out["discard"] is None and out["added"] == ["3筒"]


def test_hand_stabilizer_waits_for_a_stable_hand_and_detects_a_swap():
    """手牌还没稳定过（拿牌、理牌、每帧都在变）时的增减不是出牌信号；稳定后“打出一张 + 摸进一张”算一次出牌。"""
    stab = HandStabilizer()
    hand = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒"]
    stab.update(1.0, hand)
    stab.update(2.0, hand[:-1])
    out = stab.update(3.0, hand[:-1])
    assert out["discard"] is None

    stab.reset(hand)
    stab.update(10.0, hand)
    stab.update(11.0, hand)
    swapped = hand[:-1] + ["9筒"]
    assert stab.update(12.0, swapped)["discard"] is None     # 第一帧先保留
    out = stab.update(13.0, swapped)
    assert out["discard"] == "3筒"                            # 13→13：打出 3筒、摸进 9筒


# ---------------------------------------------------------------------------
# 用户纠正按轨迹长期有效 + 学习库回放
# ---------------------------------------------------------------------------

def test_confirm_persists_on_track_and_revert_restores():
    mem = _mem()
    _upd(mem, 1.0, [_det("5万", 100, conf=0.9)])
    out = _upd(mem, 2.0, [_det("5万", 100, conf=0.9)])
    tid = out[0]["track_id"]
    info = mem.confirm(tid, tile="东风", zone="上家")
    assert info is not None and info["tile"] == "东风" and info["zone"] == "上家"
    mem.get(tid).fix_id = 77
    # 后续帧模型继续给错牌名/错归属：用户纠正后的轨迹不再被改
    for i in range(4):
        out = _upd(mem, 3.0 + i, [_det("6万", 100, zone="下家", conf=0.95)])
        assert out[0]["tile"] == "东风" and out[0]["zone"] == "上家"
        assert out[0]["corrected"] is True and out[0]["correction_id"] == 77
    # 撤销纠正：恢复为自动识别
    assert mem.revert(77) == 1
    assert mem.get(tid).user_fixed is False
    assert mem.get(tid).label is None


def test_memory_lookup_fix_applies_to_one_track_only():
    calls = []

    def lookup(first_t, box):
        calls.append((first_t, box))
        return {"id": 42, "tile": "东风", "zone": "上家"}

    mem = _mem(memory_lookup=lookup)
    out = _upd(mem, 1.0, [_det("1万", 100), _det("2万", 400)])
    assert len(out) == 2
    restored = [r for r in out if r["user"]]
    assert len(restored) == 1 and restored[0]["tile"] == "东风" and restored[0]["zone"] == "上家"
    assert restored[0]["correction_id"] == 42


def test_lookup_track_fix_rejects_far_time(tmp_path):
    pytest.importorskip("numpy")
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    video = tmp_path / "v.mp4"
    ldir = tmp_path / "learning"
    box = [100, 100, 180, 220]
    saved = record_table_correction(
        video, 58.0,
        [{"box": box, "predicted": "2万", "prev_zone": "对家", "tile": "西风", "zone": "下家", "delete": False}],
        frame=frame, learning_dir=ldir,
    )
    assert lookup_track_fix(video, 58.5, box, learning_dir=ldir) is not None
    # 35 秒后同位置出现的另一张牌不能套用这条纠正
    assert lookup_track_fix(video, 93.0, box, learning_dir=ldir) is None
    assert saved["ids"]


def test_hide_record_matches_regardless_of_time_and_saves_negative_sample(tmp_path):
    """"不是牌"的结论按位置长期有效：不管过多久、同一位置再被检测到都要继续忽略；忽略时也存一张样本图。"""
    pytest.importorskip("numpy")
    frame = np.full((360, 640, 3), 30, dtype=np.uint8)
    video = tmp_path / "v.mp4"
    ldir = tmp_path / "learning"
    box = [100, 100, 180, 220]
    saved = record_table_correction(
        video, 58.0,
        [{"box": box, "predicted": "1万", "prev_zone": "对家", "tile": "", "zone": "我", "delete": True}],
        frame=frame, learning_dir=ldir,
    )
    assert saved["samples"] == 1
    found = lookup_track_fix(video, 93.0, box, learning_dir=ldir)
    assert found is not None and found["hide"] is True and found["id"] == saved["ids"][0]
    # 不重叠的位置不套用
    assert lookup_track_fix(video, 58.0, [300, 100, 380, 220], learning_dir=ldir) is None


def test_box_in_known_matches_locked_tiles_only():
    from mahjong.vision_auto import _box_in_known

    known = [[100, 100, 180, 220], [400, 100, 480, 220]]
    assert _box_in_known([104, 102, 182, 222], known) is True
    assert _box_in_known([300, 100, 380, 220], known) is False
    assert _box_in_known([700, 100, 780, 220], known) is False


def test_record_and_lookup_track_fix_and_include_table_flag(tmp_path):
    pytest.importorskip("numpy")
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    video = tmp_path / "v.mp4"
    ldir = tmp_path / "learning"
    box = [100, 100, 180, 220]
    saved = record_table_correction(
        video, 10.0,
        [{"box": box, "predicted": "5万", "prev_zone": "我", "tile": "6万", "zone": "我", "delete": False}],
        frame=frame, learning_dir=ldir,
    )
    assert saved["saved"] == 1 and len(saved["ids"]) == 1
    found = lookup_track_fix(video, 10.0, box, learning_dir=ldir)
    assert found is not None
    assert found["id"] == saved["ids"][0] and found["tile"] == "6万" and found["hide"] is False

    auto = {
        "t": 10.0, "table": [{"tile": "5万", "zone": "我", "box": box, "conf": 0.8}],
        "table_by_zone": {"我": ["5万"]}, "hand": [], "hand_tiles": [],
    }
    out_without, _ = apply_corrections_to_auto(video, 10.0, auto, learning_dir=ldir, include_table=False)
    assert out_without["table"][0]["tile"] == "5万"
    out_with, _ = apply_corrections_to_auto(video, 10.0, auto, learning_dir=ldir)
    assert out_with["table"][0]["tile"] == "6万"


# ---------------------------------------------------------------------------
# 落定即锁定
# ---------------------------------------------------------------------------

def test_settle_freezes_box_and_ignores_jitter():
    """落定即锁定：连续稳定 6 帧后冻结位置，检测抖动不再改写框和牌名。"""
    mem = _mem()
    _upd(mem, 1.0, [_det("5万", 100, conf=0.9)])
    out = _upd(mem, 2.0, [_det("5万", 100, conf=0.9)])
    assert out[0]["locked"] is True and out[0]["settled"] is False
    for i in range(6):
        out = _upd(mem, 3.0 + i, [_det("5万", 100, conf=0.9)])
    assert out[0]["settled"] is True
    frozen = list(out[0]["box"])
    # 之后检测抖动 ±6px（< 0.25 张牌宽）不改写框，牌名保持
    for i, dx in enumerate((6, -5, 4, -6, 3)):
        out = _upd(mem, 10.0 + i, [_det("5万", 100 + dx, conf=0.9)])
        assert out[0]["tile"] == "5万" and out[0]["locked"] is True
        assert out[0]["box"] == frozen


def test_settled_track_unlocks_when_pushed_and_reidentifies():
    """落定后被顶走（连续 3 帧位移 > 0.7 张牌）才解锁重识别；单帧抖动不解锁。"""
    mem = _mem()
    _upd(mem, 1.0, [_det("5万", 100, conf=0.9)])
    _upd(mem, 2.0, [_det("5万", 100, conf=0.9)])
    for i in range(6):
        out = _upd(mem, 3.0 + i, [_det("5万", 100, conf=0.9)])
    assert out[0]["settled"] is True
    # 单帧大位移：不解锁
    out = _upd(mem, 9.5, [_det("6万", 160, conf=0.9)])
    assert out[0]["tile"] == "5万" and out[0]["settled"] is True
    # 回到原位：位移计数清零
    out = _upd(mem, 9.8, [_det("5万", 100, conf=0.9)])
    assert out[0]["tile"] == "5万" and out[0]["settled"] is True
    # 被顶走 60px（0.75 张牌宽）连续出现：这是同一张牌被推走了，解锁并重新识别成新看到的牌名
    for i in range(3):
        out = _upd(mem, 10.0 + i, [_det("6万", 160, conf=0.9)])
    assert len(out) == 1
    assert out[0]["tile"] == "6万" and out[0]["locked"] is True
    assert any("大幅移动" in f["reason"] for f in mem.fixes)


# ---------------------------------------------------------------------------
# 稳定错名刷新（动态播放 opt-in）
# ---------------------------------------------------------------------------

def test_stable_refresh_disabled_by_default():
    """默认静态语义：锁定后连续多帧改口也不刷新牌名（既有不变量）。"""
    mem = _mem()
    _upd(mem, 1.0, [_det("5万", 100, conf=0.9)])
    _upd(mem, 2.0, [_det("5万", 100, conf=0.9)])
    assert out_tile(_upd(mem, 2.0, [_det("5万", 100, conf=0.9)])) == "5万"
    for i in range(5):
        out = _upd(mem, 3.0 + i, [_det("6万", 100, conf=0.95)])
        assert out[0]["tile"] == "5万"


def test_stable_refresh_fixes_locked_wrong_tile_when_opted_in():
    """开启后：首帧锁错（南风），后续稳定连续多帧认对（西风）→ 刷新成西风。"""
    mem = _mem(allow_stable_refresh=True)
    _upd(mem, 1.0, [_det("南风", 100, conf=0.9)])
    out = _upd(mem, 2.0, [_det("南风", 100, conf=0.9)])
    assert out[0]["tile"] == "南风" and out[0]["locked"] is True
    for i in range(3):
        out = _upd(mem, 3.0 + i, [_det("西风", 100, conf=0.9)])
    assert out[0]["tile"] == "西风"
    assert out[0]["source"] == "refresh"
    assert any("刷新锁错牌名" in f["reason"] for f in mem.fixes)


def test_stable_refresh_requires_consistent_frames_and_high_conf():
    """单帧改口 / 低置信 / 牌名来回跳都不刷新，防动态抖动误改。"""
    mem = _mem(allow_stable_refresh=True)
    _upd(mem, 1.0, [_det("南风", 100, conf=0.9)])
    _upd(mem, 2.0, [_det("南风", 100, conf=0.9)])
    # 单帧改口
    assert out_tile(_upd(mem, 3.0, [_det("西风", 100, conf=0.95)])) == "南风"
    # 低置信连续 4 帧
    for i in range(4):
        assert out_tile(_upd(mem, 4.0 + i, [_det("西风", 100, conf=0.5)])) == "南风"
    # 高置信但牌名来回跳（西风/北风交替）
    for i in range(6):
        assert out_tile(_upd(mem, 9.0 + i, [_det("西风" if i % 2 == 0 else "北风", 100, conf=0.9)])) == "南风"


def test_stable_refresh_never_overrides_user_or_event_frozen():
    """用户确认过 / 绑定牌局事件的牌，位置可以更新但牌名绝不被自动刷新。"""
    mem = _mem(allow_stable_refresh=True)
    _upd(mem, 1.0, [_det("南风", 100, conf=0.9)])
    out = _upd(mem, 2.0, [_det("南风", 100, conf=0.9)])
    tid = out[0]["track_id"]
    mem.confirm(tid, tile="南风", zone="我")  # 用户确认
    for i in range(5):
        out = _upd(mem, 3.0 + i, [_det("西风", 100, conf=0.95)])
        assert out[0]["tile"] == "南风"


# ---------------------------------------------------------------------------
# 画面质量加权 + 连续帧去相关（Step 2，opt-in）
# ---------------------------------------------------------------------------

def test_quality_weighting_blurry_frame_not_used_as_evidence():
    """低清晰度（模糊）帧只用于追踪，不作为牌名投票证据；清晰帧正常锁定。"""
    mem = _mem(quality_weighting=True)
    for i in range(4):
        out = _upd(mem, 1.0 + i, [_det("南风", 100, conf=0.95, sharpness=10.0, brightness=120.0)])
    assert out[0]["tile"] in ("?", "") or out[0]["locked"] is False
    for i in range(2):
        out = _upd(mem, 10.0 + i, [_det("西风", 100, conf=0.95, sharpness=300.0, brightness=120.0)])
    assert out[0]["tile"] == "西风" and out[0]["locked"] is True


def test_quality_weighting_decorrelates_adjacent_same_tile_frames():
    """相邻 0.1s 内同牌名重复帧打折（不把连续重复帧当独立证据）；间隔 >0.35s 正常计票。"""
    mem = _mem(quality_weighting=True, lock_votes=1.5, lock_min_hits=2)
    # 0.1s 间隔两帧：0.9 + 0.45 = 1.35 < 1.5，不锁定
    out = _upd(mem, 1.0, [_det("5万", 100, conf=0.9, sharpness=300.0, brightness=120.0)])
    out = _upd(mem, 1.1, [_det("5万", 100, conf=0.9, sharpness=300.0, brightness=120.0)])
    assert out[0]["locked"] is False
    # 第三帧（0.1s 后）再 +0.45 → 1.8 ≥ 1.5 锁定
    out = _upd(mem, 1.2, [_det("5万", 100, conf=0.9, sharpness=300.0, brightness=120.0)])
    assert out[0]["locked"] is True and out[0]["tile"] == "5万"
    # 间隔 1.0s 的两帧不打折：1.8 直接锁定
    mem2 = _mem(quality_weighting=True, lock_votes=1.5, lock_min_hits=2)
    _upd(mem2, 1.0, [_det("6万", 100, conf=0.9, sharpness=300.0, brightness=120.0)])
    out = _upd(mem2, 2.0, [_det("6万", 100, conf=0.9, sharpness=300.0, brightness=120.0)])
    assert out[0]["locked"] is True and out[0]["tile"] == "6万"


def test_quality_weighting_blurry_frame_does_not_refresh_locked_label():
    """已锁定牌名后，模糊帧即使分类给出不同牌名也不累积刷新证据。"""
    mem = _mem(allow_stable_refresh=True, quality_weighting=True)
    _upd(mem, 1.0, [_det("南风", 100, conf=0.95, sharpness=300.0, brightness=120.0)])
    out = _upd(mem, 2.0, [_det("南风", 100, conf=0.95, sharpness=300.0, brightness=120.0)])
    assert out[0]["tile"] == "南风" and out[0]["locked"] is True
    for i in range(5):
        out = _upd(mem, 3.0 + i, [_det(
            "西风", 100, conf=0.95, sharpness=10.0, brightness=120.0,
            cls_tile="西风", cls_conf=0.95,
        )])
        assert out[0]["tile"] == "南风"


# ---------------------------------------------------------------------------
# 画面质量加权 + 连续帧去相关（Step 2，opt-in）
# ---------------------------------------------------------------------------

def test_quality_weighting_blurry_frame_not_used_as_evidence():
    """低清晰度（模糊）帧只用于追踪，不作为牌名投票证据；清晰帧正常锁定。"""
    mem = _mem(quality_weighting=True)
    for i in range(4):
        out = _upd(mem, 1.0 + i, [_det("南风", 100, conf=0.95, sharpness=10.0, brightness=120.0)])
    assert out[0]["tile"] in ("?", "") or out[0]["locked"] is False
    for i in range(2):
        out = _upd(mem, 10.0 + i, [_det("西风", 100, conf=0.95, sharpness=300.0, brightness=120.0)])
    assert out[0]["tile"] == "西风" and out[0]["locked"] is True


def test_quality_weighting_decorrelates_adjacent_same_tile_frames():
    """相邻 0.1s 内同牌名重复帧打折（不把连续重复帧当独立证据）；间隔 >0.35s 正常计票。"""
    mem = _mem(quality_weighting=True, lock_votes=1.5, lock_min_hits=2)
    # 0.1s 间隔两帧：0.9 + 0.45 = 1.35 < 1.5，不锁定
    out = _upd(mem, 1.0, [_det("5万", 100, conf=0.9, sharpness=300.0, brightness=120.0)])
    out = _upd(mem, 1.1, [_det("5万", 100, conf=0.9, sharpness=300.0, brightness=120.0)])
    assert out[0]["locked"] is False
    # 第三帧（0.1s 后）再 +0.45 → 1.8 ≥ 1.5 锁定
    out = _upd(mem, 1.2, [_det("5万", 100, conf=0.9, sharpness=300.0, brightness=120.0)])
    assert out[0]["locked"] is True and out[0]["tile"] == "5万"
    # 间隔 1.0s 的两帧不打折：1.8 直接锁定
    mem2 = _mem(quality_weighting=True, lock_votes=1.5, lock_min_hits=2)
    _upd(mem2, 1.0, [_det("6万", 100, conf=0.9, sharpness=300.0, brightness=120.0)])
    out = _upd(mem2, 2.0, [_det("6万", 100, conf=0.9, sharpness=300.0, brightness=120.0)])
    assert out[0]["locked"] is True and out[0]["tile"] == "6万"


def test_quality_weighting_blurry_frame_does_not_refresh_locked_label():
    """已锁定牌名后，模糊帧即使分类给出不同牌名也不累积刷新证据。"""
    mem = _mem(allow_stable_refresh=True, quality_weighting=True)
    _upd(mem, 1.0, [_det("南风", 100, conf=0.95, sharpness=300.0, brightness=120.0)])
    out = _upd(mem, 2.0, [_det("南风", 100, conf=0.95, sharpness=300.0, brightness=120.0)])
    assert out[0]["tile"] == "南风" and out[0]["locked"] is True
    for i in range(5):
        out = _upd(mem, 3.0 + i, [_det(
            "西风", 100, conf=0.95, sharpness=10.0, brightness=120.0,
            cls_tile="西风", cls_conf=0.95,
        )])
        assert out[0]["tile"] == "南风"


# ---------------------------------------------------------------------------
# R8：已锁定牌间歇分类复核 + 稳定刷新容忍跳过帧 / moved + 输出当前检测框
# ---------------------------------------------------------------------------

def test_lock_recheck_ids_prefers_det_mismatch_and_locked_boxes_excludes():
    mem = _mem(allow_stable_refresh=True, live_tracking=True, lock_min_hits=1)
    _upd(mem, 1.0, [_det("南风", 100, conf=0.95), _det("5万", 400, conf=0.95)])
    out = _upd(mem, 2.0, [_det("南风", 100, conf=0.95), _det("5万", 400, conf=0.95)])
    assert [r["tile"] for r in out] == ["南风", "5万"]
    tid_bad = [r["track_id"] for r in out if r["tile"] == "南风"][0]
    # 下一帧已锁定牌跳过分类：第一张检测标签变成西风（与锁定牌名不一致）→ 复核优先挑它
    _upd(mem, 3.0, [
        _det("西风", 100, conf=0.9, cls_skipped=True),
        _det("5万", 400, conf=0.9, cls_skipped=True),
    ])
    assert mem.pick_recheck_ids(4.0, budget=1) == [tid_bad]
    assert len(mem.locked_boxes()) == 2
    assert len(mem.locked_boxes(exclude_ids=[tid_bad])) == 1


def test_refresh_survives_skipped_frames():
    mem = _mem(allow_stable_refresh=True, live_tracking=True, lock_min_hits=1)
    _upd(mem, 1.0, [_det("南风", 100, conf=0.95)])
    out = _upd(mem, 2.0, [_det("南风", 100, conf=0.95)])
    assert out[0]["tile"] == "南风" and out[0]["locked"] is True
    # 第 1 次复核：检测仍说南风（可信），分类说西风 0.95
    _upd(mem, 3.0, [_det("南风", 100, conf=0.9, cls_tile="西风", cls_conf=0.95)])
    # 中间夹一帧跳过分类（cls_skipped）：不清空已累积证据
    _upd(mem, 4.0, [_det("南风", 100, conf=0.9, cls_skipped=True)])
    # 第 2 次复核：同样西风 → 达到 refresh_frames=2 且证据 >=1.0 → 刷新
    out = _upd(mem, 5.0, [_det("南风", 100, conf=0.9, cls_tile="西风", cls_conf=0.95)])
    assert out[0]["tile"] == "西风" and out[0]["source"] == "refresh"


def test_refresh_stale_evidence_expires():
    mem = _mem(allow_stable_refresh=True, live_tracking=True, lock_min_hits=1, refresh_window=2.0)
    _upd(mem, 1.0, [_det("南风", 100, conf=0.95)])
    _upd(mem, 2.0, [_det("南风", 100, conf=0.95)])
    _upd(mem, 3.0, [_det("南风", 100, conf=0.9, cls_tile="西风", cls_conf=0.95)])
    # 跳过分类且超过 refresh_window(2s) → 之前累积的证据作废
    _upd(mem, 6.0, [_det("南风", 100, conf=0.9, cls_skipped=True)])
    out = _upd(mem, 7.0, [_det("南风", 100, conf=0.9, cls_tile="西风", cls_conf=0.95)])
    assert out[0]["tile"] == "南风"


def test_refresh_moved_tracks_opt_in():
    def _run(refresh_moved):
        mem = _mem(allow_stable_refresh=True, live_tracking=True, lock_min_hits=1,
                   refresh_moved=refresh_moved)
        _upd(mem, 1.0, [_det("南风", 100, conf=0.95)])
        out = _upd(mem, 2.0, [_det("南风", 100, conf=0.95)])
        tid = out[0]["track_id"]
        mem._tracks[tid].moved = True   # 曾经被推动过（位置大幅变化后落定）
        for i in range(2):
            out = _upd(mem, 3.0 + i, [_det("南风", 100, conf=0.9, cls_tile="西风", cls_conf=0.95)])
        return out[0]["tile"]
    assert _run(False) == "南风"
    assert _run(True) == "西风"


def test_row_box_mode_current_uses_latest_detection_box():
    def _run(mode):
        mem = _mem(row_box_mode=mode)
        for i in range(8):
            _upd(mem, 1.0 + i, [_det("5万", 100)])
        out = _upd(mem, 9.0, [_det("5万", 110)])   # 小幅位移（未触发解锁）
        return out[0]["box"][0], out[0]["settled"]
    x_settled, settled = _run("settled")
    x_current, settled2 = _run("current")
    assert settled and settled2
    assert x_settled == pytest.approx(100.0, abs=0.5)
    assert x_current == pytest.approx(110.0, abs=0.5)


# ---------------------------------------------------------------------------
# R8-P1b：强分类证据单帧刷新（strong_refresh）
# ---------------------------------------------------------------------------

def test_strong_refresh_applies_on_single_strong_frame():
    def _run(strong):
        mem = _mem(allow_stable_refresh=True, live_tracking=True, lock_min_hits=1,
                   strong_refresh=strong)
        _upd(mem, 1.0, [_det("南风", 100, conf=0.95)])
        out = _upd(mem, 2.0, [_det("南风", 100, conf=0.95)])
        assert out[0]["tile"] == "南风" and out[0]["locked"] is True
        # 单帧：检测标签与分类复核都指向西风 0.95 → 开启时当帧即改判
        out = _upd(mem, 3.0, [_det("西风", 100, conf=0.95, det_tile="西风", cls_tile="西风", cls_conf=0.95)])
        return out[0]["tile"], out[0]["source"]
    assert _run(True) == ("西风", "strong_refresh")
    assert _run(False) == ("南风", "auto")


def test_strong_refresh_needs_det_agreement_or_very_high_conf():
    mem = _mem(allow_stable_refresh=True, live_tracking=True, lock_min_hits=1, strong_refresh=True)
    _upd(mem, 1.0, [_det("南风", 100, conf=0.95)])
    out = _upd(mem, 2.0, [_det("南风", 100, conf=0.95)])
    assert out[0]["tile"] == "南风"
    # 检测仍说南风、分类只有 0.92（低于 any_conf 0.97）→ 不单帧改判
    out = _upd(mem, 3.0, [_det("南风", 100, conf=0.95, cls_tile="西风", cls_conf=0.92)])
    assert out[0]["tile"] == "南风"
    # 检测同向（西风）+ 分类 0.92 → 单帧改判
    out = _upd(mem, 4.0, [_det("西风", 100, conf=0.95, det_tile="西风", cls_tile="西风", cls_conf=0.92)])
    assert out[0]["tile"] == "西风"


def test_strong_refresh_skips_user_fixed_and_disabled_in_static_mode():
    # 静态链路（live_tracking=False）即使开 strong_refresh 也不生效
    mem = _mem(allow_stable_refresh=True, live_tracking=False, lock_min_hits=1, strong_refresh=True)
    _upd(mem, 1.0, [_det("南风", 100, conf=0.95)])
    out = _upd(mem, 2.0, [_det("南风", 100, conf=0.95)])
    out = _upd(mem, 3.0, [_det("西风", 100, conf=0.95, det_tile="西风", cls_tile="西风", cls_conf=0.95)])
    assert out[0]["tile"] == "南风"


def test_gone_track_is_revived_instead_of_duplicate_history():
    """R8-P4：已确认后离开画面的牌（_gone）在原位置重现 → 复活原轨迹，不新建重复条目。"""
    mem = _mem(live_tracking=True)
    row = _det("5万", 100)
    for k in range(5):
        _upd(mem, 1.0 + k * 0.5, [row])
    first = mem.history_rows()
    assert len(first) == 1
    tid, seq = first[0]["track_id"], first[0]["seq"]
    t = 3.5
    for _ in range(50):          # 长时间看不到：misses 超过 remove_locked_after → 进 _gone
        t += 0.4
        _upd(mem, t, [])
    assert [r["track_id"] for r in mem.history_rows()] == [tid]
    t += 0.4
    _upd(mem, t, [row])          # 同一位置再次看到同一张牌
    hist = mem.history_rows()
    assert len(hist) == 1 and hist[0]["track_id"] == tid and hist[0]["seq"] == seq


def test_gone_track_not_revived_by_different_tile_at_same_spot():
    """_gone 复活要求牌名一致：同位置出现另一张牌名不同的牌 → 正常新建一条。"""
    mem = _mem(live_tracking=True)
    row = _det("5万", 100)
    for k in range(5):
        _upd(mem, 1.0 + k * 0.5, [row])
    t = 3.5
    for _ in range(50):
        t += 0.4
        _upd(mem, t, [])
    t += 0.4
    _upd(mem, t, [_det("6万", 100)])
    _upd(mem, t + 0.5, [_det("6万", 100)])
    assert len(mem.history_rows()) == 2


# ---------------------------------------------------------------------------
# R8-P5：relabel 后历史旧条目同步
# ---------------------------------------------------------------------------

def test_relabel_after_confirmation_syncs_history_entry_in_place():
    """已进入弃牌历史的轨迹被改判牌名：旧历史条目原地同步为新牌名（不新增条目、序号/时间不变）。"""
    mem = _mem(allow_stable_refresh=True, live_tracking=True, lock_min_hits=1, strong_refresh=True)
    _upd(mem, 1.0, [_det("南风", 100, conf=0.95)])
    _upd(mem, 2.0, [_det("南风", 100, conf=0.95)])
    hist = mem.history_rows()
    assert len(hist) == 1 and hist[0]["tile"] == "南风"
    tid, seq, first_t = hist[0]["track_id"], hist[0]["seq"], hist[0]["first_t"]
    # 单帧强分类证据把这张牌改判为 西风
    out = _upd(mem, 3.0, [_det("西风", 100, conf=0.95, det_tile="西风", cls_tile="西风", cls_conf=0.95)])
    assert out[0]["tile"] == "西风" and out[0]["source"] == "strong_refresh"
    hist2 = mem.history_rows()
    assert len(hist2) == 1, "改判不能把同一张牌变成两条历史"
    assert hist2[0]["track_id"] == tid and hist2[0]["seq"] == seq and hist2[0]["first_t"] == first_t
    assert hist2[0]["tile"] == "西风", "旧历史条目要跟着新牌名同步"


def test_copies_rule_does_not_rename_meld_or_claimed_tiles():
    """副本改判只改普通弃牌：副露牌（meld_id）和已被认领的弃牌（claimed）的牌名被副露组/历史引用，不动。"""
    from mahjong.table_memory import ACTIVE, TileTrack

    mem = _mem()

    def track(tid, conf, **kw):
        tr = TileTrack(track_id=tid, seq=tid, box=[100.0 + 150 * tid, 300.0, 180.0 + 150 * tid, 410.0],
                       zone="对家", first_t=1.0, first_box=[100.0 + 150 * tid, 300.0, 180.0 + 150 * tid, 410.0],
                       last_t=2.0)
        tr.state = ACTIVE
        tr.hits = 3
        tr.label = "2万"
        tr.label_source = "auto"
        tr.votes = {"2万": conf, "3万": 0.01}
        for k, v in kw.items():
            setattr(tr, k, v)
        mem._tracks[tid] = tr
        return tr

    meld1 = track(1, 0.60, meld_id=1)
    meld2 = track(2, 0.61, meld_id=1)
    claimed = track(3, 0.62, claimed=True, claimed_by="下家")
    normal1 = track(4, 0.99)
    normal2 = track(5, 0.98)
    mem._deal_t = 1.0     # 已经发牌：这些是牌桌上的牌（不是开局旧东西）
    mem._apply_copies_rule(10.0, [])
    # 2万 共 5 张（上限 4）：只能从普通弃牌里挑证据最弱的改判；副露/认领牌不动
    assert meld1.label == "2万" and meld2.label == "2万"
    assert claimed.label == "2万"
    assert [normal1.label, normal2.label].count("2万") <= 1
    assert normal1.label == "3万" or normal2.label == "3万"


# ---------------------------------------------------------------------------
# R8-P7：未归属历史不超过 4 张同牌（实拍 1:35 出现 5 张西风；离线 93–96.7s 5 张发财）
# ---------------------------------------------------------------------------

def _hist_track(mem, tid, tile, conf=0.95, first_t=1.0, gone=False):
    from mahjong.table_memory import ACTIVE, TileTrack

    box = [100.0 + 150 * tid, 300.0, 180.0 + 150 * tid, 410.0]
    tr = TileTrack(track_id=tid, seq=tid, box=box, zone="对家", first_t=first_t, first_box=box,
                   last_t=first_t + 1.0)
    tr.state = ACTIVE
    tr.hits = 3
    tr.confirmed = True
    tr.label = tile
    tr.label_source = "auto"
    tr.votes = {tile: conf}
    if gone:
        tr.removed = True
        mem._gone.append(tr)
    else:
        mem._tracks[tid] = tr
    return tr


def test_history_rows_never_exceeds_copies():
    """同一种牌最多 copies_of 张：5 张西风里证据最弱（票数份额最低）的那条不显示。"""
    mem = _mem(live_tracking=True)
    mem._deal_t = 1.0
    for i, conf in enumerate([0.99, 0.98, 0.97, 0.96, 0.60], start=1):
        _hist_track(mem, i, "西风", conf=conf)
    rows = mem.history_rows()
    assert sum(1 for r in rows if r["tile"] == "西风") == 4
    assert all(r["track_id"] != 5 for r in rows)       # 最弱的第 5 条被压掉
    # 其余牌名不受影响：再来 4 张北风全部保留
    for i in range(6, 10):
        _hist_track(mem, i, "北风", conf=0.95)
    rows = mem.history_rows()
    assert sum(1 for r in rows if r["tile"] == "西风") == 4
    assert sum(1 for r in rows if r["tile"] == "北风") == 4


def test_copies_rule_counts_gone_history_tracks():
    """已离开画面但仍在弃牌历史（_gone）的牌也要计入 4 张上限：第 5 张（live）被改判为次选。"""
    mem = _mem(live_tracking=True)
    mem._deal_t = 1.0
    for i in range(1, 5):
        _hist_track(mem, i, "西风", conf=0.99, gone=True)
    live = _hist_track(mem, 9, "西风", conf=0.60, gone=False)
    live.votes = {"西风": 0.60, "北风": 0.10}
    mem._apply_copies_rule(10.0, [])
    assert live.label == "北风" and live.label_source == "rule"
    assert sum(1 for r in mem.history_rows() if r["tile"] == "西风") == 4


# ---------------------------------------------------------------------------
# R8-P11 阶段A：已确认牌名锁定（强单帧只记 label_conflict 不改写；低质量帧不覆盖）
# ---------------------------------------------------------------------------

def _strong(cls_tile="西风", det_tile="西风", conf=0.95, x=100, **extra):
    return _det(cls_tile, x, conf=conf, det_tile=det_tile, cls_tile=cls_tile, cls_conf=conf, **extra)


def test_confirmed_label_not_overwritten_by_single_strong_frame_logs_conflict():
    """已确认牌名：仅凭单帧 conf>=0.97（检测不同向）只记 label_conflict，不改写历史牌名。"""
    mem = _mem(allow_stable_refresh=True, live_tracking=True, lock_min_hits=1, strong_refresh=True)
    for i in range(3):
        _upd(mem, 1.0 + i * 0.5, [_det("南风", 100, conf=0.95)])
    tr = next(iter(mem._tracks.values()))
    assert tr.label == "南风" and tr.confirmed and tr.hits >= 3
    # 检测仍说 南风、分类说 西风 0.99：conf>=any_conf(0.97) 但检测不同向 → 已确认牌名只记冲突
    out = _upd(mem, 3.0, [_det("南风", 100, conf=0.95, det_tile="南风", cls_tile="西风", cls_conf=0.99)])
    assert out[0]["tile"] == "南风", "已确认牌名不能被单帧强证据改写"
    assert tr.label == "南风"
    assert tr.label_conflict and tr.label_conflict["conflict"] == "西风"
    assert any(c["track_id"] == tr.track_id and c["conflict"] == "西风" for c in mem.label_conflicts)
    assert len(mem.history_rows()) == 1 and mem.history_rows()[0]["tile"] == "南风"


def test_locked_label_not_overwritten_by_low_quality_frame():
    """低质量帧（quality_factor<1）即使检测分类同向也只记冲突，不改已确认牌名。"""
    mem = _mem(allow_stable_refresh=True, live_tracking=True, lock_min_hits=1,
               strong_refresh=True, quality_weighting=True)
    for i in range(3):
        _upd(mem, 1.0 + i * 0.5, [_det("南风", 100, conf=0.95, sharpness=200.0)])
    tr = next(iter(mem._tracks.values()))
    assert tr.label == "南风" and tr.hits >= 3
    out = _upd(mem, 3.0, [_strong("西风", "西风", 0.95, sharpness=60.0)])   # q = 0.5 < 1
    assert out[0]["tile"] == "南风" and tr.label == "南风"
    assert tr.label_conflict and tr.label_conflict["conflict"] == "西风"


def test_locked_high_quality_det_agree_still_accepts_strong_refresh():
    """已确认牌名在「高质量帧 + 检测分类同向」下仍接受单帧强刷新（保持 R8-P1b 纠错能力）。"""
    mem = _mem(allow_stable_refresh=True, live_tracking=True, lock_min_hits=1,
               strong_refresh=True, quality_weighting=True)
    for i in range(3):
        _upd(mem, 1.0 + i * 0.5, [_det("南风", 100, conf=0.95, sharpness=200.0)])
    tr = next(iter(mem._tracks.values()))
    assert tr.hits >= 3
    out = _upd(mem, 3.0, [_strong("西风", "西风", 0.95, sharpness=200.0)])
    assert out[0]["tile"] == "西风" and out[0]["source"] == "strong_refresh"
    assert not mem.label_conflicts


def test_young_track_before_lock_still_accepts_strong_refresh():
    """未到锁定门槛（hits < label_lock_hits）的新牌仍接受单帧强刷新（保持 R8-P1b 的纠错能力）。"""
    mem = _mem(allow_stable_refresh=True, live_tracking=True, lock_min_hits=1, strong_refresh=True)
    _upd(mem, 1.0, [_det("南风", 100, conf=0.95)])
    _upd(mem, 2.0, [_det("南风", 100, conf=0.95)])
    tr = next(iter(mem._tracks.values()))
    assert tr.hits == 2 and tr.hits < mem.label_lock_hits
    out = _upd(mem, 3.0, [_strong("西风", "西风", 0.95)])
    assert out[0]["tile"] == "西风" and out[0]["source"] == "strong_refresh"


def test_user_fixed_confirmed_label_is_highest_priority():
    """user_fixed 最高优先：任何强 / 多帧证据都不能改。"""
    mem = _mem(allow_stable_refresh=True, live_tracking=True, lock_min_hits=1, strong_refresh=True)
    for i in range(3):
        _upd(mem, 1.0 + i * 0.5, [_det("南风", 100, conf=0.95)])
    tr = next(iter(mem._tracks.values()))
    tr.user_fixed = True
    out = _upd(mem, 3.0, [_strong("西风", "西风", 0.99)])
    assert out[0]["tile"] == "南风" and tr.label == "南风"
    assert len(mem.history_rows()) == 1 and mem.history_rows()[0]["tile"] == "南风"


# ---------------------------------------------------------------------------
# R8-P8：模块开关——归属（谁打的）与“动态识别+记牌”解耦
# ---------------------------------------------------------------------------

def test_ownership_off_recognizes_and_counts_without_zone_decisions():
    """归属模块关闭：牌名识别、弃牌历史/记牌照常；不推进轮转、不判 zone。"""
    mem = _mem(ownership=False)
    rows = [_det("5万", 100, conf=0.95), _det("6万", 400, conf=0.95)]
    out = None
    for i in range(4):
        out = _upd(mem, 1.0 + i * 0.5, rows)
    assert {r["tile"] for r in out} == {"5万", "6万"}       # 牌名照常识别
    assert all(r["zone"] == "" for r in out)              # 不判归属
    assert len(mem.history_rows()) == 2                   # 记牌历史照常
    assert mem.summary().get("last_placed") is None        # 不推进轮转


def test_ownership_on_after_off_decides_zones_on_reattribute():
    """关闭时积累的牌，打开归属模块（HUD 顶部“归属：开”）后重推一遍即可判出归属。"""
    mem = _mem(ownership=False)
    rows = [_det("5万", 100, conf=0.95), _det("6万", 400, conf=0.95)]
    for i in range(4):
        _upd(mem, 1.0 + i * 0.5, rows)
    assert all(r["zone"] == "" for r in mem.rows())
    mem.ownership = True
    mem._reattribute(user=True)
    assert any(r["zone"] for r in mem.rows())
    assert mem.summary().get("last_placed") is not None


# ---------------------------------------------------------------------------
# R8-P15：眼镜场景守卫——视线离开牌桌冻结账本、回来后纯几何重配准再关联
# ---------------------------------------------------------------------------

def _gaze_rows():
    return [_det("1万", 100, conf=0.95), _det("2万", 260, conf=0.95), _det("3万", 420, conf=0.95),
            _det("4万", 580, conf=0.95), _det("5万", 740, conf=0.95), _det("6万", 900, conf=0.95)]


def _gaze_setup(**kw):
    mem = _mem(live_tracking=True, lock_min_hits=1, **kw)
    rows = _gaze_rows()
    for k in range(3):
        _upd(mem, 1.0 + k * 0.5, rows)
    return mem, rows


def test_gaze_away_freezes_ledger_and_stops_aging():
    """视线离开（桌面牌与手牌都看不到）：账本原样冻结，轨迹不累加 misses、不老化。"""
    mem, rows = _gaze_setup()
    hist0 = [(r["track_id"], r["tile"], r["seq"], r["first_t"]) for r in mem.history_rows()]
    misses0 = {tid: tr.misses for tid, tr in mem._tracks.items()}
    _upd(mem, 3.0, [], hand_tiles=[])          # 第 1 帧候选离开就冻结，misses 不变
    misses_after_first = {tid: tr.misses for tid, tr in mem._tracks.items()}
    assert misses_after_first == misses0, "候选离开的第一帧起就不能再老化旧牌"
    _upd(mem, 4.0, [], hand_tiles=[])
    assert mem.view_state == "away"
    misses0 = {tid: tr.misses for tid, tr in mem._tracks.items()}
    for k in range(5):
        _upd(mem, 5.0 + k * 1.0, [], hand_tiles=[])
    assert mem.view_state == "away"
    hist1 = [(r["track_id"], r["tile"], r["seq"], r["first_t"]) for r in mem.history_rows()]
    assert hist1 == hist0, "离开期间账本必须一字不动（含顺序与 first_t）"
    assert {tid: tr.misses for tid, tr in mem._tracks.items()} == misses0, "冻结后不能再把旧牌老化成 OCCLUDED"


def test_gaze_long_away_keeps_ledger_across_time_gap():
    """离开 40 秒（超过 reset_gap）再回来：账本仍在（C6 实测原行为是整桌清空重记）。"""
    mem, rows = _gaze_setup()
    hist0 = {r["track_id"] for r in mem.history_rows()}
    for k in range(41):
        _upd(mem, 3.0 + k * 1.0, [], hand_tiles=[])
    back = _upd(mem, 44.0, rows)
    hist1 = {r["track_id"] for r in mem.history_rows()}
    assert hist0 and hist0.issubset(hist1), "长时间看别处后回来，原弃牌账本要保留"
    assert mem.view_state in ("normal", "realign")


def test_gaze_return_shifted_view_realigns_without_duplicate_entries():
    """回来后视角平移 0.25 屏宽：重配准把旧轨迹投到新坐标系并绑回原 track_id，不产生第二套条目。"""
    mem, rows = _gaze_setup()
    ids0 = {r["track_id"] for r in mem.history_rows()}
    for k in range(3):
        _upd(mem, 3.0 + k * 1.0, [], hand_tiles=[])
    shifted = [_det(r["tile"], r["box"][0] + 300, r["box"][1] + 60, conf=0.95) for r in rows]
    _upd(mem, 6.0, shifted)
    hist1 = mem.history_rows()
    assert {r["track_id"] for r in hist1} == ids0, "旧牌必须绑回原 track_id，不能另建一套"
    assert len(hist1) == len(ids0), "回来后未归属条数不应翻倍"
    assert mem.realign_info.get("ok") is True


def test_gaze_realign_failure_does_not_block_new_ledger_entries():
    """配准失败（回来后牌桌本身已变）也立刻恢复正常关联：不挂起新框、不吞真新出牌。"""
    mem = _mem(live_tracking=True, lock_min_hits=1, realign_min_inliers=4, away_min_recent_rows=3)
    rows = [_det("1万", 100, conf=0.95), _det("2万", 260, conf=0.95), _det("3万", 420, conf=0.95)]
    for k in range(3):
        _upd(mem, 1.0 + k * 0.5, rows)
    for k in range(3):
        _upd(mem, 3.0 + k * 1.0, [], hand_tiles=[])
    assert mem.view_state == "away"
    shifted = [_det(t, x + 320, 360, conf=0.95) for t, x in (("7万", 100), ("8万", 260), ("9万", 420))]
    _upd(mem, 6.0, shifted)
    assert mem.view_state == "normal"
    assert mem.realign_info.get("ok") is False
    assert not [tr for tr in mem._tracks.values() if tr.pending_association], "不得挂起新框"


def test_gaze_away_with_fake_boxes_still_freezes():
    """S5 型：离开段检测器出一堆随机假框，只要本家手牌消失且旧位置对不上 → 照样冻结不被污染。"""
    mem, rows = _gaze_setup()
    hist0 = [(r["track_id"], r["tile"], r["seq"]) for r in mem.history_rows()]
    fakes = [_det("白板", 1500 + (k % 3) * 150, 60 + (k // 3) * 220, conf=0.4) for k in range(7)]
    for k in range(5):
        _upd(mem, 3.0 + k * 0.5, fakes, hand_tiles=[])
    assert mem.view_state == "away"
    hist1 = [(r["track_id"], r["tile"], r["seq"]) for r in mem.history_rows()]
    assert hist1 == hist0, "假框不能污染冻结账本、不能新建账本条目"


def test_backward_seek_still_resets_ledger():
    """用户主动往回拖进度条仍是完整 reset（语义不变，不与“视线离开”混为一谈）。"""
    mem, rows = _gaze_setup()
    assert mem.history_rows()
    _upd(mem, 0.4, rows)          # t 比 last_t 小 >0.5s → 显式回退
    assert mem.history_rows() == []


def test_gaze_guard_off_keeps_previous_behaviour():
    """关掉守卫（gaze_guard=False）时行为与改造前一致：离开帧照常老化轨迹。"""
    mem, rows = _gaze_setup(gaze_guard=False)
    misses0 = {tid: tr.misses for tid, tr in mem._tracks.items()}
    for k in range(4):
        _upd(mem, 3.0 + k * 1.0, [], hand_tiles=[])
    assert mem.view_state == "normal"
    assert any(tr.misses > misses0.get(tr.track_id, 0) for tr in mem._tracks.values())


# ---------------------------------------------------------------------------
# R8-P11B（阶段 B）：_revive_gone 旧牌复活放宽（被推走后重现 + 复合证据 + 一对一 + 歧义待确认）
# ---------------------------------------------------------------------------

def _push_setup():
    """两张已确认旧牌：西风@400、9万@700；喂 4 帧稳定，再让西风消失 4 帧进 _gone。"""
    mem = _mem(live_tracking=True, remove_locked_after=3, lock_min_hits=1)
    for k in range(4):
        _upd(mem, 1.0 + k * 0.5, [_det("西风", 400, conf=0.95), _det("9万", 700, conf=0.95)])
    h0 = {r["tile"]: r for r in mem.history_rows()}
    tid = h0["西风"]["track_id"]
    for k in range(4):
        _upd(mem, 3.5 + k * 0.5, [_det("9万", 700, conf=0.95)])
    assert any(t.track_id == tid for t in mem._gone)
    return mem, h0["西风"], tid


def test_old_tile_pushed_while_new_tile_appears_old_revived_new_created():
    """旧西风被推走 1.2 张牌（本帧 9万 同向移动提供局部运动证据），同时真正出现新四筒：
    旧西风复活原 track_id/seq/first_t；新四筒正常新建事件；历史不重复。"""
    mem, xf0, tid = _push_setup()
    out = _upd(mem, 5.6, [
        _det("9万", 700 - 96, conf=0.95),     # 同排被推走 1.2 张牌（80px/张）
        _det("西风", 400 - 96, conf=0.95),    # 旧西风被推走 1.2 张牌后重现
        _det("4筒", 1100, conf=0.92),         # 真正的新出牌
    ])
    xf = next(r for r in out if r["tile"] == "西风")
    assert xf["track_id"] == tid and xf["seq"] == xf0["seq"] and xf["first_t"] == xf0["first_t"]
    four = next(r for r in mem.rows() if r["tile"] == "4筒")
    assert four["track_id"] != tid and four["seq"] > xf0["seq"]
    # 第二帧（同一批检测再喂一次）：新四筒确认进入历史，旧西风仍只有 1 条
    _upd(mem, 6.0, [
        _det("9万", 700 - 96, conf=0.95),
        _det("西风", 400 - 96, conf=0.95),
        _det("4筒", 1100, conf=0.92),
    ])
    hist = mem.history_rows()
    assert sum(1 for r in hist if r["tile"] == "西风") == 1
    assert sum(1 for r in hist if r["tile"] == "4筒") == 1
    assert sum(1 for r in hist if r["track_id"] == tid) == 1


def test_mismatch_high_conf_is_not_revived():
    """异牌名 + conf≥0.70：一票否决，当新牌（不复用旧 track_id）。"""
    mem, xf0, tid = _push_setup()
    rows = [_det("9万", 700 - 96, conf=0.95), _det("4筒", 400 - 96, conf=0.85)]
    out = _upd(mem, 5.6, rows)
    four = next(r for r in out if r["tile"] == "4筒")
    assert four["track_id"] != tid
    _upd(mem, 6.0, rows)        # 第二帧：新四筒确认进历史
    hist = mem.history_rows()
    assert sum(1 for r in hist if r["tile"] == "西风") == 1     # 原西风历史仍在
    assert sum(1 for r in hist if r["tile"] == "4筒") == 1     # 新牌
    assert not any(r["track_id"] == tid for r in hist if r["tile"] == "4筒")


def test_displaced_revival_needs_local_motion_evidence():
    """异名 conf<0.70 不能单独复活：没有本帧局部运动同向证据时，移位后的低置信异名框不复用旧轨迹。"""
    mem, xf0, tid = _push_setup()
    # 只喂一张移位 1.2 张牌、异名且低置信的检测（9万 不动 → 没有局部运动证据）
    out = _upd(mem, 5.6, [_det("9万", 700, conf=0.95), _det("4筒", 400 - 96, conf=0.60)])
    four = next(r for r in out if r["tile"] == "4筒" or r["track_id"] == tid)
    assert four["track_id"] != tid, "无局部运动证据的移位异名低置信不能复活旧轨迹"


def test_revival_ambiguity_goes_pending_association_not_forced():
    """一个检测同时靠近两条 _gone 旧轨迹（同分）→ 歧义，进 pending_association，不强制复活任何一条。"""
    mem = _mem(live_tracking=True, remove_locked_after=3, lock_min_hits=1)
    for k in range(4):
        _upd(mem, 1.0 + k * 0.5, [_det("西风", 400, conf=0.95), _det("西风", 480, conf=0.95)])
    tids = [t.track_id for t in mem._tracks.values()]
    # 接下来 4 帧都看不到这两张（只喂手牌让它们漏检 → 进 _gone）
    for k in range(4):
        _upd(mem, 3.5 + k * 0.5, [])
    assert len([t for t in mem._gone if t.track_id in tids]) == 2
    # 一个新检测正好落在两者中间（距两条旧轨迹各 0.5 张牌，同分）
    out = _upd(mem, 5.6, [_det("西风", 440, conf=0.95)])
    assert all(r["track_id"] not in tids for r in out if r["tile"] == "西风"), "歧义时不能强制复活旧 track_id"
    assert not any(t.track_id in tids for t in mem._tracks.values())
    pend = [t for t in mem._tracks.values() if getattr(t, "pending_association", False)]
    assert pend and pend[0].assoc_candidates, "歧义检测应建 pending_association 临时轨迹并带候选"


def test_revival_keeps_user_marks_and_zone():
    """复活保留原 track_id、seq、first_t、牌名、玩家归属与用户标记。"""
    mem, xf0, tid = _push_setup()
    tr0 = next(t for t in mem._gone if t.track_id == tid)
    tr0.user_fixed = True
    tr0.mark_key = "mk-1"
    tr0.zone = "对家"
    _upd(mem, 5.6, [_det("9万", 700 - 96, conf=0.95), _det("西风", 400 - 96, conf=0.95)])
    tr = mem._tracks.get(tid)
    assert tr is not None and tr.track_id == tid and tr.seq == xf0["seq"] and tr.first_t == xf0["first_t"]
    assert tr.label == "西风" and tr.user_fixed is True and tr.mark_key == "mk-1"
    assert tr.zone == "对家"
