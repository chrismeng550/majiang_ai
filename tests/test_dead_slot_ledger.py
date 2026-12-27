# -*- coding: utf-8 -*-
"""牌河死牌稳定账本（DeadSlotLedger）：待判定牌→死牌永久锁定、只增不减、碰撞不改名。"""
from __future__ import annotations

from mahjong.dead_slots import DeadSlotConfig, DeadSlotLedger


def _row(tile, seq, t, tid=None, **kw):
    r = {"tile": tile, "seq": seq, "first_t": t, "track_id": tid if tid is not None else seq,
         "confirmed": True, "tentative": False, "meld": False, "claimed": False, "predeal": False,
         "box": [100 + 80 * seq, 300, 150 + 80 * seq, 360]}
    r.update(kw)
    return r


def test_pending_not_locked_until_confirmed_and_then_immutable():
    dl = DeadSlotLedger(lock_delay_s=2.0)
    # t=10 刚打出：待判定牌，逐帧识别
    out = dl.update([_row("5万", 1, 10.0)], 10.0)
    assert [r["tile"] for r in out] == ["5万"] and not out[0].get("dead")
    assert dl.dead_count() == 0
    # 同一张牌在待判定期改名（当前帧识别结果变化）：仍按实时结果走
    out = dl.update([_row("6万", 1, 10.0)], 10.5)
    assert out[0]["tile"] == "6万" and not out[0].get("dead")
    # t=12.0 超过 2 秒延时 → 转正为死牌，冻结当前牌名
    out = dl.update([_row("6万", 1, 10.0)], 12.1)
    assert dl.dead_count() == 1 and out[0]["dead"] is True and out[0]["tile"] == "6万"
    # 后续帧：重新分类成别的牌名 / 遮挡 / 整行消失 → 死牌名字与存在都不变
    out = dl.update([_row("9筒", 1, 10.0)], 13.0)
    assert [r["tile"] for r in out] == ["6万"] and out[0]["dead"] is True
    out = dl.update([], 14.0)
    assert [r["tile"] for r in out] == ["6万"] and dl.dead_tiles() == ["6万"]


def test_later_discard_locks_previous_tile():
    dl = DeadSlotLedger(lock_delay_s=2.0)
    # 新牌刚打出 0.5s 后下一张又打出来：前一张确认没人要 → 立即锁定为死牌，新牌仍是待判定
    out = dl.update([_row("5万", 1, 10.0), _row("9条", 2, 10.5)], 10.6)
    by = {r["seq"]: r for r in out}
    assert by[1]["dead"] is True and by[1]["tile"] == "5万"
    assert by[2]["dead"] is False and by[2]["tile"] == "9条"
    assert dl.dead_tiles() == ["5万"]


def test_order_append_only_and_meld_claim_removes_only_claimed():
    dl = DeadSlotLedger(lock_delay_s=1.0)
    dl.update([_row("5万", 1, 10.0), _row("9条", 2, 11.0)], 11.1)   # 5万锁定；9条待判定
    out = dl.update([_row("5万", 1, 10.0), _row("9条", 2, 11.0), _row("3筒", 3, 12.5)], 13.0)
    assert [r["tile"] for r in out] == ["5万", "9条", "3筒"]
    assert dl.dead_tiles() == ["5万", "9条"]
    # 3筒被碰走（meld from_track_id=3）：只删被认领的那张，其余死牌保留
    out = dl.update([_row("5万", 1, 10.0), _row("9条", 2, 11.0), _row("3筒", 3, 12.5)], 13.5,
                    melds=[{"action": "peng", "tile": "3筒", "track_ids": [30, 31, 32], "from_track_id": 3}])
    assert dl.dead_tiles() == ["5万", "9条"]
    assert [r["tile"] for r in out] == ["5万", "9条"]


def test_collision_prefers_locked_dead_and_appends_new():
    dl = DeadSlotLedger(lock_delay_s=1.0)
    dl.update([_row("5万", 1, 10.0, box=[100, 300, 150, 360])], 11.5)
    # 新牌 9条 与死牌旧位置重叠（视觉碰撞）：死牌 5万 不改名，9条作为新待判定追加
    out = dl.update([
        _row("5万", 1, 10.0, box=[100, 300, 150, 360]),
        _row("9条", 2, 12.0, box=[150, 300, 200, 360]),
    ], 12.1)
    assert [r["tile"] for r in out] == ["5万", "9条"]
    assert out[0]["dead"] is True and out[1]["dead"] is False


def test_tentative_rows_never_locked():
    dl = DeadSlotLedger(lock_delay_s=0.5)
    out = dl.update([_row("7筒", 1, 10.0, tentative=True)], 20.0)
    assert dl.dead_count() == 0 and out[0]["dead"] is False
    out = dl.update([_row("7筒", 1, 10.0, tentative=True, confirmed=False)], 21.0)
    assert dl.dead_count() == 0


def test_reset_clears_ledger():
    dl = DeadSlotLedger(lock_delay_s=0.5)
    dl.update([_row("5万", 1, 10.0)], 11.0)
    assert dl.dead_count() == 1
    dl.reset()
    assert dl.dead_count() == 0 and dl.dead_tiles() == []


def test_copies_cap_blocks_fifth_same_tile_and_collision_reid():
    dl = DeadSlotLedger(lock_delay_s=1.0)
    # 连续打出 4 张西风（不同轨迹、不同位置）→ 全部入账（最多 4 张）
    rows = [_row("西风", i, 10.0 + i * 1.5, tid=100 + i, box=[100 + 80 * i, 300, 150 + 80 * i, 360])
            for i in range(1, 5)]
    out = dl.update(rows, 18.0)
    assert [r["tile"] for r in out].count("西风") == 4 and dl.dead_tiles().count("西风") == 4
    # 第 5 张“西风”（碰撞后把死牌重新识别成新轨迹）：超过一副牌 4 张上限 → 不追加
    rows5 = rows + [_row("西风", 5, 18.5, tid=105, box=[500, 300, 550, 360])]
    out = dl.update(rows5, 19.0)
    assert [r["tile"] for r in out].count("西风") == 4
    # 死牌旧位置又被新轨迹重新识别成另一个牌名（IoU 高）：优先信死牌，不追加新牌
    rows6 = rows + [_row("北风", 6, 20.0, tid=106, box=[180, 300, 230, 360])]
    out = dl.update(rows6, 20.5)
    assert all(r["tile"] != "北风" for r in out)
    assert [r["tile"] for r in out].count("西风") == 4


def test_copies_cap_respects_locked_own_hand():
    dl = DeadSlotLedger(lock_delay_s=0.5)
    # 本家手牌锁定有 2 张西风 → 河里最多再记 2 张西风
    rows = [_row("西风", i, 10.0 + i, tid=200 + i, box=[100 + 80 * i, 300, 150 + 80 * i, 360])
            for i in range(1, 4)]
    out = dl.update(rows, 14.0, own_hand=["西风", "西风"], copies={"西风": 4})
    assert [r["tile"] for r in out].count("西风") == 2
