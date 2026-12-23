# -*- coding: utf-8 -*-
"""history_sync 三条纯函数的单元测试（只新增）。"""
from __future__ import annotations

import copy

from mahjong.history_sync import dedupe_same_physical, drop_claimed_meld_discards, pool_balance


def _row(tid=1, tile="白板", first_t=79.0, box=None, seq=None, **kw):
    d = {"track_id": tid, "tile": tile, "first_t": first_t,
         "seq": seq if seq is not None else tid, "box": box or [100, 100, 190, 140],
         "claimed": False, "meld": False}
    d.update(kw)
    return d


def _meld(tile="白板", t=79.157, action="peng", boxes=None, **kw):
    d = {"tile": tile, "t": t, "action": action, "tiles": [tile] * 3}
    if boxes is not None:
        d["boxes"] = boxes
    d.update(kw)
    return d


def test_drop_claimed_meld_discard():
    rows = [_row(10, "白板", 79.0, [100, 100, 190, 140]), _row(11, "西风", 79.0, [500, 100, 590, 140])]
    melds = [_meld("白板", 79.157, boxes=[[100, 100, 190, 140]])]
    kept, removed = drop_claimed_meld_discards(rows, melds)
    assert len(kept) == 1 and kept[0]["tile"] == "西风"
    assert len(removed) == 1 and removed[0]["row"]["track_id"] == 10


def test_drop_claimed_idempotent_and_no_meld():
    rows = [_row(10, "白板", 79.0)]
    assert drop_claimed_meld_discards(rows, [])[0] == rows
    kept1, rem1 = drop_claimed_meld_discards(rows, [_meld()])
    kept2, rem2 = drop_claimed_meld_discards(kept1, [_meld()])
    assert kept1 == kept2 and len(rem1) == 1 and rem2 == []


def test_drop_claimed_does_not_touch_claimed_or_meld():
    rows = [_row(10, "白板", 79.0, claimed=True), _row(11, "白板", 79.0, meld=True)]
    assert len(drop_claimed_meld_discards(rows, [_meld()])[0]) == 2


def test_drop_claimed_ambiguity_keeps_all():
    rows = [_row(10, "白板", 79.0, [100, 100, 190, 140]),
            _row(11, "白板", 79.0, [105, 100, 195, 140])]
    kept, removed = drop_claimed_meld_discards(rows, [_meld()])
    assert len(kept) == 2 and removed == []


def test_drop_claimed_out_of_window():
    rows = [_row(5, "白板", 60.0)]
    assert len(drop_claimed_meld_discards(rows, [_meld(t=79.157)])[0]) == 1


def test_dedupe_same_physical_keeps_earlier():
    rows = [_row(66, "北风", 95.6, [900, 384, 1001, 428], seq=66),
            _row(25, "北风", 74.6, [811, 406, 937, 445], seq=25)]
    kept, removed = dedupe_same_physical(rows)
    assert len(kept) == 1 and kept[0]["track_id"] == 25
    assert len(removed) == 1 and removed[0]["removed"]["track_id"] == 66


def test_dedupe_does_not_merge_legal_two_same_tiles():
    rows = [_row(1, "北风", 70.0, [100, 100, 190, 140]),
            _row(2, "北风", 80.0, [500, 100, 590, 140])]
    assert len(dedupe_same_physical(rows)[0]) == 2


def test_dedupe_does_not_merge_close_in_time():
    rows = [_row(1, "发财", 70.0, [100, 100, 190, 140]),
            _row(2, "发财", 71.0, [103, 102, 193, 142])]
    assert len(dedupe_same_physical(rows)[0]) == 2


def test_pool_balance_conservation_and_over():
    copies = {t: 4 for t in ("西风", "北风", "白板", "5筒")}
    rows = [_row(tile="西风"), _row(tile="西风"), _row(tile="西风"), _row(tile="西风"), _row(tile="西风")]
    hand = ["5筒", "5筒"]
    melds = [_meld("白板")]
    b = pool_balance(rows, hand, melds, copies)
    assert b["seen"]["西风"] == 5 and b["remaining"]["西风"] == -1
    assert b["over"] == {"西风": 1} and b["over_total"] == 1
    assert b["seen"]["白板"] == 3 and b["remaining"]["白板"] == 1
    assert b["remaining"]["5筒"] == 2


def test_empty_and_missing_fields_safe():
    assert drop_claimed_meld_discards([], []) == ([], [])
    assert dedupe_same_physical([]) == ([], [])
    b = pool_balance([], [], [], {"北风": 4})
    assert b["over"] == {} and b["remaining"]["北风"] == 4
    rows = [{"tile": "北风"}]  # 缺 box / first_t / seq
    kept, removed = dedupe_same_physical(rows)
    assert kept == rows and removed == []
    before = copy.deepcopy(rows)
    drop_claimed_meld_discards(rows, [_meld("北风")])
    assert rows == before  # 不原地修改
