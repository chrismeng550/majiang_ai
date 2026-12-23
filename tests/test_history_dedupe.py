# -*- coding: utf-8 -*-
"""history_dedupe 纯函数单元测试（复活与兜底去重）。"""
from __future__ import annotations

from mahjong.history_dedupe import dedupe_history_rows, dedupe_history_rows_detail, revive_gone_match, tile_center_dist


def _gone(tid=7, tile="北风", box=None, last_t=10.0, **kw):
    d = {"track_id": tid, "tile": tile, "label": tile, "box": box or [100, 100, 190, 140],
         "last_t": last_t, "confirmed": True, "hidden": False, "claimed": False,
         "retracted": False, "meld_id": None, "pending_association": False, "predeal": False}
    d.update(kw)
    return d


def _det(tile="北风", box=None, conf=0.9, t=12.0):
    return {"tile": tile, "box": box or [103, 102, 193, 142], "conf": conf, "t": t}


def test_tile_center_dist():
    assert abs(tile_center_dist([100, 100, 190, 140], [103, 102, 193, 142])) < 0.06
    assert tile_center_dist([100, 100, 190, 140], [300, 100, 390, 140]) > 2.0


def test_revive_same_tile_same_box():
    assert revive_gone_match(_det(), [_gone()]) == 7


def test_revive_no_tile_very_close_only():
    assert revive_gone_match(_det(tile="", conf=0.0), [_gone()]) == 7
    far = [103 + 45, 102, 193 + 45, 142]  # 0.5 张牌 > 0.40
    assert revive_gone_match(_det(tile="", box=far), [_gone()]) is None


def test_revive_wrong_label_high_conf_not_revived():
    assert revive_gone_match(_det(tile="西风", conf=0.9), [_gone()]) is None
    assert revive_gone_match(_det(tile="西风", conf=0.3), [_gone()]) == 7


def test_revive_excluded_states():
    for kw in ({"claimed": True}, {"meld_id": 3}, {"predeal": True},
               {"hidden": True}, {"confirmed": False}, {"retracted": True}):
        assert revive_gone_match(_det(), [_gone(**kw)]) is None, kw


def test_revive_age_and_distance_limits():
    assert revive_gone_match(_det(t=12.0), [_gone(last_t=10.0)], max_age=1.5) is None
    assert revive_gone_match(_det(box=[300, 100, 390, 140]), [_gone()]) is None
    assert revive_gone_match(_det(t=9.0), [_gone(last_t=10.0)]) is None  # 负年龄


def test_revive_ambiguity_returns_none():
    g1 = _gone(tid=7, box=[100, 100, 190, 140])
    g2 = _gone(tid=8, box=[104, 100, 194, 140])
    assert revive_gone_match(_det(), [g1, g2]) is None


def test_dedupe_keeps_earlier_entry():
    rows = [
        {"track_id": 7, "seq": 7, "first_t": 10.0, "tile": "北风", "box": [100, 100, 190, 140]},
        {"track_id": 66, "seq": 66, "first_t": 20.0, "tile": "北风", "box": [103, 102, 193, 142]},
    ]
    kept, removed = dedupe_history_rows_detail(rows)
    assert len(kept) == 1 and kept[0]["track_id"] == 7
    assert len(removed) == 1 and removed[0]["kept_seq"] == 7


def test_dedupe_does_not_delete_four_legal_same_tiles():
    rows = [
        {"track_id": i, "seq": i, "first_t": 10.0 + i, "tile": "北风",
         "box": [100 + i * 150, 100, 190 + i * 150, 140]}
        for i in range(1, 5)
    ]
    assert len(dedupe_history_rows(rows)) == 4


def test_empty_and_missing_box_safe():
    assert revive_gone_match(_det(), []) is None
    assert revive_gone_match({"tile": "北风"}, [_gone()]) is None
    assert dedupe_history_rows([]) == []
    rows = [{"track_id": 1, "seq": 1, "first_t": 1.0, "tile": "北风"}]
    assert len(dedupe_history_rows(rows)) == 1
