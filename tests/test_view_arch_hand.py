# -*- coding: utf-8 -*-
"""VIEW_arch V3 回归：手牌展示纯函数搬家后符号身份与行为不变。"""
from __future__ import annotations

from mahjong import glasses as G
from mahjong import view_hand as VH


def test_hand_display_symbol_is_same_object():
    assert G.order_own_hand_for_display is VH.order_own_hand_for_display


def test_hand_display_orders_by_box_x_and_keeps_multiset():
    own = ["5条", "1筒", "5筒", "红中"]
    rows = [{"tile": "5条", "box": [600, 700, 640, 850]},
            {"tile": "1筒", "box": [100, 700, 140, 850]},
            {"tile": "5筒", "box": [200, 700, 240, 850]},
            {"tile": "红中", "box": [300, 700, 340, 850]}]
    assert VH.order_own_hand_for_display(own, rows, []) == ["1筒", "5筒", "红中", "5条"]
    assert sorted(VH.order_own_hand_for_display(own, rows, [])) == sorted(own)
    assert VH.order_own_hand_for_display(own, [], list(reversed(own))) == list(reversed(own))
    assert VH.order_own_hand_for_display([], [], []) == []


def test_build_glasses_view_with_own_hand_snapshot():
    # 固定输入快照：确认 hand 展示函数搬家未影响 build_glasses_view 的 own_hand/hand_analysis 段
    from mahjong.events import Event
    from mahjong.game_io import GameDocument
    from mahjong.live import SYNC_MODE, LiveAnalysisSession

    rules = G.load_ruleset_config("hainan_mahjong")
    doc = GameDocument.create_new(rules)
    doc.add_event(Event(timestamp=1.0, player="我", action="discard", tile="5万", seq=1))
    sess = LiveAnalysisSession(doc, 0.0, 60.0, mode=SYNC_MODE, video_name="x.mp4")
    meta = {"session_id": "s", "video_name": "x.mp4", "start_time": 0.0, "end_time": 60.0,
            "mode": SYNC_MODE, "is_simulated": False,
            "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136,
                     "tile_set": "basic_136", "tiles": list(rules.get("tiles") or [])}}
    own = ["1万", "1万", "2万", "3万", "4筒", "5筒", "6筒", "7条", "8条", "9条", "东风", "东风", "红中"]
    auto = {"ok": True, "t": 5.0, "hand_tiles": own,
            "hand": [{"tile": x, "box": [100 + 40 * i, 700, 135 + 40 * i, 850]} for i, x in enumerate(own)],
            "table_history": [], "table": [], "turn": {}, "melds": []}
    view = G.build_glasses_view(doc, doc.effective_rules(), sess.analysis_at(5.0), own, 5.0, meta, auto_result=auto)
    assert view["own_hand"] == own
    assert view["hand_analysis"]["hand_count"] == len(own)
    counter = {r["tile"]: r for r in view["tile_counter"]}
    assert counter["1万"]["remaining"] == 2 and counter["5万"]["remaining"] == 3
