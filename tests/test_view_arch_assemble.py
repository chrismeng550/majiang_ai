# -*- coding: utf-8 -*-
"""VIEW_arch V4 回归：build_glasses_view 子装配拆包后入口与子函数可用、输出不变。"""
from __future__ import annotations

import inspect

from mahjong import glasses as G
from mahjong import view_assemble as VA
from mahjong.events import Event
from mahjong.game_io import GameDocument
from mahjong.glasses import load_ruleset_config
from mahjong.live import SYNC_MODE, LiveAnalysisSession


def test_assemble_subfunctions_exist_with_explicit_params():
    names = ("assemble_auto_inputs", "assemble_rivers_and_counter", "assemble_hand_and_state",
             "assemble_notes", "assemble_opponents", "assemble_view_result")
    for name in names:
        fn = getattr(VA, name)
        assert callable(fn)
        assert len(inspect.signature(fn).parameters) >= 2
    assert "from .view_assemble import" in inspect.getsource(G.build_glasses_view)


def test_build_glasses_view_entry_signature_and_output():
    sig = inspect.signature(G.build_glasses_view)
    assert list(sig.parameters) == ["doc", "rules", "analysis", "own_hand", "t", "meta",
                                    "auto_result", "owner_enabled"]
    rules = load_ruleset_config("hainan_mahjong")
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
    assert view["phase"] == "playing"
    assert view["river_source"] == "marked"
    assert {r["tile"]: r for r in view["tile_counter"]}["1万"]["remaining"] == 2
