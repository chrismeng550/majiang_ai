# -*- coding: utf-8 -*-
"""VIEW_arch V7 回归：view_format 外提后 glasses.py 门面符号身份与输出不变。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from mahjong import glasses as G
from mahjong import view_assemble as VA
from mahjong import view_format as VF
from mahjong.events import Event
from mahjong.game_io import GameDocument
from mahjong.live import SYNC_MODE, LiveAnalysisSession


def test_view_format_reexport_symbol_identity():
    for name in ("WAITING", "PLAYING", "FINISHED", "PHASE_LABELS", "UNKNOWN_ZONE", "UNOWNED_ZONE",
                 "visible_events_up_to", "_hidden_inference_block", "assemble_own_hand_source"):
        assert getattr(G, name) is getattr(VF, name), name
    assert VA._hidden_inference_block is VF._hidden_inference_block
    # view_* 层不再反向导入 glasses.py
    root = Path(__file__).resolve().parents[1] / "mahjong"
    for p in root.glob("view_*.py"):
        assert "from .glasses" not in p.read_text(encoding="utf-8"), p.name


def test_assemble_own_hand_source_and_visible_events():
    assert VF.assemble_own_hand_source(["5万"], ["1万"]) == (["1万"], ["5万"], "auto")
    assert VF.assemble_own_hand_source([], ["1万", "2万"]) == (["1万", "2万"], ["1万", "2万"], "manual")
    assert VF.assemble_own_hand_source([], []) == ([], [], "none")
    rules = G.load_ruleset_config("hainan_mahjong")
    doc = GameDocument.create_new(rules)
    doc.add_event(Event(timestamp=1.0, player="我", action="discard", tile="5万", seq=1))
    doc.add_event(Event(timestamp=3.0, player="我", action="discard", tile="1筒", seq=2))
    assert [e.timestamp for e in VF.visible_events_up_to(doc, 2.0)] == [1.0]


def test_build_glasses_view_entry_snapshot():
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
    assert hashlib.sha256(json.dumps(view, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest() == \
        "495b7f246cf8bfa20ae27838c6a718d7867981b30ec54f6ebc62b44e0f057b6c"
    assert view["own_hand"] == own and view["phase"] == "playing"
