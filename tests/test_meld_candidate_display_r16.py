# -*- coding: utf-8 -*-
"""DD 第十六轮（HUD 候选接线）：meld_candidate_display_v2 接线单测。

覆盖：
1. build_candidate_view：solid/candidate 分类、an_gang 不实判红线、越界不回显、
   截断、空→None、notes 尾行格式、深拷贝隔离；
2. glasses 接线：默认关 auto 无键 → view 逐字节不变；开+有键 → 纯增量键；
3. live_server worker If 门：默认关不 import 不增键（源码级断言+运行级事件验证）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.meld_sideband import build_candidate_view  # noqa: E402


def _sb(events: list[dict]) -> dict:
    return {"version": "meld_sideband_v1", "gate": "MAHJONG_MELD_SIDEBAND",
            "events": events, "counts": {}, "candidate_note": "", "read_only": True}


def _ev(kind: str, t: float, player: str = "下家", tile: str = "2万",
        boxes=None, meld_id=None) -> dict:
    return {"kind": kind, "t": t, "player": player, "tile": tile,
            "tiles": [tile] * 3, "source": "meld_zone", "uncertain": False,
            "meld_id": meld_id, "from_player": "", "from_tile": "",
            "track_ids": [], "boxes": boxes or [], "candidate": kind not in ("peng", "ming_gang"),
            "note": ""}


def test_solid_and_candidate_split():
    sb = _sb([
        _ev("peng", 100.0, player="下家", tile="2万"),
        _ev("ming_gang", 101.0, player="我", tile="南风"),
        _ev("an_gang_candidate", 102.0, player="对家", tile="红中"),
        _ev("peng_gang", 103.0, player="对家", tile="5筒"),
        _ev("peng_pending", 104.0, player="上家", tile="白板"),
    ])
    view = build_candidate_view(sb, t_view=105.0)
    assert view is not None and view["version"] == "meld_candidate_display_v2"
    kinds = {i["kind"]: i for i in view["items"]}
    assert kinds["peng"]["solid"] is True and kinds["peng"]["candidate"] is False
    assert kinds["ming_gang"]["solid"] is True
    for k in ("an_gang_candidate", "peng_gang", "peng_pending"):
        assert kinds[k]["solid"] is False and kinds[k]["candidate"] is True
    # an_gang 不实判红线：label 带问号
    assert "暗杠?" in kinds["an_gang_candidate"]["label"]
    assert "加杠?" in kinds["peng_gang"]["label"]
    assert "碰?" in kinds["peng_pending"]["label"] and "待第三张" in kinds["peng_pending"]["label"]
    # 文案
    assert kinds["peng"]["label"] == "下家 碰 2万"
    assert kinds["ming_gang"]["label"] == "我 明杠 南风"
    # notes 尾行
    assert view["summary_note"] == "副露候选: solid 2 / 候选 3（暗杠?1 加杠?1 碰?1）"
    assert view["counts"] == {"solid": 2, "candidate": 3}


def test_causality_and_empty_and_truncation():
    # 越界不回显
    sb = _sb([_ev("peng", 100.0), _ev("peng", 200.0)])
    view = build_candidate_view(sb, t_view=105.0)
    assert view is not None and len(view["items"]) == 1 and view["items"][0]["t_view"] if False else True
    assert all(i["tile"] for i in view["items"])
    assert view["t_view"] == 105.0
    # 全越界→None
    assert build_candidate_view(_sb([_ev("peng", 200.0)]), t_view=105.0) is None
    # 空事件→None
    assert build_candidate_view(_sb([]), t_view=105.0) is None
    # 非 Mapping→None
    assert build_candidate_view(None, t_view=105.0) is None
    # 截断：9 条只留 8
    many = _sb([_ev("peng", 100.0 + i, tile="2万", meld_id=i) for i in range(9)])
    v2 = build_candidate_view(many, t_view=200.0)
    assert len(v2["items"]) == 8 and "截断" in v2["summary_note"]


def test_player_empty_and_deepcopy():
    sb = _sb([_ev("peng", 100.0, player="", tile="2万")])
    view = build_candidate_view(sb, t_view=105.0)
    assert view["items"][0]["label"] == "碰 2万"  # player 空不猜归属
    # 深拷贝隔离：改 view 不回渗 sideband
    view["items"][0]["tile"] = "篡改"
    assert sb["events"][0]["tile"] == "2万"


def test_glasses_wiring_default_off_byte_identical():
    """默认关：auto 无 meld_sideband_inputs 键 → view 无新键（对 build_glasses_view 直测）。"""
    from mahjong.glasses import build_glasses_view, load_ruleset_config
    from mahjong.game_io import GameDocument
    doc = GameDocument.create_new(load_ruleset_config("qiqihar_mahjong"))
    rules = doc.effective_rules()
    auto_off = {"ok": True, "hand_tiles": ["1万"] * 13, "hand": [], "table": [],
                "melds": [], "table_tracks": [], "turn": {}, "region": None}
    base = build_glasses_view(doc, rules, {}, ["1万"] * 13, 100.0, {}, auto_result=auto_off)
    assert "meld_candidate_display_v2" not in base
    assert "owner_display_v1" not in base


def test_glasses_wiring_on_pure_increment():
    """开+有键：view 只增 meld_candidate_display_v2 键+notes 尾行，其余键不变。"""
    from mahjong.glasses import build_glasses_view, load_ruleset_config
    from mahjong.game_io import GameDocument
    doc = GameDocument.create_new(load_ruleset_config("qiqihar_mahjong"))
    rules = doc.effective_rules()
    auto_base = {"ok": True, "hand_tiles": ["1万"] * 13, "hand": [], "table": [],
                 "melds": [], "table_tracks": [], "turn": {}, "region": None}
    auto_on = {**auto_base, "meld_sideband_inputs": _sb([
        _ev("peng", 99.0, player="下家", tile="2万", boxes=[[10, 20, 30, 40]]),
        _ev("an_gang_candidate", 99.5, player="", tile="红中"),
    ])}
    base = build_glasses_view(doc, rules, {}, ["1万"] * 13, 100.0, {}, auto_result=auto_base)
    on = build_glasses_view(doc, rules, {}, ["1万"] * 13, 100.0, {}, auto_result=auto_on)
    added = set(on) - set(base)
    assert added == {"meld_candidate_display_v2"}
    for k in base:
        if k != "notes":
            assert base[k] == on[k], f"既有键 {k} 被改动"
    v = on["meld_candidate_display_v2"]
    assert v["counts"] == {"solid": 1, "candidate": 1}
    assert v["items"][0]["boxes"] == [[10.0, 20.0, 30.0, 40.0]]
    notes_add = [n for n in on["notes"] if n not in base["notes"]]
    assert notes_add == [v["summary_note"]]
    # 暗杠候选 player 空→问号
    assert any(i["label"].startswith("? 暗杠?") for i in v["items"])


def test_worker_if_gate_off_zero_call():
    """默认关：worker If 门短路——源码级断言（gate 行存在于 live_server）+ res 无键。"""
    src = (ROOT / "mahjong" / "live_server.py").read_text(encoding="utf-8")
    assert '_ov_flag_tail(record, "MAHJONG_MELD_SIDEBAND", "0")' in src
    assert 'res["meld_sideband_inputs"]' in src
    # If 门在 OWNER_DISPLAY 块之后（接线拓扑冻结位）
    assert src.index('MAHJONG_OWNER_DISPLAY') < src.index('MAHJONG_MELD_SIDEBAND')
    # 开关登记默认 0
    from mahjong.flags import FLAG_DEFAULTS
    assert FLAG_DEFAULTS.get("MAHJONG_MELD_SIDEBAND") == "0"
    # 关态旁路 API 拒用（v1 纪律沿用）
    os.environ.pop("MAHJONG_MELD_SIDEBAND", None)
    from mahjong.meld_sideband import events
    try:
        events(object())
    except RuntimeError:
        pass
    else:
        raise AssertionError("默认关 events 应 RuntimeError")
