# -*- coding: utf-8 -*-
"""2026-12-21 实机反馈修复：学习模式面板可操作、副露牌仍显示、中央牌河不误判副露。"""
from __future__ import annotations

from mahjong.glasses import build_glasses_view, load_ruleset_config
from mahjong.glasses_page import render_glasses_page
from mahjong.live import SYNC_MODE, LiveAnalysisSession
from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES

COPIES = {t: 4 for t in BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]


def _meta():
    return {
        "session_id": "sid_ux", "video_name": "v.mp4", "start_time": 0.0, "end_time": 60.0,
        "mode": SYNC_MODE, "is_simulated": False,
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136,
                 "tile_set": "basic_136", "tiles": []},
    }


def test_build_glasses_view_keeps_meld_tiles_visible_but_not_as_discards():
    """副露牌要保留在 table_tiles（学习模式画框/桌面可见），但不算打出的牌、也不重复扣记牌器。"""
    from mahjong.game_io import GameDocument

    rules = load_ruleset_config("hainan_mahjong")
    doc = GameDocument.create_new(rules)
    sess = LiveAnalysisSession(doc, 0.0, 60.0, mode=SYNC_MODE, video_name="v.mp4")
    auto = {
        "ok": True, "t": 10.0, "hand_tiles": ["1万"], "hand": [{"tile": "1万", "conf": 0.9, "box": [0, 0, 10, 10]}],
        "table": [
            {"tile": "西风", "zone": "下家", "conf": 0.8, "box": [10, 10, 20, 20]},
            {"tile": "北风", "zone": "对家", "conf": 0.9, "box": [30, 30, 40, 40], "meld": True, "meld_id": 1},
            {"tile": "北风", "zone": "对家", "conf": 0.9, "box": [40, 30, 50, 40], "meld": True, "meld_id": 1},
            {"tile": "北风", "zone": "对家", "conf": 0.9, "box": [50, 30, 60, 40], "meld": True, "meld_id": 1},
            {"tile": "南风", "zone": "对家", "conf": 0.9, "box": [70, 30, 80, 40], "claimed": True},
        ],
        "melds": [{"id": 1, "type": "peng", "player": "对家", "tiles": ["北风", "北风", "北风"], "tile": "北风"}],
        "table_by_zone": {"对家": ["北风"]}, "n_dets": 5, "frame_w": 1920, "frame_h": 1080,
    }
    view = build_glasses_view(doc, rules, sess.analysis_at(10.0), [], 10.0, _meta(), auto_result=auto)
    tiles = [r["tile"] for r in view["table_tiles"]]
    assert tiles.count("北风") == 3, tiles            # 副露牌仍显示（不再被过滤掉）
    assert "南风" not in tiles                        # 被吃碰拿走的牌不显示
    assert "西风" in tiles
    assert all(r.get("meld") for r in view["table_tiles"] if r["tile"] == "北风")
    # 副露不是打出的牌：不进 pending/牌河
    assert all(p["tile"] != "北风" for p in view["pending"])
    # 记牌器：3 张北风只扣一次（4 - 3 = 1）
    remaining = {c["tile"]: c["remaining"] for c in view["tile_counter"]}
    assert remaining["北风"] == 1


def test_fully_visible_meld_outside_meld_zone_is_not_inferred():
    """中央牌河三张牌都被认成北风：有副露带配置且不在任何副露带 → 不判碰、牌保持可见。"""
    det = lambda x: {"tile": "北风", "conf": 0.95, "box": [x, 350.0, x + 110.0, 430.0], "zone": "对家"}
    trio = [det(820.0), det(900.0), det(980.0)]     # 1920x1080 中央 (ny≈0.36)，不在 MELD_ZONES
    mem = TableMemory(COPIES, turn_order=("我", "下家", "对家", "上家"), start_player="我",
                      meld_zone_lookup=lambda box: "")
    for i in range(5):
        mem.update(2.0 + i * 0.5, trio, hand_tiles=HAND)
    assert mem.melds == []
    rows = mem.rows()
    assert len([r for r in rows if r["tile"] == "北风"]) == 3
    assert all(not r.get("meld") for r in rows)

    # 同样三张牌落在副露带里 → 仍能识别为副露
    mem2 = TableMemory(COPIES, turn_order=("我", "下家", "对家", "上家"), start_player="我",
                       meld_zone_lookup=lambda box: "上家")
    for i in range(5):
        mem2.update(2.0 + i * 0.5, trio, hand_tiles=HAND)
    assert len(mem2.melds) == 1 and mem2.melds[0]["action"] == "peng"


def test_learn_mode_page_keeps_hud_panel_interactive():
    html = render_glasses_page("sid_ux", _meta())
    assert "body.learn-mode #counter-panel{pointer-events:none;opacity:.42}" in html
    assert "body.learn-mode #hud-panel{pointer-events:auto}" in html
    assert "body.learn-mode #hud-panel{pointer-events:none}" not in html
    assert "learn-hand-toggle" in html and "显示手牌框" in html
    assert "if (showHandBoxes) handRows.forEach" in html


def test_collapse_overlapping_table_rows_merges_duplicates_only():
    from mahjong.live_server import _collapse_overlapping_table_rows
    rows = [
        {"tile": "北风", "conf": 0.99, "box": [827.0, 291.0, 936.0, 321.0]},
        {"tile": "2条", "conf": 0.56, "box": [822.0, 288.0, 939.0, 361.0]},   # 几乎完全包含在上一框里
        {"tile": "东风", "conf": 0.675, "box": [752.0, 325.0, 864.0, 382.0]},  # 相邻牌，只部分重叠
        {"tile": "7条", "conf": 0.856, "box": [702.0, 294.0, 796.0, 362.0]},
    ]
    out = _collapse_overlapping_table_rows(rows)
    assert [r["tile"] for r in out] == ["北风", "7条", "东风"]
    # 用户纠正过的行不参与合并
    rows2 = [dict(rows[0]), dict(rows[1], user_fixed=True)]
    assert len(_collapse_overlapping_table_rows(rows2)) == 2
