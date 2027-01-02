# -*- coding: utf-8 -*-
"""Qwen 1810 第十五轮：owner 归属显示数据层 v1（影子转显示）。

对齐接口冻结文档 outputs/handoff_1810/QWEN/owner归属显示接口冻结_v1.md：
1) schema 逐字段钉死（顶层 + Row 键集合与类型）；
2) tier 映射冻结（§3.3 全表 + 未知 source 兜底）；
3) 严格因果（first_t > t_view 不回显）与 superseded 排除；
4) 开关默认关字节等价：res 无 owner_display_inputs 时 view 键集合与 notes 逐字节不变；
5) owner_enabled=False 不产（归属关闭语义）；
6) 双开关语义：OWNER_DISPLAY=1 无影子钩子 → res 不增键（不造假数据）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong import flags as F
from mahjong import glasses as G
from mahjong.events import Event
from mahjong.game_io import GameDocument
from mahjong.live import SYNC_MODE, LiveAnalysisSession
from mahjong.owner_display import (
    DISPLAY_LIMIT, DISPLAY_VERSION, OWNER_DISPLAY_ENV,
    build_owner_display, inputs_from_tables, tier_of,
)
from mahjong.view_assemble import assemble_view_result  # noqa: F401  (import 面哨兵)

TOP_KEYS = {"version", "source", "tier_counts", "contradiction_count",
            "total_rows", "shown_rows", "truncated", "shadow_frames", "summary_note"}
ROW_KEYS = {"row_key", "lid", "kind", "tile", "first_t", "tier", "owner",
            "owner_source", "confidence", "contradiction", "note_text"}


def _inputs():
    """构造与 snapshot_for_display 同构的输入（含全 tier 与冲突样本）。"""
    return {
        "shadow_frames": 12,
        "rows": [
            {"lid": 1, "kind": "discard", "tile": "白板", "first_t": 75.2,
             "owner": "我", "owner_source": "hand_anchor", "confidence": 1.0, "contradiction": ""},
            {"lid": 2, "kind": "discard", "tile": "北风", "first_t": 60.5,
             "owner": "对家", "owner_source": "rotation", "confidence": 0.5, "contradiction": ""},
            {"lid": 3, "kind": "discard", "tile": "发财", "first_t": 67.25,
             "owner": "我", "owner_source": "hand_internal", "confidence": 0.5, "contradiction": ""},
            {"lid": 4, "kind": "discard", "tile": "9筒", "first_t": 78.45,
             "owner": "上家", "owner_source": "rotation_bwd", "confidence": 0.5, "contradiction": "轮转冲突：x"},
            {"lid": 5, "kind": "unknown", "tile": "8万", "first_t": 80.1,
             "owner": "", "owner_source": "unresolved", "confidence": 0.0, "contradiction": ""},
            {"lid": 6, "kind": "discard", "tile": "7筒", "first_t": 120.0,
             "owner": "我", "owner_source": "hand_anchor", "confidence": 1.0, "contradiction": ""},
        ],
    }


def test_flag_registered_default_off():
    assert F.FLAG_DEFAULTS.get(OWNER_DISPLAY_ENV) == "0"


def test_tier_mapping_frozen_full_table():
    assert tier_of("hand_anchor", 1.0) == ("settled", "手锚(硬)")
    assert tier_of("meld_relay", 1.0) == ("settled", "副露接力")
    assert tier_of("hand_internal", 0.5) == ("provisional", "手牌差分(软)")
    assert tier_of("hand_anchor_f8_expired", 0.4) == ("provisional", "手锚F8超时(降权)")
    assert tier_of("rotation", 0.5) == ("provisional", "轮转推断")
    assert tier_of("rotation_bwd", 0.5) == ("provisional", "轮转推断(反)")
    assert tier_of("unresolved", 0.0) == ("unresolved", "未决")
    assert tier_of("meld_owner_unknown", 0.0) == ("unresolved", "未决")
    # 未知 source 兜底：保留原串；conf<0.5 → unresolved
    assert tier_of("brand_new_solver", 0.9) == ("provisional", "brand_new_solver")
    assert tier_of("brand_new_solver", 0.3) == ("unresolved", "brand_new_solver")


def test_schema_frozen_top_and_rows():
    out = build_owner_display(_inputs(), t_view=100.0)
    assert out is not None
    assert set(out.keys()) == TOP_KEYS
    assert out["version"] == DISPLAY_VERSION
    assert out["source"] == "event_shadow"
    assert set(out["tier_counts"].keys()) == {"settled", "provisional", "unresolved"}
    # 因果过滤：120.0 > t_view=100.0 剔除
    assert out["total_rows"] == 5
    assert all(set(r.keys()) == ROW_KEYS for r in out["shown_rows"])
    keys = [r["row_key"] for r in out["shown_rows"]]
    fts = [r["first_t"] for r in out["shown_rows"]]
    assert fts == sorted(fts)                            # first_t 升序
    assert keys == ["北风@60.5", "发财@67.25", "白板@75.2", "9筒@78.45", "8万@80.1"]
    assert "7筒@120.0" not in keys                   # 禁未来帧
    assert keys[0] == "北风@60.5"                    # 内容键格式
    assert out["truncated"] is False
    assert out["shadow_frames"] == 12
    by = {r["row_key"]: r for r in out["shown_rows"]}
    assert by["白板@75.2"]["tier"] == "settled" and by["白板@75.2"]["owner"] == "我"
    assert by["9筒@78.45"]["contradiction"] is True
    assert by["8万@80.1"]["tier"] == "unresolved" and by["8万@80.1"]["owner"] == ""
    assert out["tier_counts"] == {"settled": 1, "provisional": 3, "unresolved": 1}
    assert out["contradiction_count"] == 1
    # 文案模板（冻结 §3.4）
    assert by["白板@75.2"]["note_text"] == "影子·已定 白板 @75.20s → 我（手锚(硬)）"
    assert by["北风@60.5"]["note_text"] == "影子·推断 北风 @60.50s ~ 对家（轮转推断 置信0.50）"
    assert by["8万@80.1"]["note_text"] == "影子·未决 8万 @80.10s"
    assert out["summary_note"].startswith("影子归属显示（显示层，不改生产判定）")
    assert out["summary_note"].endswith("列尾5/5行（owner_display_v1）")


def test_limit_truncation_keeps_tail():
    ins = _inputs()
    ins["rows"] = [dict(r, first_t=60.0 + i) for i, r in enumerate(ins["rows"] * 3)]
    out = build_owner_display(ins, t_view=1000.0)
    assert out["truncated"] is True
    assert len(out["shown_rows"]) == DISPLAY_LIMIT
    assert out["shown_rows"][0]["first_t"] > out["shown_rows"][-1]["first_t"] - DISPLAY_LIMIT


def test_none_inputs_returns_none():
    assert build_owner_display(None, t_view=10.0) is None


def test_inputs_from_tables_matches_snapshot_shape():
    """五表 dump → inputs_from_tables 与内存快照口径一致（superseded 排除、最新 resolution 取胜）。"""
    from mahjong.event_shadow import EventShadow
    sh = EventShadow()
    tables = {
        "ledger_rows": [
            {"lid": 10, "kind": "discard", "tile": "白板", "first_t": 75.2},
            {"lid": 11, "kind": "discard", "tile": "白板", "first_t": 75.2},   # 被改名取代
        ],
        "track_links": [{"kind": "rename_supersedes", "left": ["ledger", 11], "right": ["ledger", 10]}],
        "owner_resolutions": [
            {"lid": 10, "owner": "我", "source": "rotation", "confidence": 0.5, "contradiction": ""},
            {"lid": 10, "owner": "下家", "source": "rotation", "confidence": 0.5, "contradiction": ""},
        ],
    }
    ins = inputs_from_tables(tables)
    assert len(ins["rows"]) == 1
    r = ins["rows"][0]
    assert r["lid"] == 10 and r["owner"] == "下家"   # append-only：取最新 resolution
    assert ins["shadow_frames"] == -1
    out = build_owner_display(ins, t_view=80.0)
    assert out["total_rows"] == 1 and out["tier_counts"]["provisional"] == 1
    assert EventShadow  # 哨兵：口径同源五表


# ---------- view 接线等价（默认关逐字节不变 / 开时纯增量） ----------

def _view_fixture(auto_extra=None, t_view=5.0):
    rules = G.load_ruleset_config("hainan_mahjong")
    doc = GameDocument.create_new(rules)
    doc.add_event(Event(timestamp=1.0, player="我", action="discard", tile="5万", seq=1))
    sess = LiveAnalysisSession(doc, 0.0, 60.0, mode=SYNC_MODE, video_name="x.mp4")
    own = ["1万", "1万", "2万", "3万", "4筒", "5筒", "6筒", "7条", "8条", "9条", "东风", "东风", "红中"]
    auto = {"ok": True, "t": t_view, "hand_tiles": own,
            "hand": [{"tile": x, "box": [100 + 40 * i, 700, 135 + 40 * i, 850]} for i, x in enumerate(own)],
            "table_history": [], "table": [], "turn": {}, "melds": []}
    if auto_extra:
        auto.update(auto_extra)
    meta = {"session_id": "od_r15", "video_name": "x.mp4", "start_time": 0.0, "end_time": 60.0,
            "mode": "sync", "is_simulated": False,
            "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136,
                     "tile_set": "basic_136", "tiles": list(rules.get("tiles") or [])}}
    import json
    view = G.build_glasses_view(doc, doc.effective_rules(), sess.analysis_at(t_view), own,
                                t_view, meta, auto_result=auto, owner_enabled=True)
    return json.dumps(view, ensure_ascii=False, sort_keys=True, default=str)


def test_view_default_off_byte_identical_and_open_pure_addition():
    base = _view_fixture()
    assert "owner_display_v1" not in base and "owner_display_inputs" not in base
    extra = {"owner_display_inputs": _inputs()}
    opened = _view_fixture(extra)
    assert '"owner_display_v1"' in opened
    # 纯增量：除 owner_display_v1 顶层键与 notes 尾行外，其余键值与基线逐字节一致
    import json
    vb, vo = json.loads(base), json.loads(opened)
    assert set(vo.keys()) - set(vb.keys()) == {"owner_display_v1"}
    for k in vb:
        if k == "notes":
            assert vo[k][:len(vb[k])] == vb[k]                     # 原序原值
            assert len(vo[k]) == len(vb[k]) + 1
            assert "影子归属显示" in vo[k][-1]
        else:
            assert vo[k] == vb[k], k
    # 视图时刻 5.0s 早于全部 first_t → 因果门全剔（诚实显示 0 行，不造假数据）
    od = vo["owner_display_v1"]
    assert od["total_rows"] == 0 and od["shown_rows"] == []
    assert od["tier_counts"] == {"settled": 0, "provisional": 0, "unresolved": 0}
    assert od["truncated"] is False and "列尾0/0行" in od["summary_note"]


def test_view_open_at_late_t_renders_rows():
    """视图时刻晚于行 first_t：行进入显示（settled/推断/未决三档都可见）。"""
    import json
    opened = json.loads(_view_fixture({"owner_display_inputs": _inputs()}, t_view=100.0))
    od = opened["owner_display_v1"]
    # 6 行输入，first_t=120.0 > 100.0 被因果门剔除 → 5 行入显
    assert od["total_rows"] == 5 and od["tier_counts"] == {"settled": 1, "provisional": 3, "unresolved": 1}
    assert all(r["first_t"] <= 100.0 for r in od["shown_rows"])   # 因果门：120.0 不回显


def test_view_owner_disabled_no_display():
    import json
    rules = G.load_ruleset_config("hainan_mahjong")
    doc = GameDocument.create_new(rules)
    own = ["1万"]
    sess = LiveAnalysisSession(doc, 0.0, 60.0, mode=SYNC_MODE, video_name="x.mp4")
    auto = {"ok": True, "t": 100.0, "hand_tiles": own, "hand": [], "table_history": [],
            "table": [], "turn": {}, "melds": [],
            "owner_display_inputs": _inputs()}
    meta = {"session_id": "od_r15_off", "video_name": "x.mp4", "start_time": 0.0, "end_time": 60.0,
            "mode": "sync", "is_simulated": False,
            "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136,
                     "tile_set": "basic_136", "tiles": list(rules.get("tiles") or [])}}
    view = G.build_glasses_view(doc, doc.effective_rules(), sess.analysis_at(100.0), own, 100.0, meta,
                                auto_result=auto, owner_enabled=False)
    s = json.dumps(view, ensure_ascii=False, sort_keys=True, default=str)
    assert "owner_display_v1" not in s    # 归属关闭语义：不产
