# -*- coding: utf-8 -*-
"""DD R16 在线归属链：纯函数单测（合成，不读缓存/不碰生产）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DD = ROOT / "outputs" / "handoff_1350" / "DD"
if str(DD) not in sys.path:
    sys.path.insert(0, str(DD))

import owner_chain_eval as OC  # noqa: E402


def _tl(*items):
    return list(items)


# 1) 首次落定、无改写
def test_settle_first_and_no_rewrite():
    tl = _tl((1.0, "", "turn", 0.0, True), (2.0, "我", "turn", 0.85, False), (3.0, "我", "turn", 0.85, False))
    s = OC.settle_info(tl)
    assert s["settle_t"] == 2.0 and s["settled_owner"] == "我" and s["n_rewrite"] == 0


# 2) 落定后被轮转改写
def test_settle_then_rewrite():
    tl = _tl((1.0, "我", "turn", 0.85, False), (2.0, "我", "turn", 0.85, False),
             (3.0, "下家", "turn", 0.85, False))
    s = OC.settle_info(tl)
    assert s["settled_owner"] == "我" and s["n_rewrite"] == 1 and s["rewrites"][0]["to"] == "下家"


# 3) 落定后回落 unknown 计数
def test_settle_then_unsettle():
    tl = _tl((1.0, "我", "turn", 0.85, False), (2.0, "上家", "collision", 0.0, True))
    s = OC.settle_info(tl)
    assert s["unsettled_after"] == 1 and s["n_rewrite"] == 0


# 4) 从未落定 → None
def test_never_settled():
    tl = _tl((1.0, "我", "collision", 0.0, True), (2.0, "", "collision", 0.0, True))
    assert OC.settle_info(tl) is None


# 5) aggregate 比率
def test_aggregate_rates():
    settles = [
        {"settle_t": 1, "settled_owner": "我", "settle_source": "turn", "n_rewrite": 0, "rewrites": [], "unsettled_after": 0},
        {"settle_t": 2, "settled_owner": "下家", "settle_source": "turn", "n_rewrite": 1, "rewrites": [{"t": 3, "to": "对家", "source": "turn"}], "unsettled_after": 0},
        None,
    ]
    # 参数顺序：(settles, sources_at_settle, origin_amb, owner_amb)
    agg = OC.aggregate(settles, ["turn", "turn"], [False, False, False], [False, False, True])
    assert agg["n_slots"] == 3 and agg["settle_rate"] == round(2 / 3, 4)
    assert agg["post_settle_rewrite_rate"] == 0.5
    assert agg["owner_source_dist"] == {"turn": 2}
    assert agg["owner_ambiguous_rate"] == round(1 / 3, 4)


# 6) align_slots 同 tile 同位一对一
def test_align_slots_match():
    a = [{"tile": "A", "first_box": [100, 100, 160, 160]}]
    b = [{"tile": "A", "first_box": [104, 100, 164, 160]}]
    assert OC.align_slots(a, b) == [(0, 0)]


# 7) tile 不同不对齐
def test_align_slots_tile_mismatch():
    a = [{"tile": "A", "first_box": [100, 100, 160, 160]}]
    b = [{"tile": "B", "first_box": [100, 100, 160, 160]}]
    assert OC.align_slots(a, b) == []


# 8) cross_phase 相同两相位 → 一致率 1.0
def test_cross_phase_identical():
    slots = [{"tile": "A", "first_box": [100, 100, 160, 160], "settled_owner": "我"},
             {"tile": "B", "first_box": [300, 300, 360, 360], "settled_owner": "下家"}]
    cs = OC.cross_phase_consistency({40.0: slots, 50.0: [dict(x) for x in slots]})
    assert cs["overall_consistency"] == 1.0


# 9) cross_phase 归属翻转 → 低一致率
def test_cross_phase_flip():
    a = [{"tile": "A", "first_box": [100, 100, 160, 160], "settled_owner": "我"}]
    b = [{"tile": "A", "first_box": [100, 100, 160, 160], "settled_owner": "下家"}]
    cs = OC.cross_phase_consistency({40.0: a, 60.0: b})
    assert cs["overall_consistency"] == 0.0


# 10) anatomy 归因：从未落定 / 轮转改写 / blink
def test_anatomy_reasons():
    tl_never = [(1.0, "", "collision", 0.0, True)]
    s_never = OC.settle_info(tl_never)
    tl_rw = [(1.0, "我", "turn", 0.85, False), (2.0, "下家", "turn", 0.85, False)]
    s_rw = OC.settle_info(tl_rw)
    settles = [s_never, s_rw]
    tls = [tl_never, tl_rw]
    meta = [{"blink": False}, {"blink": True}]
    an = OC.anatomy(settles, tls, meta)
    assert "从未落定(owner 一直 unknown/未确认)" in an["reason_breakdown"]
    assert "落定后被轮转改写(疑似 meld 未接管/锚错)" in an["reason_breakdown"]
    assert "blink 换 track_id(seq 仍稳)" in an["reason_breakdown"]


# 11) _is_settled 边界
def test_is_settled_edges():
    assert OC._is_settled("我", 0.85, False) is True
    assert OC._is_settled("我", 0.0, False) is False
    assert OC._is_settled("我", 0.85, True) is False
    assert OC._is_settled("", 0.85, False) is False


# 12) 确定性
def test_determinism():
    tl = _tl((1.0, "我", "turn", 0.85, False), (2.0, "我", "turn", 0.85, False))
    assert OC.settle_info(tl) == OC.settle_info(list(tl))
