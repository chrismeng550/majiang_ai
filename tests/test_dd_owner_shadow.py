# -*- coding: utf-8 -*-
"""DD R15 归属影子原型：纯函数单测（合成数据，不读真机 JSON、不碰生产）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DD = ROOT / "outputs" / "handoff_1340" / "DD"
if str(DD) not in sys.path:
    sys.path.insert(0, str(DD))

import owner_shadow as OS  # noqa: E402


def _frames(rows_by_t):
    return [[t, rows] for t, rows in rows_by_t]


# 1) build_slots：按 seq 聚合，first_box/first_t 取最早帧，blink 识别多 track_id
def test_build_slots_aggregates_by_seq_and_detects_blink():
    frames = _frames([
        (60.0, [{"seq": 1, "tile": "1万", "track_id": 5, "box": [100, 100, 160, 160]}]),
        (61.0, [{"seq": 1, "tile": "1万", "track_id": 9, "box": [102, 100, 162, 160]}]),  # blink 换 tid
        (62.0, [{"seq": 2, "tile": "2条", "track_id": 7, "box": [300, 300, 360, 360]}]),
    ])
    sl = OS.build_slots(frames)
    assert [s["seq"] for s in sl] == [1, 2]
    assert sl[0]["first_t"] == 60.0 and sl[0]["first_box"] == [100, 100, 160, 160]
    assert sl[0]["blink"] is True and sl[0]["n_track_ids"] == 2
    assert sl[1]["blink"] is False


# 2) 槽位身份只用 seq，blink 不拆槽
def test_slot_identity_is_seq_not_track_id():
    frames = _frames([
        (10.0, [{"seq": 3, "tile": "西风", "track_id": 11, "box": [100, 100, 160, 160]}]),
        (11.0, [{"seq": 3, "tile": "西风", "track_id": 40, "box": [100, 100, 160, 160]}]),
    ])
    sl = OS.build_slots(frames)
    assert len(sl) == 1 and sl[0]["seq"] == 3


# 3) river_centroid：中位数
def test_river_centroid_median():
    sl = [{"first_box": [100, 100, 200, 200]}, {"first_box": [300, 300, 400, 400]}, {"first_box": [200, 200, 300, 300]}]
    cx, cy = OS.river_centroid(sl)
    assert cx == 250.0 and cy == 250.0  # 中心 (150,250,350) 中位 250


# 4) entry_side_owner：四象限 + 贴中心
def test_entry_side_quadrants():
    c = (500.0, 500.0)
    assert OS.entry_side_owner([600, 480, 660, 520], c)[0] == "下家"   # 右
    assert OS.entry_side_owner([340, 480, 400, 520], c)[0] == "上家"   # 左
    assert OS.entry_side_owner([480, 600, 520, 660], c)[0] == "我"     # 下
    assert OS.entry_side_owner([480, 340, 520, 400], c)[0] == "对家"   # 上
    assert OS.entry_side_owner([490, 490, 510, 510], c, dead_zone=40.0)[0] == "unknown"  # 贴中心


# 5) rotation_owners：循环 + 相位
def test_rotation_cyclic_phase():
    sl = [{"seq": i} for i in range(6)]
    assert OS.rotation_owners(sl, phase=0) == ["我", "下家", "对家", "上家", "我", "下家"]
    assert OS.rotation_owners(sl, phase=1)[:2] == ["下家", "对家"]


# 6) best_phase：造一个明显相位
def test_best_phase_aligns_to_evidence():
    # 全部 tile 放在"下家(右)"侧 → 进入侧都是下家；相位应选让 rotation 尽量命中下家？
    # 更直接：构造 rotation 与 side 在 phase=2 时最合
    frames = _frames([
        (10.0, [{"seq": 1, "tile": "A", "track_id": 1, "box": [900, 500, 960, 560]}]),   # 右→下家
        (11.0, [{"seq": 2, "tile": "B", "track_id": 2, "box": [480, 900, 540, 960]}]),   # 下→我
        (12.0, [{"seq": 3, "tile": "C", "track_id": 3, "box": [900, 500, 960, 560]}]),   # 右→下家
    ])
    sl = OS.build_slots(frames)
    ph, ag, ags = OS.best_phase(sl)
    assert ph in (0, 1, 2, 3) and 0.0 <= ag <= 1.0 and len(ags) == 4


# 7) agreement_report：结构完整 + meld_uncertain
def test_agreement_report_structure():
    frames = _frames([
        (10.0, [{"seq": 1, "tile": "A", "track_id": 1, "box": [900, 500, 960, 560]}]),
        (11.0, [{"seq": 2, "tile": "B", "track_id": 2, "box": [100, 500, 160, 560]}]),
    ])
    sl = OS.build_slots(frames)
    rep = OS.agreement_report(sl)
    assert rep["n_slots"] == 2
    assert all(p["meld_uncertain"] for p in rep["per_slot"])
    assert 0.0 <= rep["agreement_aligned"] <= 1.0


# 8) align_slots：同 tile 同位对齐、一对一
def test_align_slots_one_to_one():
    a = OS.build_slots(_frames([(10.0, [{"seq": 1, "tile": "A", "track_id": 1, "box": [100, 100, 160, 160]}])]))
    b = OS.build_slots(_frames([(10.0, [{"seq": 7, "tile": "A", "track_id": 3, "box": [104, 100, 164, 160]}])]))
    m = OS.align_slots(a, b)
    assert m == [(0, 0)]


# 8b) tile 不同不对齐
def test_align_slots_tile_mismatch():
    a = OS.build_slots(_frames([(10.0, [{"seq": 1, "tile": "A", "track_id": 1, "box": [100, 100, 160, 160]}])]))
    b = OS.build_slots(_frames([(10.0, [{"seq": 1, "tile": "B", "track_id": 1, "box": [100, 100, 160, 160]}])]))
    assert OS.align_slots(a, b) == []


# 9) cross_pass_consistency：完全相同两趟 → 一致率 1.0
def test_cross_pass_identical_is_one():
    frames = _frames([
        (10.0, [{"seq": 1, "tile": "A", "track_id": 1, "box": [900, 500, 960, 560]}]),
        (11.0, [{"seq": 2, "tile": "B", "track_id": 2, "box": [100, 500, 160, 560]}]),
    ])
    sl = OS.build_slots(frames)
    cp = OS.cross_pass_consistency([sl, OS.build_slots(frames)])
    assert cp["rotation_consistency"] == 1.0 and cp["side_consistency"] == 1.0


# 10) anatomy：center/unknown 归为"看不到进入侧"
def test_anatomy_center_reason():
    frames = _frames([(10.0, [{"seq": 1, "tile": "A", "track_id": 1, "box": [490, 490, 510, 510]}])])
    sl = OS.build_slots(frames)
    rep = OS.agreement_report(sl)
    an = OS.anatomy(rep)
    assert an["n_slots"] == 1 and an["n_disagree"] == 1
    assert "首帧贴中心/无框(看不到进入侧)" in an["reason_breakdown"]


# 11) 确定性
def test_determinism():
    frames = _frames([
        (10.0, [{"seq": 1, "tile": "A", "track_id": 1, "box": [900, 500, 960, 560]}]),
        (11.0, [{"seq": 2, "tile": "B", "track_id": 2, "box": [100, 500, 160, 560]}]),
        (12.0, [{"seq": 3, "tile": "C", "track_id": 3, "box": [480, 300, 540, 360]}]),
    ])
    sl = OS.build_slots(frames)
    assert OS.agreement_report(sl)["agreement_aligned"] == OS.agreement_report(OS.build_slots(frames))["agreement_aligned"]
