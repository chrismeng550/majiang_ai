# -*- coding: utf-8 -*-
"""mahjong.pool_shift_c 单测（纯函数，合成框；≥9 例）。

语义：全局平移 = 所有初始配对位移的中位数（抗少数牌被推动的干扰），
故“局部牌群”场景里静止参照牌须多于移动牌，使全局中位数落在 0，
少数同向移动的牌（>=min_group）才被识别为局部簇。
"""
from __future__ import annotations

from mahjong.pool_shift_c import estimate_pool_shift

W, H = 120.0, 60.0


def _b(x, y, w=W, h=H):
    return [float(x), float(y), float(x + w), float(y + h)]


def _prev(xs, y=200.0):
    return {i: _b(x, y) for i, x in enumerate(xs)}


def test_camera_global_shift_produces_no_local_group():
    # 所有框整体平移 (15,-5) 像素 → 全局平移，group_moves 空、pred_pos 空、无新牌
    prev = _prev([100, 400, 700, 1000, 1300])
    curr = [_b(x + 15, 200 - 5) for x in [100, 400, 700, 1000, 1300]]
    r = estimate_pool_shift(prev, curr)
    assert abs(r["global_shift"][0] - 15) < 1 and abs(r["global_shift"][1] + 5) < 1
    assert r["group_moves"] == [] and r["pred_pos"] == {}
    assert r["unmatched_dets"] == []


def test_local_three_tile_group_shift():
    # 5 张静止 + 3 张同向右移 0.8 张 (=96px)：全局=0，局部簇={0,1,2}
    prev = _prev([100, 400, 700, 1100, 1400, 1700, 2000, 2300])
    curr = [_b(100 + 96, 200), _b(400 + 96, 200), _b(700 + 96, 200)] + \
           [_b(x, 200) for x in [1100, 1400, 1700, 2000, 2300]]
    r = estimate_pool_shift(prev, curr)
    assert len(r["group_moves"]) == 1
    assert set(r["pred_pos"]) == {0, 1, 2}
    assert abs(r["group_moves"][0]["shift_tiles"][0] - 0.8) < 0.1
    assert abs(r["pred_pos"][0][0] - (100 + 96)) < 2
    assert set(r["matched_dets"]) == {0, 1, 2}
    assert r["unmatched_dets"] == []


def test_old_group_shift_plus_real_new_tile_not_suppressed():
    # 5 静止 + 3 旧牌右移 0.8 张 + 1 新牌 (2600,600) → 新牌在 unmatched_dets，绝不在 pred_pos
    prev = _prev([100, 400, 700, 1100, 1400, 1700, 2000, 2300])
    curr = [_b(100 + 96, 200), _b(400 + 96, 200), _b(700 + 96, 200)] + \
           [_b(x, 200) for x in [1100, 1400, 1700, 2000, 2300]] + [_b(2600, 600)]
    r = estimate_pool_shift(prev, curr)
    assert set(r["pred_pos"]) == {0, 1, 2}
    assert 8 in r["unmatched_dets"]
    assert 8 not in r["matched_dets"].values()


def test_four_identical_face_tiles_matched_by_geometry():
    # 4 张同牌面（框完全一样）中 3 张局部右移 0.9 张，其余静止；按位置/矢量匹配、不塞新框
    prev = _prev([100, 400, 700, 1100, 1400, 1700, 2000])
    curr = [_b(100 + 108, 200), _b(400 + 108, 200), _b(700 + 108, 200)] + \
           [_b(x, 200) for x in [1100, 1400, 1700, 2000]]
    r = estimate_pool_shift(prev, curr)
    assert len(r["pred_pos"]) == 3
    assert len(r["matched_dets"]) == 3
    assert len(set(r["matched_dets"].values())) == 3  # 每个检测只匹配一个 tid
    assert all(j in (0, 1, 2) for j in r["matched_dets"].values())  # 新位置框未被塞进 pred_pos
    assert r["unmatched_dets"] == []


def test_two_predicted_positions_collide_go_pending():
    # 3 张移动中 tid0 与 tid1 的 prev 框几乎重合（间距 0.05 张）→ 预测撞车进 pending
    prev = {0: _b(100, 200), 1: _b(106, 200), 2: _b(400, 200),
            3: _b(800, 200), 4: _b(1100, 200), 5: _b(1400, 200), 6: _b(1700, 200)}
    curr = [_b(100 + 96, 200), _b(106 + 96, 200), _b(400 + 96, 200)] + \
           [_b(x, 200) for x in [800, 1100, 1400, 1700]]
    r = estimate_pool_shift(prev, curr)
    assert 0 in r["pending_tids"] and 1 in r["pending_tids"]
    assert 0 not in r["pred_pos"] and 1 not in r["pred_pos"]


def test_only_two_moving_below_min_group():
    prev = _prev([100, 400, 700, 1100, 1400, 1700, 2000])
    curr = [_b(100 + 96, 200), _b(400 + 96, 200)] + \
           [_b(x, 200) for x in [700, 1100, 1400, 1700, 2000]]
    r = estimate_pool_shift(prev, curr)
    assert r["group_moves"] == [] and r["pred_pos"] == {}


def test_empty_and_missing_fields_safe():
    assert estimate_pool_shift({}, [])["pred_pos"] == {}
    assert estimate_pool_shift(_prev([100, 400, 700]), [])["pred_pos"] == {}
    assert estimate_pool_shift({}, [_b(100, 200)])["pred_pos"] == {}
    r = estimate_pool_shift({0: [0, 0, 10], 1: _b(100, 200)}, [_b(100, 200)])
    assert isinstance(r, dict) and "unmatched_dets" in r


def test_oversized_shift_not_treated_as_group():
    # 3 张沿 y 移动 2.5 张 (> max_shift_tiles=2.0) → 配对不上，不报牌群，这 3 张新框进 unmatched
    prev = _prev([100, 400, 700, 1400, 1700, 2000, 2300])
    curr = [_b(x, 200 + 300) for x in [100, 400, 700]] + \
           [_b(x, 200) for x in [1400, 1700, 2000, 2300]]
    r = estimate_pool_shift(prev, curr)
    assert r["group_moves"] == [] and r["pred_pos"] == {}
    assert len(r["unmatched_dets"]) == 3


def test_deterministic():
    prev = _prev([100, 400, 700, 1100, 1400, 1700, 2000, 2300])
    curr = [_b(100 + 96, 200), _b(400 + 96, 200), _b(700 + 96, 200)] + \
           [_b(x, 200) for x in [1100, 1400, 1700, 2000, 2300]] + [_b(2600, 600)]
    assert estimate_pool_shift(prev, curr) == estimate_pool_shift(prev, curr)


def test_holdout_new_tiles_only():
    # 全是新牌：prev 3 张在 y=200，curr 6 张在 y=700（距离>2 张）→ pred_pos 空、新牌全 unmatched
    prev = _prev([100, 400, 700])
    curr = [_b(x, 700) for x in [100, 400, 700, 1000, 1300, 1600]]
    r = estimate_pool_shift(prev, curr)
    assert r["pred_pos"] == {}
    assert len(r["unmatched_dets"]) == 6
