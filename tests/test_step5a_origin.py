# -*- coding: utf-8 -*-
"""Step 5A 回归测试：手来向增强（origin v2）+ 播放中出牌追拍触发条件。

覆盖：
  1) ``_side_from_origin_vector`` 方向判定与退化分支；
  2) ``_estimate_origin_enhanced``：合成 BGR 帧（肤色运动块）验证「放牌后回收」窗口也能判定来向、
     2 样本校准使 3 帧窗口可用（conf≥0.60）、多手歧义标记；
  3) 与旧 ``detect_hand_origin`` 的差异（回收窗口旧版判空）；
  4) ``_origin_hint_usable`` 阈值语义不变（0.60 可用 / 0.72 强由 TableMemory 侧负责）；
  5) ``_has_new_discard_track`` 触发条件（跳过副露/被拿走/旧轨迹）；
  6) 环境开关一键回退（MAHJONG_ORIGIN_V2=0 / MAHJONG_PLAY_DENSE=0）。
"""
from __future__ import annotations

import numpy as np
import pytest

from mahjong import live_server
from mahjong.live_server import (
    ORIGIN_CALIB_TABLE,
    ORIGIN_CAPTURE_MIN_CONF,
    ORIGIN_CAPTURE_MIN_SAMPLES,
    ORIGIN_FRESH_WINDOW,
    PENDING_ORIGIN_TTL,
    PLAY_DENSE_GAPS,
    PLAY_DENSE_MAX_FRAMES,
    PLAY_DENSE_MAX_LAG,
    PLAY_DENSE_MIN_INTERVAL,
    _dense_frames_tail,
    _estimate_origin_calibrated,
    _estimate_origin_enhanced,
    _has_new_discard_track,
    _is_new_discard_row,
    _origin_blob_side_prior,
    _origin_calib_conf,
    _origin_calib_enabled,
    _origin_hint_usable,
    _origin_predict_window,
    _origin_v2_enabled,
    _origin_window_frames,
    _play_dense_enabled,
    _pop_pending_origin,
    _side_from_origin_vector,
)
from mahjong.table_regions import detect_hand_origin

W, H = 640, 480
# 满足 skin_mask YCrCb 阈值的肤色 BGR
SKIN = (140, 170, 220)
BG = (40, 40, 40)


def _frame(hand_xy, hand_size=(80, 60)):
    img = np.full((H, W, 3), BG, dtype=np.uint8)
    if hand_xy is not None:
        hx, hy = hand_xy
        hw, hh = hand_size
        x1, y1 = int(hx - hw / 2), int(hy - hh / 2)
        x2, y2 = int(hx + hw / 2), int(hy + hh / 2)
        img[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = SKIN
    return img


def _frames(points, dt=0.3):
    return [(round(i * dt, 3), _frame(p)) for i, p in enumerate(points)]


TILE_BOX = [280, 210, 360, 270]   # 中心 (320, 240)


# ---------------------------------------------------------------------------
# 1) 方向向量
# ---------------------------------------------------------------------------

def test_side_from_origin_vector_cardinal_and_fallback():
    # 向量足够大：按主分量方向
    assert _side_from_origin_vector(0, 120, 0.5, 0.5, 480) == "bottom"
    assert _side_from_origin_vector(0, -120, 0.5, 0.5, 480) == "top"
    assert _side_from_origin_vector(120, 0, 0.5, 0.5, 480) == "right"
    assert _side_from_origin_vector(-120, 0, 0.5, 0.5, 480) == "left"
    # 向量太小：退回手位置最靠哪条边
    assert _side_from_origin_vector(1, 1, 0.5, 0.95, 480) == "bottom"
    assert _side_from_origin_vector(1, 1, 0.05, 0.5, 480) == "left"
    assert _side_from_origin_vector(0, 0, 0.5, 0.5, 480) == ""


# ---------------------------------------------------------------------------
# 2) 手来向增强：放牌后回收窗口（追拍 t→t+0.3→t+0.6 的典型形态）
# ---------------------------------------------------------------------------

def test_enhanced_origin_receding_window_detects_bottom_player():
    # 手从下方伸到牌边（t1 离牌最近），随后向下回收（t2）；这是播放追拍窗口的典型形态
    frames = _frames([(320, 300), (320, 430), (320, 440)])
    origin = _estimate_origin_enhanced(frames, TILE_BOX)
    assert origin["player"] == "我"
    assert origin["side"] == "bottom"
    assert origin["samples"] >= 2
    assert origin["confidence"] >= ORIGIN_CAPTURE_MIN_CONF
    assert origin["ambiguous"] is False
    assert _origin_hint_usable(origin)


def test_enhanced_origin_two_sample_calibration_is_usable():
    # 3 帧窗口首帧无前帧差分，最多 2 个运动样本：校准后应达到 0.60 可用线
    frames = _frames([(320, 430), (320, 300), (320, 440)])
    origin = _estimate_origin_enhanced(frames, TILE_BOX)
    assert origin["samples"] == 2
    assert origin["player"] == "我"
    assert 0.60 <= origin["confidence"] < 0.72   # 可用但非强证据，阈值语义不变


def test_old_detect_hand_origin_returns_empty_on_receding_window():
    # 回归说明：旧实现要求手单调接近牌（hand_distances 递减），放牌后回收窗口直接判空
    frames = _frames([(320, 430), (320, 300), (320, 440)])
    old = detect_hand_origin(frames, TILE_BOX)
    assert old["player"] == ""
    new = _estimate_origin_enhanced(frames, TILE_BOX)
    assert new["player"] == "我"


def test_enhanced_origin_left_and_right_directions():
    # 手从左侧伸入后回收
    left = _estimate_origin_enhanced(_frames([(200, 240), (90, 240), (80, 240)]), TILE_BOX)
    assert left["player"] == "上家"
    assert left["side"] == "left"
    # 手从右侧伸入后回收
    right = _estimate_origin_enhanced(_frames([(440, 240), (550, 240), (560, 240)]), TILE_BOX)
    assert right["player"] == "下家"
    assert right["side"] == "right"


def test_enhanced_origin_flags_ambiguous_when_two_hands_conflict():
    # 4 帧：先在下方接近，再切到左侧（两只手都动过）→ 票数冲突 → ambiguous
    frames = _frames([(320, 300), (320, 430), (320, 420), (100, 240)])
    origin = _estimate_origin_enhanced(frames, TILE_BOX)
    assert origin["samples"] >= 3
    assert origin["ambiguous"] is True
    assert origin["confidence"] < ORIGIN_CAPTURE_MIN_CONF


def test_enhanced_origin_requires_two_samples_and_tile_box():
    # 单帧无运动样本 → 空
    assert _estimate_origin_enhanced(_frames([(320, 430)]), TILE_BOX)["player"] == ""
    # 无落点框 → 无法判断来向 → 空
    assert _estimate_origin_enhanced(_frames([(320, 300), (320, 430)]), None)["player"] == ""
    # 空输入
    assert _estimate_origin_enhanced([], TILE_BOX)["player"] == ""


# ---------------------------------------------------------------------------
# 3) 可用性阈值语义不变
# ---------------------------------------------------------------------------

def test_origin_hint_usable_thresholds_unchanged():
    base = {"player": "我", "samples": ORIGIN_CAPTURE_MIN_SAMPLES,
            "confidence": ORIGIN_CAPTURE_MIN_CONF, "ambiguous": False}
    assert _origin_hint_usable(base) is True
    assert _origin_hint_usable({**base, "confidence": 0.599}) is False
    assert _origin_hint_usable({**base, "samples": ORIGIN_CAPTURE_MIN_SAMPLES - 1}) is False
    assert _origin_hint_usable({**base, "ambiguous": True}) is False
    assert _origin_hint_usable({**base, "player": ""}) is False
    assert ORIGIN_CAPTURE_MIN_CONF == 0.60


# ---------------------------------------------------------------------------
# 4) 播放中出牌追拍：触发条件
# ---------------------------------------------------------------------------

def _track(**kw):
    row = {"first_t": 50.0, "zone_source": "river", "meld": False, "claimed": False}
    row.update(kw)
    return row


def test_has_new_discard_track_matches_new_track_only():
    res = {"table_tracks": [_track(first_t=50.0)]}
    assert _has_new_discard_track(res, 50.0) is True
    assert _has_new_discard_track(res, 50.05) is True
    assert _has_new_discard_track(res, 50.2) is False
    assert _has_new_discard_track({"table_tracks": []}, 50.0) is False
    assert _has_new_discard_track({}, 50.0) is False
    assert _has_new_discard_track(None, 50.0) is False


def test_has_new_discard_track_skips_meld_and_claimed():
    for bad in (
        _track(meld=True),
        _track(claimed=True),
        _track(zone_source="meld_zone"),
    ):
        assert _has_new_discard_track({"table_tracks": [bad]}, 50.0) is False
    # 混合列表：只有非副露新轨迹才触发
    res = {"table_tracks": [_track(meld=True), _track(first_t=40.0), _track(first_t=50.0)]}
    assert _has_new_discard_track(res, 50.0) is True


def test_play_dense_budget_constants():
    # 每事件最多 2 帧、全局最小间隔与滞后上限
    assert PLAY_DENSE_MAX_FRAMES == 2
    # DS R5：历史窗口偏移——出牌落定前 0.3/0.6s 才有"手→桌面"过程画面；
    # 旧 (0.3, 0.6) 是未来帧，被"禁止读未来帧"铁律守卫（tt > run_t 跳过）全杀，grabbed 恒 0
    assert PLAY_DENSE_GAPS == (-0.6, -0.3)
    assert all(k < 0 for k in PLAY_DENSE_GAPS)   # 未来帧铁律：追拍只读本帧之前的历史画面
    assert PLAY_DENSE_MIN_INTERVAL >= 1.0
    assert PLAY_DENSE_MAX_LAG <= 2.0
    assert ORIGIN_FRESH_WINDOW <= 2.0


# ---------------------------------------------------------------------------
# 5) 轻量抓拍辅助：密帧窗口 / 待用 origin 回填
# ---------------------------------------------------------------------------

def test_dense_frames_tail_keeps_only_contiguous_tail():
    # 播放 ~1s 帧间隔中间夹了 0.3s 追拍帧：只取末尾连续段
    frames = [(10.0, "a"), (11.0, "b"), (11.3, "c"), (11.6, "d"), (12.0, "e")]
    tail = _dense_frames_tail(frames)
    # 12.0→11.6 差 0.4 ≤0.45；11.6→11.3 差 0.3；11.3→11.0 差 0.3；11.0→10.0 差 1.0 断开
    assert [x[0] for x in tail] == [11.0, 11.3, 11.6, 12.0]
    assert _dense_frames_tail([]) == []
    assert [x[0] for x in _dense_frames_tail([(1.0, "x")])] == [1.0]


def test_pop_pending_origin_matches_nearest_fresh_box():
    pending = [
        {"t": 50.0, "box": [280, 210, 360, 270], "origin_zone": "我", "origin_conf": 0.66,
         "origin_side": "bottom", "origin_ambiguous": False},
        {"t": 50.0, "box": [100, 100, 180, 160], "origin_zone": "上家", "origin_conf": 0.7,
         "origin_side": "left", "origin_ambiguous": False},
    ]
    # 下一帧同一张牌框略移动：按中心距离匹配到「我」，且取出后移除
    got = _pop_pending_origin(pending, [284, 212, 362, 272], 51.0)
    assert got is not None and got["origin_zone"] == "我"
    assert len(pending) == 1
    # 再取同一框不应重复命中
    assert _pop_pending_origin(pending, [284, 212, 362, 272], 51.0) is None
    # 过期（超过 TTL）不匹配
    pending2 = [{"t": 50.0, "box": [280, 210, 360, 270], "origin_zone": "我", "origin_conf": 0.66}]
    assert _pop_pending_origin(pending2, [280, 210, 360, 270], 50.0 + PENDING_ORIGIN_TTL + 0.1) is None
    assert len(pending2) == 1
    # 太远的框不匹配
    assert _pop_pending_origin(pending2, [600, 400, 680, 460], 50.5) is None
    # 非法输入
    assert _pop_pending_origin([], [280, 210, 360, 270], 50.0) is None
    assert _pop_pending_origin(pending2, None, 50.0) is None


def test_is_new_discard_row_basic():
    assert _is_new_discard_row(_track(first_t=50.0), 50.0) is True
    assert _is_new_discard_row(_track(first_t=50.0), 50.2) is False
    assert _is_new_discard_row(_track(first_t=50.0, meld=True), 50.0) is False
    assert _is_new_discard_row(_track(first_t=50.0, claimed=True), 50.0) is False
    assert _is_new_discard_row(_track(first_t=50.0, zone_source="meld_zone"), 50.0) is False
    assert _is_new_discard_row(None, 50.0) is False


# ---------------------------------------------------------------------------
# 6) 环境开关一键回退
# ---------------------------------------------------------------------------

def test_env_switches_default_on_and_can_rollback(monkeypatch):
    monkeypatch.delenv("MAHJONG_ORIGIN_V2", raising=False)
    monkeypatch.delenv("MAHJONG_PLAY_DENSE", raising=False)
    assert _origin_v2_enabled() is True
    assert _play_dense_enabled() is True
    for val in ("0", "false", "OFF", "no", ""):
        monkeypatch.setenv("MAHJONG_ORIGIN_V2", val)
        monkeypatch.setenv("MAHJONG_PLAY_DENSE", val)
        assert _origin_v2_enabled() is False
        assert _play_dense_enabled() is False
    for val in ("1", "true", "on", "yes"):
        monkeypatch.setenv("MAHJONG_ORIGIN_V2", val)
        monkeypatch.setenv("MAHJONG_PLAY_DENSE", val)
        assert _origin_v2_enabled() is True
        assert _play_dense_enabled() is True


# ---------------------------------------------------------------------------
# 7) Step 5A-R2：v2.1 校准层（侧别先验归一 / 形状门槛 / 多窗口投票 / conf 校准）
# ---------------------------------------------------------------------------

def _blob(edges, area=5000.0, w=80, h=60, nx=0.5, ny=0.5):
    return {"edges": list(edges), "area": area, "w": w, "h": h, "nx": nx, "ny": ny}


def test_origin_calib_conf_mapping_monotonic_and_threshold():
    assert _origin_calib_conf(0.0) == 0.0
    assert _origin_calib_conf(1.0) == 0.92
    assert _origin_calib_conf(0.65) == 0.72      # raw=0.65 是 conf>=0.72 的分界
    assert _origin_calib_conf(2.0) == 0.92      # 越界截断
    assert _origin_calib_conf(-1.0) == 0.0
    vals = [_origin_calib_conf(x / 100.0) for x in range(0, 101, 5)]
    assert all(b >= a for a, b in zip(vals, vals[1:]))   # 单调不降
    assert ORIGIN_CALIB_TABLE[0] == (0.0, 0.0)


def test_origin_calib_enabled_rollback(monkeypatch):
    monkeypatch.delenv("MAHJONG_ORIGIN_CALIB", raising=False)
    assert _origin_calib_enabled() is True
    for val in ("0", "false", "OFF", "no", ""):
        monkeypatch.setenv("MAHJONG_ORIGIN_CALIB", val)
        assert _origin_calib_enabled() is False
    monkeypatch.setenv("MAHJONG_ORIGIN_CALIB", "1")
    assert _origin_calib_enabled() is True


def test_origin_window_frames_filters_and_sorts():
    frames = [(9.5, "a"), (9.7, "b"), (10.0, "c"), (10.3, "d"), (10.4, "e"), (10.8, "f")]
    got = _origin_window_frames(frames, 10.0, -0.4, 0.4)
    assert [x[1] for x in got] == ["b", "c", "d", "e"]     # 边界含在内，按时间升序
    # DS R5：B 窗随追拍历史化翻转为 (-0.65, 0.0)——出牌落定前的手→桌面段
    assert _origin_window_frames(frames, 10.0, -0.65, 0.0) == [(9.5, "a"), (9.7, "b"), (10.0, "c")]
    assert _origin_window_frames([], 10.0, -0.4, 0.4) == []
    # 乱序输入也按时间排序
    assert [x[1] for x in _origin_window_frames([(10.3, "d"), (10.0, "c")], 10.0, -0.4, 0.4)] == ["c", "d"]


def test_blob_side_prior_geometry_rules():
    # 贴底边大臂 → 我（强先验）
    assert _origin_blob_side_prior(_blob(["bottom"], area=30000)) == {"bottom": 3.2}
    # 贴底边小臂 → 下家为主、我次之
    p = _origin_blob_side_prior(_blob(["bottom"], area=8000))
    assert p["right"] > p["bottom"] > 0
    # 同时贴底+顶且巨大 → 我（横跨画面的近景手臂）
    assert _origin_blob_side_prior(_blob(["bottom", "top"], area=70000)) == {"bottom": 2.6}
    # 贴左 → 上家；贴左+顶 → 上家加强
    assert _origin_blob_side_prior(_blob(["left"]))["left"] == 1.3
    assert _origin_blob_side_prior(_blob(["left", "top"]))["left"] == pytest.approx(2.4)
    # 贴顶长条（w>=140 且宽高比>=1.3）→ 上家
    assert _origin_blob_side_prior(_blob(["top"], w=160, h=80))["left"] == 1.1
    # 贴顶短条 → 对家
    assert _origin_blob_side_prior(_blob(["top"], w=100, h=80))["top"] == 1.1
    # 贴顶+右且面积大 → 我（从右下伸到上方的长臂，不是下家）
    assert _origin_blob_side_prior(_blob(["top", "right"], area=30000, w=250, h=120))["bottom"] == 2.6
    # 只贴右 → 下家
    assert _origin_blob_side_prior(_blob(["right"], area=12000))["right"] == 1.2
    # 未贴边 → 按中心最靠的边给弱票
    assert _origin_blob_side_prior(_blob([], nx=0.1, ny=0.5))["left"] == 0.5


def _box_frame(x1, y1, x2, y2):
    img = np.full((H, W, 3), BG, dtype=np.uint8)
    img[y1:y2, x1:x2] = SKIN
    return img


def _box_frames(boxes_by_t):
    return [(t, _box_frame(*b) if b is not None else _box_frame(0, 0, 0, 0)) for t, b in boxes_by_t]


def test_predict_window_bottom_big_arm_is_self():
    # 第二帧突然出现贴底边大臂（运动肤色块）→ 我
    frames = _box_frames([
        (10.0, None),
        (10.35, (200, 300, 440, 480)),
        (10.7, (220, 300, 460, 480)),
    ])
    p = _origin_predict_window(frames, TILE_BOX)
    assert p["player"] == "我"
    assert p["side"] == "bottom"
    assert p["samples"] >= 1
    assert p["raw"] > 0.4
    assert p["ambiguous"] is False


def test_predict_window_left_right_and_top_right():
    left = _origin_predict_window(_box_frames([
        (20.0, None), (20.35, (0, 120, 180, 330)), (20.7, (0, 130, 170, 330)),
    ]), TILE_BOX)
    assert left["player"] == "上家" and left["side"] == "left"
    right = _origin_predict_window(_box_frames([
        (30.0, None), (30.35, (470, 60, 640, 300)), (30.7, (480, 70, 640, 300)),
    ]), TILE_BOX)
    assert right["player"] == "下家" and right["side"] == "right"
    tr = _origin_predict_window(_box_frames([
        (40.0, None), (40.35, (240, 0, 640, 280)), (40.7, (260, 0, 640, 280)),
    ]), TILE_BOX)
    assert tr["player"] == "我"


def test_predict_window_empty_inputs():
    assert _origin_predict_window([], TILE_BOX)["player"] == ""
    assert _origin_predict_window(_box_frames([(1.0, None), (1.3, None)]), TILE_BOX)["player"] == ""
    assert _origin_predict_window(_box_frames([(1.0, None), (1.3, (200, 300, 440, 480))]), None)["player"] == ""


def _fake_win(player, raw, samples=2, amb=False, shape=True):
    return {"player": player, "side": "", "raw": raw, "share": raw, "samples": samples,
            "ambiguous": amb, "votes": {player: 1.0} if player else {}, "shape_full": shape}


def test_calibrated_two_window_agree_raises_conf(monkeypatch):
    monkeypatch.setattr(live_server, "_origin_predict_window",
                        lambda frames, tile_box, m=0.0006: _fake_win("我", 0.5) if len(frames) == 3
                        else _fake_win("我", 0.6))
    out = _estimate_origin_calibrated([(0, 1)] * 3, [(0, 1)] * 4, TILE_BOX)
    assert out["player"] == "我" and out["calib"] is True
    assert out["agree"] is True and out["ambiguous"] is False
    assert out["raw_conf"] == 0.7             # 0.5*(0.5+0.6)+0.15
    assert out["confidence"] == _origin_calib_conf(0.7)
    assert out["confidence"] >= 0.72


def test_calibrated_two_window_disagree_and_veto(monkeypatch):
    # B 强（>=0.65）→ 标 ambiguous 且不给玩家
    monkeypatch.setattr(live_server, "_origin_predict_window",
                        lambda frames, tile_box, m=0.0006: _fake_win("我", 0.5) if len(frames) == 3
                        else _fake_win("上家", 0.7))
    out = _estimate_origin_calibrated([(0, 1)] * 3, [(0, 1)] * 4, TILE_BOX)
    assert out["player"] == "" and out["ambiguous"] is True
    assert out["raw_conf"] == round(0.55 * 0.7, 3)
    # B 弱（<0.65）→ 取 A 并打 0.85 折
    monkeypatch.setattr(live_server, "_origin_predict_window",
                        lambda frames, tile_box, m=0.0006: _fake_win("我", 0.5) if len(frames) == 3
                        else _fake_win("上家", 0.5))
    out2 = _estimate_origin_calibrated([(0, 1)] * 3, [(0, 1)] * 4, TILE_BOX)
    assert out2["player"] == "我" and out2["ambiguous"] is False and out2["agree"] is False
    assert out2["raw_conf"] == round(0.5 * 0.85, 3)


def test_calibrated_single_window_discounts(monkeypatch):
    monkeypatch.setattr(live_server, "_origin_predict_window",
                        lambda frames, tile_box, m=0.0006: _fake_win("我", 0.6))
    only_a = _estimate_origin_calibrated([(0, 1)] * 3, [], TILE_BOX)
    assert only_a["player"] == "我" and only_a["single"] == "A"
    assert only_a["raw_conf"] == round(0.6 * 0.9, 3)
    only_b = _estimate_origin_calibrated([], [(0, 1)] * 3, TILE_BOX)
    assert only_b["player"] == "我" and only_b["single"] == "B"
    assert only_b["raw_conf"] == round(0.6 * 0.7, 3)
    # 两窗口都不可用 → 空
    monkeypatch.setattr(live_server, "_origin_predict_window",
                        lambda frames, tile_box, m=0.0006: _fake_win("我", 0.3))
    empty = _estimate_origin_calibrated([(0, 1)] * 3, [(0, 1)] * 3, TILE_BOX)
    assert empty["player"] == "" and empty["raw_conf"] == 0.0
    # 非法输入
    assert _estimate_origin_calibrated([], [], TILE_BOX)["player"] == ""
    assert _estimate_origin_calibrated([(0, 1)] * 3, [(0, 1)] * 3, None)["player"] == ""


def test_calibrated_uses_real_synthetic_frames_and_agree():
    a = _box_frames([(10.0, None), (10.35, (200, 300, 440, 480)), (10.7, (220, 300, 460, 480))])
    b = _box_frames([(10.35, (200, 300, 440, 480)), (10.65, (220, 300, 460, 480)),
                     (10.95, (220, 320, 460, 480))])
    out = _estimate_origin_calibrated(a, b, TILE_BOX)
    assert out["player"] == "我"
    assert out["calib"] is True
    assert out["agree"] is True
    assert out["raw_conf"] >= 0.5
    assert _origin_hint_usable(out)


def test_origin_hint_usable_allows_calib_single_sample():
    calib = {"player": "我", "samples": 1, "confidence": 0.62, "ambiguous": False, "calib": True}
    assert _origin_hint_usable(calib) is True
    assert _origin_hint_usable({**calib, "confidence": 0.59}) is False
    assert _origin_hint_usable({**calib, "ambiguous": True}) is False
    assert _origin_hint_usable({**calib, "player": ""}) is False
    # 非校准结果仍要求 samples>=2（旧语义不变）
    assert _origin_hint_usable({"player": "我", "samples": 1, "confidence": 0.62, "ambiguous": False}) is False


# ---------------------------------------------------------------------------
# 8) Step 5A-R2：副露带 ROI（下家/对家）
# ---------------------------------------------------------------------------

def test_meld_roi_boxes_and_env_switch(monkeypatch):
    from mahjong import vision_auto as VA

    boxes = VA._meld_roi_boxes(1920, 1080)
    assert len(boxes) == 2
    for x1, y1, x2, y2 in boxes:
        assert 0 <= x1 < x2 <= 1920 and 0 <= y1 < y2 <= 1080
        assert (x2 - x1) >= 120 and (y2 - y1) >= 60
    # 下家副露带在右侧、对家副露带在上方中间
    assert any(x1 > 1100 for x1, _, _, _ in boxes)
    assert any(x2 < 1400 and y1 < 300 for _, y1, x2, _ in boxes)
    assert VA._meld_roi_boxes(100, 100) == []     # 画面太小跳过

    monkeypatch.delenv("MAHJONG_MELD_ROI", raising=False)
    assert VA._meld_roi_enabled() is True
    for val in ("0", "false", "OFF", "no", ""):
        monkeypatch.setenv("MAHJONG_MELD_ROI", val)
        assert VA._meld_roi_enabled() is False
    monkeypatch.setenv("MAHJONG_MELD_ROI", "1")
    assert VA._meld_roi_enabled() is True


def test_meld_roi_runs_extra_crops_only_when_enabled(monkeypatch):
    from mahjong.vision_auto import GlassesVision

    monkeypatch.setenv("MAHJONG_MELD_ROI", "0")
    eng = GlassesVision()
    calls = []
    eng._detector = object()
    eng._detect = lambda frame: (calls.append(frame.shape[:2]), [])[1]
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    eng.analyze_frame(img, {}, fast=True, roi=True)
    assert len(calls) == 2      # 整帧 + 中央牌堆 ROI
    monkeypatch.setenv("MAHJONG_MELD_ROI", "1")
    calls.clear()
    for _ in range(4):
        eng.analyze_frame(img, {}, fast=True, roi=True)
    # 每 4 个 ROI 帧才追加一次下家/对家副露带裁切：4×(整帧+中央 ROI) + 2 个副露带裁切
    assert len(calls) == 4 * 2 + 2
    # roi=False 时（被 desk_diff/ROI_GAP 门控关掉）不做任何局部 ROI
    calls.clear()
    eng.analyze_frame(img, {}, fast=True, roi=False)
    assert len(calls) == 1      # 只有整帧检测
