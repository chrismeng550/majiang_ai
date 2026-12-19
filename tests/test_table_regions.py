# -*- coding: utf-8 -*-
"""牌桌区域锁定（按牌墙自动划分四家区域）与手来向判定测试。"""
from pathlib import Path

import numpy as np
import pytest

from mahjong import table_regions as tr


def _wall_frame(h=720, w=1280):
    cv2 = pytest.importorskip("cv2")
    img = np.full((h, w, 3), 40, dtype=np.uint8)
    # 四面绿色牌墙围出牌桌
    cv2.rectangle(img, (100, 100), (w - 100, 130), (40, 200, 60), -1)
    cv2.rectangle(img, (100, h - 130), (w - 100, h - 100), (40, 200, 60), -1)
    cv2.rectangle(img, (100, 100), (130, h - 100), (40, 200, 60), -1)
    cv2.rectangle(img, (w - 130, 100), (w - 100, h - 100), (40, 200, 60), -1)
    return img


def test_auto_region_lock_from_tile_walls_and_zone_lookup():
    img = _wall_frame()
    lock = tr.build_region_lock(img, t=3.0)
    assert lock.method == "auto" and lock.confidence > 0.5
    assert lock.zone_at(0.5, 0.18) == "对家"
    assert lock.zone_at(0.10, 0.50) == "上家"
    assert lock.zone_at(0.90, 0.50) == "下家"
    assert lock.zone_at(0.5, 0.93) == "我"
    assert lock.zone_at(0.5, 0.50) == ""       # 中间牌河不属于任何一家
    # 像素框 → 区域
    assert lock.zone_of_box([1100, 350, 1180, 460], 1280, 720) == "下家"


def test_region_lock_falls_back_when_no_tile_wall():
    img = np.full((480, 640, 3), 30, dtype=np.uint8)
    lock = tr.build_region_lock(img, t=0.0)
    assert lock.method == "fallback" and lock.zones
    assert lock.zone_at(0.5, 0.95) == "我"
    assert lock.zone_at(0.5, 0.12) == "对家"


def test_manual_quad_and_save_load_per_video(tmp_path):
    pytest.importorskip("cv2")
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 100)
    img = _wall_frame()
    lock = tr.build_region_lock(img, t=5.0, manual_quad=[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]])
    assert lock.method == "manual" and lock.confidence == 1.0
    path = tr.save_region_lock(video, lock, learning_dir=tmp_path / "learning")
    assert Path(path).exists()
    loaded = tr.load_region_lock(video, learning_dir=tmp_path / "learning")
    assert loaded is not None and loaded.method == "manual"
    assert loaded.zone_at(0.5, 0.15) == "对家" and loaded.zone_at(0.5, 0.92) == "我"
    # 不同视频不串用
    other = tmp_path / "other.mp4"
    other.write_bytes(b"y" * 100)
    assert tr.load_region_lock(other, learning_dir=tmp_path / "learning") is None
    assert tr.clear_region_lock(video, learning_dir=tmp_path / "learning") is True
    assert tr.load_region_lock(video, learning_dir=tmp_path / "learning") is None


def test_warp_region_lock_follows_camera_motion_and_relocks():
    pytest.importorskip("cv2")
    img = _wall_frame()
    lock = tr.build_region_lock(img, t=0.0)
    # 画面整体右移 100px：区域跟着右移
    motion = np.array([[1.0, 0.0, 100.0], [0.0, 1.0, 20.0], [0.0, 0.0, 1.0]])
    moved = tr.warp_region_lock(lock, motion, 1280, 720)
    assert moved.zones["下家"] != lock.zones["下家"]
    old_cx = np.mean([p[0] for p in lock.zones["对家"]])
    new_cx = np.mean([p[0] for p in moved.zones["对家"]])
    assert new_cx > old_cx + 0.05
    assert tr.motion_shift(motion, 1280, 720) > 0.05
    # 位移很小不重锁；大范围转动要重锁
    small = np.array([[1.0, 0.0, 4.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]])
    assert tr.should_relock(lock, small, 1280, 720) is False
    big = np.array([[1.0, 0.0, 260.0], [0.0, 1.0, 40.0], [0.0, 0.0, 1.0]])
    assert tr.should_relock(lock, big, 1280, 720) is True
    # 人工标定的区域不自动覆盖
    manual = tr.build_region_lock(img, manual_quad=[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]])
    assert tr.should_relock(manual, big, 1280, 720) is False


def _hand_frame(h=360, w=640, box=None):
    img = np.full((h, w, 3), 35, dtype=np.uint8)
    if box is not None:
        x1, y1, x2, y2 = box
        img[y1:y2, x1:x2] = (140, 170, 220)   # 肤色 BGR
    return img


def test_hand_origin_detects_side_the_hand_comes_from():
    pytest.importorskip("cv2")
    tile_box = [290, 160, 350, 230]
    # 手从右侧伸向中间的牌：最早在右边缘，之后逐步靠近
    frames = []
    for i, x in enumerate((540, 470, 400, 350)):
        img = _hand_frame(box=(x, 150, x + 70, 240))
        frames.append((float(i), img))
    res = tr.detect_hand_origin(frames, tile_box)
    assert res["player"] == "下家" and res["side"] == "right"
    assert res["confidence"] >= 0.6 and res["samples"] >= 2

    # 手从上边伸下来 → 对家
    frames_top = [(float(i), _hand_frame(box=(260, y, 340, y + 60))) for i, y in enumerate((0, 30, 70, 110))]
    assert tr.detect_hand_origin(frames_top, tile_box)["player"] == "对家"

    # 手从左边伸进来 → 上家
    frames_left = [(float(i), _hand_frame(box=(x, 150, x + 70, 240))) for i, x in enumerate((0, 50, 110, 160))]
    assert tr.detect_hand_origin(frames_left, tile_box)["player"] == "上家"


def test_hand_origin_returns_unknown_when_no_hand_seen():
    pytest.importorskip("cv2")
    frames = [(0.0, _hand_frame()), (1.0, _hand_frame())]
    res = tr.detect_hand_origin(frames, [290, 160, 350, 230])
    assert res["player"] == "" and res["confidence"] == 0.0 and res["samples"] == 0
    assert tr.detect_hand_origin([], None)["player"] == ""
