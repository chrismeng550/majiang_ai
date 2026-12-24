# -*- coding: utf-8 -*-
"""R8-P15 手牌物理顺序稳定器与调度 ROI / fast 检测模式参数传递测试。"""
from __future__ import annotations

import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong import live_server as LS  # noqa: E402


PHYS = ["1筒", "2筒", "5筒", "5筒", "7筒", "2万", "2万", "4万", "7万", "8万", "8万", "5条", "白板"]
SUIT_SORTED = sorted(PHYS, key=LS._hand_tile_sort_key)


def _boxes(order, x0=100, step=80):
    return [{"tile": t, "box": [x0 + i * step, 700, x0 + i * step + 70, 810]} for i, t in enumerate(order)]


def test_stabilize_order_exact_box_match_returns_physical():
    out = LS._stabilize_hand_display_order([], PHYS, _boxes(PHYS))
    assert out == PHYS


def test_stabilize_order_skip_hand_does_not_revert_to_suit_sort():
    # prev_order 已经是物理顺序，但 stable_tiles 来自 HandLock（花色排序），本帧 skip_hand → rows=[]
    out = LS._stabilize_hand_display_order(PHYS, SUIT_SORTED, [])
    assert out == PHYS, "skip_hand 帧不能把显示顺序退回花色排序"


def test_stabilize_order_partial_occlusion_keeps_prev_order():
    # 被手指挡住少了 2 张框，稳定手牌仍 13 张 → 保持原物理顺序
    rows = _boxes(PHYS[:6] + PHYS[8:])
    out = LS._stabilize_hand_display_order(PHYS, SUIT_SORTED, rows)
    assert out == PHYS


def test_stabilize_order_discard_keeps_relative_order():
    stable = [t for t in PHYS if t != "7筒"]  # 打出一张 7筒
    out = LS._stabilize_hand_display_order(PHYS, stable, [])
    assert out == [t for t in PHYS if t != "7筒"]


def test_stabilize_order_draw_appends_new_tile_without_resorting():
    stable = PHYS + ["1筒"]  # 新摸一张 1筒
    out = LS._stabilize_hand_display_order(PHYS, stable, [])
    assert Counter(out) == Counter(stable) and len(out) == len(stable)
    assert out[:len(PHYS)] == PHYS, "摸新牌时原有手牌相对顺序不应被打乱"


def test_stabilize_order_first_frame_fallback_and_empty():
    assert LS._stabilize_hand_display_order([], PHYS, _boxes(PHYS[:-1])) == PHYS  # 首帧框残缺时保持 stable 顺序不变
    assert LS._stabilize_hand_display_order([], [], []) == []
    out = LS._stabilize_hand_display_order([], ["2万", "1筒"], _boxes(["2万"]))
    assert sorted(out) == sorted(["2万", "1筒"])


def test_auto_worker_passes_explicit_roi_and_fast_table_mode(monkeypatch, tmp_path):
    import cv2
    from mahjong.live import build_simulated_document
    from mahjong.glasses import load_ruleset_config

    video_path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(150):
        writer.write(np.full((120, 160, 3), i % 255, dtype=np.uint8))
    writer.release()

    calls: list[dict] = []

    class _FakeEngine:
        available = True

        def warmup(self):
            return True

        def analyze_frame(self, frame, rules_, **kw):
            calls.append(dict(kw))
            return {"hand": [], "hand_tiles": [], "hand_conf": 0.0, "table": [], "table_by_zone": {}, "n_dets": 0}

    import mahjong.vision_auto as vision_auto
    monkeypatch.setattr(vision_auto, "get_vision_engine", lambda: _FakeEngine())
    monkeypatch.setenv("MAHJONG_HAND_ORDER_STABLE", "1")
    monkeypatch.delenv("MAHJONG_FAST_TABLE_MODE", raising=False)

    rules = load_ruleset_config("hainan_mahjong")
    doc = build_simulated_document(rules, 0.0, 15.0, seed=3)
    rec = LS.LiveSessionRecord(
        session_id="roi_test", video_path=str(video_path), start_time=0.0, end_time=15.0,
        doc=doc, mode=LS.SIM_MODE, video_name="tiny.mp4", analysis=None,  # type: ignore
        auto_enabled=True, auto_status="warming", target_t=0.5,
    )
    stop = threading.Event()

    def advance():
        t = 0.5
        while not stop.is_set() and t < 14.0:
            t += 0.6   # 大步推进触发 fast/chase 分支
            rec.target_t = t
            time.sleep(0.08)

    th = threading.Thread(target=advance, daemon=True)
    th.start()
    wt = threading.Thread(target=LS._auto_worker, args=(rec,), daemon=True)
    wt.start()
    th.join(timeout=3.0)
    time.sleep(0.5)
    rec.auto_stop.set()
    stop.set()
    wt.join(timeout=5.0)

    assert calls, "worker 应至少调用一次 analyze_frame"
    # roi 必须显式传递（True 或 False），不能省略导致引擎在 fast 帧自行关掉 ROI
    assert all("roi" in c for c in calls), f"存在未传 roi 的调用: {calls[:3]}"
    fast_calls = [c for c in calls if c.get("fast")]
    if fast_calls:
        assert all(c.get("table_detect_mode") == "wide_once" for c in fast_calls)
