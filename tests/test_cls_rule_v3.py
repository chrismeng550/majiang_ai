# -*- coding: utf-8 -*-
"""mahjong.cls_rule_v3 单测（纯函数，合成 Top3 序列）。"""
from __future__ import annotations

from mahjong.cls_rule_v3 import soft_vote_frame, soft_vote_row


def _t3(*pairs):
    return [{"tile": t, "p": p} for t, p in pairs]


def _row(tile, box=(100, 100, 200, 160)):
    return {"tile": tile, "box": [float(v) for v in box], "conf": 0.5}


def test_soft_vote_corrects_single_frame_glitch():
    cur = _row("3条")
    neighbors = [
        (1.0, _t3(("1条", 0.9), ("3条", 0.05))),
        (0.5, _t3(("1条", 0.9), ("白板", 0.05))),
        (0.5, _t3(("1条", 0.85), ("白板", 0.05))),
    ]
    out, rule = soft_vote_row(cur, neighbors)
    assert rule == "cls_soft_vote_v3" and out["tile"] == "1条"
    assert cur["tile"] == "3条"  # 入参未改


def test_soft_vote_keeps_correct_row():
    cur = _row("北风")
    neighbors = [(0.5, _t3(("北风", 0.99), ("西风", 0.005)))] * 3
    out, rule = soft_vote_row(cur, neighbors)
    assert rule == "" and out["tile"] == "北风"


def test_low_share_or_margin_does_not_change():
    cur = _row("西风")
    # 软票分散：share 不足
    neighbors = [(1.0, _t3(("北风", 0.4), ("西风", 0.35), ("南风", 0.25)))]
    assert soft_vote_row(cur, neighbors)[1] == ""
    # share 够但 margin 不足
    neighbors2 = [(1.0, _t3(("北风", 0.52), ("西风", 0.48)))]
    assert soft_vote_row(cur, neighbors2)[1] == ""


def test_empty_and_missing_fields_are_safe():
    assert soft_vote_row({}, []) == ({}, "")
    assert soft_vote_row({"tile": "西风"}, [(1.0, [])])[1] == ""
    assert soft_vote_row({"tile": "西风"}, [(0.0, _t3(("北风", 0.99)))])[1] == ""
    assert soft_vote_row({"tile": "西风"}, [(1.0, [{"bad": 1}])])[1] == ""


def test_soft_vote_frame_uses_spatial_and_time_neighbors():
    frames = [
        {"t": 10.0, "rows": [_row("1条", (100, 100, 200, 160))]},
        {"t": 10.3, "rows": [_row("1条", (100, 100, 200, 160))]},
        {"t": 10.6, "rows": [_row("3条", (100, 100, 200, 160))]},
        {"t": 10.6, "rows": [_row("发财", (900, 900, 1000, 960))]},
        {"t": 12.0, "rows": [_row("北风", (100, 100, 200, 160))]},  # 超出 window
    ]
    # 10.0/10.3/10.6 同一槽位：前两帧为 1条(0.92)，当前帧抖动成 3条(0.80)
    frames[0]["rows"][0]["class_top3"] = _t3(("1条", 0.92), ("3条", 0.04))
    frames[1]["rows"][0]["class_top3"] = _t3(("1条", 0.92), ("3条", 0.04))
    frames[2]["rows"][0]["class_top3"] = _t3(("3条", 0.80), ("1条", 0.12))
    frames[3]["rows"][0]["class_top3"] = _t3(("发财", 0.95), ("3条", 0.02))
    frames[4]["rows"][0]["class_top3"] = _t3(("北风", 0.95), ("3条", 0.02))
    out, ch = soft_vote_frame(frames[2]["rows"], frames, 10.6, window_s=0.9, radius_px=45,
                              min_share=0.60, min_margin=0.20)
    assert len(ch) == 1 and ch[0]["new_tile"] == "1条" and out[0]["tile"] == "1条"


def test_window_excludes_far_frames():
    frames = [
        {"t": 0.0, "rows": [dict(_row("1条"), class_top3=_t3(("1条", 0.99), ("3条", 0.005)))]},
        {"t": 5.0, "rows": [dict(_row("3条"), class_top3=_t3(("3条", 0.99), ("1条", 0.005)))]},
    ]
    out, ch = soft_vote_frame(frames[1]["rows"], frames, 5.0, window_s=0.9)
    assert ch == [] and out[0]["tile"] == "3条"
