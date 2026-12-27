# -*- coding: utf-8 -*-
"""回归：回拖进度条后，未来帧（已摊牌手牌）不得提前泄漏到未摊牌的当前帧。

用户反馈：“手牌没亮出来就已经提前识别我的手牌是什么了”——根因是 auto_history 保留旧时点之后
的帧，而 _glasses_payload 的 6 秒手牌窗只按 abs(t差)<=6s 选“最完整手牌”，未检查因果方向。
"""
from __future__ import annotations

import ast
import inspect

from mahjong import live_helpers as LH
from mahjong import live_server as LS


def test_pick_hand_history_best_is_strictly_causal():
    history = [
        {"t": 39.8, "hand_tiles": [], "hand_conf": 0.0},
        {"t": 40.4, "hand_tiles": [], "hand_conf": 0.0},
        {"t": 42.0, "hand_tiles": ["1万", "2万", "3万"], "hand_conf": 0.99},   # 未来帧：已摊牌
        {"t": 38.0, "hand_tiles": ["5筒"], "hand_conf": 0.8},
        {"t": 29.0, "hand_tiles": ["9条", "9条", "9条"], "hand_conf": 0.99},   # 距 35.9 已 6.9 秒，超出窗口
    ]
    # 当前 t=40.4 尚未摊牌：绝不能用 42.0 的未来手牌，只能用 38.0 的旧帧（在 6s 窗内）
    best = LH.pick_hand_history_best(history, 40.4)
    assert best is not None and best["t"] == 38.0
    # 当前 t=39.0：38.0 可用，42.0 不可用
    assert LH.pick_hand_history_best(history, 39.0)["t"] == 38.0
    # 当前 t=35.9：29.0 超出 6 秒窗（6.9s），其余为未来帧 → 无可用帧
    assert LH.pick_hand_history_best(history, 35.9) is None
    # 当前 t=34.9：29.0 在 5.9s 窗内可用
    assert LH.pick_hand_history_best(history, 34.9)["t"] == 29.0
    # 当前 t=42.0：自己及过去帧可选，选张数最多/置信度最高的 42.0
    assert LH.pick_hand_history_best(history, 42.0)["t"] == 42.0
    assert LH.pick_hand_history_best([], 40.0) is None
    # 负向对照：旧逻辑（只比 abs 差）会把 42.0 未来帧选给 40.4
    old_best = max(
        [h for h in history if abs(h["t"] - 40.4) <= 6.0],
        key=lambda h: (len(h["hand_tiles"]), h["hand_conf"]),
    )
    assert old_best["t"] == 42.0


def test_glasses_payload_uses_causal_picker_and_copies_result():
    # _glasses_payload 在 _make_handler 闭包内：检查 live_server 源码已改用因果选择器，且不再原地改写共享 auto_result
    # 2026-12-27 进一步加强：参考时刻取 min(当前画面 t, res_t)，连 res_t 轻微超前 t 的缝隙也堵死
    full = inspect.getsource(LS)
    assert "pick_hand_history_best(history, min(float(t), res_t))" in full
    assert "pick_hand_history_best(history, res.get(\"t\", 0.0))" not in full
    assert "auto = dict(res)" in full
    assert "auto = res\n" not in full


def test_back_seek_clears_auto_history_in_auto_worker():
    src = inspect.getsource(LS)
    tree = ast.parse(src)
    worker = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_auto_worker")
    body = ast.get_source_segment(src, worker) or ""
    assert "record.auto_history.clear()" in body
    assert "_back_seek" in body
