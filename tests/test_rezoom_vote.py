# -*- coding: utf-8 -*-
"""DS 第十五轮单测：中央河牌二次识别线（mahjong/rezoom_vote.py）。

覆盖面：
- 接口契约（冻结文档 r15_rezoom_interface.md §1）：输入/输出字段、公共 API 签名行为；
- 裁剪放大：框越界/退化/None 帧安全回退；
- 投票：agree_need 门、时间窗清理、vote_hist_max 截断、平票规则、forget_before；
- 开关默认关：rezoom_enabled/rezoom_debug_view 默认 False；
- 字节等价（API 面）：flags 注册表新增两键默认值 "0"，且默认关时无生产消费点（模块 import 零副作用）。

不依赖真实模型：engine 用桩替身（_classify_probs 返回可控概率向量）。
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong import rezoom_vote as RZ


# ---------------------------------------------------------------- 桩替身

# CLS_ORDER 序（vision_auto 单一来源）：桩按 index 返回 one-hot 概率
class _StubEngine:
    def __init__(self, idx: int, conf: float):
        self.idx = int(idx)
        self.conf = float(conf)
        self.calls = 0

    def _classify_probs(self, crops, mode="letter", batch_size=4):
        self.calls += len(crops)
        n = 34
        out = []
        for _ in crops:
            v = np.zeros(n, dtype=np.float32)
            v[self.idx] = self.conf
            rest = (1.0 - self.conf) / (n - 1)
            v[:] = np.maximum(v, rest)
            v[self.idx] = self.conf
            out.append(v)
        return out


from mahjong.vision_auto import CLS_ORDER


def _cls_index(tile_class: str) -> int:
    # CLS_ORDER 用模型类名（"Bamboo 7"→7条 / "Character 1"→1万 / "Circle 7"→7筒）
    return CLS_ORDER.index(tile_class)


def _frame(h=240, w=320):
    return np.zeros((h, w, 3), dtype=np.uint8)


BOX = [100.0, 100.0, 140.0, 130.0]


# ---------------------------------------------------------------- 开关

def test_switches_default_off(monkeypatch):
    monkeypatch.delenv("MAHJONG_CENTRAL_REZOOM", raising=False)
    monkeypatch.delenv("MAHJONG_REZOOM_DEBUG_VIEW", raising=False)
    importlib.reload(RZ)
    assert RZ.rezoom_enabled() is False
    assert RZ.rezoom_debug_view() is False


def test_switches_on_values(monkeypatch):
    monkeypatch.setenv("MAHJONG_CENTRAL_REZOOM", "1")
    monkeypatch.setenv("MAHJONG_REZOOM_DEBUG_VIEW", "1")
    importlib.reload(RZ)
    assert RZ.rezoom_enabled() is True
    assert RZ.rezoom_debug_view() is True
    monkeypatch.delenv("MAHJONG_CENTRAL_REZOOM", raising=False)
    monkeypatch.delenv("MAHJONG_REZOOM_DEBUG_VIEW", raising=False)
    importlib.reload(RZ)


def test_flags_registry_defaults():
    from mahjong.flags import FLAG_DEFAULTS

    assert FLAG_DEFAULTS.get("MAHJONG_CENTRAL_REZOOM") == "0"
    assert FLAG_DEFAULTS.get("MAHJONG_REZOOM_DEBUG_VIEW") == "0"


# ---------------------------------------------------------------- 裁剪放大

def test_crop_zoom_bounds():
    f = _frame()
    assert RZ._crop_zoom(f, BOX, 2.0) is not None
    assert RZ._crop_zoom(f, [0, 0, 4, 4], 2.0) is None          # 过小退化
    assert RZ._crop_zoom(f, [400, 100, 500, 130], 2.0) is None  # 越界
    assert RZ._crop_zoom(None, BOX, 2.0) is None
    assert RZ._crop_zoom(f, [10, 10, 60, 40], 1.0) is not None  # zoom=1 原样
    # 外扩 8% 不越界：框贴边也不崩
    assert RZ._crop_zoom(f, [0.0, 0.0, 50.0, 30.0], 2.0) is not None


# ---------------------------------------------------------------- 接口契约

def test_update_output_fields_contract(monkeypatch):
    monkeypatch.delenv("MAHJONG_CENTRAL_REZOOM", raising=False)
    importlib.reload(RZ)
    eng = _StubEngine(_cls_index("Bamboo 7"), 0.9)
    voter = RZ.CentralRezoomVoter(agree_need=1)
    out = voter.update(_frame(), BOX, 10.0, "row-A", prior_tile="7tong", prior_conf=0.5,
                       engine=eng)
    # 冻结字段逐一在位
    for key in ("row_key", "tile", "conf", "n_votes", "vote_hist", "changed", "source"):
        assert key in out
    assert out["row_key"] == "row-A"
    assert out["source"] == "rezoom_vote_v1"
    assert out["n_votes"] == 1
    assert len(out["vote_hist"]) == 1
    assert out["vote_hist"][0]["t"] == 10.0
    assert out["changed"] is True          # 票名≠prior → 改判
    assert out["tile"] == "7条"


def test_update_low_conf_not_voted(monkeypatch):
    eng = _StubEngine(_cls_index("Bamboo 7"), 0.10)   # 低于 min_conf=0.30
    voter = RZ.CentralRezoomVoter()
    out = voter.update(_frame(), BOX, 10.0, "row-A", prior_tile="7筒", prior_conf=0.5,
                       engine=eng)
    assert out["n_votes"] == 0
    assert out["tile"] == "7筒"
    assert out["changed"] is False
    assert out["cls_conf"] == pytest.approx(0.10)


def test_vote_agree_need_gate(monkeypatch):
    eng = _StubEngine(_cls_index("Character 1"), 0.9)
    voter = RZ.CentralRezoomVoter(agree_need=2)
    o1 = voter.update(_frame(), BOX, 10.0, "r", prior_tile="1筒", prior_conf=0.5, engine=eng)
    assert o1["changed"] is False and o1["tile"] == "1筒"    # 1 票不够 agree_need=2
    o2 = voter.update(_frame(), BOX, 10.3, "r", prior_tile="1筒", prior_conf=0.5, engine=eng)
    assert o2["n_votes"] == 2
    assert o2["changed"] is True and o2["tile"] == "1万"     # 两票齐 → 改判


def test_vote_window_and_history_cap():
    eng = _StubEngine(_cls_index("bai ban") if "bai ban" in _cls_names() else 0, 0.9)
    voter = RZ.CentralRezoomVoter(vote_win_s=1.0, vote_hist_max=3, agree_need=1)
    for i in range(5):
        voter.update(_frame(), BOX, 10.0 + i * 0.5, "r", prior_tile="", prior_conf=0.0, engine=eng)
    hist = voter.history("r")
    assert len(hist) == 3                      # vote_hist_max 截断
    assert hist[0]["t"] == 11.0                # 最旧的被丢
    # 时间窗外：t=20.0 时窗内只留 t>=19.0 的票
    voter2 = RZ.CentralRezoomVoter(vote_win_s=1.0, agree_need=1)
    voter2.update(_frame(), BOX, 10.0, "x", prior_tile="", prior_conf=0.0, engine=eng)
    voter2.update(_frame(), BOX, 20.0, "x", prior_tile="", prior_conf=0.0, engine=eng)
    assert voter2.history("x")[-1]["t"] == 20.0
    assert all(v["t"] >= 19.0 for v in voter2.history("x"))


def _cls_names():
    from mahjong.vision_auto import CLS_ORDER

    return list(CLS_ORDER)


def test_forget_before():
    eng = _StubEngine(_cls_index("Bamboo 7"), 0.9)
    voter = RZ.CentralRezoomVoter(vote_win_s=2.0, agree_need=1)
    voter.update(_frame(), BOX, 10.0, "a", prior_tile="", prior_conf=0.0, engine=eng)
    voter.update(_frame(), BOX, 20.0, "b", prior_tile="", prior_conf=0.0, engine=eng)
    removed = voter.forget_before(20.0)        # 丢 t < 18.0
    assert removed == 1
    assert voter.history("a") == []
    assert len(voter.history("b")) == 1


def test_history_readonly_copy():
    eng = _StubEngine(_cls_index("Bamboo 7"), 0.9)
    voter = RZ.CentralRezoomVoter(agree_need=1)
    voter.update(_frame(), BOX, 10.0, "r", prior_tile="", prior_conf=0.0, engine=eng)
    h1 = voter.history("r")
    h1.append({"t": 99.0})
    assert len(voter.history("r")) == 1        # 副本不回写


def test_vote_tie_break():
    # 平票：平均置信高者胜
    votes = [{"t": 1.0, "tile": "7条", "conf": 0.5}, {"t": 1.1, "tile": "7筒", "conf": 0.8}]
    tile, conf, n = RZ._vote_winner(votes, agree_need=1)
    assert tile == "7筒" and n == 1
    # 平票且均值同：先出现者胜（order 负键）
    votes2 = [{"t": 1.0, "tile": "7条", "conf": 0.7}, {"t": 1.1, "tile": "7筒", "conf": 0.7}]
    tile2, _, _ = RZ._vote_winner(votes2, agree_need=1)
    assert tile2 == "7条"


def test_empty_votes():
    assert RZ._vote_winner([], 2) == ("", 0.0, 0)


# ---------------------------------------------------------------- 无状态单帧直判

def test_rezoom_classify_once(monkeypatch):
    eng = _StubEngine(_cls_index("Circle 7"), 0.85)
    tile, conf = RZ.rezoom_classify_once(eng, _frame(), BOX, zoom=2.0)
    assert tile == "7筒"
    assert conf == pytest.approx(0.85)
    bad, conf0 = RZ.rezoom_classify_once(eng, _frame(), [500, 500, 600, 600])
    assert bad == "" and conf0 == 0.0


# ---------------------------------------------------------------- 字节等价面（API）

def test_default_off_no_consume_side_effects(monkeypatch):
    """默认关：模块 import 与重载零副作用，describe_flags 含新键且默认关。"""
    monkeypatch.delenv("MAHJONG_CENTRAL_REZOOM", raising=False)
    monkeypatch.delenv("MAHJONG_REZOOM_DEBUG_VIEW", raising=False)
    importlib.reload(RZ)
    from mahjong.flags import describe_flags

    flags = describe_flags()
    assert flags["MAHJONG_CENTRAL_REZOOM"]["default"] == "0"
    assert flags["MAHJONG_CENTRAL_REZOOM"]["set"] is False
    assert flags["MAHJONG_REZOOM_DEBUG_VIEW"]["set"] is False
