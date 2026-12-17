# -*- coding: utf-8 -*-
"""概率接口与均匀蒙特卡洛基线测试。"""
import json

import pytest

from mahjong.events import Event
from mahjong.probability import (
    BehaviorModel,
    HiddenHandPredictor,
    InferenceRequest,
    NoBehaviorModel,
    RiskAnalyzer,
    TileBelief,
    UniformMonteCarloPredictor,
    brier_score,
)
from mahjong.state import GameState


def test_abstract_interfaces_cannot_be_instantiated():
    with pytest.raises(TypeError):
        HiddenHandPredictor()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        BehaviorModel()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        RiskAnalyzer()  # type: ignore[abstract]


def test_no_behavior_model():
    model = NoBehaviorModel()
    assert model.name == "none"
    assert model.log_likelihood("下家", ["1万", "2万"], []) == 0.0


def test_uniform_baseline_from_state(rules):
    state = GameState(rules)
    state.apply_events([
        Event(1, "我", "draw", "1万"),
        Event(2, "我", "discard", "1万"),
    ])
    request = InferenceRequest.from_state(state, rules, seed=11)
    predictor = UniformMonteCarloPredictor(n_samples=200, seed=11)
    prediction = predictor.predict(request)
    assert prediction.method == "uniform_monte_carlo_baseline"
    assert prediction.calibrated is False
    assert prediction.n_samples == 200
    assert prediction.wall_remaining == 83
    assert set(prediction.opponents) == {"下家", "对家", "上家"}
    assert any("均匀无放回随机分配" in a for a in prediction.assumptions)
    assert any("calibrated=false" in a for a in prediction.assumptions)
    # 没有提供自己的手牌面，但有 observer_hand_size，应给出不确定性提示
    assert any("未提供观察者自己的暗手牌面" in w for w in prediction.warnings)
    for player, beliefs in prediction.opponents.items():
        assert len(beliefs) == 34
        expected_total = sum(b.expected_count for b in beliefs.values())
        assert expected_total == pytest.approx(13, abs=1e-9)
        for belief in beliefs.values():
            assert 0.0 <= belief.p_present <= 1.0
            assert belief.p_none == pytest.approx(1.0 - belief.p_present)
            assert 0.0 <= belief.expected_count <= 4.0
    # 1万 已公开 1 张，剩 3 张，单张牌在对手手中的期望不会超过 3
    assert prediction.opponents["下家"]["1万"].expected_count <= 3.0
    json.dumps(prediction.to_dict(), ensure_ascii=False)


def test_uniform_baseline_with_own_hand_excludes_known_tiles(rules):
    state = GameState(rules)
    own_hand = ["1万", "1万", "1万", "1万", "2万", "3万", "4万", "5万", "6万", "7万", "8万", "9万", "东风"]
    request = InferenceRequest.from_state(state, rules, own_hand=own_hand, seed=7)
    prediction = UniformMonteCarloPredictor(n_samples=150, seed=7).predict(request)
    # 自己手里有 4 张 1万，对手不可能再持有 1万
    for beliefs in prediction.opponents.values():
        assert beliefs["1万"].p_present == 0.0
        assert beliefs["1万"].expected_count == 0.0
    # 自己手里 1 张东风，剩余 3 张
    assert prediction.opponents["下家"]["东风"].expected_count <= 3.0
    # 牌墙应与状态机一致：136 - 公开 0 - 自己 13 - 对手 39 = 84
    assert prediction.wall_remaining == 84
    assert prediction.warnings == []


def test_uniform_baseline_without_own_hand_or_size_warns(rules):
    request = InferenceRequest(
        rules=rules,
        public_tiles=(),
        hand_counts={"下家": 13, "对家": 13, "上家": 13},
        seed=3,
    )
    prediction = UniformMonteCarloPredictor(n_samples=50, seed=3).predict(request)
    assert any("未提供观察者自己的暗手牌面或张数" in w for w in prediction.warnings)
    for beliefs in prediction.opponents.values():
        assert sum(b.expected_count for b in beliefs.values()) == pytest.approx(13, abs=1e-9)


def test_uniform_baseline_public_information_set_an_gang(rules):
    state = GameState(rules)
    state.apply_events([
        Event(1, "对家", "an_gang", "5筒", tiles=["5筒"] * 4),
    ])
    # system 视角：已知暗杠牌面，5筒 剩余 0
    req_system = InferenceRequest.from_state(state, rules, information_set="system", seed=5)
    pred_system = UniformMonteCarloPredictor(n_samples=80, seed=5).predict(req_system)
    assert all(b["5筒"].p_present == 0.0 for b in pred_system.opponents.values())
    assert any("system" in a for a in pred_system.assumptions)
    # public 视角：暗杠牌面未知，5筒 可能被分配到对手手里，并提示牌墙数量不一致
    req_public = InferenceRequest.from_state(state, rules, information_set="public", seed=5)
    pred_public = UniformMonteCarloPredictor(n_samples=80, seed=5).predict(req_public)
    assert any("牌墙剩余" in w for w in pred_public.warnings)
    assert any(b["5筒"].p_present > 0 for b in pred_public.opponents.values())
    assert any("public" in a for a in pred_public.assumptions)


def test_uniform_baseline_insufficient_pool_raises(rules):
    request = InferenceRequest(
        rules=rules,
        public_tiles=tuple(["1万"] * 4),
        hand_counts={"下家": 200},
        own_hand=("2筒", "3筒", "4筒", "5筒", "6筒", "7筒", "8筒", "9筒",
                  "2条", "3条", "4条", "5条", "6条"),
        opponents=("下家",),
    )
    with pytest.raises(ValueError, match="不足以分配"):
        UniformMonteCarloPredictor(n_samples=10).predict(request)


def test_uniform_baseline_requires_opponents(rules):
    request = InferenceRequest(
        rules=rules,
        public_tiles=(),
        hand_counts={},
        own_hand=("1万", "2万", "3万", "4万", "5万", "6万", "7万", "8万", "9万",
                  "1筒", "2筒", "3筒", "东风"),
    )
    with pytest.raises(ValueError, match="没有需要推断的对手"):
        UniformMonteCarloPredictor(n_samples=10).predict(request)


def test_uniform_baseline_own_hand_size_mismatch_warns(rules):
    state = GameState(rules)
    request = InferenceRequest.from_state(state, rules, own_hand=["1万", "2万"], seed=1)
    prediction = UniformMonteCarloPredictor(n_samples=30, seed=1).predict(request)
    assert any("不一致" in w for w in prediction.warnings)


def test_predictor_rejects_bad_n_samples():
    with pytest.raises(ValueError):
        UniformMonteCarloPredictor(n_samples=0)
    with pytest.raises(ValueError):
        UniformMonteCarloPredictor(n_samples=True)  # type: ignore[arg-type]


def test_inference_request_from_state_public_vs_system(rules):
    state = GameState(rules)
    state.apply_events([Event(1, "对家", "an_gang", "5筒", tiles=["5筒"] * 4)])
    system_req = InferenceRequest.from_state(state, rules)
    public_req = InferenceRequest.from_state(state, rules, information_set="public")
    assert "5筒" in system_req.public_tiles
    assert "5筒" not in public_req.public_tiles
    with pytest.raises(ValueError):
        InferenceRequest.from_state(state, rules, information_set="other")


def test_tile_belief_and_prediction_helpers():
    belief = TileBelief(p_present=0.4, expected_count=0.5, p_none=0.6)
    assert belief.to_dict() == {"p_present": 0.4, "expected_count": 0.5, "p_none": 0.6}


def test_top_tiles_sorted(rules):
    state = GameState(rules)
    request = InferenceRequest.from_state(
        state, rules,
        own_hand=["1万", "1万", "1万", "1万", "2万", "3万", "4万", "5万", "6万", "7万", "8万", "9万", "东风"],
        seed=2,
    )
    prediction = UniformMonteCarloPredictor(n_samples=50, seed=2).predict(request)
    top = prediction.top_tiles("下家", n=5)
    assert len(top) == 5
    assert [b.p_present for _, b in top] == sorted([b.p_present for _, b in top], reverse=True)


def test_brier_score():
    assert brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert brier_score([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    assert brier_score([0.8, 0.2], [True, False]) == pytest.approx(0.04)
    with pytest.raises(ValueError):
        brier_score([0.5], [1, 0])
    with pytest.raises(ValueError):
        brier_score([], [])
    with pytest.raises(ValueError):
        brier_score([1.2], [1])
