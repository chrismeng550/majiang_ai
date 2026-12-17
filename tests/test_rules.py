# -*- coding: utf-8 -*-
"""规则配置结构与事件规则校验测试。"""
import copy
import json

import pytest

from mahjong.errors import RuleConfigError
from mahjong.events import Event
from mahjong.rules import (
    RuleSet,
    config_warnings,
    event_warnings,
    get_tile_pool,
    load_rules,
    pending_rule_items,
    rule_status,
    validate_event,
    validate_event_errors,
    validate_rules_config,
)


def _clone(cfg: dict) -> dict:
    return copy.deepcopy(cfg)


def test_rules_template_has_18_pending_questions(rules):
    assert rules["verification_status"] == "pending"
    assert rules["tile_set"] == "basic_136"
    assert len(rules["pending_questions"]) == 18
    assert [q["id"] for q in rules["pending_questions"]] == [f"Q{i:02d}" for i in range(1, 19)]
    assert all(q["status"] == "pending" and q["answer"] is None for q in rules["pending_questions"])
    assert validate_rules_config(rules) == []


def test_rules_rule_set_summary(rules):
    rs = RuleSet(rules)
    assert rs.is_verified is False
    assert rs.total_tiles == 136
    assert rs.initial_hand_size == 13
    assert rs.seats == ("我", "下家", "对家", "上家")
    summary = rs.summary()
    assert summary["pending_questions"] == 18
    assert summary["answered_questions"] == 0
    assert summary["total_tiles"] == 136
    assert len(rs.pending_items()) >= 10
    assert len(rs.pending_questions()) == 18
    assert "规则配置尚未核实" in " ".join(config_warnings(rules))
    assert rule_status(rules)["is_verified"] is False
    assert len(pending_rule_items(rules)) >= 10


def test_rule_set_144_and_copies(rules_144):
    rs = RuleSet(rules_144)
    assert rs.total_tiles == 144
    assert rs.copies_of("1万") == 4
    assert rs.copies_of("春") == 1
    with pytest.raises(ValueError):
        rs.copies_of("不存在")


def test_load_rules_errors(tmp_path):
    with pytest.raises(RuleConfigError, match="不存在"):
        load_rules(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(RuleConfigError, match="解析失败"):
        load_rules(bad)
    bad.write_text("[]", encoding="utf-8")
    with pytest.raises(RuleConfigError, match="顶层必须是对象"):
        load_rules(bad)
    bad.write_text(json.dumps({"name": "x"}), encoding="utf-8")
    with pytest.raises(RuleConfigError, match="缺少必需字段"):
        load_rules(bad)
    assert load_rules(bad, validate=False) == {"name": "x"}


@pytest.mark.parametrize("mutator, expected", [
    (lambda c: c.pop("name"), "缺少必需字段：name"),
    (lambda c: c.update(players=3), "仅支持 4 人"),
    (lambda c: c.update(seats=["我", "下家", "对家", "对家"]), "seats 必须恰好包含"),
    (lambda c: c.update(turn_order=["我", "我", "对家", "上家"]), "turn_order 必须恰好包含"),
    (lambda c: c.update(tile_set="unknown_set"), "未知 tile_set"),
    (lambda c: c.update(copies_per_tile=5), "copies_per_tile 必须是 1~4"),
    (lambda c: c.update(copies_per_tile=3), "不一致"),
    (lambda c: c["flowers"].update(enabled=True), "tile_set 不包含花牌"),
    (lambda c: c.update(initial_hand_size=0), "initial_hand_size"),
    (lambda c: c.update(allowed_actions=["draw", "fly"]), "未知动作"),
    (lambda c: c.update(allowed_actions=["draw", "draw"]), "重复动作"),
    (lambda c: c["pending_questions"].append(dict(c["pending_questions"][0])), "id 不能重复"),
    (lambda c: c.update(win_rules=[]), "win_rules 必须是对象"),
])
def test_validate_rules_config_rejects_bad_config(rules, mutator, expected):
    cfg = _clone(rules)
    mutator(cfg)
    errors = validate_rules_config(cfg)
    assert any(expected in err for err in errors), errors


def test_validate_rules_config_144_consistency(rules_144):
    assert validate_rules_config(rules_144) == []
    cfg = _clone(rules_144)
    cfg["flowers"]["enabled"] = False
    assert any("两者不一致" in e for e in validate_rules_config(cfg))


def test_rule_set_raises_on_bad_config(rules):
    cfg = _clone(rules)
    cfg["players"] = 3
    with pytest.raises(RuleConfigError):
        RuleSet(cfg)


# ---------------------------------------------------------------------------
# 事件规则校验
# ---------------------------------------------------------------------------

def test_validate_valid_discard_and_draw(rules):
    assert validate_event(Event(1, "下家", "discard", "1万"), rules) is None
    assert validate_event(Event(1, "下家", "draw", "东风"), rules) is None
    assert validate_event_errors(Event(1, "下家", "discard", "1万"), rules) == []


def test_validate_action_not_allowed(rules):
    cfg = _clone(rules)
    cfg["allowed_actions"] = ["discard", "draw"]
    err = validate_event(Event(1, "下家", "peng", "9条", tiles=["9条"] * 3), cfg)
    assert err and "未启用动作" in err


def test_validate_chi_combinations(rules):
    assert validate_event(
        Event(1, "下家", "chi", "1万", tiles=["1万", "2万", "3万"], from_player="我"), rules
    ) is None
    # 花色不同
    err = validate_event(Event(1, "下家", "chi", "1万", tiles=["1万", "2筒", "3万"]), rules)
    assert err and "连续 3 张" in err
    # 不连续
    err = validate_event(Event(1, "下家", "chi", "1万", tiles=["1万", "2万", "4万"]), rules)
    assert err and "连续 3 张" in err
    # 张数不足（旧版单张吃牌）
    err = validate_event(Event(1, "下家", "chi", "1万"), rules)
    assert err and "完整 3 张" in err
    # 字牌不能吃
    err = validate_event(Event(1, "下家", "chi", "东风", tiles=["东风", "南风", "西风"]), rules)
    assert err and "连续 3 张" in err


def test_validate_peng_and_gangs(rules):
    assert validate_event(Event(1, "下家", "peng", "9条", tiles=["9条"] * 3), rules) is None
    assert validate_event(Event(1, "下家", "ming_gang", "5筒", tiles=["5筒"] * 4, from_player="我"), rules) is None
    assert validate_event(Event(1, "对家", "an_gang", "5筒", tiles=["5筒"] * 4), rules) is None
    assert validate_event(Event(1, "对家", "bu_gang", "5筒", tiles=["5筒"] * 4), rules) is None

    err = validate_event(Event(1, "下家", "peng", "9条", tiles=["9条", "9条", "8条"]), rules)
    assert err and "3 张相同" in err
    err = validate_event(Event(1, "下家", "peng", "9条"), rules)
    assert err and "3 张相同" in err
    err = validate_event(Event(1, "对家", "an_gang", "5筒", tiles=["5筒"] * 3), rules)
    assert err and "4 张相同" in err
    err = validate_event(Event(1, "对家", "gang", "5筒"), rules)
    assert err and "完整 4 张" in err
    assert validate_event(Event(1, "对家", "gang", "5筒", tiles=["5筒"] * 4), rules) is None


def test_validate_from_player_constraints(rules):
    err = validate_event(Event(1, "对家", "an_gang", "5筒", tiles=["5筒"] * 4, from_player="我"), rules)
    assert err and "不能填写 from_player" in err
    err = validate_event(Event(1, "对家", "bu_gang", "5筒", tiles=["5筒"] * 4, from_player="我"), rules)
    assert err and "不能填写 from_player" in err
    err = validate_event(Event(1, "对家", "zimo", "5筒", from_player="我"), rules)
    assert err and "自摸事件不能填写" in err
    err = validate_event(Event(1, "对家", "dianpao", "5筒"), rules)
    assert err and "必须填写放炮者" in err
    assert validate_event(Event(1, "对家", "dianpao", "5筒", from_player="我"), rules) is None


def test_validate_flower_rules(rules, rules_144):
    err = validate_event(Event(1, "我", "flower", "春"), rules)
    assert err and "未启用花牌" in err
    assert validate_event(Event(1, "我", "flower", "春"), rules_144) is None
    err = validate_event(Event(1, "我", "flower", "1万"), rules_144)
    assert err and "必须使用花牌" in err
    err = validate_event(Event(1, "我", "discard", "春"), rules_144)
    assert err and "花牌只能通过 flower" in err
    # 136 牌池中花牌不在牌集合
    err = validate_event(Event(1, "我", "discard", "春"), rules)
    assert err and "不在当前牌集合" in err


def test_validate_tile_not_in_pool(rules):
    # 构造一个不在牌集合中的牌：Event 层只允许 42 种标准牌名，这里用花牌模拟
    err = validate_event(Event(1, "我", "draw", "春"), rules)
    assert err and "不在当前牌集合" in err


def test_event_warnings(rules):
    low = Event(1, "下家", "discard", "1万", confidence=0.5, confirmed=False)
    warnings = event_warnings(low, rules)
    assert any("尚未人工确认" in w for w in warnings)
    assert any("置信度低于" in w for w in warnings)
    normal = Event(1, "下家", "discard", "1万")
    assert event_warnings(normal, rules) == []
    claim = Event(1, "下家", "peng", "9条", tiles=["9条"] * 3)
    assert any("来源玩家" in w for w in event_warnings(claim, rules))
    assert any("尚未确认" in w for w in event_warnings(claim, rules))
    win = Event(1, "我", "zimo", "东风")
    assert any("胡牌/番型规则尚未核实" in w for w in event_warnings(win, rules))
    legacy = Event(1, "我", "gang", "东风", tiles=["东风"] * 4)
    assert any("旧版 gang" in w for w in event_warnings(legacy, rules))


def test_get_tile_pool(rules):
    pool = get_tile_pool(rules)
    assert len(pool) == 136
    assert pool.count("东风") == 4
