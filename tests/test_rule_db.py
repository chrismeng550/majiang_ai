# -*- coding: utf-8 -*-
"""规则数据库（mahjong/rule_db.py）测试：建库、查询、选择玩法、导出配置、练习与 CLI。"""
import copy
import json
from pathlib import Path

import pytest

from mahjong import rule_db
from mahjong.rules import RuleSet, validate_rules_config

ROOT = Path(__file__).resolve().parents[1]
SEED_PATH = ROOT / "config" / "rules" / "hainan_mahjong_v1.json"


@pytest.fixture(scope="module")
def db_path(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("rule_db") / "mahjong_rules.db"
    rule_db.build_db(seed_path=SEED_PATH, db_path=path)
    return path


def _load_seed() -> dict:
    with open(SEED_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 种子与建库
# ---------------------------------------------------------------------------

def test_seed_is_valid_and_complete():
    seed = _load_seed()
    assert seed["schema"] == rule_db.SEED_SCHEMA
    assert rule_db.validate_seed(seed) == []
    assert len(seed["rule_sets"]) == 1
    assert seed["rule_sets"][0]["id"] == "hainan_mahjong"
    assert len(seed["rule_items"]) == 42
    assert len(seed["fan_types"]) == 29
    assert len(seed["scoring_models"]) == 3
    assert len(seed["verification_questions"]) == 18
    assert len(seed["open_questions"]) == 16
    assert len(seed["practice_items"]) == 27
    assert len(seed["sources"]) >= 16


def test_validate_seed_rejects_missing_source():
    seed = _load_seed()
    seed["rule_items"][0]["source_ids"] = ["no_such_source"]
    errors = rule_db.validate_seed(seed)
    assert any("不存在的来源" in e for e in errors)


def test_build_db_creates_expected_tables_and_stats(db_path):
    assert db_path.exists()
    stats = rule_db.stats(db_path)
    assert stats["rule_sets"] == 1
    assert stats["rule_items"] == 42
    assert stats["fan_types"] == 29
    assert stats["rule_variants"] == 27
    assert stats["verification_questions"] == 18
    assert stats["open_questions"] == 16
    assert stats["practice_items"] == 27
    assert stats["rule_items_by_category"] == {
        "action": 8, "scoring": 9, "setup": 8, "special": 6, "turn": 4, "win": 7,
    }
    assert stats["questions_by_status"] == {"answered": 12, "partial": 6}


def test_build_db_is_idempotent(db_path, tmp_path):
    second = tmp_path / "second.db"
    first_stats = rule_db.build_db(seed_path=SEED_PATH, db_path=second)
    second_stats = rule_db.build_db(seed_path=SEED_PATH, db_path=second)
    assert first_stats["rule_items"] == second_stats["rule_items"] == 42
    assert rule_db.get_active_rule_set(second) == "hainan_mahjong"


# ---------------------------------------------------------------------------
# 查询
# ---------------------------------------------------------------------------

def test_rule_set_queries(db_path):
    sets = rule_db.list_rule_sets(db_path)
    assert [s["id"] for s in sets] == ["hainan_mahjong"]
    rs = rule_db.get_rule_set("hainan_mahjong", db_path)
    assert rs["name"].startswith("海南麻将")
    assert rs["players"] == 4
    assert rs["tile_count_default"] == 136
    assert rule_db.get_rule_set("missing", db_path) is None
    assert rule_db.get_active_rule_set(db_path) == "hainan_mahjong"
    assert len(rule_db.list_sources(db_path)) >= 16


def test_rule_items_filters_and_sources(db_path):
    items = rule_db.list_rule_items(db_path=db_path)
    assert len(items) == 42
    assert all(item["source_ids"] for item in items)
    scoring = rule_db.list_rule_items(db_path=db_path, category="scoring")
    assert len(scoring) == 9
    variants = rule_db.list_rule_items(db_path=db_path, status="variant")
    assert len(variants) == 24
    found = rule_db.list_rule_items(db_path=db_path, search="包牌")
    assert any(item["key"] == "bao_pai" for item in found)
    item = rule_db.get_rule_item("must_have_fan", db_path=db_path)
    assert item["title"] == "有番才能胡"
    assert "番" in item["value"] and "胡牌" in item["value"]
    assert rule_db.get_rule_item("not_exists", db_path=db_path) is None


def test_fan_types_and_value_notes(db_path):
    fans = rule_db.list_fan_types(db_path=db_path)
    assert len(fans) == 29
    core = rule_db.list_fan_types(db_path=db_path, scope="core")
    assert len(core) == 14
    qing = rule_db.get_fan("qing_yi_se", db_path=db_path)
    assert qing["name"] == "清一色"
    assert qing["fan_min"] == 2 and qing["fan_max"] == 10 and qing["fan_default"] == 5
    assert qing["value_notes"]["user_rules_text"] == "5-10 番"
    assert qing["is_win_requirement"] is True
    assert "user_rules_text" in qing["source_ids"]
    # 别名解析为列表
    peng = rule_db.get_fan("peng_peng_hu", db_path=db_path)
    assert "对对胡" in peng["aliases"]
    # 待定番种允许 fan_default 为空
    quan = rule_db.get_fan("quan_feng_xiang", db_path=db_path)
    assert quan["fan_default"] is None and quan["status"] == "pending"
    # 搜索
    assert [f["code"] for f in rule_db.list_fan_types(db_path=db_path, search="十三幺")] == ["shi_san_yao"]


def test_variants_scoring_questions_and_open_questions(db_path):
    variants = rule_db.list_variants(db_path=db_path)
    assert len(variants) == 27
    tile_variants = rule_db.list_variants(db_path=db_path, rule_key="tile_set")
    assert {v["code"] for v in tile_variants} == {"basic_136", "basic_136_plus_flowers_144"}
    assert [v["code"] for v in tile_variants if v["is_default"]] == ["basic_136"]

    models = rule_db.list_scoring_models(db_path=db_path)
    assert [m["code"] for m in models] == ["fan_additive", "classic_multiplier", "fan_multiplicative"]
    assert models[0]["is_default"] is True

    questions = rule_db.list_verification_questions(db_path=db_path)
    assert len(questions) == 18
    assert [q["id"] for q in questions] == [f"Q{i:02d}" for i in range(1, 19)]
    assert all(q["answer"] for q in questions)
    partial = rule_db.list_verification_questions(db_path=db_path, status="partial")
    assert {q["id"] for q in partial} == {"Q03", "Q08", "Q13", "Q16", "Q17", "Q18"}
    assert questions[7]["source_ids"]

    opens = rule_db.list_open_questions(db_path=db_path)
    assert len(opens) == 16
    assert any("吃牌" in oq["question"] for oq in opens)
    assert all(oq["why_it_matters"] and oq["default_choice"] for oq in opens)


def test_search_rules(db_path):
    hits = rule_db.search_rules("包牌", db_path=db_path)
    assert hits
    assert hits[0]["type"] == "rule_item" and hits[0]["ref"] == "bao_pai"
    kinds = {h["type"] for h in hits}
    assert {"rule_item", "variant", "question"} <= kinds
    # 多关键词 AND
    hits2 = rule_db.search_rules("包牌 三道", db_path=db_path)
    assert hits2 and all("包牌" in (h["title"] + h["snippet"]) or "三道" in (h["title"] + h["snippet"]) for h in hits2)
    assert rule_db.search_rules("", db_path=db_path) == []
    assert rule_db.search_rules("不存在的关键词xyz", db_path=db_path) == []
    # 来源检索
    src_hits = rule_db.search_rules("智竞杯", db_path=db_path)
    assert any(h["type"] == "source" and h["ref"] == "wechat_competition_rules" for h in src_hits)


def test_rule_context(db_path):
    ctx = rule_db.rule_context(db_path, "hainan_mahjong")
    assert ctx["rule_set"]["id"] == "hainan_mahjong"
    assert len(ctx["fan_types"]) == 29
    assert len(ctx["verification_questions"]) == 18
    assert len(ctx["open_questions"]) == 16
    assert set(ctx["rule_items"]) == {"setup", "turn", "action", "win", "scoring", "special"}
    json.dumps(ctx, ensure_ascii=False)  # 可 JSON 序列化


# ---------------------------------------------------------------------------
# 选择玩法
# ---------------------------------------------------------------------------

def test_select_rule_set(db_path):
    assert rule_db.select_rule_set("hainan_mahjong", db_path)["id"] == "hainan_mahjong"
    assert rule_db.get_active_rule_set(db_path) == "hainan_mahjong"
    with pytest.raises(ValueError, match="未知规则集"):
        rule_db.select_rule_set("sichuan_xuezhan", db_path)


# ---------------------------------------------------------------------------
# 导出运行配置
# ---------------------------------------------------------------------------

def test_export_runtime_config_default(db_path):
    cfg = rule_db.export_runtime_config(db_path=db_path)
    assert validate_rules_config(cfg) == []
    assert cfg["rule_id"] == "hainan_mahjong_researched_v1"
    assert cfg["verification_status"] == "pending"
    assert cfg["research_status"] == "researched"
    assert cfg["tile_set"] == "basic_136"
    assert cfg["flowers"]["enabled"] is False
    assert cfg["initial_hand_size"] == 13
    assert cfg["dealer"]["initial_extra_tile"] is True
    assert cfg["meld_rules"]["chi"]["allowed"] is False
    assert cfg["win_rules"]["multiple_winners"] is False
    assert cfg["win_rules"]["min_fan"] == 1
    assert cfg["scoring"]["system"] == "fan_additive"
    assert len(cfg["scoring"]["fan_table"]) == 29
    assert len(cfg["verification"]) == 14
    assert cfg["verification"]["chi"]["status"] == "pending"
    assert cfg["verification"]["peng"]["status"] == "confirmed"
    assert len(cfg["pending_questions"]) == 18
    assert all(q["answer"] for q in cfg["pending_questions"])
    rs = RuleSet(cfg)
    assert rs.is_verified is False
    assert rs.summary()["answered_questions"] == 18


def test_export_runtime_config_with_variant_overrides(db_path):
    cfg = rule_db.export_runtime_config(
        db_path=db_path,
        variant_overrides={
            "tile_set": "basic_136_plus_flowers_144",
            "chi": "chi_from_previous_only",
            "multi_winner": "multiple_winners",
            "jiang_258": "mandatory",
        },
        scoring_model="classic_multiplier",
    )
    assert validate_rules_config(cfg) == []
    assert cfg["tile_set"] == "basic_136_plus_flowers_144"
    assert cfg["flowers"]["enabled"] is True
    assert cfg["meld_rules"]["chi"]["allowed"] is True
    assert cfg["meld_rules"]["flower"]["allowed"] is True
    assert cfg["win_rules"]["multiple_winners"] is True
    assert cfg["win_rules"]["jiang_258"] == "mandatory"
    assert cfg["scoring"]["system"] == "classic_multiplier"
    assert RuleSet(cfg).total_tiles == 144

    with pytest.raises(ValueError, match="不存在变体"):
        rule_db.export_runtime_config(db_path=db_path, variant_overrides={"chi": "fly"})
    with pytest.raises(ValueError, match="未知计分模型"):
        rule_db.export_runtime_config(db_path=db_path, scoring_model="no_such_model")


def test_exported_config_can_build_state_machine(db_path):
    from mahjong.state import GameState

    cfg = rule_db.export_runtime_config(db_path=db_path)
    state = GameState(cfg)
    assert state.hand_counts["我"] == 14  # 庄家起手 14 张
    assert state.hand_counts["下家"] == 13
    assert state.total_tiles == 136


# ---------------------------------------------------------------------------
# 练习
# ---------------------------------------------------------------------------

def test_practice_quiz(db_path):
    items = rule_db.list_practice_items(db_path=db_path)
    assert len(items) == 27
    assert all(item["rule_refs"] for item in items)

    quiz = rule_db.practice_quiz(db_path=db_path, n=5, seed=42)
    assert len(quiz) == 5
    again = rule_db.practice_quiz(db_path=db_path, n=5, seed=42)
    assert [q["question"] for q in quiz] == [q["question"] for q in again]

    scoring = rule_db.practice_quiz(db_path=db_path, n=100, kind="scoring", seed=1)
    assert scoring and all(q["kind"] == "scoring" for q in scoring)

    with_fans = rule_db.practice_quiz(db_path=db_path, n=200, seed=3, include_fans=True)
    assert any(q["kind"] == "fan_card" for q in with_fans)
    fan_cards = [q for q in with_fans if q["kind"] == "fan_card"]
    assert len(fan_cards) == 29
    assert all(q["answer"] and q["question"].startswith("番种「") for q in fan_cards)


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------

def test_cli_build_and_queries(tmp_path, capsys):
    db = tmp_path / "cli.db"
    assert rule_db.main(["--db", str(db), "build", "--seed", str(SEED_PATH)]) == 0
    assert "规则数据库已生成" in capsys.readouterr().out

    assert rule_db.main(["--db", str(db), "list"]) == 0
    out = capsys.readouterr().out
    assert "hainan_mahjong" in out and "当前选中" in out

    assert rule_db.main(["--db", str(db), "show", "hainan_mahjong"]) == 0
    assert "规则条目：42 条" in capsys.readouterr().out

    assert rule_db.main(["--db", str(db), "rules", "--category", "scoring"]) == 0
    assert "包牌" in capsys.readouterr().out

    assert rule_db.main(["--db", str(db), "fans", "--search", "清一色"]) == 0
    assert "清一色" in capsys.readouterr().out

    assert rule_db.main(["--db", str(db), "gaps"]) == 0
    assert "吃牌" in capsys.readouterr().out

    assert rule_db.main(["--db", str(db), "search", "包牌"]) == 0
    assert "包牌" in capsys.readouterr().out

    assert rule_db.main(["--db", str(db), "quiz", "--n", "3", "--show-answers", "--seed", "1"]) == 0
    assert "答案：" in capsys.readouterr().out

    assert rule_db.main(["--db", str(db), "select", "hainan_mahjong"]) == 0
    assert "已选择玩法规则" in capsys.readouterr().out
    assert rule_db.main(["--db", str(db), "select", "unknown"]) == 1

    assert rule_db.main(["--db", str(db), "active"]) == 0
    assert "hainan_mahjong" in capsys.readouterr().out


def test_cli_export_config_and_context(tmp_path, capsys):
    db = tmp_path / "cli2.db"
    rule_db.build_db(seed_path=SEED_PATH, db_path=db)
    out_file = tmp_path / "exported.json"
    assert rule_db.main([
        "--db", str(db), "export-config", "--out", str(out_file),
        "--set", "tile_set=basic_136_plus_flowers_144",
        "--set", "chi=chi_from_previous_only",
    ]) == 0
    assert "校验：通过" in capsys.readouterr().out
    exported = json.loads(out_file.read_text(encoding="utf-8"))
    assert exported["tile_set"] == "basic_136_plus_flowers_144"
    assert validate_rules_config(exported) == []

    ctx_file = tmp_path / "context.json"
    assert rule_db.main(["--db", str(db), "context", "--out", str(ctx_file)]) == 0
    ctx = json.loads(ctx_file.read_text(encoding="utf-8"))
    assert ctx["rule_set"]["id"] == "hainan_mahjong"
    assert len(ctx["fan_types"]) == 29
    assert rule_db.main(["--db", str(db), "export-config", "--set", "badformat"]) == 1


def test_exported_config_file_in_repo_is_in_sync():
    """仓库里的 config/hainan_rules_researched.json 应与规则库默认导出保持一致。"""
    exported = ROOT / "config" / "hainan_rules_researched.json"
    if not exported.exists():
        pytest.skip("尚未生成 config/hainan_rules_researched.json")
    data = json.loads(exported.read_text(encoding="utf-8"))
    assert validate_rules_config(data) == []
    fresh = rule_db.export_runtime_config()
    assert copy.deepcopy(data) == fresh


# ---------------------------------------------------------------------------
# 多玩法：齐齐哈尔麻将
# ---------------------------------------------------------------------------

QQHE_SEED = ROOT / "config" / "rules" / "qiqihar_mahjong_v1.json"


@pytest.fixture(scope="module")
def multi_db(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("rule_db_multi") / "mahjong_rules.db"
    rule_db.build_db(db_path=path)  # 默认自动发现 config/rules/ 下全部种子
    return path


def test_seed_dir_discovers_both_games():
    names = {p.name for p in rule_db.discover_seed_paths()}
    assert {"hainan_mahjong_v1.json", "qiqihar_mahjong_v1.json"} <= names
    seed = json.loads(QQHE_SEED.read_text(encoding="utf-8"))
    assert rule_db.validate_seed(seed) == []
    assert seed["rule_sets"][0]["id"] == "qiqihar_mahjong"
    assert seed["rule_sets"][0]["tile_count_default"] == 112
    assert len(seed["rule_items"]) == 47
    assert len(seed["fan_types"]) == 18
    assert len(seed["rule_variants"]) == 27
    assert len(seed["verification_questions"]) == 18
    assert len(seed["open_questions"]) == 17
    assert len(seed["practice_items"]) == 26


def test_multi_db_contains_both_rule_sets(multi_db):
    sets = rule_db.list_rule_sets(multi_db)
    assert [s["id"] for s in sets] == ["hainan_mahjong", "qiqihar_mahjong"]
    stats_all = rule_db.stats(multi_db)
    assert stats_all["rule_sets"] == 2
    assert stats_all["rule_items"] == 89
    assert stats_all["fan_types"] == 47
    assert stats_all["rule_variants"] == 54
    assert stats_all["verification_questions"] == 36
    assert stats_all["open_questions"] == 33
    assert stats_all["practice_items"] == 53
    hainan = rule_db.stats(multi_db, rule_set_id="hainan_mahjong")
    assert hainan["rule_items"] == 42 and hainan["fan_types"] == 29
    qqhe = rule_db.stats(multi_db, rule_set_id="qiqihar_mahjong")
    assert qqhe["rule_items"] == 47
    assert qqhe["rule_items_by_category"] == {
        "action": 12, "scoring": 4, "setup": 7, "special": 10, "turn": 3, "win": 11,
    }
    assert qqhe["fan_types"] == 18
    assert qqhe["fans_by_scope"] == {"core": 12, "extended": 3, "platform": 3}
    assert qqhe["rule_variants"] == 27
    assert qqhe["scoring_models"] == 2
    assert qqhe["verification_questions"] == 18
    assert qqhe["open_questions"] == 17
    assert qqhe["practice_items"] == 26


def test_qiqihar_rule_items_and_fans(multi_db):
    items = rule_db.list_rule_items(db_path=multi_db, rule_set_id="qiqihar_mahjong")
    assert len(items) == 47
    keys = {i["key"] for i in items}
    assert {"tile_set", "ting_conditions", "bao_wildcard", "huan_bao", "dian_hei_pao", "gang_score"} <= keys
    assert rule_db.get_rule_item("must_have_fan", db_path=multi_db, rule_set_id="qiqihar_mahjong") is None
    tile = rule_db.get_rule_item("tile_set", db_path=multi_db, rule_set_id="qiqihar_mahjong")
    assert "112" in tile["value"] and "红中" in tile["value"]
    ting = rule_db.get_rule_item("ting_conditions", db_path=multi_db, rule_set_id="qiqihar_mahjong")
    for kw in ("开门", "幺九", "刻牌", "手把一"):
        assert kw in ting["value"]

    fans = rule_db.list_fan_types(db_path=multi_db, rule_set_id="qiqihar_mahjong")
    assert len(fans) == 18
    codes = {f["code"] for f in fans}
    assert {
        "ping_hu", "zi_mo", "jia_hu", "piao_hu", "qi_xiao_dui",
        "mo_bao", "dui_bao", "bao_zhong_bao", "qing_yi_se", "yi_tiao_long",
    } <= codes
    assert all(f["is_win_requirement"] is False for f in fans)
    bao = rule_db.get_fan("bao_zhong_bao", db_path=multi_db, rule_set_id="qiqihar_mahjong")
    assert bao["fan_default"] == 2 and "×16" in bao["value_notes"]["hzbianqu_qqhe_1334"]
    qing = rule_db.get_fan("qing_yi_se", db_path=multi_db, rule_set_id="qiqihar_mahjong")
    assert qing["status"] == "variant" and qing["fan_default"] == 2
    # 跨玩法隔离：海南规则集没有宝牌番种
    assert rule_db.get_fan("mo_bao", db_path=multi_db, rule_set_id="hainan_mahjong") is None


def test_qiqihar_variants_questions_and_quiz(multi_db):
    variants = rule_db.list_variants(db_path=multi_db, rule_set_id="qiqihar_mahjong")
    assert len(variants) == 27
    tile = rule_db.list_variants(db_path=multi_db, rule_set_id="qiqihar_mahjong", rule_key="tile_set")
    assert [v["code"] for v in tile] == ["basic_108_plus_zhong_112"]
    assert tile[0]["is_default"] is True
    qing = rule_db.list_variants(db_path=multi_db, rule_set_id="qiqihar_mahjong", rule_key="qing_yi_se")
    assert {v["code"] for v in qing} == {"allowed_as_fan", "forbidden_two_suits", "platform_optional"}
    assert [v["code"] for v in qing if v["is_default"]] == ["allowed_as_fan"]
    models = rule_db.list_scoring_models(db_path=multi_db, rule_set_id="qiqihar_mahjong")
    assert [m["code"] for m in models] == ["fan_power_of_two", "multiplier_product"]
    assert models[0]["is_default"] is True

    opens = rule_db.list_open_questions(db_path=multi_db, rule_set_id="qiqihar_mahjong")
    assert len(opens) == 17
    topics = " ".join(o["topic"] for o in opens)
    for kw in ("清一色", "宝牌生成", "换宝", "对宝", "宝中宝", "事件模型"):
        assert kw in topics
    questions = rule_db.list_verification_questions(db_path=multi_db, rule_set_id="qiqihar_mahjong")
    assert len(questions) == 18 and all(q["answer"] for q in questions)

    quiz = rule_db.practice_quiz(db_path=multi_db, n=5, rule_set_id="qiqihar_mahjong", seed=7)
    assert len(quiz) == 5 and all(q["rule_set_id"] == "qiqihar_mahjong" for q in quiz)
    with_fans = rule_db.practice_quiz(
        db_path=multi_db, n=200, rule_set_id="qiqihar_mahjong", seed=1, include_fans=True
    )
    assert sum(1 for q in with_fans if q["kind"] == "fan_card") == 18

    hits = rule_db.search_rules("宝牌", db_path=multi_db, rule_set_id="qiqihar_mahjong")
    assert any(h["ref"] == "bao_wildcard" for h in hits)
    hainan_hits = rule_db.search_rules("宝牌", db_path=multi_db, rule_set_id="hainan_mahjong")
    assert not any(h["ref"] == "bao_wildcard" for h in hainan_hits)


def test_export_qiqihar_runtime_config(multi_db):
    from mahjong.state import GameState

    cfg = rule_db.export_runtime_config(db_path=multi_db, rule_set_id="qiqihar_mahjong")
    assert validate_rules_config(cfg) == []
    assert cfg["rule_id"] == "qiqihar_mahjong_researched_v1"
    assert cfg["tile_set"] == "basic_108_plus_zhong_112"
    assert cfg["flowers"]["enabled"] is False
    assert cfg["wildcards"]["enabled"] is True
    assert cfg["meld_rules"]["chi"]["allowed"] is True
    assert cfg["win_rules"]["min_fan"] == 0
    assert cfg["win_rules"]["must_ting"] is True
    assert cfg["win_rules"]["must_open"] is True
    assert cfg["win_rules"]["must_have_yaojiu"] is True
    assert cfg["win_rules"]["must_have_ke"] is True
    assert cfg["win_rules"]["no_shoubayi"] is True
    assert cfg["win_rules"]["seven_pairs"] is True
    assert cfg["win_rules"]["thirteen_orphans"] is False
    assert cfg["win_rules"]["jiang_258"] == "none"
    assert cfg["win_rules"]["multiple_winners"] is False
    assert "清一色" in cfg["win_rules"]["color_rule"]
    assert cfg["special_rules"]["bao_wildcard"] and "听牌" in cfg["special_rules"]["bao_wildcard"]
    assert "换宝" in cfg["special_rules"]["huan_bao"]
    assert cfg["scoring"]["system"] == "fan_power_of_two"
    assert len(cfg["scoring"]["fan_table"]) == 18
    assert len(cfg["verification"]) == 14
    assert cfg["verification"]["tile_set"]["status"] == "confirmed"
    assert cfg["verification"]["chi"]["status"] == "pending"
    assert cfg["verification"]["scoring"]["status"] == "pending"
    assert any("ting" in note for note in cfg["notes"])

    rs = RuleSet(cfg)
    assert rs.total_tiles == 112
    assert rs.tile_set_id == "basic_108_plus_zhong_112"
    state = GameState(cfg)
    assert state.hand_counts == {"我": 14, "下家": 13, "对家": 13, "上家": 13}
    assert state.total_tiles == 112

    alt = rule_db.export_runtime_config(
        db_path=multi_db, rule_set_id="qiqihar_mahjong", scoring_model="multiplier_product"
    )
    assert alt["scoring"]["system"] == "multiplier_product"
    with pytest.raises(ValueError, match="不存在变体"):
        rule_db.export_runtime_config(
            db_path=multi_db, rule_set_id="qiqihar_mahjong", variant_overrides={"chi": "fly"}
        )


def test_select_rule_set_switches_active(tmp_path):
    db = tmp_path / "select.db"
    rule_db.build_db(db_path=db)
    assert rule_db.get_active_rule_set(db) == "hainan_mahjong"
    rule_db.select_rule_set("qiqihar_mahjong", db)
    assert rule_db.get_active_rule_set(db) == "qiqihar_mahjong"
    cfg = rule_db.export_runtime_config(db_path=db)
    assert cfg["rule_id"] == "qiqihar_mahjong_researched_v1"
    assert rule_db.rule_context(db)["rule_set"]["id"] == "qiqihar_mahjong"


def test_build_db_rejects_duplicate_rule_set(tmp_path):
    with pytest.raises(ValueError, match="规则集 id 重复"):
        rule_db.build_db(seed_paths=[SEED_PATH, SEED_PATH], db_path=tmp_path / "dup.db")


def test_cli_build_all_and_qiqihar_queries(tmp_path, capsys):
    db = tmp_path / "all.db"
    assert rule_db.main(["--db", str(db), "build"]) == 0
    out = capsys.readouterr().out
    assert '"rule_sets": 2' in out
    assert rule_db.main(["--db", str(db), "show", "qiqihar_mahjong"]) == 0
    assert "规则条目：47 条" in capsys.readouterr().out
    assert rule_db.main([
        "--db", str(db), "fans", "--rule-set", "qiqihar_mahjong", "--search", "宝中宝",
    ]) == 0
    assert "宝中宝" in capsys.readouterr().out
    assert rule_db.main(["--db", str(db), "gaps", "--rule-set", "qiqihar_mahjong"]) == 0
    assert "清一色" in capsys.readouterr().out
    assert rule_db.main([
        "--db", str(db), "quiz", "--rule-set", "qiqihar_mahjong",
        "--n", "3", "--show-answers", "--seed", "1",
    ]) == 0
    assert "答案：" in capsys.readouterr().out


def test_exported_qiqihar_config_file_in_repo_is_in_sync():
    exported = ROOT / "config" / "qiqihar_rules_researched.json"
    if not exported.exists():
        pytest.skip("尚未生成 config/qiqihar_rules_researched.json")
    data = json.loads(exported.read_text(encoding="utf-8"))
    assert validate_rules_config(data) == []
    fresh = rule_db.export_runtime_config(rule_set_id="qiqihar_mahjong")
    assert copy.deepcopy(data) == fresh
