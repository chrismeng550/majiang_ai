# -*- coding: utf-8 -*-
"""RULE_arch 等价拆分守卫：符号全覆盖、门面无实现、无反向依赖、CLI 与行为等价。

拆前源码仅通过 ``git show 01beb4a:mahjong/rule_db.py`` 读到系统临时目录（钉死拆前提交），
所有等价性对照均使用系统临时 sqlite 文件，不触碰仓库真实 DB。
"""
import ast
import importlib.util
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from mahjong import rule_db, rule_db_cli, rule_db_query, rule_db_schema

ROOT = Path(__file__).resolve().parents[1]
SEED_DIR = ROOT / "config" / "rules"
SUBMODULES = {
    "rule_db_schema": rule_db_schema,
    "rule_db_query": rule_db_query,
    "rule_db_cli": rule_db_cli,
}


@pytest.fixture(scope="module")
def bak_source():
    return subprocess.check_output(
        ["git", "show", "01beb4a912049ce15b4aada227742c7432bff83f:mahjong/rule_db.py"], cwd=str(ROOT)
    ).decode("utf-8")


@pytest.fixture(scope="module")
def bak_module(bak_source, tmp_path_factory):
    """把 HEAD 版 rule_db.py 落到系统临时目录并作为 mahjong 包子模块动态加载。"""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="rule_db_bak_") as tmp:
        path = Path(tmp) / "rule_db_bak.py"
        path.write_text(bak_source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("mahjong._rule_db_bak", str(path))
        mod = importlib.util.module_from_spec(spec)
        # __file__ 指向原位置，保证 PROJECT_ROOT / DEFAULT_* 与拆后模块一致
        mod.__file__ = str(ROOT / "mahjong" / "rule_db.py")
        sys.modules[spec.name] = mod
        try:
            spec.loader.exec_module(mod)
            yield mod
        finally:
            sys.modules.pop(spec.name, None)


def _top_level_symbols(source: str) -> list[str]:
    names: list[str] = []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            names.extend(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.append(node.target.id)
    return names


def _defined_symbols(source: str) -> dict[str, ast.AST]:
    result: dict[str, ast.AST] = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            result[node.name] = node
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    result[t.id] = node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            result[node.target.id] = node
    return result


def test_facade_has_no_function_definitions():
    facade_src = (ROOT / "mahjong" / "rule_db.py").read_text(encoding="utf-8")
    tree = ast.parse(facade_src)
    assert sum(isinstance(n, ast.FunctionDef) for n in tree.body) == 0
    assert sum(isinstance(n, ast.AsyncFunctionDef) for n in tree.body) == 0
    assert sum(isinstance(n, ast.ClassDef) for n in tree.body) == 0


def test_submodules_have_no_reverse_import_of_rule_db():
    for name in SUBMODULES:
        src = (ROOT / "mahjong" / f"{name}.py").read_text(encoding="utf-8")
        for node in ast.parse(src).body:
            if isinstance(node, ast.ImportFrom):
                assert not (node.level > 0 and node.module == "rule_db"), (name, node.lineno)
                assert not any(a.name == "rule_db" for a in node.names), (name, node.lineno)
            elif isinstance(node, ast.Import):
                assert not any(a.name in ("rule_db", "mahjong.rule_db") for a in node.names), (
                    name, node.lineno
                )


def test_all_pre_split_symbols_reexported_with_object_identity(bak_source):
    old_names = _top_level_symbols(bak_source)
    assert len(old_names) > 50  # 50 个函数 + 12 个模块级常量

    owner_of: dict[str, str] = {}
    for mod_name, mod in SUBMODULES.items():
        src = (ROOT / "mahjong" / f"{mod_name}.py").read_text(encoding="utf-8")
        for sym in _defined_symbols(src):
            assert sym not in owner_of, f"重复定义：{sym}"
            owner_of[sym] = mod_name

    assert set(old_names) <= set(owner_of), sorted(set(old_names) - set(owner_of))
    for name in old_names:
        assert hasattr(rule_db, name), f"门面缺失符号：{name}"
        owner = SUBMODULES[owner_of[name]]
        assert getattr(rule_db, name) is getattr(owner, name), f"对象身份不一致：{name}"


def test_cli_usage_and_help_match_pre_split(bak_module):
    new_parser = rule_db.build_parser()
    old_parser = bak_module.build_parser()
    assert new_parser.format_usage() == old_parser.format_usage()
    assert new_parser.format_help() == old_parser.format_help()
    # 全部子命令与参数集合一致
    assert set(new_parser._subparsers._group_actions[0].choices) == set(
        old_parser._subparsers._group_actions[0].choices
    )
    assert rule_db.build_parser is rule_db_cli.build_parser


def test_schema_init_dump_equivalence(bak_module, tmp_path):
    conn_bak = bak_module.connect(tmp_path / "bak_init.db")
    conn_new = rule_db.connect(tmp_path / "new_init.db")
    try:
        bak_module.init_schema(conn_bak)
        rule_db.init_schema(conn_new)
        assert list(conn_bak.iterdump()) == list(conn_new.iterdump())
    finally:
        conn_bak.close()
        conn_new.close()


def test_representative_api_and_sqlite_dump_equivalence(bak_module, tmp_path):
    """在独立临时 DB 上逐项比对拆前/拆后代表性 API 返回值与 sqlite iterdump()。"""
    seed_paths = bak_module.discover_seed_paths(SEED_DIR)
    assert seed_paths == rule_db_schema.discover_seed_paths(SEED_DIR)
    assert len(seed_paths) >= 2

    bak_db = tmp_path / "bak.db"
    new_db = tmp_path / "new.db"

    for seed_path in seed_paths:
        with open(seed_path, "r", encoding="utf-8") as f:
            seed = json.load(f)
        assert bak_module.validate_seed(seed) == rule_db_schema.validate_seed(seed) == []

    build_bak = bak_module.build_db(seed_paths=seed_paths, db_path=bak_db)
    build_new = rule_db.build_db(seed_paths=seed_paths, db_path=new_db)
    # 两个独立临时 db 路径不同，其余统计/种子路径/规则集 id 必须完全一致
    assert {**build_bak, "db_path": "<db>"} == {**build_new, "db_path": "<db>"}

    checks = [
        ("stats", {}, {}),
        ("stats", {"rule_set_id": "qiqihar_mahjong"}, {}),
        ("list_rule_sets", {}, {}),
        ("get_rule_set", {"rule_set_id": "hainan_mahjong"}, {}),
        ("get_rule_set", {}, {}),
        ("get_active_rule_set", {}, {}),
        ("list_sources", {}, {}),
        ("list_rule_items", {"rule_set_id": "qiqihar_mahjong", "category": "win"}, {}),
        ("list_rule_items", {"search": "宝牌"}, {}),
        ("get_rule_item", {"key": "bao_wildcard", "rule_set_id": "qiqihar_mahjong"}, {}),
        ("list_variants", {"rule_set_id": "hainan_mahjong"}, {}),
        ("list_fan_types", {"rule_set_id": "qiqihar_mahjong"}, {}),
        ("get_fan", {"code": "qing_yi_se", "rule_set_id": "hainan_mahjong"}, {}),
        ("list_scoring_models", {}, {}),
        ("list_verification_questions", {"rule_set_id": "hainan_mahjong"}, {}),
        ("list_open_questions", {}, {}),
        ("list_practice_items", {"kind": "scoring"}, {}),
        ("search_rules", {"query": "宝牌"}, {}),
        ("rule_context", {"rule_set_id": "hainan_mahjong"}, {}),
        ("rule_context", {"rule_set_id": "qiqihar_mahjong"}, {}),
        ("export_runtime_config", {"rule_set_id": "hainan_mahjong"}, {}),
        ("export_runtime_config", {"rule_set_id": "qiqihar_mahjong"}, {}),
        ("practice_quiz", {"n": 7, "seed": 42, "include_fans": True}, {}),
        ("practice_quiz", {"n": 5, "rule_set_id": "qiqihar_mahjong", "seed": 7}, {}),
    ]
    for name, old_kwargs, positional in checks:
        old_res = getattr(bak_module, name)(*positional.values(), db_path=bak_db, **old_kwargs)
        new_res = getattr(rule_db, name)(*positional.values(), db_path=new_db, **old_kwargs)
        assert old_res == new_res, f"返回值不一致：{name}({old_kwargs})"

    # 变体覆盖 / 计分模型选择的等价性
    overrides = {"tile_set": "basic_136_plus_flowers_144", "chi": "chi_from_previous_only"}
    assert bak_module.export_runtime_config(
        db_path=bak_db, variant_overrides=overrides, scoring_model="classic_multiplier"
    ) == rule_db.export_runtime_config(
        db_path=new_db, variant_overrides=overrides, scoring_model="classic_multiplier"
    )

    # 异常文本等价性
    for call in (
        lambda m, d: m.select_rule_set("no_such_set", d),
        lambda m, d: m.rule_context(d, "no_such_set"),
        lambda m, d: m.export_runtime_config(db_path=d, rule_set_id="no_such_set"),
        lambda m, d: m.export_runtime_config(db_path=d, variant_overrides={"chi": "fly"}),
    ):
        with pytest.raises(ValueError) as e_old:
            call(bak_module, bak_db)
        with pytest.raises(ValueError) as e_new:
            call(rule_db, new_db)
        assert str(e_old.value) == str(e_new.value)

    with sqlite3.connect(str(bak_db)) as c_bak, sqlite3.connect(str(new_db)) as c_new:
        assert list(c_bak.iterdump()) == list(c_new.iterdump())


def test_cli_outputs_match_pre_split(bak_module, tmp_path, capsys):
    """逐条运行 CLI 子命令，核对拆前/拆后 stdout 与退出码逐字一致。"""
    bak_db = tmp_path / "bak_cli.db"
    new_db = tmp_path / "new_cli.db"
    cases = [
        ["build"],
        ["list"],
        ["show", "hainan_mahjong"],
        ["rules", "--category", "scoring", "-v"],
        ["fans", "--rule-set", "qiqihar_mahjong", "-v"],
        ["variants", "--rule-set", "hainan_mahjong", "-v"],
        ["questions", "--rule-set", "hainan_mahjong", "-v"],
        ["gaps", "--rule-set", "qiqihar_mahjong"],
        ["search", "宝牌", "--rule-set", "qiqihar_mahjong"],
        ["select", "qiqihar_mahjong"],
        ["active"],
        ["export-config", "--rule-set", "qiqihar_mahjong", "--set", "chi=chi_from_previous_only"],
        ["context", "--rule-set", "hainan_mahjong"],
        ["quiz", "--n", "3", "--show-answers", "--seed", "1"],
        ["stats"],
    ]
    def _norm(text: str) -> str:
        # build 输出的 db_path 为 JSON 转义字符串，两个临时 db 路径统一置为占位符
        for path in (bak_db, new_db):
            for form in (str(path), str(Path(str(path))), json.dumps(str(path), ensure_ascii=False)[1:-1]):
                # ensure_ascii=False 与 rule_db_cli._print_json(ensure_ascii=False) 对齐：
                # basetemp 路径含非 ASCII（如 outputs/验收）时，默认 True 会把中文转成 \uXXXX
                # 导致三种替换形式全 miss——新1 第五轮 flaky 根因（2027-01-01），大脑第六轮授权修复
                text = text.replace(form, "<DB>")
        return text

    for argv in cases:
        capsys.readouterr()
        rc_old = bak_module.main(["--db", str(bak_db)] + argv)
        out_old = _norm(capsys.readouterr().out)
        capsys.readouterr()
        rc_new = rule_db.main(["--db", str(new_db)] + argv)
        out_new = _norm(capsys.readouterr().out)
        assert rc_old == rc_new, argv
        assert out_old == out_new, argv

