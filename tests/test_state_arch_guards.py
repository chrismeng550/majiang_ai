# -*- coding: utf-8 -*-
"""STATE_arch 等价拆分守卫：30 方法 AST 逐字一致、Mixin 归属、门面无实现与符号身份。

拆前源码仅通过 ``git show 01beb4a:mahjong/state.py`` 读到系统临时目录用于对照，
不写入仓库、不提交备份；不加载 ONNX、不触碰 _cpu_slot/MAIN.lock。
"""
import ast
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

import mahjong
import mahjong.game_io
import mahjong.replay
from mahjong import state, state_claims, state_core, state_events

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = "01beb4a912049ce15b4aada227742c7432bff83f"

EXPECTED_OWNERS = {
    "state_core": (
        "GameStateCoreMixin",
        [
            "__init__", "reset", "next_player", "previous_player",
            "public_tiles", "visible_tiles", "identified_tiles", "wall_remaining",
            "conservation_report", "assert_conserved",
            "_warn", "_fatal", "_soft",
            "snapshot", "from_events", "__repr__",
        ],
    ),
    "state_events": (
        "GameStateEventsMixin",
        [
            "apply_events", "apply_event", "_apply_event", "_check_turn",
            "_apply_draw", "_apply_discard", "_remove_river_tile", "_claim_river_tile",
        ],
    ),
    "state_claims": (
        "GameStateClaimsMixin",
        [
            "_apply_claim", "_apply_an_gang", "_apply_bu_gang",
            "_apply_legacy_gang", "_apply_flower", "_apply_win",
        ],
    ),
}
MIXIN_MODULES = {
    "state_core": state_core,
    "state_events": state_events,
    "state_claims": state_claims,
}


@pytest.fixture(scope="module")
def baseline_source():
    return subprocess.check_output(
        ["git", "show", f"{BASE_COMMIT}:mahjong/state.py"], cwd=str(ROOT)
    ).decode("utf-8")


@pytest.fixture(scope="module")
def baseline_tree(baseline_source):
    return ast.parse(baseline_source)


@pytest.fixture(scope="module")
def baseline_class(baseline_tree):
    return next(
        node for node in baseline_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "GameState"
    )


@pytest.fixture(scope="module")
def baseline_methods(baseline_class):
    return {
        node.name: node
        for node in baseline_class.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


@pytest.fixture(scope="module")
def baseline_constant(baseline_tree):
    node = next(
        n for n in baseline_tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "MELD_HAND_COST" for t in n.targets)
    )
    return ast.dump(node, include_attributes=False)


@pytest.fixture(scope="module")
def baseline_module(baseline_source):
    """把拆前 state.py 落到系统临时目录并作为 mahjong 包子模块动态加载。"""
    with tempfile.TemporaryDirectory(prefix="state_bak_") as tmp:
        path = Path(tmp) / "state_bak.py"
        path.write_text(baseline_source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("mahjong._state_bak", str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        try:
            spec.loader.exec_module(mod)
            yield mod
        finally:
            sys.modules.pop(spec.name, None)


def _underlying_function(raw):
    if isinstance(raw, property):
        return raw.fget
    if isinstance(raw, classmethod):
        return raw.__func__
    if isinstance(raw, staticmethod):
        return raw.__func__
    return raw


def _method_node(mod_name: str, class_name: str, func_name: str) -> ast.AST:
    path = Path(sys.modules[MIXIN_MODULES[mod_name].__name__].__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(
        n for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    return next(
        n for n in cls.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func_name
    )


def test_baseline_has_30_methods_and_constant(baseline_methods, baseline_constant):
    assert len(baseline_methods) == 30
    assert baseline_constant
    expected = {
        name for _, names in EXPECTED_OWNERS.values() for name in names
    }
    assert set(baseline_methods) == expected
    assert len(expected) == 30


def test_mro_contains_three_mixins_in_order():
    assert state.GameState.__mro__ == (
        state.GameState,
        state_core.GameStateCoreMixin,
        state_events.GameStateEventsMixin,
        state_claims.GameStateClaimsMixin,
        object,
    )


def test_facade_class_body_has_no_method_definitions():
    tree = ast.parse((ROOT / "mahjong" / "state.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GameState")
    assert [b for b in cls.body if isinstance(b, ast.Expr)] and isinstance(cls.body[0], ast.Expr)
    assert isinstance(cls.body[0].value, ast.Constant)
    assert isinstance(cls.body[0].value.value, str)
    assert not any(
        isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)) for b in cls.body
    )
    assert not any(
        isinstance(b, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "MELD_HAND_COST" for t in b.targets
        )
        for b in cls.body
    )


def test_all_30_methods_match_baseline_ast_and_expected_owner(baseline_methods):
    resolved_owners = {}
    for cls in state.GameState.__mro__:
        if cls is object or cls is state.GameState:
            continue
        for name in baseline_methods:
            if name in cls.__dict__ and name not in resolved_owners:
                resolved_owners[name] = cls

    assert set(resolved_owners) == set(baseline_methods)

    for mod_name, (class_name, names) in EXPECTED_OWNERS.items():
        for name in names:
            owner = resolved_owners[name]
            assert owner is getattr(MIXIN_MODULES[mod_name], class_name), (mod_name, name, owner)
            raw = state.GameState.__mro__[state.GameState.__mro__.index(owner)].__dict__[name]
            fn = _underlying_function(raw)
            assert fn.__module__ == MIXIN_MODULES[mod_name].__name__, (name, fn.__module__)
            new_node = _method_node(mod_name, class_name, name)
            assert ast.dump(new_node, include_attributes=False) == ast.dump(
                baseline_methods[name], include_attributes=False
            ), f"AST 不一致：{name}"


def test_meld_hand_cost_identity_and_ast(baseline_constant):
    tree = ast.parse((ROOT / "mahjong" / "state_core.py").read_text(encoding="utf-8"))
    node = next(
        n for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "MELD_HAND_COST" for t in n.targets)
    )
    assert ast.dump(node, include_attributes=False) == baseline_constant
    assert state.MELD_HAND_COST is state_core.MELD_HAND_COST
    assert state_claims.MELD_HAND_COST is state_core.MELD_HAND_COST
    assert state.MELD_HAND_COST == {
        "chi": 2, "peng": 2, "ming_gang": 3, "an_gang": 4, "bu_gang": 1,
    }


def test_cross_module_symbol_identity():
    assert state.GameState is mahjong.GameState
    assert state.GameState is mahjong.game_io.GameState
    assert state.GameState is mahjong.replay.GameState


def test_no_mixin_imports_facade():
    for mod_name in MIXIN_MODULES:
        src = (ROOT / "mahjong" / f"{mod_name}.py").read_text(encoding="utf-8")
        for node in ast.parse(src).body:
            if isinstance(node, ast.ImportFrom):
                assert not (node.level > 0 and node.module == "state"), (mod_name, node.lineno)
                assert not any(a.name == "state" for a in node.names), (mod_name, node.lineno)
            elif isinstance(node, ast.Import):
                assert not any(
                    a.name in ("state", "mahjong.state") for a in node.names
                ), (mod_name, node.lineno)


def test_runtime_snapshot_equivalence(baseline_module, rules_144):
    """拆前/拆后同一事件流重放，状态快照、警告与历史逐项一致。"""
    from mahjong.events import Event, EventLog

    raw = [
        ("我", "draw", "1万", None, ["1万"]),
        ("我", "discard", "5万", None, ["5万"]),
        ("下家", "draw", "2万", None, ["2万"]),
        ("下家", "discard", "1万", "我", ["1万"]),
        ("我", "chi", "1万", "下家", ["1万", "2万", "3万"]),
        ("对家", "flower", "春", None, ["春"]),
        ("我", "an_gang", None, None, ["7条", "7条", "7条", "7条"]),
        ("上家", "draw", "9筒", None, ["9筒"]),
        ("上家", "discard", "9筒", None, ["9筒"]),
        ("我", "dianpao", "9筒", "上家", ["9筒"]),
    ]
    events = EventLog([
        Event(
            1000 + i, p, a, t,
            event_id=f"e{i}", seq=i, from_player=fr, tiles=tiles or [],
            confirmed=True,
        )
        for i, (p, a, t, fr, tiles) in enumerate(raw)
    ])
    old = baseline_module.GameState.from_events(events, rules_144)
    new = state.GameState.from_events(events, rules_144)
    assert len(new.applied_event_ids) == len(raw)
    assert old.snapshot() == new.snapshot()
    assert old.history == new.history
    assert old.conservation_report() == new.conservation_report()
    assert repr(old) == repr(new)
