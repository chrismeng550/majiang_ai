# -*- coding: utf-8 -*-
"""LIVE_arch 守卫：mahjong/live.py 按职责拆为单一职责模块后的零行为变化。

1) 门面 mahjong.live 对拆前全部顶层符号（含私有符号与 LiveAnalysisSession）逐一 re-export，
   且身份 `is` 一致；同时保持拆前整个顶层命名空间（含原有导入名）不变；
2) 门面无 def/class 定义，子模块无反向 `from .live import` / `from mahjong.live import`；
3) 全部函数与类（及常量赋值）的归一化 AST 与拆分前提交 01beb4a 逐字一致；
4) 代表性 API 在拆前内存 bak 模块与新模块上输出逐位一致（固定 seed，随机 event_id 归一）。
"""
from __future__ import annotations

import ast
import importlib
import importlib.abc
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PRE_SPLIT_COMMIT = "01beb4a912049ce15b4aada227742c7432bff83f"
SUBMODULES = ("live_sim", "live_records_io", "live_analysis")


def _norm(node: ast.AST) -> str:
    return ast.dump(node, include_attributes=False)


def _pre_split_source() -> str:
    return subprocess.run(
        ["git", "show", f"{PRE_SPLIT_COMMIT}:mahjong/live.py"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout


def _pre_split_tree() -> ast.Module:
    return ast.parse(_pre_split_source())


def _top_defs(tree: ast.Module) -> dict[str, ast.AST]:
    out: dict[str, ast.AST] = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[n.name] = n
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = n
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            out[n.target.id] = n
    return out


def _owner_map() -> dict[str, str]:
    owners: dict[str, str] = {}
    for mod_name in SUBMODULES:
        mod = importlib.import_module(f"mahjong.{mod_name}")
        for name in _top_defs(ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))):
            assert name not in owners, f"duplicate symbol across submodules: {name}"
            owners[name] = mod_name
    return owners


def _pre_split_bak():
    """在内存中以 mahjong 子包上下文加载拆前 live.py（相对导入仍指向真实依赖模块）。"""
    name = "mahjong._live_presplit_bak"
    if name in sys.modules:
        return sys.modules[name]

    class _InMemoryLoader(importlib.abc.Loader):
        def __init__(self, source: str) -> None:
            self._source = source

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            exec(compile(self._source, f"{name}.py", "exec"), module.__dict__)

    spec = importlib.util.spec_from_loader(name, _InMemoryLoader(_pre_split_source()))
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# 每次运行必然不同的"环境噪声"字段：event_id=随机 hex（原口径）；
# created_at/updated_at=秒粒度挂钟构建戳（game_io._now_iso，bak/new 独立调用
# 必然独立打戳，跨秒边界即假阳性——新1 第十轮 live_arch 专项钉死：N=200 修复前
# 命中 1/200，野外字段级 diff 差异集合=created_at+updated_at+随机 event_id，
# 剥除此三字段后 bak/new 逐位相等；确定性探针同证）。剥除仅为守卫降噪，
# 其余所有字段仍逐位比对，守卫语义不弱化（结构行为等价性不受影响）。
_VOLATILE_FIELDS = ("event_id", "created_at", "updated_at")


def _strip_event_ids(value):
    """剔除每次运行随机生成的 event_id 与挂钟构建戳 created_at/updated_at，
    其余所有字段逐位保留用于严格比对。"""
    if isinstance(value, dict):
        return {k: _strip_event_ids(v) for k, v in value.items() if k not in _VOLATILE_FIELDS}
    if isinstance(value, list):
        return [_strip_event_ids(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_strip_event_ids(v) for v in value)
    return value


def _state_snapshot(state) -> dict:
    return {
        "status": state.status,
        "current_player": state.current_player,
        "observer": state.observer,
        "wall_remaining": state.wall_remaining,
        "players": list(state.players),
        "discards": {p: list(state.discards[p]) for p in state.players},
        "melds": {p: list(state.melds[p]) for p in state.players},
        "hand_counts": dict(state.hand_counts),
        "discard_count": state.discard_count,
        "applied_event_ids": list(state.applied_event_ids),
        "public_tiles": list(state.public_tiles),
        "conservation": state.conservation_report(),
        "result": state.result,
    }


def test_facade_reexports_every_presplit_symbol_with_identity():
    from mahjong import live

    before = _top_defs(_pre_split_tree())
    owners = _owner_map()
    assert set(before) == set(owners), (set(before) - set(owners), set(owners) - set(before))
    for name in before:
        assert hasattr(live, name), f"facade missing: {name}"
        mod = importlib.import_module(f"mahjong.{owners[name]}")
        assert getattr(live, name) is getattr(mod, name), f"identity mismatch: {name}"

    # 拆前 live.py 顶层命名空间完整保留；其中外部依赖符号与拆前是同一对象
    bak = _pre_split_bak()
    bak_keys = {k for k in bak.__dict__ if not k.startswith("__")}
    live_keys = {k for k in live.__dict__ if not k.startswith("__")}
    assert bak_keys == live_keys, (bak_keys - live_keys, live_keys - bak_keys)
    for name, value in bak.__dict__.items():
        if name.startswith("__"):
            continue
        new_value = getattr(live, name)
        if name in before:
            # bak 为独立编译加载，会另建函数/类对象；其逐字等价由 AST 守卫保证
            assert type(new_value) is type(value), f"namespace type mismatch: {name}"
            if isinstance(value, (str, int, float, bool, tuple)):
                assert new_value == value, f"namespace value mismatch: {name}"
        else:
            assert new_value is value, f"namespace identity mismatch: {name}"


def test_facade_has_no_implementation_and_no_reverse_import():
    from mahjong import live

    tree = ast.parse(Path(live.__file__).read_text(encoding="utf-8"))
    assert not [
        n for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    for mod_name in SUBMODULES:
        mod = importlib.import_module(f"mahjong.{mod_name}")
        sub_tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        for n in sub_tree.body:
            if isinstance(n, ast.ImportFrom):
                assert not (
                    (n.module == "live" and n.level >= 1)
                    or n.module == "mahjong.live"
                    or (n.module or "").endswith(".live")
                ), f"reverse import in {mod_name}: {ast.unparse(n)}"
            elif isinstance(n, ast.Import):
                for alias in n.names:
                    assert alias.name != "mahjong.live", f"reverse import in {mod_name}"


def test_all_function_class_and_constant_bodies_ast_identical_to_presplit():
    before = _top_defs(_pre_split_tree())
    owners = _owner_map()
    for name, old_node in before.items():
        mod = importlib.import_module(f"mahjong.{owners[name]}")
        new_tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        after = _top_defs(new_tree)
        assert name in after, f"{name} missing in {mod.__name__}"
        assert _norm(old_node) == _norm(after[name]), f"AST changed: {name}"


def test_representative_api_outputs_bit_identical_to_presplit():
    from mahjong import live
    from mahjong.replay import ReplaySession
    from mahjong.rules import load_rules

    bak = _pre_split_bak()
    rules = load_rules(ROOT / "config" / "hainan_rules.json")

    # 1) 固定 seed 文档构造（event_id 为随机 hex，剔除后所有字段逐位比对）
    bak_doc = bak.build_simulated_document(rules, 0.0, 60.0, seed=20261217)
    new_doc = live.build_simulated_document(rules, 0.0, 60.0, seed=20261217)
    assert _strip_event_ids(bak_doc.to_dict()) == _strip_event_ids(new_doc.to_dict())

    for mode in ("simulated", "document", "sync"):
        bak_r, bak_mode = bak.build_replay_document(
            bak_doc, 0.0, 60.0, mode=mode, seed=7, video_name="demo.mp4",
        )
        new_r, new_mode = live.build_replay_document(
            new_doc, 0.0, 60.0, mode=mode, seed=7, video_name="demo.mp4",
        )
        assert bak_mode == new_mode
        assert _strip_event_ids(bak_r.to_dict()) == _strip_event_ids(new_r.to_dict())

    # 以下均在同一个文档对象上调用拆前/拆后实现，排除随机 ID 干扰
    doc = new_doc
    rows_bak = bak.build_discard_records(doc, 0.0, 60.0)
    rows_new = live.build_discard_records(doc, 0.0, 60.0)
    assert rows_bak == rows_new
    assert rows_bak != []
    assert bak.build_discard_records(doc, 0.0, 60.0, include_draws=True) == (
        live.build_discard_records(doc, 0.0, 60.0, include_draws=True)
    )
    assert bak.discard_records_csv_bytes(rows_bak) == live.discard_records_csv_bytes(rows_new)
    assert bak.discard_records_json_bytes(rows_bak) == live.discard_records_json_bytes(rows_new)
    assert bak.discard_records_json_bytes(rows_bak).decode("utf-8") == json.dumps(
        rows_new, ensure_ascii=False, indent=2,
    ) + "\n"

    # 2) analyze_state
    replay = ReplaySession(doc, 0.0, 60.0, current_time=30.0)
    state = replay.state_at_current()
    visible = replay.events_up_to()
    a_bak = bak.analyze_state(
        state, visible, doc.effective_rules(), 30.0, is_simulated=True, future_hidden=0,
    )
    a_new = live.analyze_state(
        state, visible, doc.effective_rules(), 30.0, is_simulated=True, future_hidden=0,
    )
    assert _strip_event_ids(a_bak) == _strip_event_ids(a_new)
    assert json.dumps(_strip_event_ids(a_bak), ensure_ascii=False) == json.dumps(
        _strip_event_ids(a_new), ensure_ascii=False,
    )

    # 3) LiveAnalysisSession（state_at / analysis_at / full_records）
    s_bak = bak.LiveAnalysisSession(doc, 0.0, 60.0, mode=bak.SIM_MODE, video_name="demo.mp4")
    s_new = live.LiveAnalysisSession(doc, 0.0, 60.0, mode=live.SIM_MODE, video_name="demo.mp4")
    for t in (0.0, 3.5, 30.0, 60.0):
        assert _state_snapshot(s_bak.state_at(t)) == _state_snapshot(s_new.state_at(t))
        assert _strip_event_ids(s_bak.analysis_at(t)) == _strip_event_ids(s_new.analysis_at(t))
    # 缓存命中行为
    assert s_bak.analysis_at(30.0) is s_bak.analysis_at(30.0)
    assert s_new.analysis_at(30.0) is s_new.analysis_at(30.0)
    assert s_bak.full_records() == s_new.full_records()
