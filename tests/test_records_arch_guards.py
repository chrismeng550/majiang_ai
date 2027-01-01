# -*- coding: utf-8 -*-
"""RECORDS_arch 守卫：mahjong/live_records.py 按职责拆为单一职责模块后的零行为变化。

1) 拆前源码与 AST 只从 git show 01beb4a:mahjong/live_records.py 内存读取；
2) 7 个纯函数归一化 AST 与拆前逐字一致，且 co_code/co_names/co_varnames/co_flags/
   _norm_consts(co_consts)/__doc__ 逐位一致；两个类的归一化 AST 与全部方法字节码一致；
3) 门面对拆前全部顶层名字具备属性，且与唯一归属子模块 `is` 同一对象；
   拆前整个顶层命名空间（含原有导入可见名）完整保留；
4) 门面无 def/class，子模块无反向导入；
5) 既有 tests/test_rt_arch_records.py 继续守卫与 bak 的行为网格/字节码等价。
"""
from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PRE_SPLIT_COMMIT = "01beb4a912049ce15b4aada227742c7432bff83f"
SUBMODULES = ("live_hand_helpers", "live_session_record", "live_hand_evidence")
REC_FUNCS = (
    "_hand_v2_enabled", "_hand_rest_count", "_hand_tile_sort_key",
    "_order_tiles_by_box", "_stabilize_hand_display_order", "_should_run_hand",
    "_record_runtime_config",
)
REC_CLASSES = ("LiveSessionRecord", "HandEvidenceTracker")


def _norm(node: ast.AST) -> str:
    return ast.dump(node, include_attributes=False)


def _norm_consts(consts):
    res = []
    for c in consts:
        if hasattr(c, "co_code"):
            res.append((type(c).__name__, c.co_code, c.co_names, c.co_varnames))
        else:
            res.append(c)
    return res


def _code_equal(a, b) -> bool:
    return (
        a.co_code == b.co_code
        and a.co_names == b.co_names
        and a.co_varnames == b.co_varnames
        and a.co_flags == b.co_flags
        and _norm_consts(a.co_consts) == _norm_consts(b.co_consts)
    )


def _pre_split_source() -> str:
    return subprocess.run(
        ["git", "show", f"{PRE_SPLIT_COMMIT}:mahjong/live_records.py"],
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
    """在内存中以 mahjong 子包上下文加载拆前 live_records.py（无仓库备份文件）。"""
    name = "mahjong._records_presplit_bak"
    if name in sys.modules:
        return sys.modules[name]
    import importlib.abc
    import importlib.util

    source = _pre_split_source()

    class _InMemoryLoader(importlib.abc.Loader):
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            exec(compile(source, f"{name}.py", "exec"), module.__dict__)

    spec = importlib.util.spec_from_loader(name, _InMemoryLoader())
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_facade_reexports_every_presplit_symbol_with_identity():
    from mahjong import live_records as LR

    before = _top_defs(_pre_split_tree())
    owners = _owner_map()
    assert set(before) == set(owners), (set(before).difference(owners), set(owners).difference(before))
    for name in before:
        assert hasattr(LR, name), f"facade missing: {name}"
        mod = importlib.import_module(f"mahjong.{owners[name]}")
        assert getattr(LR, name) is getattr(mod, name), f"identity mismatch: {name}"

    # 拆前 live_records.py 顶层命名空间完整保留（原有外部导入可见名指向同一对象）
    bak = _pre_split_bak()
    bak_keys = {k for k in bak.__dict__ if not k.startswith("__")}
    lr_keys = {k for k in LR.__dict__ if not k.startswith("__")}
    assert bak_keys == lr_keys, (bak_keys.difference(lr_keys), lr_keys.difference(bak_keys))
    for name, value in bak.__dict__.items():
        if name.startswith("__"):
            continue
        new_value = getattr(LR, name)
        if name in before:
            # bak 为独立编译加载，会另建函数/类对象；逐字等价由 AST / 字节码守卫保证
            assert type(new_value) is type(value), f"namespace type mismatch: {name}"
            if isinstance(value, (str, int, float, bool, tuple, dict)):
                assert new_value == value, f"namespace value mismatch: {name}"
        else:
            assert new_value is value, f"namespace identity mismatch: {name}"


def test_facade_has_no_implementation_and_no_reverse_import():
    from mahjong import live_records as LR

    tree = ast.parse(Path(LR.__file__).read_text(encoding="utf-8"))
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
                    (n.module == "live_records" and n.level >= 1)
                    or n.module == "mahjong.live_records"
                    or (n.module or "").endswith(".live_records")
                ), f"reverse import in {mod_name}: {ast.unparse(n)}"
            elif isinstance(n, ast.Import):
                for alias in n.names:
                    assert alias.name != "mahjong.live_records", f"reverse import in {mod_name}"


def test_all_function_and_class_bodies_ast_identical_to_presplit():
    before = _top_defs(_pre_split_tree())
    owners = _owner_map()
    # DS 1400 轮 F3：LiveSessionRecord 允许新增 dataclass 字段 hand_tracker
    # （v2 HandEvidenceTracker 暴露到 record，POST /hand 手动改牌 reset 用——纯字段，
    # 无方法体变化；其余方法/类体仍逐字一致）。按协议登记字段级豁免。
    _ALLOWED_NEW_FIELDS = {"LiveSessionRecord": {"hand_tracker"}}
    for name, old_node in before.items():
        mod = importlib.import_module(f"mahjong.{owners[name]}")
        after = _top_defs(ast.parse(Path(mod.__file__).read_text(encoding="utf-8")))
        assert name in after, f"{name} missing in {mod.__name__}"
        if isinstance(old_node, ast.ClassDef) and name in _ALLOWED_NEW_FIELDS:
            new_fields = {
                s.target.id for s in after[name].body
                if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)
            }
            old_fields = {
                s.target.id for s in old_node.body
                if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)
            }
            assert new_fields - old_fields <= _ALLOWED_NEW_FIELDS[name], (
                f"unexpected new fields in {name}: {sorted(new_fields - old_fields)}")
            # 除豁免字段外，其余语句（方法体/其余注解赋值）仍逐字一致
            kept_old = [s for s in old_node.body
                        if not (isinstance(s, ast.AnnAssign)
                                and isinstance(s.target, ast.Name)
                                and s.target.id in _ALLOWED_NEW_FIELDS[name])]
            kept_new = [s for s in after[name].body
                        if not (isinstance(s, ast.AnnAssign)
                                and isinstance(s.target, ast.Name)
                                and s.target.id in _ALLOWED_NEW_FIELDS[name])]
            assert len(kept_old) == len(kept_new)
            for a, b in zip(kept_old, kept_new):
                assert _norm(a) == _norm(b), f"AST changed: {name}"
        else:
            assert _norm(old_node) == _norm(after[name]), f"AST changed: {name}"


def test_helper_bytecode_identical_to_presplit():
    from mahjong import live_records as LR

    bak = _pre_split_bak()
    for name in REC_FUNCS:
        a, b = getattr(bak, name).__code__, getattr(LR, name).__code__
        assert _code_equal(a, b), f"bytecode changed: {name}"
        assert getattr(bak, name).__doc__ == getattr(LR, name).__doc__, f"doc changed: {name}"


def test_class_method_bytecode_identical_to_presplit():
    from mahjong import live_records as LR

    bak = _pre_split_bak()
    for cls_name in REC_CLASSES:
        a_cls, b_cls = getattr(bak, cls_name), getattr(LR, cls_name)
        a_methods = {k: v for k, v in a_cls.__dict__.items() if hasattr(v, "__code__")}
        b_methods = {k: v for k, v in b_cls.__dict__.items() if hasattr(v, "__code__")}
        assert set(a_methods) == set(b_methods), cls_name
        for method, a_fn in a_methods.items():
            if cls_name == "LiveSessionRecord" and method in ("__init__", "__eq__", "__repr__"):
                # DS 1400 轮 F3：dataclass 新增 hand_tracker 字段必然改生成方法
                # （__init__ 参数表 / __eq__ __repr__ 字段元组各多一项，其余字节码一致）。
                # 按协议登记字段级豁免：差异必须且仅为 hand_tracker 一项。
                a_code, b_code = a_fn.__code__, b_methods[method].__code__
                extra_vn = set(b_code.co_varnames) - set(a_code.co_varnames)
                extra_nm = set(b_code.co_names) - set(a_code.co_names)
                allowed = {"hand_tracker"}
                assert extra_vn <= allowed and extra_nm <= allowed, (
                    f"LiveSessionRecord.{method} 差异超出 hand_tracker 豁免: "
                    f"varnames+={extra_vn - allowed} names+={extra_nm - allowed}")
                assert not (set(a_code.co_varnames) - set(b_code.co_varnames)), \
                    f"LiveSessionRecord.{method} 删除了参数（豁免只允许新增）"
                continue
            assert _code_equal(a_fn.__code__, b_methods[method].__code__), f"{cls_name}.{method}"
            assert a_fn.__doc__ == b_methods[method].__doc__, f"{cls_name}.{method} doc"
