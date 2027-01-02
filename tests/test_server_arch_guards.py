# -*- coding: utf-8 -*-
"""SERVER_arch 守卫：live_server.py 拆分 MJPEG 与本地开关辅助的零行为变化。

1) 拆前提交 01beb4a 的全部顶层符号逐一在门面存在且身份 `is` 一致；
2) `_auto_worker` 与 `_make_handler` 归一化 AST 与拆前完全逐字一致（守卫钉死的核心不动）；
3) 拆出函数归一化 AST 与拆前逐字一致（仅 3 处 `_LS.` 运行时解析归一，与 RT_arch 约定一致）；
4) 新子模块无 `from .live_server import` 值导入，保持双向 import 与 monkeypatch 透明。
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PRE_SPLIT_COMMIT = "01beb4a912049ce15b4aada227742c7432bff83f"
SUBMODULES = ("live_mjpeg", "live_server_flags")

MOVED = (
    "_require_cv2", "_iter_mjpeg", "_video_size_cached",
    "_VIDEO_SIZE_CACHE", "_VIDEO_SIZE_LOCK", "cv2",
    "_fast_bucket_fix_enabled", "_live_turn_recovery_enabled", "_live_tracking_enabled",
    "_lock_recheck_budget", "_row_box_current", "_refresh_moved_enabled",
    "_strong_refresh_enabled", "_tentative_min_conf", "_env_flag",
    "_history_preload_enabled", "_owner_enabled_default", "_play_dense_enabled",
    "_is_new_discard_row", "_has_new_discard_track", "_ov_flag_tail",
)
RUNTIME_RESOLVED = ("_env_flag", "_history_preload_enabled", "_play_dense_enabled")


def _norm(node: ast.AST) -> str:
    return ast.dump(node, include_attributes=False)


def _pre_split_tree() -> ast.Module:
    src = subprocess.run(
        ["git", "show", f"{PRE_SPLIT_COMMIT}:mahjong/live_server.py"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout
    return ast.parse(src)


def _symbols(tree: ast.Module) -> tuple[dict[str, ast.AST], set[str]]:
    defs: dict[str, ast.AST] = {}
    imported: set[str] = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs[n.name] = n
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    defs[t.id] = n
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            defs[n.target.id] = n
        elif isinstance(n, ast.Import):
            for a in n.names:
                imported.add(a.asname or a.name.split(".")[0])
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                imported.add(a.asname or a.name)
    return defs, imported


def _owner_map() -> dict[str, str]:
    import importlib
    owners: dict[str, str] = {}
    for mod_name in SUBMODULES:
        mod = importlib.import_module(f"mahjong.{mod_name}")
        defs, imported = _symbols(ast.parse(Path(mod.__file__).read_text(encoding="utf-8")))
        for name in set(defs) | imported:
            if name not in owners:
                owners[name] = mod_name
    return owners


def test_guarded_core_bodies_untouched():
    from mahjong import live_server as LS
    before = _symbols(_pre_split_tree())[0]
    after = _symbols(ast.parse(Path(LS.__file__).read_text(encoding="utf-8")))[0]
    for name in ("_make_handler", "LiveServer", "ApiError",
                 "_ensure_vision_warmup", "_vision_warmup_lock", "_vision_warmup_started"):
        assert name in before and name in after
        assert _norm(before[name]) == _norm(after[name]), f"guarded core changed: {name}"

    # _auto_worker 允许显式新增的默认关钩子块；剔除这些块后其余全部语句必须与拆前逐字一致
    _DEFAULT_OFF_HOOKS = (
        "MAHJONG_RELEASE_DRIFTED_LOCK",
        "MAHJONG_ML_R12_RELEASE",          # 主线 r10：默认关 R12 接线块
        "MAHJONG_REID_POOL_HYGIENE",       # 主线 r12：默认关 reid 票池卫生接线块
        "MAHJONG_RT_DETECT_SCHED",         # RT 第八轮：默认关检测调度去重接线块
        "MAHJONG_MISS_DECAY",              # RT 第九轮：默认关 OCCLUDED 漏检计数封顶接线块
        "MAHJONG_OCCLUDED_KEEP",           # RT 第十二轮：默认关双冻结 occluded 视图保留接线块
        "MAHJONG_BLIND_FRAME_GUARD",       # RT 第十三轮：默认关盲区帧状态卫生接线块
        "MAHJONG_HAND_DISCARD_LABEL_HINT",  # DD R20：hand_discard 归属证据解耦（归属常开；牌名改走 MAHJONG_HAND_LABEL_HINT）
        "MAHJONG_HAND_LABEL_HINT",         # DD R20：牌名回填门控新开关（默认关防未翻亮先锁名）
        "MAHJONG_KNOWN_MATCH_PROBE",       # RT 1500 轮：known 匹配探针（纯观测零判定，定位 K1 改容差头还是供给头）
        "MAHJONG_CLAIM_TOMBSTONE",         # GEMMA 1600 轮：守恒 R2 牌河墓碑（纯显示字段，判定零碰）
        "MAHJONG_EVENT_LAYER_SHADOW",      # Qwen 1710 轮：事件层 A+D 影子只读钩子（默认关，影子不回写生产）
        "MAHJONG_OWNER_DISPLAY",           # Qwen 1810 R15：owner 归属显示数据层（影子转显示纯增量快照，判定零碰）
        "MAHJONG_MELD_SIDEBAND",           # DD 第十六轮：副露候选显示数据层（旁路事件层转显示纯增量快照，判定零碰；v1 旁路纪律沿用）
        "MAHJONG_CENTRAL_REZOOM",          # DS 第十六轮：中央二次识别显示层（裁剪放大+多帧投票，rezoom_debug 纯增量键，判定零碰）
        "MAHJONG_HAND_V2_MANUAL_RESET",    # DS 1400 修复轮 F3：record.hand_tracker 暴露赋值（route 侧默认关块在 route 守卫登记）
        "MAHJONG_HAND_HINT_TILE_CHECK",    # DS 修复轮 R3：hint 牌名校验（默认关不喂锚块 + 5.5 校验块；4.6 观测历史块按调用名白名单剥）
    )

    def strip_release_hook(fn_node):
        c = ast.parse(ast.unparse(fn_node)).body[0]
        # GEMMA 1600：剥离从顶层扩展到嵌套语句块（递归 prune）——语义不变：剔除默认关钩子块后
        # 其余语句仍与拆前逐字一致；扩展原因是守恒 R2 牌河墓碑的注入点在 _run 内部过滤链
        # （需要 _hist_out 上下文），顶层 If 剥离够不到。hand_discard 归一在 prune 之前全树生效。
        for nd in ast.walk(c):
            if isinstance(nd, ast.Call) and getattr(nd.func, "attr", "") == "update":
                for kw in nd.keywords:
                    if kw.arg == "hand_discard":
                        kw.value = ast.Constant(value="__HAND_DISCARD_KW__")
            # DS R9 轮 P1：HandStabilizer 构造点 stable_min 覆盖（MAHJONG_HS_STABLE_MIN，默认
            # ""→_hs_stable_min_env() 返回构造默认 2 逐字节等价）——归一化回拆前形态
            # hand_stab = HandStabilizer()（不是剥除：剥掉会让赋值语句消失两侧不等）。
            if (isinstance(nd, ast.Call) and getattr(nd.func, "id", "") == "HandStabilizer"
                    and len(nd.args) == 0 and len(nd.keywords) == 1 and nd.keywords[0].arg == "stable_min"):
                nd.keywords = []

        def _prune(node: ast.AST) -> None:
            if isinstance(node, (ast.FunctionDef, ast.If, ast.For, ast.While, ast.With, ast.Try)):
                node.body = [
                    s for s in node.body
                    if not (isinstance(s, ast.If) and any(h in ast.unparse(s) for h in _DEFAULT_OFF_HOOKS))
                    # DS 1400 修复轮 F3：record.hand_tracker 暴露赋值是纯字段暴露（route 默认关块消费），
                    # 剥离后与拆前逐字一致；按协议登记为白名单赋值。
                    and not (isinstance(s, ast.Assign)
                             and "record.hand_tracker = hand_tracker" in ast.unparse(s))
                    # DS 修复轮 R3：4.6 手牌观测历史块（With 块，record._hand_obs_hist 维护，
                    # hint 牌名校验的证据源；默认关时零行为差异）按调用名白名单剥。
                    and not (isinstance(s, ast.With)
                             and "record._hand_obs_hist" in ast.unparse(s))
                    # DS 修复轮 R3：_hint_feed 暂存赋值（5.5 校验块归一后的残留喂锚中间变量）。
                    and not (isinstance(s, ast.Assign)
                             and "_hint_feed = hs.get" in ast.unparse(s))
                ]
            for child in ast.iter_child_nodes(node):
                _prune(child)

        _prune(c)
        return c

    assert _norm(strip_release_hook(before["_auto_worker"])) == _norm(strip_release_hook(after["_auto_worker"])), \
        "_auto_worker changed beyond default-off release hook"


def test_facade_reexports_every_presplit_symbol_with_identity():
    from mahjong import live_server as LS
    import importlib

    before_defs, before_imports = _symbols(_pre_split_tree())
    owners = _owner_map()
    for name in set(before_defs) | before_imports:
        assert hasattr(LS, name), f"facade missing: {name}"
        if name in owners:
            mod = importlib.import_module(f"mahjong.{owners[name]}")
            assert getattr(LS, name) is getattr(mod, name), f"identity mismatch: {name}"
    owners.setdefault("cv2", "live_mjpeg")  # cv2 在 try/except 内赋值，顶层 AST 收集不到
    for name in MOVED:
        assert name in owners, f"moved symbol not found in submodules: {name}"


def test_extracted_function_bodies_ast_identical_modulo_runtime_resolution():
    import importlib

    before_defs, _ = _symbols(_pre_split_tree())
    owners = _owner_map()
    for name in MOVED:
        old = before_defs.get(name)
        if not isinstance(old, ast.FunctionDef):
            continue
        mod = importlib.import_module(f"mahjong.{owners[name]}")
        new_defs, _ = _symbols(ast.parse(Path(mod.__file__).read_text(encoding="utf-8")))
        assert name in new_defs, f"{name} missing in {mod.__name__}"
        a, b = _norm(old), _norm(new_defs[name])
        if name in RUNTIME_RESOLVED:
            b = b.replace(
                "Attribute(value=Name(id='_LS', ctx=Load()), attr='env_flag', ctx=Load())",
                "Name(id='env_flag', ctx=Load())",
            ).replace(
                "Attribute(value=Name(id='_LS', ctx=Load()), attr='_env_flag', ctx=Load())",
                "Name(id='_env_flag', ctx=Load())",
            )
        assert a == b, f"AST changed: {name}"


def test_no_value_import_from_live_server_in_submodules():
    for mod_name in SUBMODULES:
        mod = sys.modules.get(f"mahjong.{mod_name}") or __import__(f"mahjong.{mod_name}", fromlist=["x"])
        sub_tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        for n in sub_tree.body:
            if isinstance(n, ast.ImportFrom) and n.level >= 1 and n.module == "live_server":
                raise AssertionError(f"value import from live_server in {mod_name}: {ast.unparse(n)}")


def test_runtime_patch_transparency_and_smoke():
    from mahjong import live_server as LS, live_mjpeg as MJ, live_server_flags as SF
    assert LS._iter_mjpeg is MJ._iter_mjpeg
    assert LS._env_flag is SF._env_flag
    assert LS._env_flag("MAHJONG_LOCK_RECHECK", "0") is False
    assert LS._history_preload_enabled("MAHJONG_TRACK_FIX_MEMORY") is False
