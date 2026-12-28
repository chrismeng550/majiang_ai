# -*- coding: utf-8 -*-
"""LEARN_arch 守卫与拆前/拆后等价性对照。

- 用 ``git show 01beb4a:mahjong/learning.py`` 取拆前源码与符号清单（钉死拆前提交，避免 HEAD 前进后基准漂移）；
- 断言门面 re-export 全部顶层符号且对象身份一致、门面无实现体、子模块无反向导入；
- 在系统临时目录动态加载拆前模块为 ``bak``，对照代表性 API 的返回值与 SQLite 库内容。
"""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import inspect
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUBMODULES = (
    "learning_core",
    "learning_corrections",
    "learning_marks",
    "learning_recognition",
    "learning_annotations",
)


def _original_source() -> str:
    return subprocess.check_output(
        ["git", "show", "01beb4a912049ce15b4aada227742c7432bff83f:mahjong/learning.py"],
        cwd=str(PROJECT_ROOT),
    ).decode("utf-8")


def _top_level_symbols(source: str) -> list[str]:
    tree = ast.parse(source)
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            names.extend(x.id for x in node.targets if isinstance(x, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.append(node.target.id)
    return names


@pytest.fixture(scope="module")
def original_source() -> str:
    return _original_source()


@pytest.fixture(scope="module")
def bak_module(original_source):
    """把拆前源码加载到系统临时目录，作为独立模块 ``mahjong._learning_arch_bak``。"""
    tmp = tempfile.TemporaryDirectory(prefix="learn_arch_bak_")
    path = Path(tmp.name) / "_learning_arch_bak.py"
    path.write_text(original_source, encoding="utf-8")
    name = "mahjong._learning_arch_bak"
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.modules.pop(name, None)
        tmp.cleanup()


def test_facade_reexports_all_symbols_with_identity(original_source, bak_module):
    import mahjong.learning as learning

    expected = _top_level_symbols(original_source)
    assert len(expected) == 78
    # 拆前模块顶层全部可见名字（含 stdlib/第三方导入符号，例如 tests 使用的 learning.closing）
    original_ns = sorted(k for k in vars(bak_module) if not k.startswith("__"))
    assert len(original_ns) == 98
    assert set(expected) <= set(original_ns)

    # 每个拆前符号在门面上都存在，且与子模块对象身份完全一致
    sub_mods = {m: importlib.import_module(f"mahjong.{m}") for m in SUBMODULES}
    owners = {}
    for mod_name, mod in sub_mods.items():
        tree = ast.parse((PROJECT_ROOT / "mahjong" / f"{mod_name}.py").read_text(encoding="utf-8"))
        defined = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined.add(node.name)
            elif isinstance(node, ast.Assign):
                defined.update(x.id for x in node.targets if isinstance(x, ast.Name))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                defined.add(node.target.id)
        for sym in defined:
            assert sym not in owners, f"duplicate definition: {sym}"
            owners[sym] = mod
    assert set(owners) == set(expected), set(expected) ^ set(owners)

    for name in original_ns:
        assert hasattr(learning, name), f"facade missing {name}"
        new_obj, bak_obj = getattr(learning, name), getattr(bak_module, name)
        if (inspect.isroutine(bak_obj) or inspect.isclass(bak_obj)) and str(
            getattr(bak_obj, "__module__", "")
        ).startswith("mahjong"):
            # 动态加载的 bak 会重新执行源码，故函数/类对象不可能是同一实例；
            # 但源码必须逐字一致（证明只搬代码、未改实现）。
            assert inspect.getsource(new_obj) == inspect.getsource(bak_obj), f"source mismatch: {name}"
        elif inspect.ismodule(bak_obj):
            assert new_obj is bak_obj, f"module identity mismatch: {name}"
        elif name in ("PROJECT_ROOT", "DEFAULT_LEARNING_DIR"):
            # 这两个常量由 __file__ 推导；bak 位于系统临时目录，只校验推导关系一致
            assert isinstance(new_obj, Path) and isinstance(bak_obj, Path), name
            assert learning.DEFAULT_LEARNING_DIR == learning.PROJECT_ROOT / "data" / "learning"
            assert bak_module.DEFAULT_LEARNING_DIR == bak_module.PROJECT_ROOT / "data" / "learning"
        else:
            assert new_obj == bak_obj, f"value mismatch vs original: {name}"
        sub_owner = next((m for m in sub_mods.values() if hasattr(m, name)), None)
        assert sub_owner is not None and new_obj is getattr(sub_owner, name), name
    for name in expected:
        assert getattr(learning, name) is getattr(owners[name], name), f"identity mismatch: {name}"


def test_facade_has_no_implementation():
    tree = ast.parse((PROJECT_ROOT / "mahjong" / "learning.py").read_text(encoding="utf-8"))
    defs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    assert defs == []
    # 只有子模块导入与可选 __all__
    allowed = (ast.ImportFrom, ast.Assign)
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # docstring
        assert isinstance(node, allowed), type(node).__name__
        if isinstance(node, ast.Assign):
            assert [t.id for t in node.targets if isinstance(t, ast.Name)] == ["__all__"]


def test_submodules_no_reverse_import_and_acyclic():
    for mod_name in SUBMODULES:
        path = PROJECT_ROOT / "mahjong" / f"{mod_name}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "learning", f"{mod_name} reverse imports learning"
                assert not (node.level and not node.module and "learning" in [a.name for a in node.names])
            if isinstance(node, ast.Import):
                assert all(a.name != "mahjong.learning" for a in node.names)
    # 依赖方向：只允许学习子模块依赖 learning_core（单向无环）
    for mod_name in SUBMODULES:
        tree = ast.parse((PROJECT_ROOT / "mahjong" / f"{mod_name}.py").read_text(encoding="utf-8"))
        deps = {
            n.module for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module in SUBMODULES
        }
        assert deps <= {"learning_core"}, (mod_name, deps)
        if mod_name != "learning_core":
            assert "learning_core" in deps, mod_name


def _normalize(obj):
    """抹平仅与运行时刻/临时目录有关的可变字段，保留全部业务数据。"""
    if isinstance(obj, dict):
        return {k: _normalize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        val = [_normalize(v) for v in obj]
        return tuple(val) if isinstance(obj, tuple) else val
    if isinstance(obj, Path):
        obj = str(obj)
    if isinstance(obj, str):
        s = obj.replace("\\", "/")
        s = re.sub(r"learn_arch_eq_[^/]+/(?:bak|new)", "<LEARNDIR>", s)
        s = re.sub(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", "<TS>", s)
        s = re.sub(r"\d{7}_[0-9a-f]{6}_", "<T>_<UID>_", s)
        s = re.sub(r"corrections_backup_\d{8}_\d{6}\.db", "corrections_backup_<STAMP>.db", s)
        return s
    return obj


def _dump_rows(db_path: Path):
    """按表逐行导出数据库内容（含 schema），用于行级等价比对。"""
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        tables = sorted(
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        )
        result = {}
        for table in tables:
            sql = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()[0]
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
            rows = conn.execute(f"SELECT {', '.join(cols)} FROM {table} ORDER BY rowid").fetchall()
            result[table] = {"sql": sql, "cols": cols, "rows": [_normalize([dict(zip(cols, r))]) for r in rows]}
        indexes = sorted(
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        )
        result["__indexes__"] = indexes
        return _normalize(result)


def _make_frame(color=(30, 120, 200)):
    frame = np.full((120, 160, 3), color, dtype=np.uint8)
    frame[20:100, 40:120] = (240, 240, 240)
    frame[50:70, 60:100] = (20, 20, 20)
    return frame


def _exercise(mod, ldir: Path, video: Path):
    """对同一模块执行代表性 API 序列，返回 (调用结果列表, 数据库行级 dump)。"""
    out: list[tuple[str, object]] = []

    def call(label, fn, *args, **kwargs):
        out.append((label, _normalize(fn(*args, **kwargs))))

    frame = _make_frame()
    frame2 = _make_frame((90, 60, 210))
    box = [40.0, 20.0, 120.0, 100.0]
    box2 = [50.0, 25.0, 115.0, 95.0]

    call("schema_version_empty", mod.schema_version, ldir)
    with contextlib.closing(mod.connect(ldir / mod.DB_NAME)):
        pass
    call("schema_version", mod.schema_version, ldir)
    call("video_key", mod.video_key, video)
    call("resolve_dir", mod.resolve_dir, ldir)
    call("parse_box", mod._parse_box, json.dumps(box))
    call("crop_box_shape", lambda c: None if c is None else c.shape, mod.crop_box(frame, box))
    call("tile_descriptor", lambda c: None if c is None else round(float(np.linalg.norm(c)), 6),
         mod.tile_descriptor(frame))
    call("appearance_descriptor", lambda c: None if c is None else round(float(np.linalg.norm(c)), 6),
         mod.appearance_descriptor(frame))
    call("tile_distance", mod._tile_distance, box, box2)
    call("iou", mod._iou, box, box2)
    call("source_rank", mod._source_rank, "user")

    call("record_hand_correction", mod.record_hand_correction, video, 1.0,
         ["一万", "二万", "三万"], ["一万", "五万", "三万"],
         frame=frame, boxes=[box, box2, box], learning_dir=ldir)
    call("record_table_correction", mod.record_table_correction, video, 2.0,
         [{"box": box, "predicted": "北风", "prev_zone": "下家", "tile": "南风", "zone": "下家"},
          {"box": box2, "predicted": "筹码", "delete": True}],
         frame=frame, learning_dir=ldir)
    auto = {
        "t": 2.1,
        "hand": [{"tile": "一万", "conf": 0.9, "box": box}, {"tile": "二万", "conf": 0.8, "box": box2}],
        "table": [{"tile": "北风", "zone": "下家", "box": box}, {"tile": "筹码", "zone": "我", "box": box2}],
    }
    call("apply_corrections_to_auto", mod.apply_corrections_to_auto, video, 2.1, auto, learning_dir=ldir)
    call("lookup_track_fix_box", mod.lookup_track_fix, video, 2.0, box, learning_dir=ldir)
    call("lookup_track_fix_tile", mod.lookup_track_fix, video, 2.0, box,
         learning_dir=ldir, tile="北风", size=[80.0, 80.0], by="tile")
    call("list_corrections", mod.list_corrections, video, learning_dir=ldir)

    learner = mod.TileLearner(learning_dir=ldir)
    call("TileLearner.count", learner.count)
    call("TileLearner.match_hand", lambda: learner.match(frame, "hand"))
    call("TileLearner.match_non_tile", lambda: learner.match_non_tile(frame, mod.video_key(video)))
    call("TileLearner.maybe_override", lambda: learner.maybe_override(frame, "hand", "二万"))
    call("apply_exemplar_overrides", mod.apply_exemplar_overrides,
         {"hand": [{"tile": "二万", "box": box}]}, frame, learning_dir=ldir, learner=learner)
    call("mark_non_tile_rows", mod.mark_non_tile_rows,
         {"table": [{"tile": "筹码", "box": box2}]}, frame, video, learning_dir=ldir, learner=learner)

    call("add_mark", mod.add_mark, video, 3.0, "下家", "discard", tile="五万",
         tiles=["五万"], from_player="下家", learning_dir=ldir)
    call("list_marks", mod.list_marks, video, learning_dir=ldir)
    call("load_mark_events", mod.load_mark_events, video, {}, learning_dir=ldir)
    call("delete_mark", mod.delete_mark, video, 3.0, "下家", "discard", tile="五万", learning_dir=ldir)

    call("save_recognition_event", mod.save_recognition_event, video, 4.0, "五万",
         player="下家", source="user", confidence=0.9, box=box, frame_size=[160, 120],
         learning_dir=ldir)
    call("save_recognition_event_upd", mod.save_recognition_event, video, 4.3, "五万",
         player="下家", source="auto", confidence=0.7, learning_dir=ldir)
    call("save_recognition_rows", mod.save_recognition_rows, video,
         [{"tile": "六万", "first_t": 5.0, "zone": "我", "confirmed": True, "conf": 0.8, "box": box2}],
         frame_size=[160, 120], learning_dir=ldir)
    call("list_recognition_events", mod.list_recognition_events, video, learning_dir=ldir)
    call("list_recognition_events_range", mod.list_recognition_events, video,
         t_max=4.5, t_min=3.5, learning_dir=ldir)
    call("get_recognition_event", mod.get_recognition_event, 1, learning_dir=ldir)
    call("update_recognition_event_player", mod.update_recognition_event_player, 1, "上家", learning_dir=ldir)
    call("update_recognition_event", mod.update_recognition_event, 1, tile="七万", learning_dir=ldir)
    call("saved_max_ids", mod.saved_max_ids, video, learning_dir=ldir)
    call("saved_near", mod.saved_near, video, 4.2, learning_dir=ldir)
    call("recognition_summary", mod.recognition_summary, video, learning_dir=ldir)
    call("delete_recognition_events_near", mod.delete_recognition_events_near, video, 9.0, learning_dir=ldir)

    call("save_hand_snapshot", mod.save_hand_snapshot, video, 1.0, ["一万", "二万"], conf=0.85,
         melds=[{"type": "peng", "tile": "五万"}], learning_dir=ldir)
    call("save_hand_snapshot_dedupe", mod.save_hand_snapshot, video, 2.0, ["一万", "二万"], conf=0.85,
         melds=[{"type": "peng", "tile": "五万"}], learning_dir=ldir)
    call("save_hand_snapshot_changed", mod.save_hand_snapshot, video, 6.0, ["一万", "三万"],
         learning_dir=ldir)
    call("latest_hand_snapshot", mod.latest_hand_snapshot, video, t_max=5.0, learning_dir=ldir)

    call("record_annotation", mod.record_annotation, video, 2.5, box, tile="南风",
         zone="下家", context="collision", frame=frame, learning_dir=ldir, note="教过")
    call("record_annotation_non_tile", mod.record_annotation, video, 2.6, box2,
         kind="non_tile", frame=frame2, learning_dir=ldir)
    call("list_annotations", mod.list_annotations, video, learning_dir=ldir)
    call("annotations_count", mod.annotations_count, video, learning_dir=ldir)
    ann_learner = mod.AnnotationLearner(learning_dir=ldir, embed_fn=lambda c: np.ones(8, dtype=np.float32))
    call("AnnotationLearner.count", ann_learner.count)
    call("AnnotationLearner.near_annotation", ann_learner.near_annotation, box, mod.video_key(video))
    call("AnnotationLearner.match", ann_learner.match, frame, mod.video_key(video), kind="non_tile")
    call("apply_annotation_overrides", mod.apply_annotation_overrides,
         {"table": [{"tile": "北风", "box": box, "zone": "下家", "conf": 0.3}]},
         frame, video, learning_dir=ldir, learner=ann_learner)
    call("learning_summary", mod.learning_summary, video, learning_dir=ldir)
    call("legacy_summary", mod.legacy_summary, video, learning_dir=ldir)

    # 旧版 v1 记录隔离与清理
    with contextlib.closing(mod.connect(ldir / mod.DB_NAME)) as conn:
        conn.execute(
            "INSERT INTO corrections (created_at, video_key, video_name, t, kind, zone, prev_zone,"
            " bbox, predicted, corrected, crop_path, note, version)"
            " VALUES ('2020-01-01T00:00:00', ?, ?, 0.5, 'table', '', '', '', '东', '南', '', 'legacy', 1)",
            (mod.video_key(video), video.name),
        )
        conn.execute(
            "INSERT INTO marks (created_at, video_key, video_name, t, player, action, tile, tiles,"
            " from_player, note, version)"
            " VALUES ('2020-01-01T00:00:00', ?, ?, 0.5, '我', 'discard', '东', '[]', '', 'legacy', 1)",
            (mod.video_key(video), video.name),
        )
        conn.commit()
    call("legacy_summary_after", mod.legacy_summary, video, learning_dir=ldir)
    call("purge_legacy", mod.purge_legacy, video, learning_dir=ldir, backup=True)

    # 删除/清空类 API 放到 dump 之前，确保 DB 最终态也一致
    call("delete_annotation", mod.delete_annotation, 1, learning_dir=ldir)
    call("delete_recognition_event", mod.delete_recognition_event, 2, learning_dir=ldir)
    call("clear_recognition_events", mod.clear_recognition_events, video, learning_dir=ldir)
    call("clear_recognition_data", mod.clear_recognition_data, video, learning_dir=ldir)
    call("delete_correction", mod.delete_correction, 1, learning_dir=ldir)
    call("clear_corrections", mod.clear_corrections, video, learning_dir=ldir)
    call("learning_summary_final", mod.learning_summary, video, learning_dir=ldir)
    return out, _dump_rows(ldir / mod.DB_NAME)


def test_behavior_and_sqlite_equivalence(bak_module):
    import mahjong.learning as learning

    with tempfile.TemporaryDirectory(prefix="learn_arch_eq_") as tmp:
        base = Path(tmp)
        bak_dir, new_dir = base / "bak", base / "new"
        bak_dir.mkdir()
        new_dir.mkdir()
        # 同名同大小 → video_key 一致，且不依赖 learning_dir 路径
        bak_video, new_video = bak_dir / "demo.mp4", new_dir / "demo.mp4"
        for v in (bak_video, new_video):
            v.write_bytes(b"fake-video-bytes-for-stable-video-key")

        bak_calls, bak_db = _exercise(bak_module, bak_dir, bak_video)
        new_calls, new_db = _exercise(learning, new_dir, new_video)

        assert len(bak_calls) == len(new_calls)
        for (label, expected), (_, actual) in zip(bak_calls, new_calls):
            assert expected == actual, f"API mismatch at {label}:\nbak={expected}\nnew={actual}"
        assert bak_db == new_db, "SQLite 表结构/行内容不一致"
