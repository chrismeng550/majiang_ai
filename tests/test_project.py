# -*- coding: utf-8 -*-
"""项目级完整性检查：语法编译、文档与配置存在性。"""
import ast
import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _project_python_files():
    files = []
    for path in ROOT.rglob("*.py"):
        parts = set(path.parts)
        if parts & {".venv", "__pycache__", ".workbuddy-ai", "build", "dist"}:
            continue
        files.append(path)
    return sorted(files)


def test_all_python_files_compile():
    files = _project_python_files()
    assert len(files) >= 12
    for path in files:
        py_compile.compile(str(path), doraise=True)


def test_app_has_json_import_and_key_sections():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "json" in imported
    assert "streamlit" in imported
    assert "mahjong" in imported
    assert "download_button" in source
    assert "GameDocument" in source
    assert "ReplaySession" in source
    assert "run_every" in source
    assert "纠错" in source


def test_requirements_and_docs_exist():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    for package in ("streamlit", "opencv-python-headless", "pandas", "numpy", "pytest"):
        assert package in requirements
    assert (ROOT / "README.md").exists()
    assert (ROOT / "docs" / "开发文档.md").exists()
    assert (ROOT / "docs" / "海南麻将规则核实清单.md").exists()
    assert (ROOT / "config" / "hainan_rules.json").exists()
    assert (ROOT / "data" / "samples" / "demo_game.json").exists()
    bat = ROOT / "start_workbench.bat"
    assert bat.exists()
    bat_bytes = bat.read_bytes()
    bat_text = bat_bytes.decode("ascii")
    assert "streamlit run app.py" in bat_text
    assert ".venv" in bat_text
    assert b"\r\n" in bat_bytes


def test_no_obvious_placeholder_pass_in_core_modules():
    """核心模块不允许用裸 pass 冒充实现（允许抽象接口 raise NotImplementedError）。"""
    core = [
        "mahjong/tiles.py", "mahjong/events.py", "mahjong/rules.py",
        "mahjong/state.py", "mahjong/inference.py", "mahjong/probability.py",
        "mahjong/game_io.py", "mahjong/vision.py", "mahjong/video.py",
        "mahjong/annotation.py", "mahjong/replay.py", "mahjong/cli.py",
        "mahjong/table_regions.py", "mahjong/table_memory.py", "mahjong/learning.py",
    ]
    for rel in core:
        source = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Pass):
                # 仅允许 except 分支中的 pass（例如注释说明）
                raise AssertionError(f"{rel} 中存在裸 pass，请检查是否缺少实现")
