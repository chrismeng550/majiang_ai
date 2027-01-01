# -*- coding: utf-8 -*-
"""flaky 复现文件（新1 第五轮，自包含，只读诊断；不进 tests/ 收集面）。"""
from __future__ import annotations

import importlib.util
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BAK_COMMIT = "01beb4a912049ce15b4aada227742c7432bff83f"
SEED_DIR = ROOT / "config" / "rules"


@pytest.fixture(scope="module")
def bak_source():
    return subprocess.check_output(
        ["git", "show", f"{BAK_COMMIT}:mahjong/rule_db.py"], cwd=str(ROOT)
    ).decode("utf-8")


@pytest.fixture(scope="module")
def bak_module(bak_source, tmp_path_factory):
    import tempfile
    with tempfile.TemporaryDirectory(prefix="rule_db_bak_") as tmp:
        path = Path(tmp) / "rule_db_bak.py"
        path.write_text(bak_source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("mahjong._rule_db_bak_repro", str(path))
        mod = importlib.util.module_from_spec(spec)
        mod.__file__ = str(ROOT / "mahjong" / "rule_db.py")
        sys.modules[spec.name] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception:
            pass
        yield mod


def test_representative_api(bak_module, tmp_path):
    from mahjong import rule_db as rule_db
    bak_db = tmp_path / "bak.db"
    new_db = tmp_path / "new.db"
    seed_paths = bak_module.discover_seed_paths(SEED_DIR)
    rule_db.validate_seed == bak_module.validate_seed
    bak_module.build_db(seed_paths=seed_paths, db_path=bak_db)
    rule_db.build_db(seed_paths=seed_paths, db_path=new_db)
    checks = [
        ("stats", {}, {}), ("list_rule_sets", {}, {}), ("get_rule_set", {"rule_set_id": "hainan_mahjong"}, {}),
        ("list_variants", {"rule_set_id": "hainan_mahjong"}, {}), ("get_fan", {"code": "qing_yi_se", "rule_set_id": "hainan_mahjong"}, {}),
        ("list_scoring_models", {}, {}), ("list_open_questions", {}, {}),
        ("search_rules", {"query": "宝牌"}, {}), ("rule_context", {"rule_set_id": "hainan_mahjong"}, {}),
    ]
    for name, kw, pos in checks:
        assert getattr(bak_module, name)(*pos.values(), db_path=bak_db, **kw) == getattr(rule_db, name)(*pos.values(), db_path=new_db, **kw), name


def test_cli_outputs(bak_module, tmp_path, capsys):
    from mahjong import rule_db as rule_db
    bak_db = tmp_path / "bak_cli.db"
    new_db = tmp_path / "new_cli.db"
    raw = {"old": [], "new": []}
    cases = [["build"], ["list"], ["show", "hainan_mahjong"], ["stats"], ["active"]]
    for argv in cases:
        capsys.readouterr()
        rc_old = bak_module.main(["--db", str(bak_db)] + argv)
        cap_o = capsys.readouterr()
        raw["old"].append({"argv": argv, "rc": rc_old, "out": cap_o.out})
        capsys.readouterr()
        rc_new = rule_db.main(["--db", str(new_db)] + argv)
        cap_n = capsys.readouterr()
        raw["new"].append({"argv": argv, "rc": rc_new, "out": cap_n.out})
        if argv == ["build"]:
            has_bak_old = "bak_cli" in cap_o.out
            has_new_old = "new_cli" in cap_o.out
            has_bak_new = "bak_cli" in cap_n.out
            has_new_new = "new_cli" in cap_n.out
            print(f"\n[DIAG] build: old_out mentions bak={has_bak_old} new={has_new_old} | "
                  f"new_out mentions bak={has_bak_new} new={has_new_new}")
            Path(ROOT / "outputs" / "验收" / "re_flaky_capsys_dump.json").write_text(
                json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    # 轻断言：build 输出绑定正确
    o = raw["old"][0]["out"]; n = raw["new"][0]["out"]
    assert "bak_cli" in o and "new_cli" not in o.replace("bak_cli", ""), "old 输出含 new_cli（错位）"
    assert "new_cli" in n, "new 输出缺 new_cli"
