# -*- coding: utf-8 -*-
"""命令行工具测试。"""
import json
from pathlib import Path

from mahjong.cli import main
from mahjong.events import Event
from mahjong.game_io import GameDocument


def test_cli_info(capsys):
    rc = main(["info"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "规则状态摘要" in out
    assert "hainan_default_pending" in out
    assert "pending" in out


def test_cli_demo_and_validate_and_stats(tmp_path, capsys):
    demo_path = tmp_path / "demo.json"
    rc = main(["demo", "--out", str(demo_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert demo_path.exists()
    assert "校验结果：通过" in out
    doc = GameDocument.load(demo_path)
    assert doc.validate() == []
    assert len(doc.events) == 60

    rc = main(["validate", "--game", str(demo_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "校验通过" in out
    assert "牌墙=55" in out

    rc = main(["stats", "--game", str(demo_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "守恒报告：通过" in out
    assert "牌墙剩余：55" in out
    assert "副露：peng" in out
    assert "剩余牌" in out


def test_cli_validate_json_output(tmp_path, capsys):
    demo_path = tmp_path / "demo.json"
    main(["demo", "--out", str(demo_path)])
    capsys.readouterr()
    rc = main(["validate", "--game", str(demo_path), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    data = json.loads(out)
    assert data["errors"] == []
    assert data["conservation"]["ok"] is True
    assert data["summary"]["wall_remaining"] == 55


def test_cli_export_csv(tmp_path, capsys):
    demo_path = tmp_path / "demo.json"
    csv_path = tmp_path / "events.csv"
    main(["demo", "--out", str(demo_path)])
    capsys.readouterr()
    rc = main(["export-csv", "--game", str(demo_path), "--out", str(csv_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert csv_path.exists()
    raw = csv_path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    assert "已导出 CSV" in out


def test_cli_predict(tmp_path, capsys):
    demo_path = tmp_path / "demo.json"
    main(["demo", "--out", str(demo_path)])
    capsys.readouterr()
    own = "1万 2万 3万 4万 5万 6万 7万 8万 9万 1筒 2筒 3筒 东风 东风"
    rc = main([
        "predict", "--game", str(demo_path), "--own-hand", own,
        "--samples", "100", "--top", "5",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "uniform_monte_carlo_baseline" in out
    assert "calibrated=False" in out
    assert "下家" in out and "对家" in out and "上家" in out
    assert "P(持有≥1)" in out


def test_cli_predict_bad_own_hand(tmp_path, capsys):
    demo_path = tmp_path / "demo.json"
    main(["demo", "--out", str(demo_path)])
    capsys.readouterr()
    rc = main(["predict", "--game", str(demo_path), "--own-hand", "不存在的牌"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "错误" in err


def test_cli_errors_for_missing_files(tmp_path, capsys):
    rc = main(["validate", "--game", str(tmp_path / "missing.json")])
    assert rc == 2
    assert "错误" in capsys.readouterr().err

    rc = main(["extract", "--video", str(tmp_path / "missing.mp4"), "--out", str(tmp_path / "frames")])
    assert rc == 2
    assert "错误" in capsys.readouterr().err


def test_cli_validate_invalid_game_returns_1(tmp_path, rules, capsys):
    doc = GameDocument.create_new(rules)
    doc.add_event(Event(1, "下家", "chi", "1万"))  # 单张吃牌，规则校验失败
    path = tmp_path / "invalid.json"
    doc.save(path)
    capsys.readouterr()
    rc = main(["validate", "--game", str(path)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "校验失败" in out
    assert "完整 3 张" in out
