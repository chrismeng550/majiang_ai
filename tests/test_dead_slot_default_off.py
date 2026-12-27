# -*- coding: utf-8 -*-
"""死牌账本默认开关回归守卫：MAHJONG_DEAD_SLOT_LEDGER 默认必须为 0（关闭）。

背景（2026-12-27 实测验收）：
- `DeadSlotLedger` 独立锁名 + 只增回填会绕过 `apply_fp_filter` / `hide_occluded` 等视图过滤，
  把历史瞬时误检永久回填到 `table_history`（官方 L.eval_frames 稠密 P 0.863→0.124、Top1 0.964→0.245）。
- 关闭后恢复生产过滤链，同牌不超 4（实测最大 3 张）。
本测试防止后续改动在未做全量 A/B 的情况下误把默认值改回开启。
"""
from __future__ import annotations

import ast
from pathlib import Path

from mahjong import flags

ROOT = Path(__file__).resolve().parents[1]


def test_flag_manifest_default_off():
    assert flags.FLAG_DEFAULTS["MAHJONG_DEAD_SLOT_LEDGER"] == "0"


def test_live_server_flag_default_literal_off():
    tree = ast.parse((ROOT / "mahjong/live_server.py").read_text(encoding="utf-8"))
    defaults = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_env_flag":
            if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "MAHJONG_DEAD_SLOT_LEDGER":
                assert len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
                defaults.append(node.args[1].value)
    assert defaults and all(d == "0" for d in defaults), f"MAHJONG_DEAD_SLOT_LEDGER 默认值必须全为 '0'，实际: {defaults}"


def test_env_unset_reads_false(monkeypatch):
    monkeypatch.delenv("MAHJONG_DEAD_SLOT_LEDGER", raising=False)
    assert flags.env_flag("MAHJONG_DEAD_SLOT_LEDGER", flags.FLAG_DEFAULTS["MAHJONG_DEAD_SLOT_LEDGER"]) is False
    monkeypatch.setenv("MAHJONG_DEAD_SLOT_LEDGER", "1")
    assert flags.env_flag("MAHJONG_DEAD_SLOT_LEDGER", flags.FLAG_DEFAULTS["MAHJONG_DEAD_SLOT_LEDGER"]) is True
