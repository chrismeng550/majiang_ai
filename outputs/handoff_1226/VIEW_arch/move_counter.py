# -*- coding: utf-8 -*-
"""VIEW_arch V2：逐字搬运记牌器/统计纯函数与 3 个常量到 mahjong/view_counter.py。"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
SRC = ROOT / "mahjong/glasses.py"
DST = ROOT / "mahjong/view_counter.py"

EXPECTED = {
    "_suit_group": "6989dd769cdf28f8fef7c029cc39fae2a6e8200b0efde9c95ed5e08a526270f3",
    "compute_tile_counter": "2742d84c30f302919f06044c785ab04ee7cadb4b55a58f31f753a17808bea0d3",
    "group_tile_counter": "2552aa98206c38f3b5bb5d641e3d168b6a2fa82eaa299fb8c450a71ba259f27a",
    "_hand_counts": "cd308244d523655222633e3f7a8e65fb8980fba6008720bddfee5e28daf26782",
    "hainan_hand_facts": "b566fc61026aa0a6ec05320b877808244125df12eeeefafdb847dac419b6829a",
    "qiqihar_ting_checks": "94051325700372a5fd47fae003e040d4876d12d289684449173062e4d8b93bd6",
    "find_mark_issues": "78460d1c5ca5a4d8d1379e91c57677e8aed104af58f93eebffaf513e9fd43599",
    "marks_before_deal": "272c06e7faba6b9ef8bc1d8f961491fe2667e69651f552fc041fda93370f39d8",
}
RANGES = [
    ("_suit_group", 130, 136),
    ("compute_tile_counter", 139, 182),
    ("group_tile_counter", 185, 194),
    ("_hand_counts", 201, 202),
    ("hainan_hand_facts", 205, 222),
    ("qiqihar_ting_checks", 225, 283),
    ("find_mark_issues", 309, 355),
    ("marks_before_deal", 358, 376),
]
CONST_RANGE = (41, 47)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main() -> None:
    with SRC.open("r", encoding="utf-8", newline="") as f:
        text = f.read()
    assert text.count("\r\n") == text.count("\n"), "inconsistent line endings"
    EOL = "\r\n"
    lines = text.splitlines(keepends=True)

    blocks = {}
    for name, lo, hi in RANGES:
        raw = "".join(lines[lo - 1:hi])
        assert raw.startswith(f"def {name}("), (name, raw[:60])
        assert sha("\n".join(raw.splitlines())) == EXPECTED[name], name
        blocks[name] = raw.rstrip(EOL)
    consts_raw = "".join(lines[CONST_RANGE[0] - 1:CONST_RANGE[1]]).rstrip(EOL)
    assert consts_raw.startswith("GROUP_ORDER = ") and "MELD_ACTIONS = " in consts_raw

    header = (
        "# -*- coding: utf-8 -*-" + EOL +
        '"""记牌器 / 手牌静态检查 / 标记问题统计纯函数（从 glasses.py 逐字搬出）。' + EOL +
        EOL +
        "包含 ``compute_tile_counter``、``group_tile_counter``、``_suit_group``、``_hand_counts``、" + EOL +
        "``hainan_hand_facts``、``qiqihar_ting_checks``、``find_mark_issues``、``marks_before_deal`` " + EOL +
        "及最小依赖常量 ``GROUP_ORDER`` / ``VISIBLE_ACTIONS`` / ``MELD_ACTIONS``。" + EOL +
        "由 ``mahjong.glasses`` re-export，既有导入路径与对象身份不变。" + EOL +
        '"""' + EOL +
        "from __future__ import annotations" + EOL + EOL +
        "from collections import Counter" + EOL +
        "from typing import Any, Mapping, Optional, Sequence" + EOL + EOL +
        "from .events import Event" + EOL +
        "from .rules import get_tile_spec" + EOL +
        "from .tiles import tile_rank, tile_suit" + EOL + EOL + EOL
    )
    with DST.open("w", encoding="utf-8", newline="") as f:
        f.write(header + consts_raw + (EOL * 3) + (EOL * 3).join(blocks.values()) + EOL)

    # 校验新模块中函数源码块与常量逐字一致
    dst_text = DST.read_text(encoding="utf-8")
    tree = ast.parse(dst_text)
    dlines = dst_text.splitlines()
    found = {}
    const_lines = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in EXPECTED:
            found[node.name] = "\n".join(dlines[node.lineno - 1:node.end_lineno])
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("GROUP_ORDER", "VISIBLE_ACTIONS", "MELD_ACTIONS"):
            const_lines[node.targets[0].id] = "\n".join(dlines[node.lineno - 1:node.end_lineno])
    assert set(found) == set(EXPECTED)
    for name, expected in EXPECTED.items():
        assert sha(found[name]) == expected, (name, sha(found[name]))
    assert set(const_lines) == {"GROUP_ORDER", "VISIBLE_ACTIONS", "MELD_ACTIONS"}
    assert "\n".join(const_lines[k] for k in ("GROUP_ORDER", "VISIBLE_ACTIONS", "MELD_ACTIONS")) == "\n".join(
        ln for ln in consts_raw.splitlines() if ln.strip()
    )

    # 原文件删除常量 41..47、函数 130..285、函数 309..378，顶部加 re-export
    kept = [line for idx, line in enumerate(lines, 1)
            if not (41 <= idx <= 47 or 130 <= idx <= 285 or 309 <= idx <= 378)]
    new_text = "".join(kept)
    anchor = ")" + EOL + EOL + EOL + "WAITING = "  # view_rivers import 结束后的 WAITING 常量
    assert anchor in new_text or "WAITING = " in new_text
    marker = "from .turn_order import order_check_from_view" + EOL
    assert marker in new_text
    # 找到 view_rivers re-export 块结尾（")" 后紧接空行 + WAITING）
    insert_after = "    _latest_event_for_view, _turn_for_view, _turn_notes, build_rivers," + EOL + ")" + EOL
    assert insert_after in new_text
    new_text = new_text.replace(
        insert_after,
        insert_after +
        "from .view_counter import (  # noqa: F401" + EOL +
        "    GROUP_ORDER, MELD_ACTIONS, VISIBLE_ACTIONS, _hand_counts, _suit_group," + EOL +
        "    compute_tile_counter, find_mark_issues, group_tile_counter, hainan_hand_facts," + EOL +
        "    marks_before_deal, qiqihar_ting_checks," + EOL +
        ")" + EOL,
        1,
    )
    with SRC.open("w", encoding="utf-8", newline="") as f:
        f.write(new_text)
    print("moved 8 functions + 3 constants verbatim; new glasses.py lines =", len(new_text.splitlines()))


if __name__ == "__main__":
    main()
