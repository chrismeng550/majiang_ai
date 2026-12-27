# -*- coding: utf-8 -*-
"""VIEW_arch V1：逐字搬运 4 个牌河/归属/轮转视图纯函数到 mahjong/view_rivers.py。"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
SRC = ROOT / "mahjong/glasses.py"
DST = ROOT / "mahjong/view_rivers.py"

EXPECTED = {
    "build_rivers": "4bace4424126bf4f94955e6fe876a70f7c218e79dc920a166c63bb1d0180d105",
    "_turn_notes": "17a7c2b3950d877e4a3c52eb165e2a197e87abc51b33e29467ce0ceb43d1ba6a",
    "_turn_for_view": "482363a5649cadbccef0edbf0c5120b8d51bef6e0844e26a3f56df0eecb63418",
    "_latest_event_for_view": "2c2ae0b41213f7fe9d77e827a9ebe19f7ab5da69d8a0b74323f783a594b5aeab",
}


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main() -> None:
    with SRC.open("r", encoding="utf-8", newline="") as f:
        text = f.read()
    assert text.count("\r\n") == text.count("\n"), "inconsistent line endings"
    EOL = "\r\n"
    lines = text.splitlines(keepends=True)

    def block(lo: int, hi: int) -> str:
        return "".join(lines[lo - 1:hi])

    blocks = {
        "build_rivers": block(376, 445),
        "_turn_notes": block(448, 495),
        "_turn_for_view": block(564, 579),
        "_latest_event_for_view": block(582, 595),
    }
    for name, src in blocks.items():
        assert src.startswith(f"def {name}("), (name, src[:60])
        # 与 AST 审计一致：按 LF 连接（去掉行尾 \r）后比对源码块 SHA256
        assert sha("\n".join(src.splitlines())) == EXPECTED[name], (name, sha("\n".join(src.splitlines())))

    header = (
        "# -*- coding: utf-8 -*-" + EOL +
        '"""牌河 / 归属 / 轮转视图的纯函数（从 glasses.py 逐字搬出）。' + EOL +
        EOL +
        "包含 ``build_rivers``、``_turn_notes``、``_turn_for_view``、``_latest_event_for_view``；" + EOL +
        "仅依赖 ``typing`` 与 ``.events`` 的 ``PLAYERS`` / ``Event`` 类型，无 glasses 内部符号，无循环依赖。" + EOL +
        "由 ``mahjong.glasses`` re-export，既有导入路径与对象身份不变。" + EOL +
        '"""' + EOL +
        "from __future__ import annotations" + EOL + EOL +
        "from typing import Any, Mapping, Sequence" + EOL + EOL +
        "from .events import PLAYERS, Event" + EOL + EOL + EOL
    )
    with DST.open("w", encoding="utf-8", newline="") as f:
        f.write(header + (EOL * 2).join(b.rstrip(EOL) for b in blocks.values()) + EOL)

    # 校验新模块中四个函数源码块逐字一致（AST 源码行块 SHA256）
    dst_text = DST.read_text(encoding="utf-8")
    import ast
    tree = ast.parse(dst_text)
    dst_blocks = {}
    dlines = dst_text.splitlines()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in EXPECTED:
            dst_blocks[node.name] = "\n".join(dlines[node.lineno - 1:node.end_lineno])
    assert set(dst_blocks) == set(EXPECTED)
    for name, expected in EXPECTED.items():
        assert sha(dst_blocks[name]) == expected, (name, sha(dst_blocks[name]))

    # 原文件删除 376..497 与 564..597，顶部加 re-export
    kept = [line for idx, line in enumerate(lines, 1) if not (376 <= idx <= 497 or 564 <= idx <= 597)]
    new_text = "".join(kept)
    anchor = "from .turn_order import order_check_from_view" + EOL
    assert anchor in new_text
    new_text = new_text.replace(
        anchor,
        anchor + "from .view_rivers import (  # noqa: F401" + EOL +
        "    _latest_event_for_view, _turn_for_view, _turn_notes, build_rivers," + EOL +
        ")" + EOL,
        1,
    )
    with SRC.open("w", encoding="utf-8", newline="") as f:
        f.write(new_text)
    print("moved 4 functions verbatim; new glasses.py lines =", len(new_text.splitlines()))


if __name__ == "__main__":
    main()
