# -*- coding: utf-8 -*-
"""VIEW_arch V3：逐字搬运 order_own_hand_for_display 到 mahjong/view_hand.py。"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
SRC = ROOT / "mahjong/glasses.py"
DST = ROOT / "mahjong/view_hand.py"
EXPECTED = "021b6825f69b95105ef241da2b286edd90484347083ba0b07b0c2544942e59aa"


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main() -> None:
    with SRC.open("r", encoding="utf-8", newline="") as f:
        text = f.read()
    assert text.count("\r\n") == text.count("\n"), "inconsistent line endings"
    EOL = "\r\n"
    lines = text.splitlines(keepends=True)
    raw = "".join(lines[150:214])  # 151..214
    assert raw.startswith("def order_own_hand_for_display(") and sha("\n".join(raw.splitlines())) == EXPECTED

    header = (
        "# -*- coding: utf-8 -*-" + EOL +
        '"""手牌 HUD 展示顺序对齐纯函数（从 glasses.py 逐字搬出）。' + EOL +
        EOL +
        "仅包含 ``order_own_hand_for_display``，无 glasses 内部符号依赖；" + EOL +
        "由 ``mahjong.glasses`` re-export，既有导入路径与对象身份不变。" + EOL +
        '"""' + EOL +
        "from __future__ import annotations" + EOL + EOL +
        "from typing import Any, Mapping, Optional, Sequence" + EOL + EOL + EOL
    )
    with DST.open("w", encoding="utf-8", newline="") as f:
        f.write(header + raw.rstrip(EOL) + EOL)

    dst_text = DST.read_text(encoding="utf-8")
    tree = ast.parse(dst_text)
    dlines = dst_text.splitlines()
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "order_own_hand_for_display"]
    assert len(fn) == 1
    assert sha("\n".join(dlines[fn[0].lineno - 1:fn[0].end_lineno])) == EXPECTED

    kept = [line for idx, line in enumerate(lines, 1) if not (151 <= idx <= 216)]
    new_text = "".join(kept)
    anchor = "    marks_before_deal, qiqihar_ting_checks," + EOL + ")" + EOL
    assert anchor in new_text
    new_text = new_text.replace(
        anchor,
        anchor + "from .view_hand import order_own_hand_for_display  # noqa: F401" + EOL,
        1,
    )
    with SRC.open("w", encoding="utf-8", newline="") as f:
        f.write(new_text)
    print("moved 1 function verbatim; new glasses.py lines =", len(new_text.splitlines()))


if __name__ == "__main__":
    main()
