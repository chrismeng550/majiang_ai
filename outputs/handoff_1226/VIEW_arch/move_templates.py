# -*- coding: utf-8 -*-
"""VIEW_arch step 1: 逐字搬运 _LANDING / _GLASSES 到 mahjong/templates/glasses_html.py。

严格保留原文件 CRLF 行尾（raw string 字面量内含 \r\n，一旦改为 LF 会改变输出字节）。
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
SRC = ROOT / "mahjong/glasses_page.py"
TPL_DIR = ROOT / "mahjong/templates"
TPL = TPL_DIR / "glasses_html.py"
INIT = TPL_DIR / "__init__.py"

RAW_EXPECTED = {
    "_LANDING": "6547e061fac00b1df4582d433423edff96bafbc5f5b3cfba8f12689356dea024",
    "_GLASSES": "f832fb9062f6f12bf432950a1e4c49ea4a870ad7269dafa8d6657c9bdef1c819",
}


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main() -> None:
    with SRC.open("r", encoding="utf-8", newline="") as f:
        text = f.read()
    assert text.count("\r\n") == text.count("\n"), "inconsistent line endings"
    EOL = "\r\n"
    lines = text.splitlines(keepends=True)
    tree = ast.parse(text)
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in RAW_EXPECTED:
                assert isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
                consts[name] = node.value.value
                assert sha(node.value.value) == RAW_EXPECTED[name], (name, sha(node.value.value))
    assert set(consts) == set(RAW_EXPECTED)

    # 精确行块（含 CRLF）：18..171 / 204..3874（1-based）
    landing_lines = "".join(lines[17:171])
    glasses_lines = "".join(lines[203:3874])
    assert landing_lines.startswith('_LANDING = r"""<!DOCTYPE html>') and landing_lines.endswith('"""' + EOL)
    assert glasses_lines.startswith('_GLASSES = r"""<!DOCTYPE html>') and glasses_lines.endswith('"""' + EOL)

    TPL_DIR.mkdir(parents=True, exist_ok=True)
    header = (
        '# -*- coding: utf-8 -*-' + EOL +
        '"""智能眼镜页面内联 HTML/CSS/JS 模板常量（从 glasses_page.py 逐字搬出）。' + EOL +
        EOL +
        '- ``_LANDING``：玩法选择首页模板，含 ``__RULESETS__`` / ``__VIDEOS__`` / ``__SESSIONS__`` 占位符。' + EOL +
        '- ``_GLASSES``：智能眼镜 HUD 模板，含 ``__SID__`` / ``__META__`` 占位符。' + EOL +
        '由 ``mahjong.glasses_page`` re-export，渲染函数与输出逐字节不变。' + EOL +
        '"""' + EOL +
        'from __future__ import annotations' + EOL + EOL
    )
    with TPL.open("w", encoding="utf-8", newline="") as f:
        f.write(header + EOL + landing_lines + EOL + glasses_lines)
    with INIT.open("w", encoding="utf-8", newline="") as f:
        f.write('"""HTML 模板常量包。"""' + EOL)

    # 校验新模块常量值逐字一致（含 \r\n）
    ns: dict = {}
    exec(compile(TPL.read_text(encoding="utf-8"), str(TPL), "exec"), ns)
    for name, expected in RAW_EXPECTED.items():
        assert sha(ns[name]) == expected, (name, sha(ns[name]))

    # 从原文件删除两段字面量及其专属段注释，改为 re-export
    out_lines = []
    for idx, line in enumerate(lines, 1):
        if 12 <= idx <= 171 or 200 <= idx <= 3876:
            continue
        out_lines.append(line)
    new_text = "".join(out_lines)
    anchor = "from typing import Any, Mapping, Sequence" + EOL
    assert anchor in new_text
    new_text = new_text.replace(
        anchor,
        anchor + "from .templates.glasses_html import _GLASSES, _LANDING  # noqa: F401" + EOL,
        1,
    )
    with SRC.open("w", encoding="utf-8", newline="") as f:
        f.write(new_text)
    print("moved verbatim; new glasses_page.py lines =", len(new_text.splitlines()))


if __name__ == "__main__":
    main()
