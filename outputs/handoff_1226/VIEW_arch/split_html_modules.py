# -*- coding: utf-8 -*-
"""VIEW_arch V6：把 hud_css / hud_js_* 常量族拆到 glasses_css.py / glasses_js.py。"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
sys.path.insert(0, str(ROOT))
TPL = ROOT / "mahjong/templates"
HTML = TPL / "glasses_html.py"
CSS = TPL / "glasses_css.py"
JS = TPL / "glasses_js.py"
BAK = ROOT / "outputs/handoff_1226/VIEW_arch/glasses_html.py.before_submod_split"

EOL = "\r\n"
EXPECTED = {
    "_GLASSES": "f832fb9062f6f12bf432950a1e4c49ea4a870ad7269dafa8d6657c9bdef1c819",
    "_LANDING": "6547e061fac00b1df4582d433423edff96bafbc5f5b3cfba8f12689356dea024",
}
# 名称 -> (起始行, 结束行)，1-based inclusive，来自备份逐字切片
BLOCKS = {
    "_LANDING": (11, 164),
    "_HUD_HTML_HEAD": (166, 172),
    "hud_css": (174, 791),
    "_HUD_HTML_BODY": (793, 1122),
    "hud_js_core": (1124, 1506),
    "hud_js_unowned": (1508, 1573),
    "hud_js_learn": (1575, 1630),
    "hud_js_overlay": (1632, 1659),
    "hud_js_diag": (1661, 3827),
    "hud_js_poll": (3829, 3850),
    "_HUD_HTML_TAIL": (3852, 3854),
}
JS_NAMES = ["hud_js_core", "hud_js_unowned", "hud_js_learn", "hud_js_overlay", "hud_js_diag", "hud_js_poll"]


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main() -> None:
    with BAK.open("r", encoding="utf-8", newline="") as f:
        text = f.read()
    assert text.count("\r\n") == text.count("\n")
    lines = text.splitlines(keepends=True)
    header = "".join(lines[:8]) + EOL  # 保留原 docstring + from __future__ import annotations

    blocks = {}
    for name, (lo, hi) in BLOCKS.items():
        blk = "".join(lines[lo - 1:hi]).rstrip(EOL)
        assert blk.startswith(f"{name} = r\"\"\""), (name, blk[:60])
        assert blk.endswith('"""'), name
        blocks[name] = blk

    def module_doc(title: str, desc: str) -> str:
        return (
            "# -*- coding: utf-8 -*-" + EOL +
            f'"""{title}' + EOL + EOL +
            desc + EOL +
            '"""' + EOL +
            "from __future__ import annotations" + EOL + EOL + EOL
        )

    with CSS.open("w", encoding="utf-8", newline="") as f:
        f.write(module_doc("智能眼镜 HUD 页面 CSS 模板常量（从 glasses_html.py 逐字搬出）。",
                           "仅包含 ``hud_css``（``<style>…</style>``）；由 ``mahjong.templates.glasses_html`` 按原顺序导入拼接。")
                + blocks["hud_css"] + EOL)
    with JS.open("w", encoding="utf-8", newline="") as f:
        f.write(module_doc("智能眼镜 HUD 页面 JS 模板常量族（从 glasses_html.py 逐字搬出）。",
                           "按原顺序包含 ``hud_js_core`` / ``hud_js_unowned`` / ``hud_js_learn`` / "
                           "``hud_js_overlay`` / ``hud_js_diag`` / ``hud_js_poll``，切分点均在注释边界。")
                + (EOL * 3).join(blocks[n] for n in JS_NAMES) + EOL)

    html_parts = [
        header,
        blocks["_LANDING"] + EOL * 3,
        "from .glasses_css import hud_css  # noqa: F401" + EOL,
        "from .glasses_js import (" + EOL +
        "    hud_js_core, hud_js_unowned, hud_js_learn," + EOL +
        "    hud_js_overlay, hud_js_diag, hud_js_poll," + EOL +
        ")" + EOL + EOL + EOL,
        blocks["_HUD_HTML_HEAD"] + EOL * 3,
        blocks["_HUD_HTML_BODY"] + EOL * 3,
        blocks["_HUD_HTML_TAIL"] + EOL * 3,
        "_GLASSES = (" + EOL,
        "    _HUD_HTML_HEAD +" + EOL,
        "    hud_css +" + EOL,
        "    _HUD_HTML_BODY +" + EOL,
        *[f"    {n} +" + EOL for n in JS_NAMES],
        "    _HUD_HTML_TAIL" + EOL,
        ")" + EOL,
    ]
    with HTML.open("w", encoding="utf-8", newline="") as f:
        f.write("".join(html_parts))

    # 逐符号与整串哈希校验
    ns_bak: dict = {}
    exec(compile(text, str(BAK), "exec"), ns_bak)
    from mahjong.templates import glasses_css as GC, glasses_html as GH, glasses_js as GJ
    for name in BLOCKS:
        assert ns_bak[name] == getattr(GH, name), name
    assert GH.hud_css is GC.hud_css
    for n in JS_NAMES:
        assert getattr(GH, n) is getattr(GJ, n), n
    assert sha(GH._GLASSES) == EXPECTED["_GLASSES"], sha(GH._GLASSES)
    assert sha(GH._LANDING) == EXPECTED["_LANDING"]
    print("submodule split OK; _GLASSES sha =", sha(GH._GLASSES), "lines =", len(HTML.read_text(encoding="utf-8").splitlines()))


if __name__ == "__main__":
    main()
