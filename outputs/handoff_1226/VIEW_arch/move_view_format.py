# -*- coding: utf-8 -*-
"""VIEW_arch V7：把 glasses.py 剩余视图常量/纯格式化辅助外提到 view_format.py，去掉 view_assemble→glasses 反向依赖。"""
from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
sys.path.insert(0, str(ROOT))
SRC = ROOT / "mahjong/glasses.py"
ASM = ROOT / "mahjong/view_assemble.py"
DST = ROOT / "mahjong/view_format.py"
BAK = ROOT / "outputs/handoff_1226/VIEW_arch/glasses.py.before_viewarch7"
ASM_BAK = ROOT / "outputs/handoff_1226/VIEW_arch/view_assemble.py.before_viewarch7"

EOL = "\r\n"


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main() -> None:
    with BAK.open("r", encoding="utf-8", newline="") as f:
        text = f.read()
    assert text.count("\r\n") == text.count("\n")
    lines = text.splitlines(keepends=True)

    consts = "".join(lines[36:48]).rstrip(EOL)  # 37..48
    vis = "".join(lines[118:126]).rstrip(EOL)   # 119..126
    hid = "".join(lines[132:149]).rstrip(EOL)   # 133..149
    inline = "".join(lines[189:197]).rstrip(EOL)  # 190..197
    assert consts.startswith("WAITING = ") and "UNOWNED_ZONE = " in consts
    assert vis.startswith("def visible_events_up_to(")
    assert hid.startswith("def _hidden_inference_block(")
    assert inline.startswith("    events = visible_events_up_to(doc, t)") and "hand_source =" in inline

    # 逐字核验源码块 SHA256
    tree = ast.parse(text)
    src_lines = text.splitlines()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("visible_events_up_to", "_hidden_inference_block"):
            assert sha("\n".join(src_lines[node.lineno - 1:node.end_lineno])) == sha(
                "\n".join((vis if node.name == "visible_events_up_to" else hid).splitlines())
            )

    assemble_own = (
        "def assemble_own_hand_source(" + EOL +
        "    auto_hand: Sequence[str], own_hand: Sequence[str]," + EOL +
        ") -> tuple[list[str], Sequence[str], str]:" + EOL +
        '    """手牌来源与展示顺序选择（从 build_glasses_view 内联块逐字抽离）。"""' + EOL +
        inline.replace("    events = visible_events_up_to(doc, t)" + EOL, "", 1).rstrip(EOL) +
        EOL + "    return manual_hand, effective_own, hand_source" + EOL
    )

    header = (
        "# -*- coding: utf-8 -*-" + EOL +
        '"""眼镜视图常量与纯格式化/装配辅助（从 glasses.py 逐字外提）。' + EOL +
        EOL +
        "包含阶段/区域常量、``visible_events_up_to``、``_hidden_inference_block``、" + EOL +
        "``assemble_own_hand_source``；由 ``mahjong.glasses`` re-export，对象身份不变。" + EOL +
        '"""' + EOL +
        "from __future__ import annotations" + EOL + EOL +
        "from typing import Any, Mapping, Sequence" + EOL + EOL +
        "from .events import Event" + EOL + EOL + EOL
    )
    with DST.open("w", encoding="utf-8", newline="") as f:
        f.write(header + consts + (EOL * 3) + vis + (EOL * 3) + hid + (EOL * 3) + assemble_own + EOL)

    # 重写 glasses.py：删除常量 36..48、辅助 115..150，加 re-export，替换内联块
    out_lines = [ln for idx, ln in enumerate(lines, 1) if not (36 <= idx <= 48 or 115 <= idx <= 150)]
    new_text = "".join(out_lines)
    anchor = "from .view_hand import order_own_hand_for_display  # noqa: F401" + EOL
    assert anchor in new_text
    new_text = new_text.replace(
        anchor,
        anchor +
        "from .view_format import (  # noqa: F401" + EOL +
        "    FINISHED, PHASE_LABELS, PLAYING, UNKNOWN_ZONE, UNOWNED_ZONE, WAITING," + EOL +
        "    _hidden_inference_block, assemble_own_hand_source, visible_events_up_to," + EOL +
        ")" + EOL,
        1,
    )
    assert inline in new_text
    new_text = new_text.replace(
        inline,
        "    events = visible_events_up_to(doc, t)" + EOL +
        "    manual_hand, effective_own, hand_source = assemble_own_hand_source(auto_hand, own_hand)",
        1,
    )
    with SRC.open("w", encoding="utf-8", newline="") as f:
        f.write(new_text)

    # view_assemble.py：去掉 from .glasses 反向依赖，改从 .view_format 导入
    with ASM_BAK.open("r", encoding="utf-8", newline="") as f:
        asm = f.read()
    assert "from .glasses import (" in asm
    asm = asm.replace("from .glasses import (", "from .view_format import (", 1)
    assert "from .glasses" not in asm
    with ASM.open("w", encoding="utf-8", newline="") as f:
        f.write(asm)

    # 符号与常量身份校验
    from mahjong import glasses as G, view_format as VF, view_assemble as VA
    for name in ("WAITING", "PLAYING", "FINISHED", "PHASE_LABELS", "UNKNOWN_ZONE", "UNOWNED_ZONE",
                 "visible_events_up_to", "_hidden_inference_block", "assemble_own_hand_source"):
        assert getattr(G, name) is getattr(VF, name), name
    assert VA._hidden_inference_block is VF._hidden_inference_block
    print("view_format extraction OK; glasses.py lines =", len(new_text.splitlines()))


if __name__ == "__main__":
    main()
