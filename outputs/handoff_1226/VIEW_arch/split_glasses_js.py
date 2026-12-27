# -*- coding: utf-8 -*-
"""VIEW_arch V5：把 _GLASSES 的 CSS/JS 段按原顺序切成 Python 常量再拼回，逐字节不变。"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
SRC = ROOT / "mahjong/templates/glasses_html.py"
BAK = ROOT / "outputs/handoff_1226/VIEW_arch/glasses_html.py.before_js_split"
EXPECTED_GLASSES = "f832fb9062f6f12bf432950a1e4c49ea4a870ad7269dafa8d6657c9bdef1c819"
EXPECTED_LANDING = "6547e061fac00b1df4582d433423edff96bafbc5f5b3cfba8f12689356dea024"

EOL = "\r\n"
PREFIX = '_GLASSES = r"""'
# (常量名, 起始行, 结束行, 1-based inclusive)
CHUNKS = [
    ("_HUD_HTML_HEAD", 166, 171),
    ("hud_css", 172, 788),
    ("_HUD_HTML_BODY", 789, 1117),
    ("hud_js_core", 1118, 1499),
    ("hud_js_unowned", 1500, 1564),
    ("hud_js_learn", 1565, 1619),
    ("hud_js_overlay", 1620, 1646),
    ("hud_js_diag", 1647, 3812),
    ("hud_js_poll", 3813, 3833),
    ("_HUD_HTML_TAIL", 3834, 3835),
]


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main() -> None:
    with BAK.open("r", encoding="utf-8", newline="") as f:
        text = f.read()
    assert text.count("\r\n") == text.count("\n")
    lines = text.splitlines(keepends=True)
    assert lines[165].startswith(PREFIX) and lines[165].endswith("<!DOCTYPE html>" + EOL)
    assert lines[3835].rstrip("\r\n") == '"""'
    landing_block = "".join(lines[10:164])  # 原 _LANDING 定义（11..164）
    assert landing_block.startswith('_LANDING = r"""<!DOCTYPE html>') and landing_block.endswith('"""' + EOL)

    # Python 解析源码时把 CRLF 归一化为 LF，字符串值以解析结果为准（源文件仍写 CRLF）
    ns_bak: dict = {}
    exec(compile(text, str(BAK), "exec"), ns_bak)
    original = ns_bak["_GLASSES"]
    assert sha(original) == EXPECTED_GLASSES

    # 切分点核验：JS 段起点必须在 <script> 内部注释边界
    for name, lo, hi in CHUNKS:
        if name.startswith("hud_js_") and name != "hud_js_core":
            assert lines[lo - 1].startswith("  //"), (name, lines[lo - 1][:80])
    assert lines[171].rstrip("\r\n") == "<style>"
    assert lines[787].rstrip("\r\n") == "</style>"
    assert lines[1117].rstrip("\r\n") == "<script>"
    assert lines[3832].rstrip("\r\n") == "</script>"

    pieces = {}
    for name, lo, hi in CHUNKS:
        s = (lines[165][len(PREFIX):] + "".join(lines[166:hi])) if lo == 166 else "".join(lines[lo - 1:hi])
        assert '"""' not in s, name
        assert not s.rstrip("\r\n").endswith("\\"), name
        pieces[name] = s  # 源文件 CRLF 文本
        assert s.replace("\r\n", "\n") in original, name
    assert "".join(pieces[k[0]].replace("\r\n", "\n") for k in CHUNKS) == original

    # 保留原来的文件头与 _LANDING 定义（逐字），替换 _GLASSES 定义
    header = "".join(lines[:10])
    assert header.startswith("# -*- coding: utf-8 -*-")
    out = [header, landing_block, EOL]
    for name, _, _ in CHUNKS:
        out.append(f'{name} = r"""{pieces[name]}"""' + EOL + EOL)
    out.append("_GLASSES = (" + EOL)
    for i, (name, _, _) in enumerate(CHUNKS):
        out.append(f"    {name}" + (" +" if i < len(CHUNKS) - 1 else "") + EOL)
    out.append(")" + EOL)

    with SRC.open("w", encoding="utf-8", newline="") as f:
        f.write("".join(out))

    # 导入校验：必须是同一个 _GLASSES 字符串
    ns: dict = {}
    compiled = compile(SRC.read_text(encoding="utf-8"), str(SRC), "exec")
    exec(compiled, ns)
    assert sha(ns["_GLASSES"]) == EXPECTED_GLASSES, sha(ns["_GLASSES"])
    assert sha(ns["_LANDING"]) == EXPECTED_LANDING
    for name, _, _ in CHUNKS:
        assert ns[name] == pieces[name].replace("\r\n", "\n"), name
    print("split OK; _GLASSES sha =", sha(ns["_GLASSES"]), "lines =", len(SRC.read_text(encoding="utf-8").splitlines()))


if __name__ == "__main__":
    main()
