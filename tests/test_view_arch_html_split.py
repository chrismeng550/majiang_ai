# -*- coding: utf-8 -*-
"""VIEW_arch V6 回归：CSS/JS 常量族拆到子模块后拼接顺序与输出逐字节不变。"""
from __future__ import annotations

import hashlib
import re

from mahjong.glasses_page import render_glasses_page
from mahjong.templates import glasses_css as GC
from mahjong.templates import glasses_html as GH
from mahjong.templates import glasses_js as GJ

JS_NAMES = ("hud_js_core", "hud_js_unowned", "hud_js_learn", "hud_js_overlay", "hud_js_diag", "hud_js_poll")


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def test_submodule_symbols_are_same_objects():
    assert GH.hud_css is GC.hud_css
    for name in JS_NAMES:
        assert getattr(GH, name) is getattr(GJ, name), name


def test_concatenation_and_hashes_unchanged():
    assert "".join([GH._HUD_HTML_HEAD, GC.hud_css, GH._HUD_HTML_BODY,
                    *(getattr(GJ, n) for n in JS_NAMES), GH._HUD_HTML_TAIL]) == GH._GLASSES
    assert _sha(GH._GLASSES) == "4afebe4dc95a80ebac2781d22ef7e349a27572667dcb08d0d8a199bc61ceeb0b"
    assert _sha(GH._LANDING) == "6547e061fac00b1df4582d433423edff96bafbc5f5b3cfba8f12689356dea024"
    assert _sha(render_glasses_page("view_arch_fixed_sid_001", {
        "start_time": 38.0, "end_time": 72.0,
        "players": ["我", "下家", "对家", "上家"],
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tiles": []},
        "video_name": "麻将素材1.mp4", "session_id": "view_arch_fixed_sid_001", "mode": "sync",
    })) == "3ee1b45ebfdc26d7bef25da0c2a15ea1d27d15ea59b631f2d1b24286b5f625b3"


def test_no_external_resources():
    html = render_glasses_page("sid", {"rule": {"id": "hainan_mahjong"}, "video_name": "x.mp4"})
    assert re.findall(r'(?:src|href)\s*=\s*["\']https?://[^"\']+', html) == []
