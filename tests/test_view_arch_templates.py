# -*- coding: utf-8 -*-
"""VIEW_arch 回归：HTML 模板常量逐字搬家后输出字节与符号身份不变。"""
from __future__ import annotations

import hashlib
import re

from mahjong import glasses_page as GP
from mahjong.templates import glasses_html as TPL

RULES = [
    {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136},
    {"id": "qiqihar_mahjong", "name": "齐齐哈尔麻将", "tile_count": 136},
]
VIDEOS = ["麻将素材1.mp4", "demo.mp4"]
SESSIONS = [
    {"session_id": "abc123", "video_name": "麻将素材1.mp4", "rule_name": "海南麻将",
     "start_time": 38.0, "end_time": 72.0},
]
SID = "view_arch_fixed_sid_001"
META = {
    "start_time": 38.0,
    "end_time": 72.0,
    "players": ["我", "下家", "对家", "上家"],
    "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tiles": []},
    "video_name": "麻将素材1.mp4",
    "session_id": SID,
    "mode": "sync",
}


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def test_template_symbols_are_same_object():
    assert GP._LANDING is TPL._LANDING
    assert GP._GLASSES is TPL._GLASSES


def test_render_landing_page_byte_identical():
    html = GP.render_landing_page(RULES, VIDEOS, SESSIONS)
    assert _sha(TPL._LANDING) == "6547e061fac00b1df4582d433423edff96bafbc5f5b3cfba8f12689356dea024"
    assert _sha(html) == "bba2e1e7e2d6234ab241bb618adeb2af895f762d3ad0a9813ebbf9a2cd7d664f"
    assert not [k for k in ("__RULESETS__", "__VIDEOS__", "__SESSIONS__") if k in html]


def test_render_glasses_page_byte_identical():
    html = GP.render_glasses_page(SID, META)
    assert _sha(TPL._GLASSES) == "f832fb9062f6f12bf432950a1e4c49ea4a870ad7269dafa8d6657c9bdef1c819"
    assert _sha(html) == "2f39437597f42d335c6ec7d0742cde4296d903bec63f5604155adda0189ce35d"
    assert "__SID__" not in html and "__META__" not in html
    assert SID in html and '"video_name": "麻将素材1.mp4"' in html
    assert re.findall(r'(?:src|href)\s*=\s*["\']https?://[^"\']+', html) == []
