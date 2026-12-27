# -*- coding: utf-8 -*-
"""VIEW_arch 模板搬家前后逐字节哈希自检（固定输入，不依赖任何运行期状态）。"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
sys.path.insert(0, str(ROOT))

from mahjong import glasses_page as GP  # noqa: E402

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


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main() -> dict:
    landing = GP.render_landing_page(RULES, VIDEOS, SESSIONS)
    glasses = GP.render_glasses_page(SID, META)
    out = {
        "raw_landing_sha256": sha(GP._LANDING),
        "raw_glasses_sha256": sha(GP._GLASSES),
        "render_landing_sha256": sha(landing),
        "render_glasses_sha256": sha(glasses),
        "landing_len": len(landing),
        "glasses_len": len(glasses),
        "landing_placeholders_left": [k for k in ("__RULESETS__", "__VIDEOS__", "__SESSIONS__") if k in landing],
        "glasses_placeholders_left": [k for k in ("__SID__", "__META__") if k in glasses],
        "sid_replaced": SID in glasses and "__SID__" not in glasses,
        "meta_replaced": '"view_arch_fixed_sid_001"' in glasses or "view_arch_fixed_sid_001" in glasses,
        "external_refs": re.findall(r'(?:src|href)\s*=\s*["\']https?://[^"\']+', landing + glasses),
    }
    assert out["landing_placeholders_left"] == [], out["landing_placeholders_left"]
    assert out["glasses_placeholders_left"] == [], out["glasses_placeholders_left"]
    assert out["sid_replaced"] and out["meta_replaced"]
    return out


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "result"
    res = main()
    path = ROOT / "outputs/handoff_1226/VIEW_arch" / f"hash_{tag}.json"
    path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
