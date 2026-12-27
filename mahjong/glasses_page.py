# -*- coding: utf-8 -*-
"""智能眼镜模拟的 HTML 页面：玩法选择首页 + 全屏眼镜 HUD。

- ``render_landing_page``：先选麻将玩法（海南 / 齐齐哈尔…），再选视频与片段，进入眼镜模拟；
- ``render_glasses_page``：第一视角视频 + 智能眼镜风格 HUD（记牌器、本家手牌、规则校验、
  对手危险牌、最新动作），并带“录入”抽屉用于把当前画面里的手牌/出牌同步进 HUD。
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from .templates.glasses_html import _GLASSES, _LANDING  # noqa: F401


def render_landing_page(
    rulesets: Sequence[Mapping[str, Any]],
    videos: Sequence[str],
    sessions: Sequence[Mapping[str, Any]] = (),
) -> str:
    """生成玩法选择首页 HTML。"""
    safe_rulesets = json.dumps(list(rulesets), ensure_ascii=False).replace("</", "<\\/")
    safe_videos = json.dumps(list(videos), ensure_ascii=False).replace("</", "<\\/")
    if sessions:
        rows = "".join(
            f'<li><a href="/glasses/{s.get("session_id", "")}">{s.get("video_name", "")}</a>'
            f'（{s.get("rule_name", "")}｜{float(s.get("start_time", 0)):.0f}s ~ '
            f'{float(s.get("end_time", 0)):.0f}s｜{s.get("session_id", "")}）</li>'
            for s in sessions
        )
        session_html = f"<ul>{rows}</ul>"
    else:
        session_html = '<div class="empty">暂无进行中的会话。选择上方玩法与视频即可创建。</div>'
    return (
        _LANDING
        .replace("__RULESETS__", safe_rulesets)
        .replace("__VIDEOS__", safe_videos)
        .replace("__SESSIONS__", session_html)
    )


def render_glasses_page(session_id: str, meta: Mapping[str, Any]) -> str:
    """生成智能眼镜 HUD 页面；meta 会安全嵌入脚本。"""
    safe_meta = json.dumps(dict(meta), ensure_ascii=False).replace("</", "<\\/")
    return _GLASSES.replace("__SID__", str(session_id)).replace("__META__", safe_meta)
