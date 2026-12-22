# -*- coding: utf-8 -*-
"""AR 智能眼镜全屏 HUD v2：6 大浮动模块、待做占位配置与 ?uiDemo=1 预览分支测试。"""
from __future__ import annotations

import re

from mahjong.glasses_page import render_glasses_page


def _meta(rule_id="hainan_mahjong", name="海南麻将", tile_count=136):
    return {
        "session_id": "sid_hud",
        "video_name": "v.mp4",
        "start_time": 0.0,
        "end_time": 60.0,
        "mode": "sync",
        "is_simulated": False,
        "rule": {
            "id": rule_id, "name": name, "tile_count": tile_count,
            "tile_set": "basic_136" if tile_count == 136 else "basic_108_plus_zhong_112",
            "tiles": ["1万", "东风"],
        },
    }


def _html():
    return render_glasses_page("sid_hud", _meta())


def test_hud_v2_has_six_core_containers():
    html = _html()
    for cid in (
        "hud-status-pill", "hud-top-alert", "hud-pool-card",
        "hud-left-card", "hud-right-card", "hud-bottom-strategy",
    ):
        assert f'id="{cid}"' in html, cid
    # 容器内关键文字/子元素
    assert "AI · 等待识别" in html
    assert "等待开局 · 监测牌面中" in html
    assert "剩余牌池" in html and "记牌器 · 剩余张数 = 总张数 − 已见牌" in html
    assert "本家最优策略 · 综合收益最高" in html
    assert 'id="hud-left-name">上家' in html and 'id="hud-right-name">下家' in html
    assert 'id="hud-pool-summary"' in html and 'id="hud-pool-zi"' in html
    assert 'id="hud-strategy-rec"' in html and 'id="hud-strategy-risk"' in html


def test_hud_v2_render_functions_exist_and_wired():
    html = _html()
    for fn in (
        "function renderHudStatus(", "function renderTopAlert(", "function renderPoolCard(",
        "function renderSideCard(", "function renderBottomStrategy(", "function renderHudModules(",
        "function setUiDemo(", "function renderTodoOrReal(", "function renderSlot(",
        "var HUD_TODO_SLOTS = {",
    ):
        assert fn in html, fn
    # render(data) 内确实调用新模块渲染
    assert "renderHudModules(data);" in html
    # 数据对接锚点：tile_groups / rivers.ordered / melds / hand_analysis / latest_event
    assert "data.tile_groups" in html and "rivers[name]" in html and "ordered" in html
    assert "latest_event" in html and "data.melds" in html and "data.hand_analysis" in html


def test_hud_v2_todo_slots_default_placeholders_not_demo():
    html = _html()
    # 配置对象包含所有待做槽位
    for key in (
        "alert_predict", "left_shape", "left_need", "right_shape", "right_need",
        "strategy_predict", "safe_discard", "danger_discard",
    ):
        assert key in html, key
    # 默认静态占位：柔和灰蓝胶囊 + 待做文案
    assert html.count('class="hud-todo"') >= 8
    assert "待做（对手牌型预测未接入）" in html
    assert "待做（番种与收益预测未接入）" in html
    assert '<span class="todo-k">预测牌型：</span>' in html
    assert '<span class="todo-k">可能需要：</span>' in html
    assert '<span class="risk-k">安全打：</span>' in html
    assert '<span class="risk-k">慎打 · 点炮风险：</span>' in html
    # 占位渲染函数：无真实值 → hud-todo；只有 UI_DEMO 才输出模拟值
    fn = html[html.index("function renderTodoOrReal"):html.index("function renderSlot")]
    assert "if (hasReal) return esc(String(realVal));" in fn
    assert 'class="hud-todo"' in fn
    assert "if (UI_DEMO) return '<span class=\"hud-demo-val\">'" in fn
    # 演示横幅默认隐藏（绝不默认显示模拟数据）
    banner = re.search(r'<div id="hud-todo-demo-banner"[^>]*>([^<]*)</div>', html)
    assert banner is not None
    assert "hidden" in banner.group(0)
    assert "演示排版模式（模拟数据）" in banner.group(1)


def test_hud_v2_ui_demo_preview_branch():
    html = _html()
    assert "uiDemo=1" in html
    assert "var UI_DEMO = /[?&]uiDemo=1(?:&|$)/.test(location.search);" in html
    assert 'id="btn-ui-demo"' in html
    assert "预览待做排版（模拟数据）" in html
    assert "setUiDemo(!UI_DEMO)" in html
    assert "setUiDemo(UI_DEMO);" in html
    # 示例值只存在于 HUD_TODO_SLOTS 的 demo 字段（供预览模式填充）
    assert "清一色 · 万 64%" in html
    assert "平胡 · 预计 2 番 · 收益 +12" in html
    assert "演示排版模式（模拟数据）" in html


def test_hud_v2_pool_card_renders_groups_and_expand():
    html = _html()
    fn = html[html.index("function renderPoolCard"):html.index("function renderSideCard")]
    assert "data.tile_groups" in fn
    assert "byName[name]" in fn and "'万', '条', '筒', '字'" in fn
    assert "hud-pool-summary" in fn and "hud-pool-zi" in fn
    assert "HUD_ZI_SHORT" in fn
    assert "hud-pool-expand" in html and "hud-pool-close" in html
    # 点击牌池卡打开完整记牌器浮层（原 #counter-panel / #counter-groups 保留）
    assert "poolPanel.classList.toggle('open')" in html
    assert 'id="counter-panel"' in html and 'id="counter-groups"' in html


def test_hud_v2_side_cards_show_river_melds_and_keep_todo_rows():
    html = _html()
    fn = html[html.index("function renderSideCard"):html.index("function renderBottomStrategy")]
    assert "rivers[name]" in fn and "ordered" in fn
    assert "data.melds" in fn and "data.records" in fn
    assert "tenpai_hint" in fn and "danger_tiles" in fn
    assert "hud-' + side + '-shape'" in fn and "hud-' + side + '-need'" in fn
    # 颜色语义：紫色副露胶囊 / 青绿安全胶囊 / 橙红风险胶囊 / 待做灰蓝胶囊都在 CSS 中
    for token in (
        ".alert-tag.meld{background:rgba(139,92,246,.28);color:#ddd6fe",
        ".meld-tag{", ".hud-todo{", ".risk-pill.safe{", ".risk-pill.danger{",
    ):
        assert token in html, token


def test_hud_v2_bottom_strategy_uses_real_hand_analysis_and_todo_risk():
    html = _html()
    fn = html[html.index("function renderBottomStrategy"):html.index("function renderHudModules")]
    assert "ha.available" in fn and "ha.recommendations" in fn
    assert "推荐打：" in fn and "进张" in fn and "推荐待留/有效牌" in fn
    assert "推荐待留：识别手牌后自动计算" in fn
    assert "data.checks" in fn and "hud-strategy-checks" in fn
    assert "data.opponents" in fn and "danger_tiles" in fn
    assert "renderSlot('safe_discard', '')" in fn
    assert "renderSlot('danger_discard', dangerReal)" in fn
    # 风险胶囊：无 danger_tiles 时走 待做 占位（renderSlot 默认输出 hud-todo）
    assert "risk-pill safe" in fn and "risk-pill danger" in fn
    # 可折叠查看本家手牌/规则详情（原 #own-hand / #checks 保留在详情抽屉）
    assert 'id="hud-panel"' in html and 'id="own-hand"' in html and 'id="checks"' in html
    assert 'id="btn-strategy-detail"' in html and "toggleHudDetail(true)" in html


def test_hud_v2_glass_style_and_ar_decorations():
    html = _html()
    for token in (
        "backdrop-filter:blur(12px)", "rgba(15,23,34,.58)", "rgba(148,210,235,.25)",
        ".edge-ticks", "border:2px solid rgba(56,189,248,.85)",
        "width:100vw;height:100vh;object-fit:contain",
        "font-variant-numeric:tabular-nums",
    ):
        assert token in html, token
    # 顶部工具栏收纳与原功能容器保留
    for token in (
        'id="btn-rivers"', 'id="btn-hud-detail"', 'id="btn-learn"', 'id="btn-diag"',
        'id="btn-entry"', 'id="btn-quickbar"', 'id="btn-pending"', 'id="auto-ignore-toggle"',
        'id="btn-fullscreen"', 'id="btn-range"', 'id="hud-toggle"', 'id="panel-toggle"',
        'id="recog-layer"', 'id="diag-layer"', 'id="diag-panel"', 'id="quick-bar"',
        'id="suggest-bar"', 'id="entry-drawer"', 'id="range-box"',
    ):
        assert token in html, token
    assert 'id="latest-event"' in html and 'id="learn-card"' in html and 'id="player-rivers"' in html


def test_hud_v2_quickbar_pending_defaults_and_drawer_structure():
    html = _html()
    # 重交互工具默认收起，保持首屏干净；开关按钮仍在
    assert '<div class="quick-bar hidden" id="quick-bar">' in html
    assert "⌨ 记牌条：关" in html
    assert "toggleHudDetail" in html and 'id="hud-panel-close"' in html
    assert "showPendingBar" in html and 'id="btn-pending"' in html
    # 详情抽屉内仍包含完整原有信息区（id 未删）
    for token in (
        'id="phase-banner"', 'id="own-hand"', 'id="checks"', 'id="hand-analysis"',
        'id="hidden-inference"', 'id="opponents"', 'id="marked-events"', 'id="notes"',
        'id="hud-alpha"', 'id="hud-reset"', 'id="hud-drag"',
    ):
        assert token in html, token


def test_hud_v2_no_placeholder_left_and_xss_safe():
    html = _html()
    assert "__SID__" not in html and "__META__" not in html
    evil = dict(_meta(), video_name="</script><script>alert(1)</script>")
    html2 = render_glasses_page("sid_evil", evil)
    assert "</script><script>alert(1)" not in html2
    assert "__SID__" not in html2 and "__META__" not in html2
