# -*- coding: utf-8 -*-
"""智能眼镜页面内联 HTML/CSS/JS 模板常量（从 glasses_page.py 逐字搬出）。

- ``_LANDING``：玩法选择首页模板，含 ``__RULESETS__`` / ``__VIDEOS__`` / ``__SESSIONS__`` 占位符。
- ``_GLASSES``：智能眼镜 HUD 模板，含 ``__SID__`` / ``__META__`` 占位符。
由 ``mahjong.glasses_page`` re-export，渲染函数与输出逐字节不变。
"""
from __future__ import annotations

_LANDING = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mahjong AI · 选择玩法 → 智能眼镜模拟</title>
<style>
:root{--bg:#070b16;--panel:#101828;--panel2:#151f35;--line:#243252;--text:#eaf1ff;--muted:#8fa3c8;
  --accent:#5eead4;--accent2:#fbbf24;--danger:#fb7185;--ok:#34d399}
*{box-sizing:border-box}
html,body{margin:0;min-height:100%;background:radial-gradient(1200px 600px at 20% -10%,#12233f 0%,var(--bg) 55%);
  color:var(--text);font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",system-ui,sans-serif}
a{color:inherit;text-decoration:none}
header{display:flex;align-items:center;gap:12px;padding:14px 22px;border-bottom:1px solid var(--line);
  background:rgba(10,16,30,.85);backdrop-filter:blur(8px);position:sticky;top:0;z-index:5}
.brand{font-weight:800;letter-spacing:.6px;font-size:18px;display:flex;align-items:center;gap:8px}
.brand .dot{width:10px;height:10px;border-radius:50%;background:var(--accent);box-shadow:0 0 12px var(--accent)}
.tagline{color:var(--muted);font-size:12px;margin-left:auto}
main{max-width:1180px;margin:0 auto;padding:26px 20px 60px}
.hero h1{margin:0 0 8px;font-size:28px;letter-spacing:.5px}
.hero p{margin:0;color:var(--muted);font-size:14px;line-height:1.7}
.steps{display:flex;gap:10px;margin:16px 0 6px;flex-wrap:wrap}
.step{font-size:12px;color:#cfe3ff;background:rgba(94,234,212,.08);border:1px solid rgba(94,234,212,.25);
  border-radius:999px;padding:5px 12px}
.step b{color:var(--accent)}
.setup{display:flex;gap:14px;flex-wrap:wrap;align-items:flex-end;margin:22px 0 6px;padding:14px 16px;
  background:var(--panel);border:1px solid var(--line);border-radius:14px}
.setup label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:var(--muted)}
.setup select,.setup input{background:var(--panel2);color:var(--text);border:1px solid var(--line);
  border-radius:9px;padding:8px 10px;font-size:13px;min-width:120px}
.setup select{min-width:360px;max-width:100%}
.setup .note{font-size:11px;color:var(--muted);margin-left:auto;max-width:340px;line-height:1.6}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:16px;margin-top:16px}
.card{background:linear-gradient(180deg,rgba(22,32,54,.95),rgba(14,21,36,.95));border:1px solid var(--line);
  border-radius:16px;padding:18px;display:flex;flex-direction:column;gap:10px;position:relative;overflow:hidden;
  transition:.2s;cursor:pointer}
.card:hover{border-color:var(--accent);transform:translateY(-2px);box-shadow:0 10px 30px rgba(0,0,0,.35)}
.card:before{content:"";position:absolute;inset:0 0 auto 0;height:3px;background:linear-gradient(90deg,var(--accent),#38bdf8)}
.card h2{margin:0;font-size:21px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.region{font-size:11px;color:#a5f3e5;background:rgba(94,234,212,.12);border:1px solid rgba(94,234,212,.3);
  border-radius:999px;padding:2px 8px;font-weight:600}
.pill{font-size:11px;color:#fcd34d;background:rgba(251,191,36,.1);border:1px solid rgba(251,191,36,.35);
  border-radius:999px;padding:2px 8px}
.summary{font-size:12.5px;color:#c3d3ee;line-height:1.7;margin:0}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{font-size:11px;color:#bcd0f0;background:rgba(148,163,184,.1);border:1px solid rgba(148,163,184,.25);
  border-radius:8px;padding:3px 8px}
.chip b{color:var(--accent)}
.fans{font-size:11.5px;color:var(--muted);line-height:1.6}
.enter{margin-top:auto;display:flex;align-items:center;justify-content:space-between;gap:10px;
  background:linear-gradient(135deg,#0d9488,#0284c7);border-radius:10px;padding:10px 14px;font-weight:800;
  color:#fff;font-size:14px;border:0;cursor:pointer;width:100%}
.enter:hover{filter:brightness(1.1)}
.enter small{font-weight:500;opacity:.85;font-size:11px}
.sessions{margin-top:28px;background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px 16px}
.sessions h3{margin:0 0 8px;font-size:14px;color:#dbe7ff}
.sessions ul{margin:0;padding-left:18px;font-size:12.5px;line-height:1.9;color:#bcd0f0}
.sessions a{color:var(--accent)}
.empty{color:var(--muted);font-size:12.5px}
footer{margin-top:26px;color:#6f82a6;font-size:11.5px;line-height:1.8}
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span>MAHJONG AI · 智能眼镜实时分析大屏</div>
  <div class="tagline">先选玩法 → 再进入模拟智能眼镜 HUD</div>
</header>
<main>
  <section class="hero">
    <h1>选择麻将玩法，进入智能眼镜模拟</h1>
    <p>玩法决定牌池（136 / 112 张）、规则校验与记牌器口径。选好玩法与视频片段后，将进入第一视角的眼镜 HUD：
      自动识别本家手牌与桌面可见牌，给出记牌器、向听/进张/推荐打牌与暗牌概率推断。
      自动识别可能漏检或误判，可用【录入】修正或作为兜底。</p>
    <div class="steps">
      <span class="step"><b>①</b> 选择麻将玩法</span>
      <span class="step"><b>②</b> 选择视频与片段</span>
      <span class="step"><b>③</b> 进入眼镜 HUD（记牌器 / 手牌 / 危险牌）</span>
    </div>
  </section>

  <section class="setup">
    <label>选择视频（data/uploads/）<select id="video"></select></label>
    <label>起始时间（秒）<input id="start" type="number" min="0" value="0" step="1"></label>
    <label>片段长度（秒）<input id="len" type="number" min="30" max="7200" value="300" step="30"></label>
    <div class="note">默认从 00:00 开始看 5 分钟（第一局）。长视频可以调整起始时间跳到你想要分析的局。</div>
  </section>

  <section class="cards" id="cards"></section>

  <section class="sessions">
    <h3>进行中的会话</h3>
    __SESSIONS__
  </section>

  <footer>
    说明：自动识别由本地 ONNX 视觉模型完成（本家手牌检测 + 单张分类复核），桌面牌由“牌桌记忆”持续跟踪：
    谁打的不看画面位置，按轮转规则判定（庄家先出、逆时针，吃碰后从吃碰的人继续），拿不准的标“待确认”让你点一下；
    你改过一张，后面的自动重排。被手遮挡、倾斜或过小的牌会漏检；暗牌推断为均匀先验概率基线，仅作参考。
    规则来自本地规则知识库（SQLite）。
  </footer>
</main>
<script>
(function(){
  "use strict";
  var RULESETS = __RULESETS__;
  var VIDEOS = __VIDEOS__;
  var videoSel = document.getElementById('video');
  var startInput = document.getElementById('start');
  var lenInput = document.getElementById('len');
  var cardsEl = document.getElementById('cards');

  if (!VIDEOS.length) {
    videoSel.innerHTML = '<option value="">（data/uploads/ 下暂无视频，请先上传或复制）</option>';
  } else {
    videoSel.innerHTML = VIDEOS.map(function(v){ return '<option value="' + esc(v) + '">' + esc(v) + '</option>'; }).join('');
  }

  function esc(s){
    return String(s == null ? '' : s).replace(/[&<>"']/g, function(c){
      return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];
    });
  }
  function enter(ruleId){
    var video = videoSel.value;
    if (!video) { alert('请先把视频放到 data/uploads/ 或在上方选择视频'); return; }
    var start = Math.max(0, Number(startInput.value) || 0);
    var len = Math.max(30, Number(lenInput.value) || 300);
    var url = '/glasses?rule=' + encodeURIComponent(ruleId) + '&video=' + encodeURIComponent(video) +
      '&start=' + start.toFixed(1) + '&end=' + (start + len).toFixed(1) + '&autoplay=1';
    window.location.href = url;
  }
  cardsEl.innerHTML = RULESETS.map(function(r){
    return '<div class="card" data-rule="' + esc(r.id) + '">' +
      '<h2>' + esc(r.short_name) + ' <span class="region">' + esc(r.region || r.family || '') + '</span>' +
        '<span class="pill">' + esc(r.tile_count) + ' 张 · ' + esc(r.tile_set) + '</span></h2>' +
      '<p class="summary">' + esc(r.summary) + '</p>' +
      '<div class="chips">' +
        '<span class="chip">规则 <b>' + r.rule_items + '</b> 条</span>' +
        '<span class="chip">番种 <b>' + r.fan_types + '</b> 个</span>' +
        '<span class="chip">待确认 <b>' + r.open_questions + '</b> 项</span>' +
        '<span class="chip">' + esc(r.status_label || '资料已整理') + '</span>' +
      '</div>' +
      '<div class="fans">核心番种：' + esc((r.core_fans || []).join('、')) + '</div>' +
      '<button class="enter" type="button">进入智能眼镜模拟 <small>' + esc(r.short_name) + ' →</small></button>' +
    '</div>';
  }).join('');
  Array.prototype.forEach.call(cardsEl.querySelectorAll('.card'), function(card){
    card.addEventListener('click', function(){ enter(card.getAttribute('data-rule')); });
  });
})();
</script>
</body>
</html>
"""


from .glasses_css import hud_css  # noqa: F401
from .glasses_js import (
    hud_js_core, hud_js_unowned, hud_js_learn,
    hud_js_overlay, hud_js_diag, hud_js_poll,
)


_HUD_HTML_HEAD = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>智能眼镜模拟 · Mahjong AI</title>
"""


_HUD_HTML_BODY = r"""</head>
<body>
<div class="topbar">
  <div class="brand"><span class="dot"></span>MAHJONG AI · 智能眼镜模拟</div>
  <span id="rule-badge" class="badge rule">玩法加载中…</span>
  <span id="mode-badge" class="badge playing">自动识别 · 本地 ONNX 视觉模型</span>
  <span id="video-name" class="vname"></span>
  <div class="clock"><b id="t-now">00:00</b> / <span id="t-end">00:00</span></div>
  <button id="btn-rivers" title="显示或隐藏按玩家方位排列的出牌记录">记牌方位</button>
  <button id="btn-hud-detail" title="展开/收起 本家手牌与规则详情">本家手牌/规则详情</button>
  <button id="btn-learn" class="warn" title="识别到牌自动暂停，点画面上的框直接纠正并写入学习库">🎓 学习模式：关</button>
  <button id="btn-table-overlay" title="在画面上直接标出打出的牌（框+牌名）。被手挡住/已离开画面的牌只计入左侧“未归属”列表，画面中只框当前可见的牌">🁢 桌面牌名：开</button>
  <button id="btn-diag" class="warn" title="识别诊断：显示 det_id/track_id、分类 Top3、运动状态、归属依据与事件编号；只旁路记录，不改识别结果">🔍 识别诊断：关</button>
  <button id="btn-entry" class="warn">✎ 录入 / 纠错</button>
  <button id="btn-quickbar" class="warn" title="显示/隐藏快速记牌条">⌨ 记牌条：关</button>
  <button id="btn-pending" title="待确认归属：点击展开待确认归属快捷处理条">待确认 <span id="pending-count">0</span></button>
  <button id="btn-owner" title="归属（谁打的）功能：默认关闭，只显示牌名；点此可手动开启">归属：关</button>
  <label class="ck" title="自动忽略误检（和以前忽略过的筹码/牌背长得像的就不算牌）"><input type="checkbox" id="auto-ignore-toggle" checked> 自动忽略</label>
  <label class="ck" title="显示/隐藏 HUD 面板（记牌器/详情/快速记牌条）"><input type="checkbox" id="panel-toggle" checked> 面板</label>
  <button id="btn-fullscreen" title="全屏显示（F 键切换，Esc 退出）">⛶ 全屏</button>
  <button id="btn-ui-demo" title="预览待做排版（模拟数据）" aria-label="预览待做排版（模拟数据）">预览排版</button>
  <a class="btn" href="/">⟵ 玩法</a>
</div>

<div class="stage" id="stage">
  <img id="screen" alt="第一视角画面">
  <div id="draw-layer"></div>
  <div id="table-overlay"></div>
  <div id="recog-layer"></div>
  <div id="diag-layer"></div>
  <div id="diag-panel"></div>
  <button type="button" id="diag-panel-toggle" title="显示/隐藏诊断详情">诊断面板</button>
  <div id="player-rivers" class="player-rivers"></div>
  <div class="corner tl"></div><div class="corner tr"></div><div class="corner bl"></div><div class="corner br"></div>
  <div class="edge-ticks left"></div><div class="edge-ticks right"></div>
  <div class="learn-tip hidden" id="learn-tip">学习模式：拖拽画框标注漏掉/框错的牌，点框可纠正
    <label title="默认隐藏手牌框，优先显示公共区域（桌面/牌河）的牌"><input type="checkbox" id="learn-hand-toggle"> 显示手牌框</label>
  </div>
  <div class="hud-layer" id="hud-layer">
    <!-- AR HUD v2 · 6 大浮动模块 -->
    <div class="hud-card" id="hud-status-pill" title="AI 识别状态">
      <div class="status-line">
        <span class="status-dot off" id="hud-status-dot"></span>
        <span class="status-text" id="hud-status-text">AI · 等待识别</span>
        <span class="status-icons" aria-hidden="true">
          <svg viewBox="0 0 16 12" fill="none" stroke="#7dd3fc" stroke-width="1.4" stroke-linecap="round"><path d="M1.5 9.5v1.5M5 7.5v3.5M8.5 5.5v5.5M12 3.5v7.5"/></svg>
          <span class="battery ok" id="hud-battery"><i></i></span>
        </span>
      </div>
      <div class="status-sub" id="hud-status-sub">眼镜视角 · 智能麻将 · 等待开局 | HUD v2</div>
    </div>

    <div class="hud-card" id="hud-top-alert">
      <div class="alert-title" id="hud-alert-title">等待开局 · 监测牌面中</div>
      <div class="alert-tags" id="hud-alert-tags"></div>
      <div class="alert-predict">预测牌型：<span id="hud-alert-predict-val"><span class="hud-todo" title="待后端接入对手牌型预测；当前仅保留排版占位">待做（对手牌型预测未接入）</span></span></div>
    </div>

    <div class="hud-card" id="hud-unowned-river" style="display:none" title="归属显示已关闭：桌面打出的牌只显示牌名，按时间顺序统一显示在这里">
      <div class="un-owned-head"><span class="card-title">未归属 · 已识别出牌</span><span class="un-owned-cnt" id="hud-unowned-count">0 张</span><span class="un-owned-tip">归属已关 · 只显示牌名</span></div>
      <div class="un-owned-tiles" id="hud-unowned-tiles"><span class="muted">等待识别桌面打出的牌…</span></div>
    </div>

    <div class="hud-card" id="hud-pool-card" title="记牌器 · 剩余张数 = 总张数 − 已见牌（点击展开完整记牌器）">
      <div class="card-head">
        <span class="card-title">剩余牌池</span>
        <span class="card-sub">记牌器</span>
        <button type="button" id="hud-pool-expand" class="mini" title="展开完整 34 张记牌器">展开</button>
      </div>
      <div class="pool-sub">记牌器 · 剩余张数 = 总张数 − 已见牌</div>
      <div class="pool-summary" id="hud-pool-summary">万 — | 条 — | 筒 — | 字 —</div>
      <div class="pool-zi" id="hud-pool-zi"><span class="muted">字牌：—</span></div>
    </div>

    <aside class="hud-card side-card" id="hud-left-card">
      <span class="crosshair" aria-hidden="true"></span>
      <div class="side-head"><span class="side-name" id="hud-left-name">上家</span><span class="side-count" id="hud-left-count">已出 0 张</span></div>
      <div class="side-label">已打</div>
      <div class="side-river" id="hud-left-river"><span class="muted">暂无出牌</span></div>
      <div class="side-melds" id="hud-left-melds"></div>
      <div class="side-hint" id="hud-left-hint" style="display:none"></div>
      <div class="todo-row"><span class="todo-k">预测牌型：</span><span class="todo-val" id="hud-left-shape"><span class="hud-todo" title="待后端接入：上家牌型预测">待做</span></span></div>
      <div class="todo-row"><span class="todo-k">可能需要：</span><span class="todo-val" id="hud-left-need"><span class="hud-todo" title="待后端接入：上家可能需要牌">待做</span></span></div>
    </aside>

    <aside class="hud-card side-card" id="hud-right-card">
      <span class="crosshair" aria-hidden="true"></span>
      <div class="side-head"><span class="side-name" id="hud-right-name">下家</span><span class="side-count" id="hud-right-count">已出 0 张</span></div>
      <div class="side-label">已打</div>
      <div class="side-river" id="hud-right-river"><span class="muted">暂无出牌</span></div>
      <div class="side-melds" id="hud-right-melds"></div>
      <div class="side-hint" id="hud-right-hint" style="display:none"></div>
      <div class="todo-row"><span class="todo-k">预测牌型：</span><span class="todo-val" id="hud-right-shape"><span class="hud-todo" title="待后端接入：下家牌型预测">待做</span></span></div>
      <div class="todo-row"><span class="todo-k">可能需要：</span><span class="todo-val" id="hud-right-need"><span class="hud-todo" title="待后端接入：下家可能需要牌">待做</span></span></div>
    </aside>

    <section class="hud-card" id="hud-bottom-strategy">
      <div class="strategy-head">
        <span class="card-title">本家最优策略 · 综合收益最高</span>
        <span class="strategy-sub" id="hud-strategy-sub">当前处于等待手牌 / 向听分析状态</span>
        <span class="strategy-badges">
          <button type="button" class="mini" id="hud-strategy-checks" title="查看规则检查明细">规则检查 —</button>
          <button type="button" class="mini" id="btn-strategy-detail" title="展开本家手牌 / 规则详情">手牌/详情 ▾</button>
        </span>
      </div>
      <div class="strategy-predict">预测牌型：<span id="hud-strategy-predict-val"><span class="hud-todo" title="待后端接入：番种与收益预测；当前仅保留排版占位">待做（番种与收益预测未接入）</span></span></div>
      <div class="strategy-row">
        <div class="strategy-rec" id="hud-strategy-rec"><span class="muted">推荐待留：识别手牌后自动计算</span></div>
        <div class="strategy-risk" id="hud-strategy-risk">
          <span class="risk-pill safe" title="安全打：暂无精确点炮风险计算"><span class="risk-k">安全打：</span><span class="hud-todo" title="待后端接入：精确安全打 / 点炮风险计算">待做</span></span>
          <span class="risk-pill danger" title="慎打 · 点炮风险：暂无精确点炮风险计算"><span class="risk-k">慎打 · 点炮风险：</span><span class="hud-todo" title="待后端接入：精确安全打 / 点炮风险计算">待做</span></span>
        </div>
      </div>
      <div class="hand-strip" id="hand-strip"></div>
    </section>

    <div class="toast" id="latest-event">等待开局…</div>
    <div id="hud-todo-demo-banner" class="hud-demo-banner hidden">演示排版模式（模拟数据）</div>

    <aside class="panel" id="counter-panel">
      <div class="panel-title"><span>剩余牌池 · 记牌器 <span id="counter-sub">剩余张数 = 总张数 − 已见牌</span></span><button type="button" id="hud-pool-close" class="mini" title="收起完整记牌器">收起</button></div>
      <div id="counter-groups"><div class="muted">正在加载…</div></div>
    </aside>

    <aside class="panel" id="hud-panel">
      <div class="panel-title hud-drag" id="hud-drag" title="拖动标题栏移动面板；右下角可拉伸大小">
        <span>眼镜提示 <span id="phase-chip">等待开局</span></span>
        <span class="hud-tools">
          <button type="button" id="hud-panel-close" title="收起详情面板">✕</button>
          <input type="range" id="hud-alpha" min="10" max="95" value="55" title="面板透明度（越小越透明，越能看到后面的牌）">
          <button type="button" id="hud-reset" title="恢复面板默认位置/大小/透明度">↺</button>
        </span>
      </div>
      <div class="phase-banner waiting" id="phase-banner"><b>等待开局</b>当前时间点还没有录入牌面事件</div>
      <div class="sec">
        <div class="sec-t">本家手牌（自动识别 / 手动修正）</div>
        <div class="hand-row" id="own-hand"><span class="muted">等待自动识别…</span></div>
      </div>
      <div class="sec" id="checks-sec">
        <div class="sec-t">规则校验（静态检查）</div>
        <div id="checks"><span class="muted">识别/录入手牌后显示</span></div>
      </div>
      <div class="sec">
        <div class="sec-t">手牌分析（向听 / 进张 / 推荐打牌）</div>
        <div id="hand-analysis"><span class="muted">识别到 13/14 张手牌后自动分析</span></div>
      </div>
      <div class="sec">
        <div class="sec-t">暗牌推断（概率基线）</div>
        <div id="hidden-inference"><span class="muted">根据未见牌池推断暗牌可能是什么</span></div>
      </div>
      <div class="sec">
        <div class="sec-t" id="opponents-title">对手出牌与推演（你标记的 + 自动识别按轮转判定的）</div>
        <div id="opponents"><span class="muted">暂无识别结果</span></div>
      </div>
      <div class="sec">
        <div class="sec-t" id="marked-title">牌河 · 谁打了什么（同一张牌只算一次）</div>
        <div id="marked-events"><span class="muted">还没有人出牌。第一张牌上桌后会请你点一下是谁打的，之后按逆时针轮转自动归属</span></div>
      </div>
      <div class="sec">
        <div class="sec-t">分析提示</div>
        <ul id="notes"><li>正在加载…</li></ul>
      </div>
    </aside>

  </div>

  <div class="quick-bar hidden" id="quick-bar">
    <div class="qb-head">
      <span class="qb-title">快速记牌</span>
      <span class="qb-players" id="qb-players"></span>
      <button type="button" id="qb-undo" class="mini" title="撤销最近一条标记">撤销上一条</button>
      <span class="qb-msg" id="qb-msg">点牌面记录当前玩家出牌，自动轮到下家</span>
    </div>
    <div class="qb-pad" id="qb-pad"></div>
  </div>
  <div class="suggest-bar hidden" id="suggest-bar"></div>
</div>

<footer class="controls">
  <button id="btn-play" class="primary">▶ 播放</button>
  <button id="btn-back" title="后退 5 秒">-5s</button>
  <button id="btn-fwd" title="前进 5 秒">+5s</button>
  <input id="seek" type="range" min="0" max="1000" value="0" step="1">
  <select id="speed" title="播放速度">
    <option value="0.5">0.5×</option><option value="1" selected>1.0×</option>
    <option value="2">2.0×</option><option value="4">4.0×</option>
  </select>
  <button id="btn-range" title="输入视频时间范围并复制问题定位信息">区间</button>
  <button id="btn-fullscreen-foot" title="全屏观看（隐藏顶栏/播控条；F 键切换，Esc 退出）">⛶ 全屏</button>
  <label class="ck"><input type="checkbox" id="hud-toggle" checked> HUD</label>
</footer>
<button id="btn-exit-immersive" type="button" title="退出全屏（Esc）">⤢ 退出全屏</button>
<button id="btn-owner-float" type="button" title="归属（谁打的）功能：默认关闭，只显示牌名；点此可手动开启">归属：关</button>

<div class="range-box hidden" id="range-box">
  <div class="range-head"><b>问题片段定位</b><button type="button" id="range-close" class="mini">收起</button></div>
  <div class="range-fields">
    <label>开始 <input id="range-start" type="text" inputmode="decimal" placeholder="00:01:08.250"></label>
    <label>结束 <input id="range-end" type="text" inputmode="decimal" placeholder="00:01:10.500"></label>
  </div>
  <input id="range-note" type="text" placeholder="问题描述，例如：七筒漏识、把下家判成我">
  <div class="range-actions"><button type="button" id="range-go" class="primary">定位并应用区间</button>
    <button type="button" id="range-copy">复制问题位置</button></div>
  <div id="range-msg" class="hint">格式 HH:MM:SS.mmm，也可输入秒数；时间按原视频时间轴。显示毫秒，实际精度受视频帧率限制。</div>
</div>
<div class="drawer hidden" id="entry-drawer">
  <div class="drawer-inner">
    <div class="drawer-head">标记与纠错 · 当前视频时间 <b id="entry-time">00:00</b>
      <span class="muted" style="font-weight:400">打开后视频已暂停；关闭后点播放继续；标记与纠正自动记住</span>
      <button id="btn-close-entry">✕ 关闭</button></div>
    <div class="tabs">
      <button class="tab active" id="tab-btn-mark" data-tab="mark">⚡ 顺序标记（按顺序点牌，谁打的/数量以此为准）</button>
      <button class="tab" id="tab-btn-correct" data-tab="correct">✏ 纠错识别（手牌 / 桌面牌改名·归属·删除）</button>
    </div>

    <section class="tabpane" id="pane-mark">
      <div class="box">
        <div class="box-t">1. 谁的动作（出牌后自动轮到下家；吃/碰/明杠后自动轮到该玩家再出牌）</div>
        <div class="chips" id="q-player-chips"></div>
      </div>
      <div class="box">
        <div class="box-t">2. 动作（出牌 / 吃 / 碰 / 杠 / 胡 可单独标记）</div>
        <div class="chips" id="q-action-chips"></div>
        <div class="row" id="q-from-row" style="margin-top:6px">
          <label class="ck">来源玩家</label>
          <select id="q-from"></select>
          <span class="muted" id="q-hint">点下面牌面立即记录；吃需要依次点三张牌</span>
        </div>
      </div>
      <div class="box">
        <div class="box-t">3. 点牌记录（<span id="q-current-label"></span>）</div>
        <div id="q-tile-pad" class="tile-pad"></div>
        <div class="row" style="margin-top:6px">
          <span class="muted" id="q-selected"></span>
          <button id="q-clear-sel" style="display:none">清除选择</button>
          <span id="entry-msg"></span>
        </div>
      </div>
      <div class="box">
        <div class="box-t">已标记记录（按顺序；单条可删除，删除会同步学习库）</div>
        <div class="row" style="margin-bottom:6px">
          <button id="btn-undo">撤销最近一条</button>
          <button id="btn-marks-dedupe" title="同一个人 1 秒内重复记了同一张牌的（重复点击造成），一键删掉后一条">删除重复标记</button>
          <button id="btn-marks-clear" class="danger" title="删除本视频的全部标记（旧版本自动归属出错时记下的那些）。桌面牌的改名/忽略纠正不受影响">清空全部标记</button>
        </div>
        <div id="q-event-list" class="q-list"><span class="muted">暂无标记</span></div>
      </div>
    </section>

    <section class="tabpane hidden" id="pane-correct">
      <div class="pane-grid">
        <div class="box">
          <div class="box-t">本家手牌纠错（空格分隔，只填你能看清的手牌）</div>
          <div class="row">
            <input id="hand-input" type="text" placeholder="例如：1万 2万 3万 4万 5万 6万 7万 8万 9万 1筒 2筒 3筒 东风">
            <button id="btn-save-hand" class="primary">保存手牌</button>
            <button id="btn-clear-hand">清空</button>
          </div>
          <div class="row" style="margin-top:6px">
            <label class="ck"><input type="checkbox" id="hand-remember" checked> 记住这次纠正（写入学习库）</label>
          </div>
          <div class="hint">保存后仅在当前时间前后约 3 秒内用手动结果覆盖自动识别（不会把整段视频的手牌都锁成这一组；之后仍按出牌/摸牌/吃碰杠更新）；勾选“记住这次纠正”会写入本视频学习库，以后同一时段自动按正确手牌显示；改错的牌面裁剪图会作为样本帮助后续帧纠错。点“清空”恢复自动识别。</div>
        </div>
        <div class="box">
          <div class="box-t">桌面牌纠错（认错的牌改牌名/归属；已纠正的点“撤销纠正”真正删除记录，未纠正的误检点“忽略此牌”）</div>
          <div id="table-corr-list" class="corr-list"><span class="muted">当前画面暂无自动识别的桌面牌（可先播放/暂停到有牌的画面，再点【录入】）</span></div>
          <div class="row" style="margin-top:8px">
            <button id="btn-save-table-corr" class="primary">保存桌面牌纠错并学习</button>
            <button id="btn-delete-all-table" class="danger" title="把本帧自动识别到的桌面牌全部忽略（写入忽略记录，本帧及随后数秒不再显示）">本帧全部忽略</button>
            <span id="corr-msg"></span>
          </div>
          <div class="row" style="margin-top:8px">
            <span class="muted" title="你点过“忽略”的误检（筹码、牌背…）会记住样子；以后长得像的检测直接忽略，不用反复点">自动忽略误检：顶部工具栏可开关（和以前忽略过的筹码/牌背长得像的就不算牌）</span>
            <span id="auto-ignore-info" class="muted"></span>
          </div>
          <div class="row" style="margin-top:8px">
            <label class="ck" title="手动开启后：仅当当前时段附近（±5 秒）有已保存的识别记录时回放，其余时段照常实时识别并继续保存">
              <input type="checkbox" id="saved-mode-toggle"> 使用已保存的识别结果（仅保存记录附近时段回放，其余实时识别）
            </label>
            <button id="btn-saved-clear" class="danger" title="删除本视频已保存的识别事件与手牌快照，之后重新实时识别">清空保存的识别结果</button>
            <span id="saved-mode-info" class="muted"></span>
          </div>
          <div class="hint">桌面牌是谁打的不用逐张改：改了某一张（或标记里删掉一条），后面的牌会按逆时针轮转自动重排。<b>“忽略此牌”</b>让这张误检不再显示，并把它的样子记进学习库，以后类似的误检会自动忽略；<b>“撤销纠正”</b>真正删除那条纠正记录、恢复自动识别。改牌名/归属后点“保存桌面牌纠错并学习”即写入学习库。如果以前反复纠正、积累了很多脏记录，用下方“已保存的纠正记录”逐条撤销或按类型清空。</div>
        </div>
      </div>
      <div class="box corr-manage">
        <div class="box-t">已保存的纠正记录（本视频所有纠正；撤销后不再应用，可清除反复纠正造成的脏数据）</div>
        <div class="cm-list" id="cm-list"><span class="cm-empty">加载中…</span></div>
        <div class="row" style="margin-top:6px">
          <button id="btn-cm-refresh">刷新列表</button>
          <button id="btn-cm-clear-table" class="danger">清空桌面牌纠正</button>
          <button id="btn-cm-clear-all" class="danger">清空全部纠正</button>
          <button id="btn-cm-purge-legacy" class="danger" title="旧版（v1）纠正/忽略/标记已停用，不再自动套用；这里可先备份数据库再清理掉">清理旧版数据</button>
          <span id="cm-msg" style="font-size:11px;color:#fcd34d"></span>
        </div>
        <div class="hint">纠正只作用于当前帧真实检测到的牌，不会凭空补出“幽灵牌”（牌桌上没牌时不再显示旧纠正）。如果你之前反复纠正同一张牌积累了多条记录，可在上面逐条撤销，或按类型清空。清空后立即生效，不影响本视频的“顺序标记”。</div>
      </div>
      <div class="box corr-manage">
        <div class="box-t">我教过的牌（学习模式拖拽框选的标注；可逐条撤销，不影响其他数据）</div>
        <div class="cm-list" id="ann-list"><span class="cm-empty">加载中…</span></div>
        <div class="row" style="margin-top:6px">
          <button id="btn-ann-refresh">刷新列表</button>
          <span id="ann-msg" style="font-size:11px;color:#fcd34d"></span>
        </div>
        <div class="hint">学习模式里在画面上拖拽画框（框住模型漏掉或框错的牌）即可标注牌名/归属/不是牌；标注按“分类模型概率特征”相似度在后续帧复核，只改牌名和“是不是牌”，不改“谁打的”。</div>
      </div>
    </section>
  </div>
</div>

<div class="learn-card hidden" id="learn-card">
  <h4 id="lc-title">纠正识别结果</h4>
  <div class="lc-row"><label>牌名</label><select id="lc-tile"></select></div>
  <div class="lc-row"><label>归属</label><select id="lc-zone"></select></div>
  <div class="lc-row" id="lc-context-row"><label>情形</label><select id="lc-context">
    <option value="normal">正常</option><option value="collision">碰撞后</option>
    <option value="tilted">斜牌</option><option value="occluded">被遮挡</option>
  </select></div>
  <div class="lc-row" id="lc-new-row" style="display:none"><label>新牌</label>
    <label class="ck" style="white-space:normal"><input type="checkbox" id="lc-new" checked> 新打的牌（框与旧牌重叠也不覆盖旧牌）</label>
  </div>
  <div class="lc-btns">
    <button type="button" id="lc-save" class="primary">更正并记住</button>
    <button type="button" id="lc-delete" class="danger">忽略误检</button>
    <button type="button" id="lc-cancel">取消</button>
  </div>
  <div class="lc-msg" id="lc-msg"></div>
</div>

"""


_HUD_HTML_TAIL = r"""</body>
</html>
"""


_GLASSES = (
    _HUD_HTML_HEAD +
    hud_css +
    _HUD_HTML_BODY +
    hud_js_core +
    hud_js_unowned +
    hud_js_learn +
    hud_js_overlay +
    hud_js_diag +
    hud_js_poll +
    _HUD_HTML_TAIL
)
