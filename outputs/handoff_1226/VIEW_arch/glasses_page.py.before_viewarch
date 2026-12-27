# -*- coding: utf-8 -*-
"""智能眼镜模拟的 HTML 页面：玩法选择首页 + 全屏眼镜 HUD。

- ``render_landing_page``：先选麻将玩法（海南 / 齐齐哈尔…），再选视频与片段，进入眼镜模拟；
- ``render_glasses_page``：第一视角视频 + 智能眼镜风格 HUD（记牌器、本家手牌、规则校验、
  对手危险牌、最新动作），并带“录入”抽屉用于把当前画面里的手牌/出牌同步进 HUD。
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# 玩法选择首页
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# 智能眼镜 HUD 页面
# ---------------------------------------------------------------------------

_GLASSES = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>智能眼镜模拟 · Mahjong AI</title>
<style>
:root{--bg:#05080f;--panel:rgba(10,16,30,.78);--panel-solid:#0d1526;--line:rgba(94,234,212,.22);
  --text:#eaf3ff;--muted:#93a7c9;--accent:#5eead4;--accent2:#fbbf24;--danger:#fb7185;--ok:#34d399}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);
  font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",system-ui,sans-serif;overflow:hidden}
button,select,input{font-family:inherit}
.topbar{position:fixed;inset:0 0 auto 0;height:48px;display:flex;align-items:center;gap:10px;padding:0 14px;
  background:linear-gradient(180deg,rgba(5,8,15,.96),rgba(5,8,15,.55));z-index:30;font-size:12px}
.brand{font-weight:800;font-size:14px;letter-spacing:.6px;display:flex;align-items:center;gap:7px;white-space:nowrap}
.brand .dot{width:8px;height:8px;border-radius:50%;background:var(--accent);box-shadow:0 0 10px var(--accent)}
.badge{font-size:11px;padding:3px 9px;border-radius:999px;border:1px solid transparent;white-space:nowrap}
.badge.rule{background:rgba(94,234,212,.12);color:#99f6e4;border-color:rgba(94,234,212,.35);font-weight:700}
.badge.sync{background:rgba(251,191,36,.12);color:#fcd34d;border-color:rgba(251,191,36,.35)}
.badge.playing{background:rgba(52,211,153,.14);color:#6ee7b7;border-color:rgba(52,211,153,.4)}
.vname{color:var(--muted);font-size:11px;max-width:24vw;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.clock{margin-left:auto;font-variant-numeric:tabular-nums;font-size:13px;color:#dbe7ff;white-space:nowrap}
.clock b{color:var(--accent)}
.stage{position:fixed;inset:48px 0 56px 0;background:#000;overflow:hidden}
.stage img{width:100%;height:100%;object-fit:contain;display:block;background:#000}
.corner{position:absolute;width:26px;height:26px;border:2px solid rgba(94,234,212,.65);pointer-events:none;z-index:12}
.corner.tl{left:10px;top:10px;border-right:0;border-bottom:0}
.corner.tr{right:10px;top:10px;border-left:0;border-bottom:0}
.corner.bl{left:10px;bottom:10px;border-right:0;border-top:0}
.corner.br{right:10px;bottom:10px;border-left:0;border-top:0}
.hud-layer{position:absolute;inset:0;pointer-events:none;z-index:15}
/* 学习模式：识别框叠加层 */
#recog-layer{position:absolute;inset:0;pointer-events:none;z-index:14}
/* 普通模式桌面牌名叠加层：只框当前画面可见的已确认桌面牌，pointer-events:none 不挡点击；
   学习模式开启时清空让位给可交互识别框，避免两套框重叠 */
#table-overlay{position:absolute;inset:0;pointer-events:none;z-index:11}
.tbox{position:absolute;box-sizing:border-box;border:1.5px solid #5eead4;border-radius:4px;
  background:rgba(94,234,212,.05);pointer-events:none}
.tbox .tname{position:absolute;left:50%;transform:translateX(-50%);bottom:-17px;white-space:nowrap;
  font-size:12px;font-weight:500;padding:0 5px;border-radius:3px;background:rgba(4,35,31,.85);
  color:#d7f9f1;line-height:1.5;pointer-events:none}
.tbox.meld{border-style:dashed;border-color:#94a3b8;background:rgba(148,163,184,.05)}
.tbox.meld .tname{background:rgba(30,41,59,.85);color:#cbd5e1}
.recog-box{position:absolute;pointer-events:auto;cursor:pointer;border:2px solid var(--accent);
  border-radius:5px;background:rgba(94,234,212,.08);transition:background .15s,border-color .15s}
.recog-box:hover{background:rgba(94,234,212,.28);border-color:#fff}
.recog-box.uncertain{border-style:dashed;border-color:#94a3b8;background:rgba(148,163,184,.10)}
.recog-box.uncertain:hover{background:rgba(148,163,184,.24);border-color:#cbd5e1}
.recog-box.uncertain .lbl{background:#64748b;color:#f1f5f9}
.recog-box.hand{border-color:var(--accent2);background:rgba(251,191,36,.08)}
.recog-box.hand:hover{background:rgba(251,191,36,.3)}
.recog-box.corrected{border-color:var(--ok);background:rgba(52,211,153,.14)}
.recog-box .lbl{position:absolute;left:-2px;top:-17px;white-space:nowrap;font-size:11px;font-weight:800;
  padding:1px 5px;border-radius:4px;background:var(--accent);color:#04231f;line-height:1.4}
.recog-box.hand .lbl{background:var(--accent2);color:#3b2600}
.recog-box.corrected .lbl{background:var(--ok);color:#04231f}
.recog-box .lbl small{font-weight:500;opacity:.8}
.learn-tip{position:absolute;left:50%;top:8px;transform:translateX(-50%);z-index:16;pointer-events:auto;
  background:rgba(5,10,20,.88);border:1px solid var(--accent);border-radius:8px;padding:5px 12px;
  font-size:12px;color:#d7f9f1;box-shadow:0 4px 18px rgba(0,0,0,.4);white-space:nowrap}
.learn-tip label{display:inline-flex;align-items:center;gap:4px;margin-left:10px;cursor:pointer;font-size:11px;color:#bae6fd}
.learn-tip input{vertical-align:middle}
.learn-tip.hidden{display:none}
.learn-card{position:fixed;z-index:60;width:250px;background:var(--panel-solid);border:1px solid var(--accent);
  border-radius:10px;padding:10px 12px;box-shadow:0 12px 40px rgba(0,0,0,.6);font-size:12px}
.learn-card.hidden{display:none}
.learn-card h4{margin:0 0 7px;font-size:13px;color:#d7f9f1}
.learn-card .lc-row{display:flex;align-items:center;gap:6px;margin:5px 0}
.learn-card .lc-row label{width:44px;color:var(--muted);font-size:11px;flex:0 0 44px}
.learn-card select{flex:1;min-width:0}
.learn-card .lc-btns{display:flex;gap:6px;margin-top:9px;flex-wrap:wrap}
.learn-card .lc-btns button{flex:1;justify-content:center}
.learn-card .lc-msg{font-size:11px;color:#fcd34d;margin-top:6px;min-height:14px}
/* 学习模式拖拽画框（框住模型漏掉/框错的牌） */
#draw-layer{position:absolute;inset:0;pointer-events:none;z-index:13}
body.learn-mode #draw-layer{pointer-events:auto;cursor:crosshair}
/* 学习模式：只让左下角记牌器不拦截点击（它实际渲染宽度会超出 210px，盖住左侧手牌框）；
   眼镜提示面板必须保持可点击/可拖动/可拉伸，否则学习模式下用户点不了面板。 */
body.learn-mode #counter-panel{pointer-events:none;opacity:.42}
body.learn-mode #hud-panel{pointer-events:auto}
body.learn-mode .recog-box.hand{opacity:.32}
body.learn-mode .recog-box.hand:hover{opacity:1}
.draw-rect{position:absolute;border:2px dashed #fbbf24;background:rgba(251,191,36,.12);pointer-events:none;border-radius:3px}
.recog-box.learned{border-color:#a78bfa;background:rgba(167,139,250,.14)}
.recog-box.learned .lbl{background:#a78bfa;color:#1e1b4b}
/* 识别诊断模式：检测/轨迹叠加层 + 诊断面板（不改识别结果，只显示中间结果） */
#diag-layer{position:absolute;inset:0;pointer-events:none;z-index:12}
.diag-box{position:absolute;pointer-events:auto;cursor:pointer;border:2px solid #38bdf8;box-sizing:border-box;
  background:rgba(56,189,248,.06);border-radius:3px}
.diag-box:hover{background:rgba(56,189,248,.2)}
.diag-box.selected{outline:2px solid #fff;outline-offset:1px}
.diag-box.stable{border-color:#34d399}
.diag-box.confirmed{border-color:#5eead4}
.diag-box.moving{border-color:#fbbf24;border-style:dashed}
.diag-box.occluded{border-color:#94a3b8;border-style:dotted;background:rgba(148,163,184,.10)}
.diag-box.reappeared{border-color:#a78bfa;border-style:dashed}
.diag-box.collision{border-color:#fb7185;background:rgba(251,113,133,.12)}
.diag-box.pending_association{border-color:#f472b6;border-style:dashed;background:rgba(244,114,182,.12)}
.diag-box.unknown{border-color:#64748b;border-style:dotted}
.diag-box .dlbl{display:none;position:absolute;left:2px;top:2px;white-space:normal;max-width:220px;
  font-size:10px;font-weight:700;line-height:1.35;padding:2px 5px;border-radius:4px;
  background:rgba(8,14,28,.82);color:#e2e8f0;border:1px solid rgba(148,163,184,.38);pointer-events:none}
.diag-box:hover .dlbl,.diag-box.selected .dlbl{display:block}
.diag-det .did{display:none}
#diag-panel{right:12px;top:12px}
#diag-panel-toggle{position:absolute;right:10px;top:10px;z-index:19;display:none;padding:3px 8px;
  font-size:10px;background:rgba(8,14,28,.72);opacity:.72}
#diag-panel-toggle:hover{opacity:1}
.player-rivers{position:absolute;inset:0;z-index:11;pointer-events:none}
.player-rivers.hidden{display:none}
.player-river{position:absolute;max-width:29vw;min-width:90px;overflow:hidden;padding:4px 6px;
  border-radius:7px;background:rgba(5,10,20,.53);border:1px solid rgba(148,163,184,.25);
  color:#e2e8f0;font-size:10px;backdrop-filter:blur(2px)}
.player-river .pr-head{font-size:10px;font-weight:800;color:#99f6e4;margin-bottom:2px}
.player-river .pr-tiles{display:flex;gap:2px;overflow-x:auto;max-width:100%;scrollbar-width:thin}
.player-river .tile{min-width:23px;height:29px;padding:1px 3px;font-size:10px;flex:0 0 auto}
.player-river.bottom{left:12px;bottom:10px}
.player-river.right{right:12px;top:50%;transform:translateY(-50%)}
.player-river.top{left:50%;top:10px;transform:translateX(-50%)}
.player-river.left{left:12px;top:50%;transform:translateY(-50%)}
.diag-box .dlbl small{font-weight:500;opacity:.85}
.diag-box .dlbl .t3{color:#93c5fd;font-weight:500}
.diag-box .dlbl .own-unknown{color:#fca5a5;font-weight:800}
.diag-det{position:absolute;border:1px dashed rgba(148,163,184,.55);pointer-events:none;box-sizing:border-box}
.diag-det.rejected{border-color:rgba(248,113,113,.7)}
.diag-det .did{position:absolute;left:-1px;top:-12px;font-size:9px;line-height:1.3;color:#cbd5e1;
  background:rgba(15,23,42,.78);padding:0 3px;border-radius:3px;white-space:nowrap}
#diag-panel{position:absolute;right:356px;top:12px;width:308px;max-height:72%;overflow:auto;z-index:18;
  pointer-events:auto;background:rgba(8,14,28,.93);border:1px solid rgba(94,234,212,.4);border-radius:10px;
  padding:9px 11px;font-size:11px;color:#e2e8f0;line-height:1.5;display:none;box-shadow:0 8px 28px rgba(0,0,0,.5)}
#diag-panel.open{display:block}
#diag-panel h5{margin:0 0 6px;font-size:12px;color:#5eead4;display:flex;justify-content:space-between;align-items:center;gap:6px;
  cursor:move;touch-action:none;user-select:none}
#diag-panel.hud-dragging{opacity:.9}
#diag-panel h5 button{padding:1px 6px;font-size:10px;min-width:0}
#diag-panel .kv{display:grid;grid-template-columns:92px 1fr;gap:1px 6px;margin-bottom:4px}
#diag-panel .kv b{color:#94a3b8;font-weight:500}
#diag-panel .kv .v{color:#e2e8f0;word-break:break-all}
#diag-panel .sec-t{margin:6px 0 2px;font-size:10px;color:#94a3b8;letter-spacing:.5px}
#diag-panel .tr-item{border-left:2px solid rgba(148,163,184,.45);padding:1px 0 1px 6px;margin:2px 0;color:#cbd5e1}
#diag-panel .tr-item.warn{border-left-color:#fb7185;color:#fecdd3}
#diag-panel .tr-item.ok{border-left-color:#34d399;color:#d1fae5}
#diag-panel .tag{display:inline-block;padding:0 5px;border-radius:4px;font-size:10px;margin-right:4px;
  background:rgba(148,163,184,.18);border:1px solid rgba(148,163,184,.35)}
#diag-panel .tag.st-confirmed{background:rgba(52,211,153,.18);border-color:rgba(52,211,153,.5);color:#a7f3d0}
#diag-panel .tag.st-pending{background:rgba(251,191,36,.16);border-color:rgba(251,191,36,.5);color:#fde68a}
#diag-panel .tag.st-candidate{background:rgba(148,163,184,.18);color:#cbd5e1}
#diag-panel .tag.st-revoked{background:rgba(248,113,113,.18);border-color:rgba(248,113,113,.5);color:#fecaca}
#diag-panel .muted{color:#94a3b8}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;
  backdrop-filter:blur(7px);box-shadow:0 6px 26px rgba(0,0,0,.35)}
.panel-title{font-size:12px;font-weight:800;color:#d7f9f1;display:flex;justify-content:space-between;
  align-items:center;gap:8px;margin-bottom:6px}
.panel-title span{font-weight:400;font-size:10px;color:var(--muted)}
#counter-panel{position:absolute;left:6px;top:auto;bottom:62px;width:210px;max-height:42vh;padding:6px;overflow:auto;pointer-events:auto}
.cgroup{margin-bottom:4px}
.cgroup:last-child{margin-bottom:0}
.cgroup-title{font-size:9px;color:var(--muted);margin:1px 0 2px;letter-spacing:1px}
.cgrid{display:grid;grid-template-columns:repeat(9,1fr);gap:2px}
.cell{position:relative;background:rgba(248,250,252,.94);border-radius:4px;height:28px;display:flex;
  flex-direction:column;align-items:center;justify-content:center;color:#0f172a;border:1px solid #cbd5e1;overflow:hidden}
.cell .tl{font-size:7.5px;line-height:1.05;font-weight:700;white-space:nowrap}
.cell .rn{font-size:11.5px;line-height:1.05;font-weight:900}
.cell.wan .tl{color:#b91c1c}.cell.tong .tl{color:#1d4ed8}.cell.tiao .tl{color:#15803d}.cell.zi .tl{color:#7e22ce}
.cell.rem-0{background:rgba(51,65,85,.55);border-color:rgba(148,163,184,.25);color:#64748b}
.cell.rem-0 .tl{color:#64748b}
.cell.rem-low{box-shadow:inset 0 0 0 1px rgba(251,191,36,.8)}
.cell.rem-low .rn{color:#b45309}
.cell.rem-full .rn{color:#0f766e}
#hud-panel{position:absolute;right:12px;top:12px;bottom:96px;width:332px;padding:10px 12px;overflow:auto;pointer-events:auto;
  display:flex;flex-direction:column;gap:8px;
  min-width:200px;min-height:160px;resize:both;
  background:rgba(9,15,28,var(--hud-alpha,.55));backdrop-filter:none;box-shadow:0 4px 20px rgba(0,0,0,.45)}
#hud-panel.hud-dragging{user-select:none;opacity:.85;box-shadow:0 10px 34px rgba(0,0,0,.6)}
.hud-drag{cursor:move;user-select:none;touch-action:none}
.hud-tools{display:flex;align-items:center;gap:5px;margin-left:auto}
.hud-tools input[type=range]{width:58px;min-width:58px;accent-color:var(--accent)}
.hud-tools button{padding:2px 7px;font-size:11px;min-width:24px;justify-content:center}
.sec{border-top:1px dashed rgba(148,163,184,.2);padding-top:7px}
.sec:first-of-type{border-top:0;padding-top:0}
.sec-t{font-size:11px;color:#a5f3e5;font-weight:700;margin-bottom:5px;letter-spacing:.4px}
.phase-banner{border-radius:9px;padding:8px 10px;font-size:12px;line-height:1.6;border:1px solid}
.phase-banner.waiting{background:rgba(251,191,36,.08);border-color:rgba(251,191,36,.35);color:#fde68a}
.phase-banner.playing{background:rgba(52,211,153,.08);border-color:rgba(52,211,153,.3);color:#a7f3d0}
.phase-banner.finished{background:rgba(148,163,184,.12);border-color:rgba(148,163,184,.35);color:#cbd5e1}
.phase-banner b{display:block;font-size:14px;margin-bottom:2px}
.hand-row{display:flex;flex-wrap:wrap;gap:3px;min-height:24px}
.tile{display:inline-flex;align-items:center;justify-content:center;min-width:26px;height:32px;padding:0 4px;
  border-radius:5px;font-size:12px;font-weight:800;background:#f8fafc;color:#0f172a;border:1px solid #cbd5e1}
.tile.wan{color:#b91c1c}.tile.tong{color:#1d4ed8}.tile.tiao{color:#15803d}.tile.zi{color:#7e22ce}
.tile.big{min-width:34px;height:42px;font-size:14px}
.muted{color:var(--muted);font-size:11px;line-height:1.6}
.check{display:flex;gap:6px;align-items:flex-start;font-size:11.5px;line-height:1.55;margin:3px 0}
.check .ic{flex:0 0 16px;height:16px;border-radius:50%;font-size:10px;font-weight:900;display:flex;align-items:center;
  justify-content:center;margin-top:1px;background:rgba(148,163,184,.25);color:#cbd5e1}
.check.ok .ic{background:rgba(52,211,153,.25);color:#6ee7b7}
.check.bad .ic{background:rgba(251,113,133,.22);color:#fda4af}
.check .detail{color:var(--muted);font-size:10.5px}
.opp{font-size:11px;line-height:1.6;margin-bottom:4px}
.opp b{color:#dbeafe}
.danger-chip{display:inline-block;font-size:10px;padding:1px 5px;margin:1px 2px 1px 0;border-radius:4px;
  background:rgba(251,113,133,.16);color:#fecdd3;border:1px solid rgba(251,113,133,.35)}
#notes{margin:0;padding-left:15px;font-size:11px;line-height:1.65;color:#c9d8f2}
#notes li{margin-bottom:3px}
.hud-bottom{position:absolute;left:286px;right:356px;bottom:12px;display:flex;flex-direction:column;
  align-items:center;gap:8px;pointer-events:none}
.toast{background:rgba(5,10,20,.82);border-left:3px solid var(--accent2);border-radius:8px;padding:6px 12px;
  font-size:13px;font-weight:700;color:#fff;max-width:100%;text-align:center}
.hand-strip{display:flex;flex-wrap:wrap;gap:3px;justify-content:center;background:rgba(5,10,20,.55);
  border-radius:8px;padding:4px 8px;min-height:0}
.hand-strip:empty{display:none}
.controls{position:fixed;inset:auto 0 0 0;height:56px;display:flex;align-items:center;gap:8px;padding:0 14px;
  background:rgba(6,10,19,.96);border-top:1px solid var(--line);z-index:30;font-size:12px}
button,.btn{background:#152036;color:var(--text);border:1px solid #26365a;border-radius:8px;padding:6px 11px;
  font-size:12px;cursor:pointer;white-space:nowrap;text-decoration:none;display:inline-flex;align-items:center;gap:4px}
button:hover,.btn:hover{border-color:var(--accent);color:var(--accent)}
button.primary{background:linear-gradient(135deg,#0d9488,#0284c7);border:0;color:#fff;font-weight:800;min-width:84px;justify-content:center}
button.primary:hover{color:#fff;filter:brightness(1.1)}
button.warn{background:rgba(251,191,36,.14);border-color:rgba(251,191,36,.4);color:#fcd34d}
input[type=range]{flex:1;min-width:100px;accent-color:var(--accent)}
select{background:#152036;color:var(--text);border:1px solid #26365a;border-radius:8px;padding:5px 7px;font-size:12px}
label.ck{display:flex;align-items:center;gap:4px;color:var(--muted);font-size:11px;white-space:nowrap}
.range-box{position:fixed;right:14px;bottom:64px;z-index:35;width:min(390px,calc(100vw - 28px));padding:10px 12px;
  border:1px solid rgba(94,234,212,.4);border-radius:10px;background:rgba(8,14,28,.94);box-shadow:0 8px 28px rgba(0,0,0,.5)}
.range-box.hidden{display:none}
.range-head,.range-fields,.range-actions{display:flex;align-items:center;gap:8px}
.range-head{justify-content:space-between;color:#99f6e4;font-size:12px;margin-bottom:8px}
.range-fields{margin-bottom:7px}
.range-fields label{display:flex;align-items:center;gap:4px;color:#cbd5e1;font-size:11px;flex:1}
.range-box input{min-width:0;background:#0d1526;color:#e2e8f0;border:1px solid #26365a;border-radius:6px;padding:6px 7px;font-size:11px}
.range-fields input{width:100%}
#range-note{width:100%;box-sizing:border-box;margin-bottom:7px}
.range-actions{justify-content:flex-end}
#range-msg{min-height:14px}
.drawer{position:fixed;left:0;right:0;top:48px;bottom:56px;z-index:40;background:rgba(6,10,19,.985);
  border-top:1px solid var(--line);box-shadow:0 12px 40px rgba(0,0,0,.55);overflow:auto}
.drawer.hidden{display:none}
.drawer-inner{padding:12px 16px 24px;max-width:1320px;margin:0 auto}
.drawer-head{display:flex;align-items:center;gap:10px;font-size:13px;font-weight:800;color:#d7f9f1;margin-bottom:10px}
.drawer-head b{color:var(--accent2)}
.drawer-head button{margin-left:auto}
.drawer-grid{display:grid;grid-template-columns:1fr 1.35fr;gap:12px}
.tabs{display:flex;gap:8px;margin-bottom:10px;flex-wrap:wrap}
.tab{background:#10192c;border:1px solid #26365a;color:var(--muted);font-weight:700;padding:8px 14px;border-radius:8px;font-size:12.5px}
.tab.active{background:rgba(45,212,191,.16);border-color:var(--accent);color:#d7f9f1}
.tabpane{display:flex;flex-direction:column;gap:10px}
.tabpane.hidden{display:none}
.pane-grid{display:grid;grid-template-columns:0.95fr 1.25fr;gap:10px}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{background:#121c30;border:1px solid #26365a;color:var(--text);border-radius:999px;padding:6px 13px;font-size:12px;cursor:pointer}
.chip:hover{border-color:var(--accent)}
.chip.active{background:linear-gradient(135deg,#0d9488,#0284c7);border-color:transparent;color:#fff;font-weight:800}
.tile-pad{display:flex;flex-direction:column;gap:6px;margin-top:4px}
.tp-group{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.tp-label{font-size:11px;color:var(--muted);width:24px;flex:0 0 24px}
.tile-btn{min-width:44px;height:40px;border-radius:7px;background:#f8fafc;color:#0f172a;border:1px solid #cbd5e1;
  font-weight:800;font-size:12px;padding:0 6px;justify-content:center}
.tile-btn:hover{border-color:var(--accent);background:#ecfeff;color:#0f172a}
.tile-btn.wan{color:#b91c1c}.tile-btn.tong{color:#1d4ed8}.tile-btn.tiao{color:#15803d}.tile-btn.zi{color:#7e22ce}
.q-list{display:flex;flex-direction:column;gap:4px;max-height:230px;overflow:auto;margin-top:4px}
.q-row{display:flex;align-items:center;gap:8px;font-size:12px;background:rgba(15,23,42,.55);
  border:1px solid rgba(148,163,184,.18);border-radius:6px;padding:4px 8px}
.q-row .muted{margin-left:auto;font-size:11px}
button.mini{padding:3px 9px;font-size:11px;border-radius:6px}
button.danger{background:rgba(251,113,133,.12);border-color:rgba(251,113,133,.4);color:#fda4af}
button.danger:hover{border-color:#fb7185;color:#fff}
.river{margin-bottom:6px}
.river-h{font-size:11px;color:#dbeafe;margin-bottom:2px}
.meld-chip{display:inline-block;font-size:10px;padding:1px 5px;border-radius:4px;background:rgba(96,165,250,.16);
  color:#bfdbfe;border:1px solid rgba(96,165,250,.35);margin:1px 2px 1px 0}
.box{background:rgba(18,28,48,.85);border:1px solid var(--line);border-radius:10px;padding:10px}
.box-t{font-size:11.5px;color:#a5f3e5;font-weight:700;margin-bottom:7px}
.row{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.row input[type=text]{flex:1;min-width:180px;background:#0d1526;color:var(--text);border:1px solid #26365a;
  border-radius:8px;padding:7px 9px;font-size:12.5px}
.hint{font-size:10.5px;color:var(--muted);margin-top:6px;line-height:1.5}
#entry-msg{font-size:11px;color:#fcd34d;margin-left:6px}
#corr-msg{font-size:11px;color:#fcd34d;margin-left:6px}
.corr-list{max-height:190px;overflow:auto;display:flex;flex-direction:column;gap:4px;margin-top:4px}
.corr-row{display:flex;align-items:center;gap:6px;flex-wrap:wrap;font-size:11px;background:rgba(15,23,42,.55);
  border:1px solid rgba(148,163,184,.18);border-radius:6px;padding:4px 6px}
.corr-row select{background:#0d1526;color:var(--text);border:1px solid #26365a;border-radius:6px;padding:3px 5px;font-size:11px}
.corr-row .muted{font-size:10px}
.corr-manage{margin-top:10px;border-top:1px dashed rgba(148,163,184,.2);padding-top:10px}
.cm-list{max-height:210px;overflow:auto;display:flex;flex-direction:column;gap:4px;margin:6px 0}
.cm-row{display:flex;align-items:center;gap:7px;flex-wrap:wrap;font-size:11.5px;background:rgba(15,23,42,.55);
  border:1px solid rgba(148,163,184,.18);border-radius:6px;padding:5px 8px}
.cm-row .cm-t{color:var(--accent2);font-variant-numeric:tabular-nums;font-weight:700}
.cm-row .cm-kind{color:var(--muted);font-size:10.5px}
.cm-row .cm-val{color:#dbeafe}
.cm-row .cm-del{margin-left:auto}
.cm-empty{color:var(--muted);font-size:11px;padding:6px 0}
.hidden-hud .hud-layer{display:none}
/* 快速记牌条：点牌面即记录当前玩家出牌，自动轮到下家（默认一直显示，可点底栏按钮收起） */
.quick-bar{position:absolute;left:50%;top:44px;transform:translateX(-50%);z-index:19;
  background:rgba(5,10,20,.88);border:1px solid rgba(94,234,212,.28);border-radius:10px;
  padding:5px 8px 6px;display:flex;flex-direction:column;gap:4px;max-width:96%}
.quick-bar.hidden{display:none}
.qb-head{display:flex;align-items:center;gap:6px;flex-wrap:wrap;font-size:11px}
.qb-title{color:#a5f3e5;font-weight:700;letter-spacing:.4px}
.qb-players{display:inline-flex;gap:4px}
.qb-players .chip{padding:2px 9px;font-size:11px;border-radius:999px}
.qb-msg{color:var(--muted);font-size:10.5px}
.qb-pad{display:flex;flex-wrap:wrap;gap:3px;max-width:620px}
.qb-btn{min-width:29px;height:25px;border-radius:5px;background:#f8fafc;color:#0f172a;border:1px solid #cbd5e1;
  font-size:12px;font-weight:700;cursor:pointer;padding:0 3px;line-height:1}
.qb-btn:hover{border-color:var(--accent);background:#ecfeff}
.qb-btn.wan{color:#b91c1c}.qb-btn.tong{color:#1d4ed8}.qb-btn.tiao{color:#15803d}.qb-btn.zi{color:#7e22ce}
.qb-sep{width:1px;background:rgba(148,163,184,.35);margin:2px 2px}
/* 待确认条：归属拿不准的牌直接点是谁打的（✗ = 这不是牌）；确认后后面的牌按轮转自动归属 */
.suggest-bar{position:absolute;left:50%;top:142px;transform:translateX(-50%);z-index:18;
  display:flex;gap:6px;flex-wrap:wrap;justify-content:center;max-width:72%}
.suggest-bar.hidden{display:none}
.sg-chip{display:inline-flex;align-items:center;gap:5px;background:rgba(5,10,20,.86);
  border:1px solid rgba(251,191,36,.45);border-radius:999px;padding:2px 5px 2px 10px;font-size:11.5px;color:#fde68a}
.sg-chip button{border:0;border-radius:999px;padding:2px 7px;font-size:10.5px;cursor:pointer;font-weight:700}
.sg-no{background:#334155;color:#e2e8f0}
.sg-chip.pend{border-color:rgba(251,191,36,.65)}
.sg-chip small{color:var(--muted);font-weight:400}
.sg-chip .sg-p{background:#1e293b;color:#e2e8f0}
.sg-chip .sg-p:hover{background:#0d9488;color:#fff}
.sg-chip .sg-p.guess{background:#0e7490;color:#ecfeff}
.sg-chip.turn{border-color:rgba(94,234,212,.45);color:#99f6e4}
.sg-chip.warn{border-color:rgba(251,113,133,.6);color:#fecdd3}
.tile.auto{background:#e2e8f0;border-style:dashed;border-color:#94a3b8;opacity:.92}
.tile.issue{outline:2px solid var(--danger);outline-offset:1px}
.river-h .cnt{color:var(--muted);font-weight:400}
.issue-box{background:rgba(251,113,133,.1);border:1px solid rgba(251,113,133,.4);border-radius:8px;padding:5px 8px;
  margin-bottom:6px;font-size:11px;line-height:1.55;color:#fecdd3}
.issue-box button{margin-left:6px}
.q-row.issue{border-color:rgba(251,113,133,.6)}
body.clean #quick-bar,body.clean #suggest-bar{display:none}
body.clean #counter-panel, body.clean #hud-panel{display:none}
body.clean .hud-bottom{left:16px;right:16px}
@media (max-width:1150px){
  #counter-panel{width:190px;bottom:60px;max-height:40vh;padding:5px}
  .cgrid{grid-template-columns:repeat(9,1fr);gap:2px}
  .cell{height:25px}.cell .tl{font-size:7px}.cell .rn{font-size:10.5px}
  #hud-panel{width:280px}
  .hud-bottom{left:208px;right:300px}
  .drawer-grid,.pane-grid{grid-template-columns:1fr}
}
@media (max-height:720px){
  #counter-panel{max-height:36vh}
}
@media (min-width:1600px){
  #hud-panel{width:390px}
  #counter-panel{width:230px}
  .hud-bottom{left:252px;right:414px}
}
/* ================= AR 智能眼镜全屏悬浮 HUD v2 ================= */
:root{--bg:#03070d;--panel:rgba(15,23,34,.58);--panel-solid:#0f1722;--line:rgba(148,210,235,.25);
  --text:#f8fafc;--muted:#94a3b8;--accent:#38bdf8;--accent2:#f59e0b;--danger:#ef4444;--ok:#34d399;
  --cyan:#22d3ee;--glass:rgba(15,23,34,.58);--glass-line:rgba(148,210,235,.25);
  --purple:rgba(139,92,246,.28);--purple-text:#ddd6fe}
html,body{background:#000;color:#cbd5e1}
.hidden{display:none!important}
.stage{position:fixed;inset:0;background:#000;overflow:hidden}
.stage img{width:100vw;height:100vh;object-fit:contain;display:block;background:#000}
.corner{position:absolute;width:34px;height:34px;border:2px solid rgba(56,189,248,.85);pointer-events:none;z-index:16;
  filter:drop-shadow(0 0 6px rgba(56,189,248,.45))}
.corner.tl{left:12px;top:12px;border-right:0;border-bottom:0;border-top-left-radius:4px}
.corner.tr{right:12px;top:12px;border-left:0;border-bottom:0;border-top-right-radius:4px}
.corner.bl{left:12px;bottom:12px;border-right:0;border-top:0;border-bottom-left-radius:4px}
.corner.br{right:12px;bottom:12px;border-left:0;border-top:0;border-bottom-right-radius:4px}
.edge-ticks{position:absolute;top:15%;bottom:15%;width:9px;z-index:15;pointer-events:none;opacity:.42;
  background:repeating-linear-gradient(to bottom,rgba(56,189,248,.75) 0 1px,transparent 1px 14px)}
.edge-ticks.left{left:6px;border-left:1px solid rgba(56,189,248,.42)}
.edge-ticks.right{right:6px;border-right:1px solid rgba(56,189,248,.42)}
.hud-layer{position:absolute;inset:0;pointer-events:none;z-index:20}
.hud-card{position:absolute;pointer-events:auto;color:#cbd5e1;font-size:12px;line-height:1.45;
  background:rgba(15,23,34,.58);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);
  border:1px solid rgba(148,210,235,.25);border-radius:14px;
  box-shadow:0 8px 28px rgba(0,0,0,.35),inset 0 1px 0 rgba(148,210,235,.08)}
.hud-card .card-title{font-size:13px;font-weight:700;color:#e2e8f0;letter-spacing:.3px}
.hud-card .card-sub{font-size:10.5px;color:#94a3b8;font-weight:400}
.hud-todo{display:inline-flex;align-items:center;padding:1px 8px;border-radius:999px;
  background:rgba(148,163,184,.16);border:1px solid rgba(148,163,184,.28);color:#94a3b8;
  font-size:11px;font-weight:600;font-style:italic}
.hud-demo-val{display:inline-flex;align-items:center;padding:1px 8px;border-radius:999px;
  background:rgba(56,189,248,.18);border:1px dashed rgba(125,211,252,.55);color:#e0f2fe;font-size:11px;font-weight:700;font-style:normal}
.hud-demo-banner{position:absolute;left:16px;bottom:146px;z-index:72;pointer-events:none;
  padding:5px 12px;border-radius:999px;font-size:11.5px;font-weight:800;color:#fde68a;
  background:rgba(120,53,15,.78);border:1px solid rgba(245,158,11,.72);box-shadow:0 0 18px rgba(245,158,11,.4)}
/* 顶部极简浮动工具栏 */
.topbar{position:fixed;top:8px;left:50%;right:auto;bottom:auto;transform:translateX(-50%);
  height:auto;min-height:38px;max-width:calc(100vw - 20px);display:flex;align-items:center;justify-content:center;
  flex-wrap:wrap;gap:3px 5px;padding:4px 10px;border-radius:18px;z-index:50;font-size:11.5px;white-space:nowrap;
  background:rgba(15,23,34,.6);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);
  border:1px solid rgba(148,210,235,.25);box-shadow:0 4px 22px rgba(0,0,0,.45)}
.topbar>*{flex:0 0 auto}
.topbar::-webkit-scrollbar{display:none}
.topbar #mode-badge,.topbar .vname{display:none}
.topbar .brand{font-size:12.5px;font-weight:800;color:#e2e8f0;letter-spacing:.4px}
.topbar .brand .dot{width:7px;height:7px;background:#38bdf8;box-shadow:0 0 8px #38bdf8}
.topbar .badge{font-size:10.5px;padding:2px 7px}
.topbar .vname{max-width:16vw;font-size:10.5px;color:#94a3b8}
.topbar .clock{margin-left:0;font-size:11.5px;color:#cbd5e1;font-variant-numeric:tabular-nums}
.topbar .clock b{color:#38bdf8}
.topbar button,.topbar .btn,.topbar label.ck{font-size:10.5px;padding:4px 8px;border-radius:999px;gap:3px;
  background:rgba(30,41,59,.5);border:1px solid rgba(148,210,235,.2);color:#cbd5e1}
.topbar button:hover,.topbar .btn:hover{border-color:#38bdf8;color:#e0f2fe;background:rgba(56,189,248,.14)}
.topbar button.primary{background:linear-gradient(135deg,#0891b2,#38bdf8);border-color:transparent;color:#04131f;font-weight:800}
.topbar label.ck{padding:3px 8px;white-space:nowrap}
.topbar input[type=checkbox]{accent-color:#38bdf8;margin:0;vertical-align:middle}
#btn-pending span{font-variant-numeric:tabular-nums;font-weight:800}
#btn-pending.hot{background:rgba(245,158,11,.18);border-color:rgba(245,158,11,.6);color:#fde68a;
  box-shadow:0 0 12px rgba(245,158,11,.3)}
#btn-owner.on{background:rgba(56,189,248,.2);border-color:rgba(125,211,252,.7);color:#e0f2fe}
#btn-ui-demo.active{background:rgba(56,189,248,.24);border-color:rgba(125,211,252,.75);color:#e0f2fe}
/* 左上：AI 识别状态胶囊 */
#hud-status-pill{left:14px;top:54px;min-width:232px;max-width:min(340px,30vw);padding:9px 12px 8px;
  border-color:rgba(56,189,248,.34);background:linear-gradient(135deg,rgba(15,23,34,.72),rgba(15,23,34,.5))}
.status-line{display:flex;align-items:center;gap:8px}
.status-dot{flex:0 0 8px;width:8px;height:8px;border-radius:50%;background:#64748b}
.status-dot.ok{background:#34d399;box-shadow:0 0 10px rgba(52,211,153,.8);animation:hudPulse 2s infinite}
.status-dot.warn{background:#f59e0b;box-shadow:0 0 9px rgba(245,158,11,.7)}
.status-dot.bad{background:#ef4444;box-shadow:0 0 9px rgba(239,68,68,.75)}
.status-dot.off{background:#64748b}
@keyframes hudPulse{0%{box-shadow:0 0 0 0 rgba(52,211,153,.55)}70%{box-shadow:0 0 0 7px rgba(52,211,153,0)}100%{box-shadow:0 0 0 0 rgba(52,211,153,0)}}
.status-text{font-size:13.5px;font-weight:800;color:#f8fafc;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.status-icons{margin-left:auto;display:inline-flex;align-items:center;gap:6px}
.status-icons svg{width:16px;height:12px;opacity:.85}
.battery{display:inline-block;width:20px;height:10px;border:1px solid rgba(148,210,235,.6);border-radius:2px;position:relative;padding:1px}
.battery:after{content:"";position:absolute;right:-3px;top:2px;width:2px;height:4px;background:rgba(148,210,235,.6);border-radius:0 1px 1px 0}
.battery i{display:block;height:100%;width:78%;background:#34d399;border-radius:1px}
.battery.warn i{width:48%;background:#f59e0b}.battery.bad i{width:22%;background:#ef4444}.battery.off i{width:10%;background:#64748b}
.status-sub{margin-top:4px;font-size:10.5px;color:#94a3b8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
/* 正上方：焦点动态 / 对家预警浮卡 */
#hud-top-alert{left:50%;top:88px;transform:translateX(-50%);width:clamp(360px,40vw,580px);padding:10px 14px 9px;
  text-align:center;border-color:rgba(56,189,248,.3);border-radius:16px;overflow:hidden}
#hud-top-alert:before{content:"";position:absolute;left:12%;right:12%;top:0;height:1px;pointer-events:none;
  background:linear-gradient(90deg,transparent,rgba(56,189,248,.9),rgba(34,211,238,.9),transparent);
  box-shadow:0 0 10px rgba(56,189,248,.8)}
.alert-title{font-size:13px;color:#cbd5e1;letter-spacing:.3px}
.alert-title b{font-size:15px;font-weight:800;color:#f8fafc}
.alert-guess{color:#f59e0b;font-weight:700}
.alert-tags{display:flex;flex-wrap:wrap;gap:7px;justify-content:center;margin-top:6px}
.alert-tag{display:inline-flex;align-items:center;gap:4px;padding:2px 9px;border-radius:999px;font-size:11px;font-weight:700;line-height:1.5}
.alert-tag.meld{background:rgba(139,92,246,.28);color:#ddd6fe;border:1px solid rgba(139,92,246,.45)}
.alert-tag.warn{background:rgba(245,158,11,.16);color:#fcd34d;border:1px solid rgba(245,158,11,.45)}
.alert-tag.danger{background:rgba(239,68,68,.16);color:#fca5a5;border:1px solid rgba(239,68,68,.45)}
.alert-tag.clickable{cursor:pointer}
.alert-tag.clickable:hover{background:rgba(245,158,11,.3)}
.alert-predict{margin-top:6px;font-size:11.5px;color:#94a3b8}
/* 右上：剩余牌池卡 */
#hud-pool-card{right:14px;top:54px;width:clamp(260px,23vw,330px);padding:9px 12px;cursor:pointer;
  border-color:rgba(56,189,248,.32)}
#hud-pool-card:hover{border-color:rgba(56,189,248,.6)}
#hud-pool-card .card-head{display:flex;align-items:center;gap:7px}
#hud-pool-card .card-title{font-size:13.5px;color:#f8fafc}
#hud-pool-card .card-sub{margin-left:auto;font-size:10px}
#hud-pool-card .mini{padding:2px 8px;font-size:10.5px;border-radius:999px}
.pool-sub{font-size:10px;color:#94a3b8;margin-top:2px}
.pool-summary{margin-top:7px;font-size:12.5px;font-weight:800;color:#f8fafc;font-variant-numeric:tabular-nums;
  display:flex;flex-wrap:wrap;gap:3px 7px;align-items:center}
.pool-summary .pg{white-space:nowrap}
.pool-summary .pg b{color:#38bdf8;font-weight:800}
.pool-summary .pool-sep{color:#475569}
.pool-zi{margin-top:6px;display:flex;flex-wrap:wrap;gap:5px;font-size:11.5px;color:#cbd5e1;font-variant-numeric:tabular-nums}
.zi-item{display:inline-flex;align-items:center;gap:1px;padding:1px 5px;border-radius:6px;background:rgba(148,163,184,.12);border:1px solid rgba(148,163,184,.18)}
.zi-item b{color:#e0f2fe;font-weight:800}
.zi-item.rem-0{opacity:.45;filter:grayscale(.6)}
.zi-item.rem-0 b{color:#94a3b8}
/* 中左 / 中右：上家 / 下家卡 */
#hud-left-card{left:14px;top:50%;transform:translateY(-50%);width:clamp(180px,16vw,240px);padding:10px 11px;border-color:rgba(56,189,248,.36)}
#hud-right-card{right:14px;top:50%;transform:translateY(-50%);width:clamp(180px,16vw,240px);padding:10px 11px;border-color:rgba(56,189,248,.36)}
.side-card:before{content:"";position:absolute;inset:4px;border-radius:10px;border:1px solid rgba(56,189,248,.12);pointer-events:none}
.side-card.turn-active{border-color:rgba(56,189,248,.95);
  box-shadow:0 0 0 1px rgba(56,189,248,.35),0 0 22px rgba(56,189,248,.3),inset 0 1px 0 rgba(148,210,235,.12)}
.side-card .crosshair{position:absolute;right:8px;top:8px;width:18px;height:18px;pointer-events:none;opacity:.62;
  background-image:radial-gradient(rgba(125,211,252,.9) 1px,transparent 1.2px);background-size:5px 5px}
.side-head{display:flex;align-items:baseline;gap:7px}
.side-name{font-size:14px;font-weight:800;color:#f8fafc;letter-spacing:.5px}
.side-count{font-size:10.5px;color:#94a3b8;font-variant-numeric:tabular-nums;margin-left:auto}
.side-label{font-size:10px;color:#7dd3fc;letter-spacing:1px;margin:8px 0 4px}
.side-river{display:flex;flex-wrap:wrap;gap:3px;max-height:118px;overflow-y:auto;scrollbar-width:thin;padding-right:2px}
.river-chip{display:inline-flex;align-items:center;justify-content:center;min-width:25px;height:25px;padding:0 4px;
  border-radius:5px;font-size:10.5px;font-weight:800;background:rgba(248,250,252,.92);color:#0f172a;border:1px solid rgba(203,213,225,.8)}
.river-chip.wan{color:#b91c1c}.river-chip.tong{color:#1d4ed8}.river-chip.tiao{color:#15803d}.river-chip.zi{color:#7e22ce}
.river-chip.auto{background:rgba(226,232,240,.32);color:#e2e8f0;border-style:dashed;border-color:rgba(148,163,184,.6)}
.side-melds{display:flex;flex-wrap:wrap;gap:4px;margin-top:6px}
.side-melds:empty{display:none}
.meld-tag{display:inline-flex;align-items:center;padding:1px 7px;border-radius:999px;font-size:10.5px;font-weight:700;
  background:rgba(139,92,246,.28);color:#ddd6fe;border:1px solid rgba(139,92,246,.4)}
.side-hint{display:flex;flex-wrap:wrap;gap:4px;margin-top:6px}
.hint-tag{display:inline-flex;padding:1px 6px;border-radius:999px;font-size:10px;font-weight:700}
.hint-tag.warn{background:rgba(245,158,11,.16);color:#fcd34d;border:1px solid rgba(245,158,11,.4)}
.hint-tag.danger{background:rgba(239,68,68,.16);color:#fca5a5;border:1px solid rgba(239,68,68,.4)}
.todo-row{display:flex;align-items:center;gap:5px;margin-top:5px;font-size:11px;color:#94a3b8;min-height:20px}
.todo-k{color:#94a3b8;white-space:nowrap}
/* 底部居中：本家最优策略卡 */
#hud-bottom-strategy{left:50%;bottom:62px;transform:translateX(-50%);width:clamp(460px,52vw,720px);max-width:calc(100vw - 28px);
  padding:10px 14px 9px;border-radius:16px;border-color:rgba(56,189,248,.34);overflow:hidden}
#hud-bottom-strategy:before{content:"";position:absolute;left:16px;right:16px;top:0;height:1px;pointer-events:none;
  background:linear-gradient(90deg,transparent,rgba(56,189,248,.75),transparent)}
.strategy-head{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.strategy-head .card-title{font-size:13.5px;color:#e2e8f0}
.strategy-sub{font-size:10.5px;color:#94a3b8}
.strategy-badges{margin-left:auto;display:inline-flex;gap:6px}
.strategy-badges .mini{padding:2px 8px;font-size:10.5px;border-radius:999px}
.strategy-badges .mini.has-bad{border-color:rgba(239,68,68,.55);color:#fca5a5}
.strategy-predict{margin-top:6px;font-size:11.5px;color:#94a3b8}
.strategy-row{display:flex;align-items:flex-start;gap:10px;margin-top:5px;flex-wrap:wrap}
.strategy-rec{flex:1 1 280px;min-width:0;font-size:12.5px;color:#e2e8f0;font-variant-numeric:tabular-nums;line-height:1.55}
.strategy-rec b{color:#f8fafc;font-size:14px}
.rec-waits{color:#7dd3fc;font-size:11.5px}
.strategy-risk{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.risk-pill{display:inline-flex;align-items:center;gap:4px;padding:2px 9px;border-radius:999px;font-size:11px;font-weight:800;white-space:nowrap}
.risk-pill .risk-k{font-weight:700;opacity:.92}
.risk-pill.safe{background:rgba(52,211,153,.14);color:#6ee7b7;border:1px solid rgba(52,211,153,.45)}
.risk-pill.danger{background:rgba(239,68,68,.14);color:#fca5a5;border:1px solid rgba(239,68,68,.45)}
.risk-pill .hud-todo{background:rgba(15,23,34,.35);border-color:rgba(148,163,184,.3);color:#cbd5e1}
#hand-strip{margin-top:6px;padding:0;gap:2px}
#hand-strip .tile.big{min-width:24px;height:26px;font-size:10.5px;padding:0 3px}
/* 最新事件 toast（短条，不挡牌桌） */
#latest-event{position:absolute;left:50%;bottom:236px;transform:translateX(-50%);z-index:18;pointer-events:none;
  background:rgba(15,23,34,.62);backdrop-filter:blur(10px);border:1px solid rgba(148,210,235,.22);
  border-left:3px solid #f59e0b;border-radius:10px;padding:5px 12px;font-size:11.5px;font-weight:700;color:#e2e8f0;
  max-width:min(640px,80vw);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
/* 本家手牌 / 规则详情抽屉（默认收起，玻璃态；保留拖拽/拉伸/透明度） */
#hud-panel{display:none;position:fixed;left:max(14px,calc(50% - 280px));top:54px;right:auto;bottom:auto;
  width:min(560px,calc(100vw - 28px));max-height:calc(100vh - 132px);padding:10px 13px;overflow:auto;z-index:46;
  background:rgba(15,23,34,.84);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
  border:1px solid rgba(148,210,235,.35);border-radius:14px;box-shadow:0 14px 44px rgba(0,0,0,.55);
  flex-direction:column;gap:8px;resize:both;pointer-events:auto}
#hud-panel.open{display:flex}
#hud-panel .panel-title{color:#e0f2fe}
#hud-panel .sec-t{color:#7dd3fc}
/* 完整记牌器浮层（点击右上角剩余牌池卡展开） */
#counter-panel{display:none;position:fixed;left:50%;top:50%;right:auto;bottom:auto;transform:translateX(-50%) translateY(-50%);
  width:min(560px,calc(100vw - 28px));max-height:78vh;overflow:auto;padding:12px 14px;z-index:52;
  pointer-events:auto;border-radius:14px;background:rgba(15,23,34,.88);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
  border:1px solid rgba(148,210,235,.42);box-shadow:0 18px 50px rgba(0,0,0,.6),0 0 26px rgba(56,189,248,.18)}
#counter-panel.open{display:block}
#counter-panel .panel-title{font-size:13px;color:#e0f2fe;margin-bottom:8px;gap:8px}
#counter-panel #counter-sub{font-weight:400;font-size:10px;color:#94a3b8;margin-right:auto}
#counter-panel .panel-title .mini{padding:2px 9px;font-size:10.5px;border-radius:999px}
/* 快速记牌条 / 待确认条（重交互工具：默认收起，玻璃态） */
.quick-bar{position:absolute;left:50%;top:278px;transform:translateX(-50%);z-index:24;max-width:min(760px,92vw);
  background:rgba(15,23,34,.66);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);
  border:1px solid rgba(148,210,235,.28);border-radius:14px;padding:7px 10px 8px;box-shadow:0 8px 28px rgba(0,0,0,.4)}
.qb-title{color:#7dd3fc}
.qb-players .chip{background:rgba(30,41,59,.6);border-color:rgba(148,210,235,.22);color:#cbd5e1}
.qb-players .chip.active{background:linear-gradient(135deg,#0891b2,#38bdf8);border-color:transparent;color:#04131f}
.suggest-bar{position:absolute;left:50%;top:222px;transform:translateX(-50%);z-index:25;max-width:78vw}
.suggest-bar.flash .sg-chip{box-shadow:0 0 0 2px rgba(245,158,11,.6),0 0 18px rgba(245,158,11,.45)}
.sg-chip{background:rgba(15,23,34,.82);backdrop-filter:blur(10px)}
/* 底部极简播控条 */
.controls{position:fixed;inset:auto 0 0 0;height:50px;display:flex;align-items:center;gap:8px;padding:0 14px;z-index:50;
  background:linear-gradient(180deg,rgba(5,10,18,.3),rgba(5,10,18,.84));backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);
  border-top:1px solid rgba(148,210,235,.18);font-size:12px;opacity:.72;transition:opacity .2s}
.controls:hover{opacity:1}
.controls button,.controls .btn,.controls select{background:rgba(30,41,59,.6);border:1px solid rgba(148,210,235,.22);
  color:#e2e8f0;border-radius:999px;padding:5px 11px;font-size:11.5px}
.controls button:hover,.controls .btn:hover{border-color:#38bdf8;color:#e0f2fe}
.controls button.primary{background:linear-gradient(135deg,#0891b2,#38bdf8);border:0;color:#04131f;font-weight:800}
.controls input[type=range]{accent-color:#38bdf8}
.controls .ck{color:#94a3b8;font-size:11px}
/* 抽屉 / 区间 / 学习卡片玻璃态微调 */
.drawer{background:rgba(5,10,18,.93);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);z-index:60;border-top:0;padding-top:52px}
.drawer-inner{padding:14px 18px 42px;max-width:1320px;margin:0 auto}
.drawer-head{color:#e0f2fe}
.drawer-head b{color:#38bdf8}
.box{background:rgba(15,23,34,.66);border:1px solid rgba(148,210,235,.2)}
.range-box{position:fixed;right:14px;bottom:60px;z-index:70;width:min(390px,calc(100vw - 28px));padding:11px 13px;
  border:1px solid rgba(148,210,235,.35);border-radius:14px;background:rgba(15,23,34,.88);backdrop-filter:blur(12px);
  -webkit-backdrop-filter:blur(12px);box-shadow:0 10px 34px rgba(0,0,0,.5)}
.range-head{color:#7dd3fc}
.learn-tip{position:absolute;left:50%;top:86px;transform:translateX(-50%);z-index:34;pointer-events:auto;
  background:rgba(15,23,34,.8);backdrop-filter:blur(10px);border:1px solid rgba(56,189,248,.5);
  color:#e0f2fe;border-radius:999px;padding:5px 14px;font-size:11.5px;box-shadow:0 4px 18px rgba(0,0,0,.45)}
.learn-tip label{color:#7dd3fc}
.learn-card{background:rgba(15,23,34,.94);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
  border:1px solid rgba(56,189,248,.45);border-radius:14px}
.player-river{background:rgba(15,23,34,.55);border:1px solid rgba(148,210,235,.22);border-radius:10px;
  backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px)}
.player-river .pr-head{color:#7dd3fc}
/* 学习模式：HUD 浮卡让位给识别框（提示面板仍可点/可拖/可拉伸） */
body.learn-mode .hud-card{pointer-events:none;opacity:.32}
body.learn-mode #hud-top-alert{display:none}
body.learn-mode #hud-panel{pointer-events:auto;opacity:1}
body.learn-mode #hud-pool-popover,body.learn-mode #hud-todo-demo-banner{pointer-events:none}
body.clean #hud-panel,body.clean #counter-panel,body.clean #quick-bar,body.clean #suggest-bar{display:none}
/* 全屏 / 沉浸观看模式：隐藏顶栏与播控条，只留 HUD + 视频；Esc 或右上角按钮退出 */
#btn-exit-immersive{display:none;position:fixed;top:10px;right:12px;z-index:95;padding:6px 13px;border-radius:999px;
  font-size:12px;font-weight:700;color:#e0f2fe;background:rgba(15,23,34,.62);border:1px solid rgba(148,210,235,.45);
  backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);cursor:pointer;box-shadow:0 4px 18px rgba(0,0,0,.4)}
#btn-exit-immersive:hover{border-color:#38bdf8;background:rgba(56,189,248,.22)}
body.immersive .topbar{display:none!important}
body.immersive .controls{display:none!important}
body.immersive #btn-exit-immersive{display:inline-flex;align-items:center;gap:6px}
body.immersive .corner.tl{top:12px}
body.immersive #hud-pool-popover{bottom:24px!important}
/* 未归属统一显示栏（归属关闭时）：所有自动识别到的桌面出牌按时间顺序集中显示，沉浸/全屏也可见 */
#hud-unowned-river{left:14px;top:116px;width:clamp(250px,29vw,400px);max-height:190px;overflow-y:auto;padding:8px 10px 7px;
  border-color:rgba(125,211,252,.38);z-index:22}
#hud-unowned-river .un-owned-head{display:flex;align-items:center;gap:6px;margin-bottom:5px;flex-wrap:wrap}
#hud-unowned-river .card-title{font-weight:800;color:#e0f2fe}
#hud-unowned-river .un-owned-cnt{font-size:11px;color:#7dd3fc;font-weight:700}
#hud-unowned-river .un-owned-tip{font-size:10px;color:#94a3b8;margin-left:auto}
#hud-unowned-river .un-owned-tiles{display:flex;flex-wrap:wrap;gap:3px;align-items:center}
#hud-unowned-river .un-owned-tiles .tile{min-width:27px;height:33px;padding:1px 4px;font-size:11px}
#btn-owner-float{display:none;position:fixed;top:10px;right:118px;z-index:95;padding:6px 13px;border-radius:999px;
  font-size:12px;font-weight:700;color:#e0f2fe;background:rgba(15,23,34,.62);border:1px solid rgba(148,210,235,.45);
  backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);cursor:pointer;box-shadow:0 4px 18px rgba(0,0,0,.4)}
#btn-owner-float:hover{border-color:#38bdf8;background:rgba(56,189,248,.22)}
#btn-owner-float.on{border-color:rgba(125,211,252,.8);background:rgba(56,189,248,.28);color:#e0f2fe}
body.immersive #btn-owner-float{display:inline-flex;align-items:center;gap:4px}
@media (max-width:1150px){
  #hud-left-card,#hud-right-card{width:160px;padding:8px}
  #hud-pool-card{width:230px}
  #hud-status-pill{max-width:250px}
  .topbar .vname{display:none}
  #hud-bottom-strategy{width:calc(100vw - 28px)}
}
@media (max-height:760px){
  #hud-left-card,#hud-right-card{max-height:46vh;overflow:auto}
  #hud-top-alert{padding:8px 12px}
  #hud-bottom-strategy{padding:8px 12px}
}
</style>
</head>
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

<script>
(function(){
  "use strict";
  var SID = "__SID__";
  var META = __META__;
  var SESSION_START = Number(META.start_time), SESSION_END = Number(META.end_time);
  var START = SESSION_START, END = SESSION_END;
  var RULE = META.rule || {};
  var TILES = RULE.tiles || [];
  var PLAYERS = META.players || ["我","下家","对家","上家"];

  var img = document.getElementById('screen');
  var btnPlay = document.getElementById('btn-play');
  var seek = document.getElementById('seek');
  var speedSel = document.getElementById('speed');
  var hudToggle = document.getElementById('hud-toggle');
  var panelToggle = document.getElementById('panel-toggle');
  var drawer = document.getElementById('entry-drawer');
  var toast = document.getElementById('latest-event');
  var counterEl = document.getElementById('counter-groups');
  var ownHandEl = document.getElementById('own-hand');
  var handStripEl = document.getElementById('hand-strip');
  var checksEl = document.getElementById('checks');
  var handAnalysisEl = document.getElementById('hand-analysis');
  var hiddenEl = document.getElementById('hidden-inference');
  var opponentsEl = document.getElementById('opponents');
  var markedEl = document.getElementById('marked-events');
  var tableCorrEl = document.getElementById('table-corr-list');
  var corrMsg = document.getElementById('corr-msg');
  var notesEl = document.getElementById('notes');
  var phaseBanner = document.getElementById('phase-banner');
  var phaseChip = document.getElementById('phase-chip');

  var T = START, playing = false, speed = 1.0, lastTs = performance.now(), lastPollTs = 0;
  var lastToast = '', pollBusy = false, seekDragging = false, lastView = null; var lastToastUnSerial = 0;
  var pollAgain = false;
  // 学习模式：识别到牌自动暂停 + 点击识别框直接纠正（写入学习库）
  var learnMode = false, learnPauseT = null, learnCardSel = null, learnLock = false;
  var showHandBoxes = false;   // 学习模式默认只画桌面/公共区域的框；手牌已锁定时不再用 13 个框喧宾夺主
  // 普通模式桌面牌名叠加层：默认开，可关；localStorage 持久化，URL 参数 table_overlay=0/1 覆盖
  var TABLE_OVERLAY_KEY = 'mahjong_table_overlay';
  var tableOverlayOn = true;
  try { if (localStorage.getItem(TABLE_OVERLAY_KEY) === '0') tableOverlayOn = false; } catch (e) {}
  var _tovParam = /[?&]table_overlay=([01])/.exec(location.search);
  if (_tovParam) tableOverlayOn = _tovParam[1] === '1';
  // 识别诊断模式：叠加层显示 det_id/track_id/Top3/状态/归属问号/事件编号，点击看完整诊断
  var diagMode = false, diagSel = null, diagBusy = false, diagPanelOpen = false;
  // 眼镜提示面板：可拖拽 / 拉伸 / 调透明度，位置与透明度存 localStorage
  var HUD_LAYOUT_KEY = 'mahjong_hud_layout_v1';

  function $(id){ return document.getElementById(id); }
  function esc(s){
    return String(s == null ? '' : s).replace(/[&<>"']/g, function(c){
      return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];
    });
  }
  function fmt(sec){
    var total = Math.max(0, Math.round((Number(sec) || 0) * 1000));
    var h = Math.floor(total / 3600000), m = Math.floor((total % 3600000) / 60000);
    var s = Math.floor((total % 60000) / 1000), ms = total % 1000;
    return String(h).padStart(2,'0') + ':' + String(m).padStart(2,'0') + ':' +
      String(s).padStart(2,'0') + '.' + String(ms).padStart(3,'0');
  }
  function parseTime(value){
    var s = String(value || '').trim();
    if (/^\\d+(?:\\.\\d{1,3})?$/.test(s)) return Number(s);
    var m = s.match(/^(?:(\\d{1,2}):)?(\\d{1,2}):(\\d{2})(?:\\.(\\d{1,3}))?$/);
    if (!m) return NaN;
    var h = Number(m[1] || 0), min = Number(m[2]), sec = Number(m[3]);
    if (min > 59 || sec > 59) return NaN;
    return h * 3600 + min * 60 + sec + Number(('0.' + (m[4] || '0')));
  }
  // 提交给后端的时间与轮询一致（毫秒精度），避免暂停时刚标记的事件因浮点舍入落到“未来”而被隐藏
  function tStamp(){ return Number(T.toFixed(3)); }
  function fmtT(sec){ return Number(sec).toFixed(3) + 's'; }
  function suitClass(tile){
    if (tile === '东风' || tile === '南风' || tile === '西风' || tile === '北风'
        || tile === '红中' || tile === '发财' || tile === '白板') return 'zi';
    if (tile.slice(-1) === '万') return 'wan';
    if (tile.slice(-1) === '筒') return 'tong';
    if (tile.slice(-1) === '条') return 'tiao';
    return 'zi';
  }
  function tileChip(tile, big){
    return '<span class="tile ' + suitClass(tile) + (big ? ' big' : '') + '">' + esc(tile) + '</span>';
  }
  function streamUrl(t){ return '/stream/' + SID + '?start=' + t.toFixed(3) + '&speed=' + speed + '&_=' + Date.now(); }
  function frameUrl(t){ return '/frame/' + SID + '?t=' + t.toFixed(3) + '&_=' + Date.now(); }
  function showSnapshot(t){ img.src = frameUrl(t); }
  function startStream(t){ img.src = streamUrl(t); }

  function updateClock(){
    $('t-now').textContent = fmt(T);
    $('t-end').textContent = fmt(END);
    $('entry-time').textContent = fmt(T);
    if (!seekDragging) {
      var ratio = (T - START) / Math.max(0.001, END - START);
      seek.value = String(Math.round(Math.min(1, Math.max(0, ratio)) * 1000));
    }
  }
  function setPlaying(p){
    if (p) {
      if (T >= END - 0.02) T = START;
      playing = true;
      btnPlay.textContent = '⏸ 暂停';
      lastTs = performance.now();
      startStream(T);
    } else {
      playing = false;
      btnPlay.textContent = '▶ 播放';
      showSnapshot(Math.max(START, Math.min(T, END - 0.05)));
    }
    updateClock();
    poll();
  }
  function seekTo(t){
    T = Math.min(END, Math.max(START, t));
    updateClock();
    if (playing) startStream(T); else showSnapshot(Math.max(START, Math.min(T, END - 0.05)));
    poll();
  }
  function loop(ts){
    var dt = Math.min(0.3, Math.max(0, (ts - lastTs) / 1000));
    lastTs = ts;
    if (playing) {
      T += dt * speed;
      if (T >= END) { T = END; setPlaying(false); return; }
      updateClock();
      if (ts - lastPollTs > 380) { lastPollTs = ts; poll(); }
    }
    requestAnimationFrame(loop);
  }

  function poll(){
    if (pollBusy) { pollAgain = true; return; }
    pollBusy = true;
    fetch('/api/glasses/' + SID + '?t=' + T.toFixed(3), {cache: 'no-store'})
      .then(function(res){ return res.ok ? res.json() : null; })
      .then(function(data){ if (data) render(data); })
      .catch(function(){ /* 忽略瞬时网络错误 */ })
      .then(function(){
        pollBusy = false;
        if (pollAgain) { pollAgain = false; poll(); }
      });
  }

  function renderCounter(groups){
    counterEl.innerHTML = (groups || []).map(function(g){
      var cells = (g.tiles || []).map(function(c){
        var cls = 'cell ' + suitClass(c.tile);
        if (c.remaining <= 0) cls += ' rem-0';
        else if (c.remaining <= 1) cls += ' rem-low';
        else if (c.remaining === c.total) cls += ' rem-full';
        return '<div class="' + cls + '" title="' + esc(c.tile) + '：共 ' + c.total + ' 张，已见 ' + c.seen + ' 张，剩余 ' + c.remaining + ' 张">' +
          '<span class="tl">' + esc(c.tile) + '</span><span class="rn">' + c.remaining + '</span></div>';
      }).join('');
      return '<div class="cgroup"><div class="cgroup-title">' + esc(g.group) + '</div><div class="cgrid">' + cells + '</div></div>';
    }).join('') || '<div class="muted">暂无牌池信息</div>';
  }

  function renderChecks(checks){
    if (!checks || !checks.length) {
      checksEl.innerHTML = '<span class="muted">录入本家手牌后显示</span>';
      return;
    }
    checksEl.innerHTML = checks.map(function(c){
      var cls = c.ok === true ? 'ok' : (c.ok === false ? 'bad' : '');
      var ic = c.ok === true ? '✓' : (c.ok === false ? '✕' : 'i');
      return '<div class="check ' + cls + '"><span class="ic">' + ic + '</span><div><div>' + esc(c.name) +
        '</div><div class="detail">' + esc(c.detail) + '</div></div></div>';
    }).join('');
  }

  function renderHandAnalysis(a){
    if (!a || !a.available) {
      handAnalysisEl.innerHTML = '<span class="muted">' + esc((a && a.note) || '识别到 13/14 张手牌后自动分析') + '</span>';
      return;
    }
    var html = '<div style="font-size:12px;margin-bottom:4px">当前：<b style="color:#5eead4">' + esc(a.shanten_label) + '</b>（手牌 ' + a.hand_count + ' 张）</div>';
    if (a.recommendations && a.recommendations.length) {
      html += a.recommendations.map(function(r, i){
        var waits = (r.waits || []).slice(0, 5).map(function(w){ return esc(w.tile) + '(' + w.remaining + ')'; }).join('、');
        return '<div class="check ok" style="margin:3px 0"><span class="ic">' + (i+1) + '</span><div><div>打 <b>' + esc(r.discard) +
          '</b> → ' + esc(r.shanten_label) + '，进张 <b>' + r.waits_total + '</b> 张</div>' +
          '<div class="detail">' + (waits ? '有效牌：' + waits : '暂无有效牌') + '</div></div></div>';
      }).join('');
    } else {
      var waits = (a.waits || []).slice(0, 8).map(function(w){ return esc(w.tile) + '(' + w.remaining + ')'; }).join('、');
      html += '<div class="muted">听牌/进张：' + (waits || '暂无') + '（共 ' + (a.waits_total || 0) + ' 张）</div>';
    }
    html += '<div class="muted" style="margin-top:4px">' + esc(a.note || '') + '</div>';
    handAnalysisEl.innerHTML = html;
  }

  function renderHidden(h){
    if (!h || !h.by_player) {
      hiddenEl.innerHTML = '<span class="muted">暂无未见牌数据</span>';
      return;
    }
    var html = Object.keys(h.by_player).map(function(name){
      var info = h.by_player[name] || {};
      var top = (info.top || []).slice(0, 4).map(function(t){
        return '<span class="danger-chip" style="background:rgba(94,234,213,.12);color:#99f6e4;border-color:rgba(94,234,213,.3)">' +
          esc(t.tile) + ' ' + Math.round((t.prob || 0) * 100) + '%</span>';
      }).join('');
      return '<div class="opp"><b>' + esc(name) + '</b> 约 ' + (info.hand_size || 13) + ' 张暗牌：' + (top || '<span class="muted">—</span>') + '</div>';
    }).join('');
    html += '<div class="muted" style="margin-top:3px">未见牌 ' + (h.unseen_total || 0) + ' 张｜' + esc(h.note || '') + '</div>';
    hiddenEl.innerHTML = html;
  }

  function renderOpponents(opponents, data){
    var title = $('opponents-title');
    var auto = !!(data && data.recognition && data.recognition.auto);
    var ownerOff = !!(data && data.owner_enabled === false);
    if (title) {
      title.textContent = ownerOff
        ? '对手推演（归属已关闭：自动识别牌统一见“未归属”，这里只按你的标记推演）'
        : auto
          ? '对手出牌与推演（你标记的 + 自动识别按轮转判定的）'
          : '对手推演（按你的记牌：听牌风险 / 危险牌 / 标签）';
    }
    var list = opponents || [];
    if (!list.length) {
      opponentsEl.innerHTML = '<span class="muted">' + (auto
        ? '还没有对手出牌。牌上桌、确认是谁打的之后，这里会按人列出。'
        : '还没有对手出牌。') + '</span>';
      return;
    }
    var anyInferred = list.some(function(p){ return p.inferred; });
    var html = list.map(function(p){
      var tags = (p.tags || []).map(function(t){ return '<span class="meld-chip">' + esc(t) + '</span>'; }).join('');
      var danger = (p.danger_tiles || []).map(function(t){ return '<span class="danger-chip">' + esc(t) + '</span>'; }).join('');
      var nMarked = p.marked_count || 0, nAuto = p.auto_count || 0;
      var src = (nMarked || nAuto) ? '<span class="muted">（标记 ' + nMarked + '· 自动识别 ' + nAuto + '）</span>' : '';
      var tiles = (p.visible_tiles || []).map(function(t, i){
        // 前 marked_count 张是用户标记的，其余是自动识别按轮转判定的（虚线框）
        var isAuto = i >= nMarked;
        return '<span class="tile ' + suitClass(t) + (isAuto ? ' auto' : '') + '"' +
          (isAuto ? ' title="自动识别，按轮转规则判定是这家打的"' : '') + '>' + esc(t) + '</span>';
      }).join('');
      return '<div class="opp"><b>' + esc(p.name) + '</b>：已出 ' + (p.discard_count || 0) + ' 张' + src +
        (p.last_discard ? '，最近 ' + esc(p.last_discard) : '') +
        (p.inferred ? '｜听牌风险 ' + esc(p.tenpai_hint || '—') : '') +
        (tags ? '<div style="margin-top:2px">' + tags + '</div>' : '') +
        '<div class="hand-row" style="margin-top:2px">' + (tiles || '<span class="muted">暂无出牌</span>') + '</div>' +
        (p.inferred ? '<div style="margin-top:2px">' + (danger ? '危险牌：' + danger : '<span class="muted">暂无危险牌提示</span>') + '</div>' : '') +
        '</div>';
    }).join('');
    if (auto) {
      html += '<div class="muted">听牌风险 / 危险牌的推演只基于你标记过的牌，不含自动识别判定的出牌。</div>';
    }
    opponentsEl.innerHTML = html;
  }

  // 牌河：你标记的 + 自动识别按轮转判定的（虚线框），同一张牌只算一次；标记里不符合规则的高亮
  var MELD_NAMES = {peng: '碰', chi: '吃', ming_gang: '明杠', gang: '杠', an_gang: '暗杠', bu_gang: '补杠'};
  function autoMeldChip(m, ownerOff){
    var label = MELD_NAMES[m.action] || m.action || '副露';
    var tiles = (m.tiles && m.tiles.length ? m.tiles : [m.tile]).filter(Boolean).join(' ');
    var tip = '自动识别到的副露（不计入牌河）' + (ownerOff ? '；归属已关闭' : (m.uncertain ? '；归属待确认' : '；依据 ' + (m.source || '画面')));
    return '<span class="meld-chip" title="' + esc(tip) + '">' + esc(label) + ' ' + esc(tiles) +
      ((m.from_player && !ownerOff) ? ' ←' + esc(m.from_player) : '') +
      ((m.uncertain && !ownerOff) ? ' <small>待确认</small>' : '') + '</span>';
  }
  function renderMarkedEvents(data){
    if (!markedEl) return;
    data = data || {};
    var records = data.records || [];
    var rivers = data.rivers || {};
    var pending = data.pending || [];
    var issues = data.mark_issues || [];
    var autoMelds = (data.melds || []).filter(function(m){ return m && m.action; });
    var auto = !!(data.recognition && data.recognition.auto);
    var ownerOff = data.owner_enabled === false;
    if (ownerOff) autoMelds = autoMelds.map(function(m){ return Object.assign({}, m, {player: '', from_player: '', uncertain: false}); });
    var mtEl = $('marked-title');
    if (mtEl) mtEl.textContent = ownerOff
      ? '未归属 · 自动识别出的牌（同一张牌只算一次）'
      : '牌河 · 谁打了什么（同一张牌只算一次）';
    var unowned = rivers['未归属'] || null;
    var order = PLAYERS.slice();
    if (unowned && ((unowned.auto || []).length || (unowned.ordered || []).length)) order.push('未归属');
    records.forEach(function(r){
      if (r && r.player && order.indexOf(r.player) < 0) order.push(r.player);
    });
    autoMelds.forEach(function(m){
      if (m && m.player && order.indexOf(m.player) < 0) order.push(m.player);
    });
    var nMarked = 0, nAuto = 0;
    order.forEach(function(p){
      var r = rivers[p] || {};
      nMarked += (r.marked || []).length;
      nAuto += (r.auto || []).length;
    });
    var html = '';
    if (issues.length){
      var dupN = issues.filter(function(i){ return i.type === 'duplicate'; }).length;
      var turnN = issues.length - dupN;
      var parts = [];
      if (dupN) parts.push(dupN + ' 条重复标记');
      if (turnN) parts.push(turnN + ' 处同一个人连出两张（不符合规则）');
      html += '<div class="issue-box">⚠ ' + parts.join('、') + (auto ? '：' : '：') +
        issues.slice(0, 3).map(function(i){ return esc(i.text); }).join('；') + (issues.length > 3 ? '…' : '') +
        '. 到【录入 / 纠错】里删掉记错的那条，牌河和记牌会跟着改正' +
        '<button type="button" class="mini danger marks-dedupe-btn"' + (dupN ? '' : ' style="display:none"') + '>删除重复标记</button></div>';
    }
    var oc = data.order_check || null;
    if (!ownerOff && oc && oc.ok === false && (oc.violations || []).length){
      html += '<div class="issue-box">⚠ 出牌顺序不符合逆时针轮转（庄家先出、逆时针，没人吃碰杠时各家张数最多差 1 张）：' +
        esc(oc.summary || '') + '. 点“待确认”核对归属，或到【录入 / 纠错】改正记错的牌。</div>';
    }
    if (!nMarked && !nAuto && !records.length && !autoMelds.length){
      markedEl.innerHTML = html + '<span class="muted">还没有人出牌' +
        (auto ? (ownerOff ? '；桌面牌识别后统一显示在“未归属”，需要判断谁打的可在顶部开启“归属”' : '；第一张牌上桌后会请你点一下是谁打的，之后按逆时针轮转自动归属') : '') + '</span>';
      return;
    }
    html += '<div class="muted" style="margin-bottom:4px">共 ' + (nMarked + nAuto) + ' 张：你标记 ' + nMarked + ' 张' +
      (nAuto ? '、自动识别 ' + nAuto + ' 张' : '') +
      (ownerOff ? '（归属显示已关闭，只显示牌名）' : '') +
      (pending.length ? '、<span style="color:#fde68a">待确认 ' + pending.length + ' 张</span>' : '') +
      (autoMelds.length ? '、自动副露 ' + autoMelds.length + ' 组' : '') + '</div>';
    html += order.map(function(p){
      var r = rivers[p] || {};
      var isUnowned = (p === '未归属');
      var marked = r.marked || [], autoTiles = r.auto || [];
      var items = records.filter(function(x){ return x && x.player === p; });
      var melds = items.filter(function(x){ return x.action !== 'discard'; });
      var autoMeldHtml = autoMelds.filter(function(m){ return m.player === p; }).map(function(m){ return autoMeldChip(m, ownerOff); }).join('');
      if (!marked.length && !autoTiles.length && !melds.length && !autoMeldHtml) return '';
      var discRecs = items.filter(function(x){ return x.action === 'discard'; });
      var chips = marked.map(function(t, i){
        var rec = discRecs[i];
        var issue = rec && rec.issue;
        return '<span class="tile ' + suitClass(t) + (issue ? ' issue' : '') + '"' +
          (rec ? ' title="' + esc('t=' + fmtT(rec.timestamp) + (issue ? ' · ' + rec.issue_text : '')) + '"' : '') + '>' + esc(t) + '</span>';
      }).join('');
      var autoTitle = isUnowned
        ? '自动识别 · 归属显示已关闭，只显示牌名'
        : '自动识别，按轮转规则判定是这家打的';
      var autoHtml = autoTiles.map(function(t){
        return '<span class="tile auto ' + suitClass(t) + '" title="' + esc(autoTitle) + '">' + esc(t) + '</span>';
      }).join('');
      var meldHtml = melds.map(function(x){
        return '<span class="meld-chip">' + esc(x.action_label || x.action) +
          (x.tile ? ' ' + esc(x.tile) : '') + (x.from_player ? ' ←' + esc(x.from_player) : '') + '</span>';
      }).join('');
      var cntTxt = isUnowned
        ? ('已识别 ' + autoTiles.length + ' 张 · 归属已关')
        : ('已出 ' + (marked.length + autoTiles.length) + ' 张');
      return '<div class="river"><div class="river-h"><b>' + esc(isUnowned ? '未归属（统一显示）' : p) + '</b> ' +
        '<span class="cnt">' + cntTxt + '</span></div>' +
        '<div class="hand-row">' + (chips || '') + autoHtml + meldHtml + autoMeldHtml + '</div></div>';
    }).join('');
    var unknownMelds = autoMelds.filter(function(m){ return !m.player || PLAYERS.indexOf(m.player) < 0; });
    if (unknownMelds.length){
      html += '<div class="river"><div class="river-h"><b>副露</b> <span class="cnt">' +
        (ownerOff ? '自动识别 · 未归属' : '自动识别 · 归属待确认') + '</span></div>' +
        '<div class="hand-row">' + unknownMelds.map(function(m){ return autoMeldChip(m, ownerOff); }).join('') + '</div></div>';
    }
    markedEl.innerHTML = html;
  }

  function renderPlayerRivers(data){
    var layer = $('player-rivers');
    if (!layer) return;
    var rivers = (data && data.rivers) || {};
    var names = [PLAYERS[0] || '我', PLAYERS[1] || '下家', PLAYERS[2] || '对家', PLAYERS[3] || '上家'];
    var positions = ['bottom','right','top','left'];
    layer.innerHTML = names.map(function(name, i){
      var items = (rivers[name] && rivers[name].ordered) || [];
      if (!items.length) return '';
      var chips = items.map(function(item){
        var tile = String(item.tile || '?'), auto = item.source === 'auto';
        return '<span class="tile ' + suitClass(tile) + (auto ? ' auto' : '') + '" title="' +
          esc(fmtT(item.t || 0) + (auto ? ' · 自动识别' : ' · 手动记录')) + '">' + esc(tile) + '</span>';
      }).join('');
      return '<div class="player-river ' + positions[i] + '"><div class="pr-head">' + esc(name) +
        ' · ' + items.length + '张</div><div class="pr-tiles">' + chips + '</div></div>';
    }).join('');
  }

  // 同步单个未归属 chip 的牌名/花色样式/提示（新建与复用都走这里，杜绝"计数更新但牌名不显示"）
  function syncUnownedChip(node, it){
    if (!node) return;
    var tile = String((it && it.tile) || '?');
    if (node.textContent !== tile) node.textContent = tile;
    var cls = 'tile auto ' + suitClass(tile);
    if (node.className !== cls) node.className = cls;
    var title = ((it && it.t != null) ? fmtT(it.t) + ' · ' : '') + '自动识别 · 未归属（归属已关）';
    if (node.getAttribute('title') !== title) node.setAttribute('title', title);
  }
  // 未归属统一显示栏：归属关闭时所有自动识别到的桌面出牌按时间顺序集中显示（全屏/沉浸也可见）
  function renderUnownedRiver(data){
    var box = $('hud-unowned-river');
    if (!box) return;
    data = data || {};
    var ownerOff = data.owner_enabled === false;
    var un = (data.rivers && data.rivers['未归属']) || null;
    var items = (un && (un.ordered && un.ordered.length ? un.ordered : (un.auto || []).map(function(t){ return {tile: t}; }))) || [];
    if (!ownerOff) { box.style.display = 'none'; return; }
    box.style.display = '';
    var cnt = $('hud-unowned-count'); if (cnt) cnt.textContent = items.length + ' 张';
    var tilesEl = $('hud-unowned-tiles'); if (!tilesEl) return;
    if (!items.length) {
      tilesEl.innerHTML = '<span class="muted">等待识别桌面打出的牌…（识别到后按时间顺序统一显示在这里）</span>';
      return;
    }
    // 键控增量更新：key 序列未变时不重建 DOM（避免每次轮询闪动），只增删真变化的牌节点；
    // 新建与复用的节点都会同步牌名/花色样式/提示，杜绝"只更新计数、chip 不显示"的问题。
    var seenKey = {};
    var wantKeys = items.map(function(it, idx){
      var base = it.track_id != null ? ('t' + it.track_id)
        : ('i' + idx + '_' + (it.tile || '') + '_' + (it.t || 0));
      var k = base, occ = 1;
      while (seenKey[k]) { k = base + '#' + (occ++); }   // 重复 key 去重，避免节点丢失/残留
      seenKey[k] = true;
      return k;
    });
    var curNodes = Array.prototype.slice.call(tilesEl.querySelectorAll('.tile.auto[data-ukey]'));
    var same = (curNodes.length === items.length) && wantKeys.every(function(k, i){
      return curNodes[i].dataset.ukey === k;
    });
    if (same) {
      // key 序列一致仍可能内容变化（同 track_id 牌名改变）：逐个同步，不重建
      items.forEach(function(it, i){ syncUnownedChip(curNodes[i], it); });
      return;
    }
    var byKey = {}, keep = {};
    curNodes.forEach(function(n){ if (!(n.dataset.ukey in byKey)) byKey[n.dataset.ukey] = n; });
    var prevNode = null;
    wantKeys.forEach(function(k, idx){
      var it = items[idx], node;
      if (byKey[k]) { node = byKey[k]; delete byKey[k]; }
      else { node = document.createElement('span'); node.dataset.ukey = k; }
      keep[k] = true;
      syncUnownedChip(node, it);
      var anchor = prevNode ? prevNode.nextSibling : tilesEl.firstChild;
      if (node !== anchor) tilesEl.insertBefore(node, anchor);
      prevNode = node;
    });
    Array.prototype.slice.call(tilesEl.childNodes).forEach(function(n){
      var nk = (n.dataset && n.dataset.ukey);
      if (!nk || !keep[nk]) tilesEl.removeChild(n);   // 清掉旧 key 节点与空态占位文案
    });
  }

  // ---------------- 学习模式：画面识别框 + 点击纠正 ----------------
  // 把原图坐标的检测框映射到 contain 显示的画面上，返回 {left,top,width,height} 像素
  function boxToScreen(box, fw, fh){
    var stage = $('stage'), im = img;
    var cw = stage.clientWidth, ch = stage.clientHeight;
    var nw = im.naturalWidth || fw, nh = im.naturalHeight || fh;
    if (!nw || !nh || !fw || !fh || !box || box.length < 4) return null;
    var sc = Math.min(cw / nw, ch / nh);
    var dw = nw * sc, dh = nh * sc;
    var ox = (cw - dw) / 2, oy = (ch - dh) / 2;
    // 检测框是原图(fw×fh)坐标；画面内容按 natural 尺寸 contain，比例一致
    var rx = fw / nw, ry = fh / nh;
    return {
      left: ox + (box[0] / rx) * sc,
      top: oy + (box[1] / ry) * sc,
      width: ((box[2] - box[0]) / rx) * sc,
      height: ((box[3] - box[1]) / ry) * sc
    };
  }

  function renderLearnBoxes(data){
    var layer = $('recog-layer');
    if (!layer) return;
    if (!learnMode || !data || !data.recognition || !data.recognition.auto){
      layer.innerHTML = '';
      return;
    }
    var fw = data.recognition.frame_w, fh = data.recognition.frame_h;
    var ownerOff = data.owner_enabled === false;
    var handRows = data.own_hand_rows || [];
    // “开局就有”的检测（predeal：还没发牌时桌上的筹码、骰子盘之类）不算牌：不画框、不用用户处理
    var tableRows = (data.table_tiles || []).filter(function(r){ return !r.predeal; });
    var html = '';
    function addBox(row, kind, idx){
      var r = boxToScreen(row.box, fw, fh);
      if (!r || r.width < 2 || r.height < 2) return;
      var corrected = row.corrected ? ' corrected' : '';
      var learned = (row.learned || row.learned_source === 'annotation') ? ' learned' : '';
      var uncertain = (kind === 'table' && !ownerOff && !row.owner_hidden && (row.zone_uncertain || !row.zone)) ? ' uncertain' : '';
      // 牌名已确认就正常显示牌名；归属未定只用中性弱样式提示，不在 label 上拼接状态文字
      var label = esc(row.tile || '?') +
        (row.learned_source === 'annotation' ? ' <small>·你教的</small>' : '');
      var tipText = row.learned_note ? (row.learned_note + '（点击可纠正）') : '点击纠正这张牌';
      if (uncertain && !ownerOff) tipText += '；归属待确认：点击选择是谁打的';
      var tip = ' title="' + esc(tipText) + '"';
      html += '<div class="recog-box ' + kind + uncertain + corrected + learned + '" data-kind="' + kind + '" data-idx="' + idx + '"' +
        ' style="left:' + r.left.toFixed(1) + 'px;top:' + r.top.toFixed(1) + 'px;width:' + r.width.toFixed(1) +
        'px;height:' + r.height.toFixed(1) + 'px"' + tip + '>' +
        '<span class="lbl">' + label + '</span></div>';
    }
    if (showHandBoxes) handRows.forEach(function(row, i){ addBox(row, 'hand', i); });
    tableRows.forEach(function(row, i){ addBox(row, 'table', i); });
    layer.innerHTML = html;
  }

  // 普通模式桌面牌名叠加层：默认只画"当前画面可见 + 已确认"的桌面牌（框+牌名）。
  // 原始检测精确率约 55%，tentative 未确认行全画会满屏假框，故默认不画；meld（副露）用虚线弱化。
  // 可用 MAHJONG_TABLE_OVERLAY_TENTATIVE 语义在前端没有，这里用 JS 变量 tableOverlayTentative 预留（默认 false）。
  var tableOverlayTentative = false;
  function renderTableOverlay(data){
    var layer = $('table-overlay');
    if (!layer) return;
    if (!tableOverlayOn || learnMode){ layer.innerHTML = ''; return; }
    var rec = (data && data.recognition) || {};
    var fw = rec.frame_w, fh = rec.frame_h;
    if (!fw || !fh){ layer.innerHTML = ''; return; }
    var rows = (data && data.table_tiles) || [];
    var html = '';
    rows.forEach(function(row){
      if (!row || row.predeal || row.claimed) return;
      var confirmed = !!row.confirmed || !row.tentative;
      if (!confirmed && !tableOverlayTentative) return;
      var r = boxToScreen(row.box, fw, fh);
      if (!r || r.width < 3 || r.height < 3) return;
      var cls = 'tbox' + (row.meld ? ' meld' : '');
      html += '<div class="' + cls + '" style="left:' + r.left.toFixed(1) + 'px;top:' + r.top.toFixed(1) +
        'px;width:' + r.width.toFixed(1) + 'px;height:' + r.height.toFixed(1) + 'px"><span class="tname">' +
        esc(row.tile || '?') + '</span></div>';
    });
    layer.innerHTML = html;
  }

  // ---------------- 识别诊断模式：检测/轨迹叠加 + 中间结果面板 ----------------
  function diagStateClass(state){
    var s = String(state || 'unknown');
    var ok = ['stable','confirmed','moving','occluded','reappeared','collision','pending_association','unknown','removed'];
    return ok.indexOf(s) >= 0 ? s : 'unknown';
  }
  function fmtTop3(list){
    if (!list || !list.length) return '—';
    return list.slice(0, 3).map(function(x){
      var p = Number(x.p != null ? x.p : (x.share || 0));
      return esc(x.tile || '?') + ' ' + p.toFixed(2);
    }).join(' / ');
  }
  function diagOwnerText(t){
    return (t.owner === 'unknown' || !t.owner) ? '?' : t.owner;
  }
  function trDesc(x){
    x = x || {};
    var tt = (x.t != null) ? Number(x.t).toFixed(1) + 's ' : '';
    var tid = (x.track_id != null) ? '#' + x.track_id + ' ' : '';
    switch (x.type){
      case 'new_track': return tt + '新轨迹 ' + tid + (x.tile || '?') + ' (det D' + (x.det_id == null ? '—' : x.det_id) + ', ' + (x.motion_state || '') + ')';
      case 'removed_track': return tt + '轨迹移除 ' + tid + (x.tile || '?') + (x.event_id ? '（事件 #' + x.event_id + '）' : '');
      case 'occluded': return tt + '进入遮挡 ' + tid + (x.from ? '（原 ' + x.from + '）' : '');
      case 'reappeared': return tt + '遮挡后重新出现 ' + tid + (x.to ? '（' + x.to + '）' : '');
      case 'moving': return tt + '开始移动 ' + tid;
      case 'settled': return tt + '落定稳定 ' + tid;
      case 'moved': return tt + '身份转移/位置变化 ' + tid + ' ' + JSON.stringify(x.prev_bbox || []) + ' → ' + JSON.stringify(x.bbox || []);
      case 'jump': return tt + '位置跳变 ' + tid + ' ' + (x.dist_tiles != null ? x.dist_tiles + ' 张牌' : '');
      case 'collision': return tt + '碰撞隔离 ' + tid;
      case 'pending_association': return tt + '身份待确认 ' + tid + ' 候选 ' + JSON.stringify(x.candidates || []);
      case 'owner_changed': return tt + '归属变化 ' + tid + ' ' + (x.from || '?') + ' → ' + (x.to || '?') + '（' + (x.owner_source || '') + ' ' + Number(x.owner_conf || 0).toFixed(2) + '）';
      case 'tile_changed': return tt + '牌名变化 ' + tid + ' ' + (x.from || '?') + ' → ' + (x.to || '?');
      case 'event_bound': return tt + '绑定牌局事件 ' + tid + ' → #' + x.event_id + ' ' + (x.tile || '?') + ' / ' + (x.owner || '?');
      case 'det_reassigned': return tt + '检测编号切换 ' + tid + ' D' + x.from_det + ' → D' + x.to_det;
      case 'state_change': return tt + '状态 ' + tid + ' ' + (x.from || '?') + ' → ' + (x.to || '?');
      default: return tt + (x.type || '变化') + ' ' + tid;
    }
  }
  function renderDiag(data){
    var layer = $('diag-layer'), panel = $('diag-panel');
    if (!layer || !panel) return;
    if (!diagMode){
      layer.innerHTML = ''; panel.classList.remove('open');
      $('diag-panel-toggle').style.display = 'none'; return;
    }
    panel.classList.toggle('open', !!diagPanelOpen);
    $('diag-panel-toggle').style.display = 'block';
    var rec = (data && data.recognition) || {};
    var diag = (data && data.diagnostics) || null;
    if (!diag){
      layer.innerHTML = '';
      panel.innerHTML = '<h5><span>识别诊断</span></h5><div class="muted">' +
        (data && data.diag_enabled ? '等待识别线程产生诊断帧…' : '诊断未开启（点上方“识别诊断”按钮开启）') + '</div>';
      return;
    }
    var fw = diag.frame_w || rec.frame_w || 0, fh = diag.frame_h || rec.frame_h || 0;
    var targets = diag.targets || [], dets = diag.raw_dets || [];
    var html = '';
    // 原始检测（含被过滤掉的）：细虚线框 + D编号；被拒绝的用红色虚线
    dets.forEach(function(d){
      if (!d || !d.bbox) return;
      var r = boxToScreen(d.bbox, fw, fh);
      if (!r || r.width < 2 || r.height < 2) return;
      var bad = (d.status !== 'kept' && d.status !== 'hand');
      var why = d.status === 'rejected' ? (d.reject_reason || 'rejected') : d.status;
      html += '<div class="diag-det' + (bad ? ' rejected' : '') + '" style="left:' + r.left.toFixed(1) + 'px;top:' + r.top.toFixed(1) +
        'px;width:' + r.width.toFixed(1) + 'px;height:' + r.height.toFixed(1) + 'px" title="原始检测 D' + esc(d.det_id) + ' ' +
        esc(d.tile) + ' ' + Number(d.conf || 0).toFixed(2) + ' · ' + esc(why) + '">' +
        '<span class="did">D' + esc(d.det_id) + (bad ? '·' + esc(why) : '') + '</span></div>';
    });
    // 轨迹目标：不同颜色/线型区分稳定/移动/遮挡/待确认/已确认/碰撞；归属未知显示 ?
    targets.forEach(function(t){
      if (!t || !t.bbox) return;
      var r = boxToScreen(t.bbox, fw, fh);
      if (!r || r.width < 2 || r.height < 2) return;
      var st = diagStateClass(t.motion_state);
      var own = diagOwnerText(t);
      var conf = Number(t.class_conf || 0).toFixed(2);
      var lbl = '<b>#' + esc(t.track_id) + '</b> D' + esc(t.det_id == null ? '—' : t.det_id) + ' ' + esc(t.tile || '?') +
        ' <small>' + conf + '</small> <span class="' + (own === '?' ? 'own-unknown' : '') + '">' + esc(own) + '</span>' +
        '<br><span class="t3">top3 ' + fmtTop3(t.class_top3) + '</span>';
      html += '<div class="diag-box ' + st + (diagSel === t.track_id ? ' selected' : '') + '" data-track="' + esc(t.track_id) + '"' +
        ' style="left:' + r.left.toFixed(1) + 'px;top:' + r.top.toFixed(1) + 'px;width:' + r.width.toFixed(1) + 'px;height:' + r.height.toFixed(1) + 'px"' +
        ' title="点击查看完整诊断">' + '<span class="dlbl">' + lbl + '</span></div>';
    });
    layer.innerHTML = html;
    renderDiagPanel(data);
  }
  function renderDiagPanel(data){
    var panel = $('diag-panel');
    if (!panel) return;
    var rec = (data && data.recognition) || {};
    var diag = (data && data.diagnostics) || {};
    var targets = diag.targets || [];
    var t = null;
    for (var i = 0; i < targets.length; i++){
      if (String(targets[i].track_id) === String(diagSel)){ t = targets[i]; break; }
    }
    var html = '';
    function kv(k, v){ return '<div><b>' + k + '</b></div><div class="v">' + v + '</div>'; }
    if (!t){
      var stCount = {};
      targets.forEach(function(x){ var k = diagStateClass(x.motion_state); stCount[k] = (stCount[k] || 0) + 1; });
      var ev = diag.events || {};
      var trs = diag.transitions || [];
      html += '<h5 title="拖动这里可移动诊断面板"><span>识别诊断 · 帧 ' + esc(diag.frame != null ? diag.frame : '—') + ' · t=' + Number(diag.t || 0).toFixed(1) + 's</span>' +
        '<button type="button" id="diag-close" class="mini">收起</button></h5>';
      if (diag.note) html += '<div class="muted" style="margin-bottom:4px">' + esc(diag.note) + '</div>';
      html += '<div class="muted">源帧 t=' + (diag.source_t != null ? Number(diag.source_t).toFixed(1) + 's' : '—') +
        (diag.saved ? ' · 回放' : '') + ' · 轨迹 ' + targets.length + ' 个 · 原始检测 ' + (diag.raw_dets || []).length + ' 个' +
        (rec.stale_s ? ' · 滞后 ' + Number(rec.stale_s).toFixed(1) + 's' : '') + '</div>';
      var parts = Object.keys(stCount).map(function(k){ return k + ' ' + stCount[k]; }).join('、');
      html += '<div class="sec-t">状态分布</div><div>' + (parts || '—') + '</div>';
      var turn = diag.turn || {};
      if (Object.keys(turn).length){
        html += '<div class="sec-t">轮转</div><div>上一位 ' + esc(turn.last_player || '—') + ' → 该 ' + esc(turn.next_player || '—') +
          ' 出牌 · ' + (turn.turn_certain ? '确定' : '不确定') +
          (turn.conflict ? ' · 冲突 ' + turn.conflict : '') + (turn.collision ? ' · 碰撞 ' + turn.collision : '') + '</div>';
      }
      var created = ev.created || [], skipped = ev.skipped || [], updated = ev.updated || [];
      html += '<div class="sec-t">本帧事件层</div>';
      html += '<div>新建 ' + created.length + ' 条' + (created.length ? '：' + created.map(function(e){ return '#' + e.event_id + ' ' + esc(e.tile) + '/' + esc(e.player); }).join('、') : '') + '</div>';
      if (updated.length) html += '<div>补归属 ' + updated.map(function(e){ return '#' + e.event_id + '→' + esc(e.player); }).join('、') + '</div>';
      if (skipped.length){
        html += '<div class="muted">未生成事件 ' + skipped.length + ' 个：' + skipped.slice(0, 6).map(function(s){ return '#' + esc(s.track_id) + ' ' + esc(s.reason); }).join('、') + (skipped.length > 6 ? '…' : '') + '</div>';
      }
      if (trs.length){
        html += '<div class="sec-t">状态变化</div>' + trs.slice(-8).map(function(x){
          var cls = (x.type === 'collision' || x.type === 'owner_changed' || x.type === 'tile_changed') ? ' warn' : ((x.type === 'event_bound' || x.type === 'settled') ? ' ok' : '');
          return '<div class="tr-item' + cls + '">' + esc(trDesc(x)) + '</div>';
        }).join('');
      }
      html += '<div class="sec-t">操作</div>' +
        '<div><button type="button" id="diag-annotate" class="mini">框选新牌（漏检）</button> ' +
        '<span class="muted">自动暂停，可拖框新建轨迹，不覆盖旧牌</span></div>' +
        '<div class="muted">点画面上的诊断框查看该目标的 15 项诊断字段；诊断只记录，不改识别结果。</div>';
      panel.innerHTML = html;
      var btn = $('diag-close');
      if (btn) btn.addEventListener('click', function(){
        diagPanelOpen = false; panel.classList.remove('open');
      });
      var annBtn = $('diag-annotate');
      if (annBtn) annBtn.addEventListener('click', function(){
        if (!learnMode) setLearnMode(true);
        setPlaying(false);
        panel.classList.remove('open');
        var tip = $('learn-tip');
        if (tip) tip.textContent = '漏检纠正：在新牌上拖框 → 勾选“新打的牌”→ 选牌名和归属；旧牌不会被覆盖';
      });
      return;
    }
    html += '<h5 title="拖动这里可移动诊断面板"><span>诊断 · track #' + esc(t.track_id) + ' / det D' + esc(t.det_id == null ? '—' : t.det_id) + '</span>' +
      '<button type="button" id="diag-back" class="mini">返回总览</button></h5>' +
      '<div><button type="button" id="diag-fix-box" class="mini">纠正这个框（改牌名/归属）</button></div>';
    var quad = t.quad ? JSON.stringify(t.quad) : '—（模型未输出四角点）';
    html += '<div class="kv">' +
      kv('det_id', esc(t.det_id == null ? '—' : t.det_id)) +
      kv('track_id', esc(t.track_id)) +
      kv('bbox', esc(JSON.stringify(t.bbox || []))) +
      kv('quad', esc(quad)) +
      kv('class_top3', fmtTop3(t.class_top3)) +
      kv('class_conf', Number(t.class_conf || 0).toFixed(3)) +
      kv('motion_state', '<span class="tag">' + esc(t.motion_state) + '</span>' + (t.moved ? ' 已移动' : '') + (t.reappeared ? ' 重新出现' : '') + (t.collision ? ' 碰撞' : '')) +
      kv('association_candidates', esc((t.association_candidates || []).length ? JSON.stringify(t.association_candidates) : '—')) +
      kv('association_score', esc(t.association_score == null ? '—' : Number(t.association_score).toFixed(3))) +
      kv('owner', (t.owner === 'unknown' ? '<span class="own-unknown">? (unknown)</span>' : esc(t.owner)) + ' <span class="muted">' + esc(t.owner_source || '未知') + '</span>') +
      kv('owner_source', esc(t.owner_source || '未知') + (t.owner_source_raw ? ' <span class="muted">(' + esc(t.owner_source_raw) + ')</span>' : '')) +
      kv('owner_conf', Number(t.owner_conf || 0).toFixed(3)) +
      kv('event_id', esc(t.event_id == null ? '—（未生成事件）' : t.event_id)) +
      kv('event_status', '<span class="tag st-' + esc(t.event_status || '') + '">' + esc(t.event_status) + '</span>') +
      '</div>';
    html += '<div class="sec-t">补充（判定中间量）</div><div class="kv">' +
      kv('牌名/来源', esc(t.tile || '?') + ' <span class="muted">' + esc(t.label_source || '—') + '</span>' + (t.locked ? ' 已锁定' : ' 未锁定')) +
      kv('检测原始', esc(t.det_tile || '—') + ' / ' + Number(t.det_conf || 0).toFixed(3)) +
      kv('移动后候选', esc((t.reid_candidates || []).length ? JSON.stringify(t.reid_candidates) : '—')) +
      kv('命中/漏检', esc(t.hits) + ' / ' + esc(t.misses) + ' 帧') +
      kv('首次出现', t.first_t != null ? Number(t.first_t).toFixed(2) + 's' : '—') +
      kv('手来向', esc(t.origin_zone || '—') + ' / ' + Number(t.origin_conf || 0).toFixed(2)) +
      kv('事件牌名', esc(t.event_tile || '—') + ' · 事件归属 ' + esc(t.event_zone || '—')) +
      '</div>';
    var trs2 = (diag.transitions || []).filter(function(x){ return String(x.track_id) === String(t.track_id); });
    if (trs2.length){
      html += '<div class="sec-t">本帧该目标的变化</div>' + trs2.map(function(x){
        return '<div class="tr-item' + (x.type === 'collision' || x.type === 'owner_changed' || x.type === 'tile_changed' ? ' warn' : '') + '">' + esc(trDesc(x)) + '</div>';
      }).join('');
    }
    panel.innerHTML = html;
    var back = $('diag-back');
    if (back) back.addEventListener('click', function(){ diagSel = null; renderDiag(lastView); });
    var fixBtn = $('diag-fix-box');
    if (fixBtn) fixBtn.addEventListener('click', function(e){
      if (!learnMode) setLearnMode(true);
      setPlaying(false);
      openAnnotateCard(t.bbox, e.clientX, e.clientY);
      if ($('lc-new')) $('lc-new').checked = false;   // 这是已有轨迹：改牌名/归属，不新建
      var tip = $('learn-tip');
      if (tip) tip.textContent = '纠正已有轨迹：直接选牌名/归属，不会新建重复的牌';
    });
  }
  function setDiagUi(on){
    on = !!on;
    var was = diagMode;
    diagMode = on;
    // 只在“关闭诊断”时收起面板；开启诊断时默认展开。render() 每次轮询都会调用本函数，
    // 不能在这里无条件把 diagPanelOpen 置 false，否则面板点开后不到 1 秒就被下一次轮询关掉。
    if (on && !was) diagPanelOpen = true;
    var panelToggle = $('diag-panel-toggle');
    if (panelToggle) panelToggle.style.display = diagMode ? 'block' : 'none';
    var btn = $('btn-diag');
    if (btn){
      btn.textContent = '🔍 识别诊断：' + (diagMode ? '开' : '关');
      btn.style.background = diagMode ? 'linear-gradient(135deg,#0d9488,#0284c7)' : '';
    }
    if (!diagMode){
      diagPanelOpen = false;
      diagSel = null;
      var layer = $('diag-layer'), panel = $('diag-panel');
      if (layer) layer.innerHTML = '';
      if (panel){ panel.classList.remove('open'); panel.innerHTML = ''; }
    }
  }
  function toggleDiag(){
    if (diagBusy) return;
    diagBusy = true;
    var want = !diagMode;
    postJson('/api/glasses/' + SID + '/diag', {t: tStamp(), on: want}).then(function(res){
      if (res.ok && res.data && !res.data.error){
        setDiagUi(want);
        if (res.data.view) render(res.data.view);
        else poll();
      }
    }).catch(function(){ /* 忽略网络错误 */ }).then(function(){ diagBusy = false; });
  }

  // 识别到新牌面（画面稳定）时自动暂停，方便用户逐张纠正
  function maybeLearnPause(data){
    if (!learnMode || !playing || learnLock) return;
    var rec = data.recognition || {};
    if (!rec.auto || rec.auto_t == null || rec.fresh !== true) return;
    // 开局检测（predeal）不算牌：视频刚打开时桌上的筹码、骰子盘不该把播放停下来
    var hasFace = (data.own_hand || []).length > 0 ||
      (data.table_tiles || []).some(function(r){ return !r.predeal; });
    if (!hasFace) return;
    // 同一帧只暂停一次；每次暂停后需要用户手动继续（learnLock 由 setPlaying(true) 解除）
    if (learnPauseT != null && Math.abs(Number(rec.auto_t) - learnPauseT) < 0.6) return;
    learnPauseT = Number(rec.auto_t);
    setPlaying(false);
    var tip = $('learn-tip');
    if (tip){
      tip.textContent = '已暂停在 t=' + Number(rec.auto_t).toFixed(1) + 's：点画面上的识别框纠正，或点播放继续';
      tip.classList.remove('hidden');
    }
  }

  function fillLearnSelect(sel, values, current){
    sel.innerHTML = values.map(function(v){
      return '<option value="' + esc(v) + '"' + (v === current ? ' selected' : '') + '>' + esc(v) + '</option>';
    }).join('');
  }

  function openLearnCard(kind, idx, ev){
    var data = lastView;
    if (!data) return;
    var rows = kind === 'hand' ? (data.own_hand_rows || []) : (data.table_tiles || []);
    var row = rows[idx];
    if (!row) return;
    learnCardSel = {kind: kind, idx: idx, row: row};
    var card = $('learn-card');
    $('lc-title').textContent = '纠正识别 · ' + (kind === 'hand' ? '本家手牌' : '桌面牌') +
      '（原识别：' + (row.tile || '?') + '）';
    fillLearnSelect($('lc-tile'), TILES, row.tile);
    var zoneSel = $('lc-zone');
    zoneSel.parentElement.style.display = kind === 'table' ? '' : 'none';
    if ($('lc-context-row')) $('lc-context-row').style.display = 'none';
    if ($('lc-new-row')) $('lc-new-row').style.display = 'none';
    $('lc-save').textContent = '更正并记住';
    $('lc-delete').textContent = '忽略误检';
    if (kind === 'table') {
      // 归属没确定（待确认）的牌：默认“不改归属”，只改牌名不会把猜测的归属坐实
      var zoneNow = (row.zone && !row.zone_uncertain) ? row.zone : '';
      zoneSel.innerHTML = '<option value=""' + (zoneNow ? '' : ' selected') + '>待确认（不改归属）</option>' +
        PLAYERS.map(function(p){
          return '<option value="' + esc(p) + '"' + (p === zoneNow ? ' selected' : '') + '>' + esc(p) + '</option>';
        }).join('');
    }
    $('lc-msg').textContent = '';
    var x = Math.min(Math.max(8, ev.clientX || 80), window.innerWidth - 266);
    var y = Math.min(Math.max(56, ev.clientY || 120), window.innerHeight - 240);
    card.style.left = x + 'px';
    card.style.top = y + 'px';
    card.classList.remove('hidden');
  }

  // 学习模式拖拽画框：框住模型漏掉/框错的牌 → 弹出标注卡片（牌名/归属/不是牌/情形）
  function openAnnotateCard(box, cx, cy){
    learnCardSel = {kind: 'draw', box: box, row: null};
    var card = $('learn-card');
    $('lc-title').textContent = '标注新牌（框选 ' + Math.round(box[2] - box[0]) + '×' + Math.round(box[3] - box[1]) + '）';
    fillLearnSelect($('lc-tile'), TILES, TILES[0] || '');
    var zoneSel = $('lc-zone');
    zoneSel.parentElement.style.display = '';
    zoneSel.innerHTML = '<option value="" selected>待确认（不指定谁打的）</option>' +
      PLAYERS.map(function(p){ return '<option value="' + esc(p) + '">' + esc(p) + '</option>'; }).join('');
    if ($('lc-context-row')) $('lc-context-row').style.display = '';
    if ($('lc-context')) $('lc-context').value = 'normal';
    if ($('lc-new-row')) $('lc-new-row').style.display = '';
    if ($('lc-new')) $('lc-new').checked = true;
    $('lc-save').textContent = '标注并记住';
    $('lc-delete').textContent = '不是牌';
    $('lc-msg').textContent = '';
    var x = Math.min(Math.max(8, cx || 80), window.innerWidth - 266);
    var y = Math.min(Math.max(56, cy || 120), window.innerHeight - 260);
    card.style.left = x + 'px';
    card.style.top = y + 'px';
    card.classList.remove('hidden');
  }

  function closeLearnCard(){
    $('learn-card').classList.add('hidden');
    learnCardSel = null;
  }

  function postLearnCorrection(payload){
    return fetch('/api/glasses/' + SID + '/' + payload.action, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload.body)
    }).then(function(res){ return res.json().then(function(j){ return {ok: res.ok, data: j}; }); });
  }

  function saveLearnCorrection(deleteMode){
    if (!learnCardSel || learnLock) return;
    var sel = learnCardSel, row = sel.row;
    var tile = $('lc-tile').value;
    var zone = $('lc-zone').value;
    var body = {t: tStamp()};
    learnLock = true;
    $('lc-msg').textContent = '保存中…';
    var req;
    if (sel.kind === 'draw'){
      // 拖拽框选标注：走 /annotate（annotations 表，语义是“我教的牌/情形”，不按 6 秒时间窗）
      var ctx = $('lc-context') ? $('lc-context').value : 'normal';
      req = postLearnCorrection({action: 'annotate', body: {
        t: tStamp(), box: sel.box, tile: deleteMode ? '' : tile,
        zone: deleteMode ? '' : zone, kind: deleteMode ? 'non_tile' : 'tile',
        context: ctx,
        force_new: deleteMode ? false : !!($('lc-new') && $('lc-new').checked)
      }});
    } else if (sel.kind === 'hand'){
      // 手牌接口按整手提交：复制当前手牌，替换被点的那张
      var tiles = (lastView && lastView.own_hand ? lastView.own_hand.slice() : []);
      while (tiles.length <= sel.idx) tiles.push('');
      tiles[sel.idx] = deleteMode ? '' : tile;
      tiles = tiles.filter(function(x){ return x; });
      req = postLearnCorrection({action: 'hand', body: {t: tStamp(), tiles: tiles.join(' '), remember: !deleteMode}});
    } else {
      req = postLearnCorrection({action: 'correct', body: {
        t: tStamp(),
        // zone 留空 = 不改归属（这张牌是谁打的仍按规则判/待确认）
        // prev_tile / saved_id：回放出来的已保存行按 id 写回原识别记录（update_recognition_event）
        table: [{box: row.box, predicted: row.tile, prev_tile: row.tile,
                 // “待确认”的牌内部可能带着画面区域猜测（如 我/下家），不能把它当成已确认归属发给后端，
                 // 否则用户选同一个归属会被误判为“没有改动”
                 prev_zone: row.zone_uncertain ? '' : (row.zone || ''),
                 prev_zone_uncertain: !!row.zone_uncertain,
                 saved_id: row.saved_id || row.event_id || 0, tile: deleteMode ? '' : tile,
                 zone: deleteMode ? '' : zone, delete: !!deleteMode}]
      }});
    }
    req.then(function(out){
      if (!out.ok || out.data.error){ $('lc-msg').textContent = out.data.error || '保存失败'; return; }
      $('lc-msg').textContent = out.data.message || '已记住';
      closeLearnCard();
      poll();
    }).catch(function(e){ $('lc-msg').textContent = '保存失败：' + e; })
      .then(function(){ learnLock = false; });
  }

  function setLearnMode(on){
    learnMode = !!on;
    document.body.classList.toggle('learn-mode', learnMode);
    $('btn-learn').textContent = '🎓 学习模式：' + (learnMode ? '开' : '关');
    $('btn-learn').style.background = learnMode ? 'linear-gradient(135deg,#0d9488,#0284c7)' : '';
    $('learn-tip').classList.toggle('hidden', !learnMode);
    if (!learnMode){ $('recog-layer').innerHTML = ''; closeLearnCard(); learnPauseT = null; }
    else poll();
    if (lastView) renderTableOverlay(lastView);
  }

  // ---------------- 学习模式：拖拽画框标注（框住模型漏掉/框错的牌） ----------------
  var drawState = null;
  function clientToFrame(ev){
    var data = lastView, rec = (data && data.recognition) || {};
    var fw = rec.frame_w, fh = rec.frame_h;
    if (!fw || !fh) return null;
    var stage = $('stage');
    var rect = stage.getBoundingClientRect();
    var cw = stage.clientWidth, ch = stage.clientHeight;
    var nw = img.naturalWidth || fw, nh = img.naturalHeight || fh;
    var sc = Math.min(cw / nw, ch / nh);
    var ox = (cw - nw * sc) / 2, oy = (ch - nh * sc) / 2;
    var x = (ev.clientX - rect.left - ox) / sc;
    var y = (ev.clientY - rect.top - oy) / sc;
    if (x < 0 || y < 0 || x > fw || y > fh) return null;
    return {x: x, y: y};
  }
  function stagePos(ev){
    var rect = $('stage').getBoundingClientRect();
    return {x: ev.clientX - rect.left, y: ev.clientY - rect.top};
  }
  $('draw-layer').addEventListener('pointerdown', function(e){
    if (!learnMode || !lastView || e.button !== 0) return;
    var p = clientToFrame(e);
    if (!p) return;
    if (playing) setPlaying(false);
    var sp = stagePos(e);
    var el = document.createElement('div');
    el.className = 'draw-rect';
    el.style.left = sp.x + 'px'; el.style.top = sp.y + 'px';
    el.style.width = '0px'; el.style.height = '0px';
    $('draw-layer').appendChild(el);
    drawState = {x0: p.x, y0: p.y, sx: sp.x, sy: sp.y, el: el};
    try { e.target.setPointerCapture(e.pointerId); } catch (err) {}
    e.preventDefault();
  });
  $('draw-layer').addEventListener('pointermove', function(e){
    if (!drawState || !drawState.el) return;
    var sp = stagePos(e);
    drawState.el.style.left = Math.min(drawState.sx, sp.x) + 'px';
    drawState.el.style.top = Math.min(drawState.sy, sp.y) + 'px';
    drawState.el.style.width = Math.abs(sp.x - drawState.sx) + 'px';
    drawState.el.style.height = Math.abs(sp.y - drawState.sy) + 'px';
  });
  function finishDraw(e, cancelled){
    if (!drawState) return;
    var st = drawState;
    drawState = null;
    if (st.el && st.el.parentNode) st.el.parentNode.removeChild(st.el);
    if (cancelled) return;
    var p = clientToFrame(e);
    if (!p) return;
    var x1 = Math.min(st.x0, p.x), y1 = Math.min(st.y0, p.y);
    var x2 = Math.max(st.x0, p.x), y2 = Math.max(st.y0, p.y);
    if (x2 - x1 < 8 || y2 - y1 < 8) return;
    openAnnotateCard([Math.round(x1), Math.round(y1), Math.round(x2), Math.round(y2)], e.clientX, e.clientY);
  }
  $('draw-layer').addEventListener('pointerup', function(e){ finishDraw(e, false); });
  $('draw-layer').addEventListener('pointercancel', function(e){ finishDraw(e, true); });

  // 我教过的牌（annotations）列表：查看 / 逐条撤销
  function loadAnnotationList(){
    var list = $('ann-list');
    if (!list) return;
    list.innerHTML = '<span class="cm-empty">加载中…</span>';
    fetch('/api/glasses/' + SID + '/annotations', {cache: 'no-store'})
      .then(function(res){ return res.ok ? res.json() : null; })
      .then(function(d){
        if (!d || !d.annotations){ list.innerHTML = '<span class="cm-empty">加载失败</span>'; return; }
        var rows = d.annotations;
        if (!rows.length){ list.innerHTML = '<span class="cm-empty">还没有手动标注；学习模式里在画面上拖拽画框即可标注</span>'; return; }
        list.innerHTML = rows.map(function(r){
          var what = r.kind === 'non_tile' ? '不是牌' : (esc(r.tile || '?') + (r.zone ? ' · ' + esc(r.zone) : ' · 归属待确认'));
          return '<div class="cm-row">' +
            '<span class="cm-t">' + fmt(Number(r.t || 0)) + '</span>' +
            '<span class="cm-kind">' + esc(r.context_label || r.context || '正常') + '</span>' +
            '<span class="cm-val">' + what + '</span>' +
            '<button type="button" class="mini danger ann-del" data-id="' + esc(r.id) + '">撤销</button>' +
            '</div>';
        }).join('');
      })
      .catch(function(){ list.innerHTML = '<span class="cm-empty">加载失败，请重试</span>'; });
  }
  $('btn-ann-refresh').addEventListener('click', loadAnnotationList);
  $('ann-list').addEventListener('click', function(e){
    var btn = e.target && e.target.classList && e.target.classList.contains('ann-del') ? e.target : null;
    if (!btn) return;
    btn.disabled = true;
    var msg = $('ann-msg');
    postJson('/api/glasses/' + SID + '/annotate_delete', {t: tStamp(), id: Number(btn.getAttribute('data-id'))})
      .then(function(res){
        if (msg) msg.textContent = (res.data && (res.data.error || res.data.message)) || (res.ok ? '已撤销' : '失败');
        loadAnnotationList();
        if (res.ok && res.data && res.data.view) render(res.data.view);
      }).catch(function(){ btn.disabled = false; if (msg) msg.textContent = '网络错误'; });
  });

  // ---------------- AR HUD v2：待做占位配置 & 演示预览（默认关闭，绝不默认显示模拟数据） ----------------
  var UI_DEMO = /[?&]uiDemo=1(?:&|$)/.test(location.search);
  var HUD_TODO_SLOTS = {
    alert_predict: {label: '待做（对手牌型预测未接入）', tip: '待后端接入：对手牌型预测；当前仅保留排版占位', demo: '清一色 · 万 64%'},
    left_shape: {label: '待做', tip: '待后端接入：上家牌型预测', demo: '混一色 · 筒 41%'},
    left_need: {label: '待做', tip: '待后端接入：上家可能需要牌', demo: '3万、6筒'},
    right_shape: {label: '待做', tip: '待后端接入：下家牌型预测', demo: '碰碰胡 · 条 33%'},
    right_need: {label: '待做', tip: '待后端接入：下家可能需要牌', demo: '2筒、8条'},
    strategy_predict: {label: '待做（番种与收益预测未接入）', tip: '待后端接入：番种与收益预测；当前仅保留排版占位', demo: '平胡 · 预计 2 番 · 收益 +12'},
    safe_discard: {label: '待做', tip: '待后端接入：精确安全打 / 点炮风险计算', demo: '1万、9筒'},
    danger_discard: {label: '待做', tip: '待后端接入：精确安全打 / 点炮风险计算', demo: '5万、7筒'}
  };
  // 统一占位渲染：有真实值 → 真实值；无真实值 → 默认「待做」柔和胶囊（带 tooltip）；仅 UI_DEMO 预览时才填示例值
  function renderTodoOrReal(realVal, todoLabel, demoVal, tipLabel){
    var hasReal = !(realVal == null || realVal === '' || (Array.isArray(realVal) && !realVal.length));
    if (hasReal) return esc(String(realVal));
    if (UI_DEMO) return '<span class="hud-demo-val">' + esc(demoVal == null ? '示例' : String(demoVal)) + '</span>';
    return '<span class="hud-todo" title="' + esc(tipLabel || ('待后端接入：' + (todoLabel || '待做'))) + '">' +
      esc(todoLabel || '待做') + '</span>';
  }
  function renderSlot(slotKey, realVal){
    var s = HUD_TODO_SLOTS[slotKey] || {label: '待做', tip: '待后端能力接入', demo: '示例'};
    return renderTodoOrReal(realVal, s.label, s.demo, s.tip);
  }
  function setUiDemo(on){
    UI_DEMO = !!on;
    document.body.classList.toggle('ui-demo', UI_DEMO);
    var banner = $('hud-todo-demo-banner');
    if (banner) banner.classList.toggle('hidden', !UI_DEMO);
    var btn = $('btn-ui-demo');
    if (btn) btn.classList.toggle('active', UI_DEMO);
    renderHudModules(lastView || {});
  }
  var HUD_MELD_NAMES = {peng: '碰', chi: '吃', ming_gang: '明杠', gang: '杠', an_gang: '暗杠', bu_gang: '补杠'};
  function hudMeldText(m){
    if (!m) return {label: '副露', tiles: '', short: '副露'};
    var label = m.action_label || HUD_MELD_NAMES[m.action] || m.action || '副露';
    var tiles = (m.tiles && m.tiles.length ? m.tiles : [m.tile]).filter(Boolean).map(String);
    var txt;
    if (m.action === 'chi' && tiles.length >= 3) txt = tiles.join('-');
    else txt = String(m.tile || tiles[0] || '');
    return {label: label, tiles: txt, short: label + (txt ? ' ' + txt : '')};
  }
  function renderHudStatus(data){
    data = data || {};
    var rec = data.recognition || {}, rule = data.rule || {};
    var stale = Number(rec.stale_s || 0), phase = data.phase || 'waiting';
    var dot = 'off', text = 'AI · 等待识别';
    if (rec.warming) { dot = 'warn'; text = 'AI · 模型预热中'; }
    else if (rec.status === 'unavailable') { dot = 'bad'; text = 'AI · 模型不可用'; }
    else if (rec.status === 'error') { dot = 'bad'; text = 'AI · 识别出错'; }
    else if (rec.auto || rec.status === 'running') {
      if (stale >= 1.5) { dot = 'warn'; text = 'AI · 识别滞后 ' + stale.toFixed(1) + 's'; }
      else { dot = 'ok'; text = 'AI · 实时识别中'; }
    } else if (data.auto_status === 'off' || rec.status === 'off') { dot = 'off'; text = 'AI · 未开启（手动录入）'; }
    var dt = $('hud-status-dot'); if (dt) dt.className = 'status-dot ' + dot;
    var tx = $('hud-status-text'); if (tx) tx.textContent = text;
    var sub = '眼镜视角 · 智能' + (rule.name || '麻将') + ' · ' + (data.phase_label || phase);
    if (rec.saved) sub += ' · 已保存回放';
    if (rec.auto_t != null) {
      sub += ' · 识别 t=' + Number(rec.auto_t).toFixed(1) + 's';
      if (stale >= 1.5) sub += '（滞后 ' + stale.toFixed(1) + 's）';
    }
    sub += ' | HUD v2';
    var se = $('hud-status-sub'); if (se) se.textContent = sub;
    var bat = $('hud-battery'); if (bat) bat.className = 'battery ' + (dot === 'ok' ? 'ok' : dot === 'warn' ? 'warn' : dot === 'bad' ? 'bad' : 'off');
  }
  function renderTopAlert(data){
    data = data || {};
    var pending = data.pending || [];
    var latestEv = data.latest_event || null;
    var lastPlaced = (data.turn && data.turn.last_placed) || null;
    var autoMelds = (data.melds || []).filter(function(m){ return m && m.action; });
    var meldLast = null;
    autoMelds.forEach(function(m){ if (meldLast == null || Number(m.t || 0) >= Number(meldLast.t || 0)) meldLast = m; });
    var title = '等待开局 · 监测牌面中';
    var ownerOff = data.owner_enabled === false;
    var unowned = (data.rivers && data.rivers['未归属']) || null;
    var unOrd = (unowned && unowned.ordered) || [];
    var evT = latestEv ? Number(latestEv.timestamp || 0) : -1;
    var lp = (lastPlaced && lastPlaced.player) ? lastPlaced : null;
    var lpP = lp ? Number(lp.t || 0) : -1;
    var mP = meldLast ? Number(meldLast.t || 0) : -1;
    if (ownerOff) {
      // 归属关闭：只显示“识别到哪张牌（未归属）”，不显示谁打的/待确认
      var unLast = unOrd.length ? unOrd[unOrd.length - 1] : null;
      var unT = unLast ? Number(unLast.t || 0) : -1;
      if (mP >= 0 && mP >= unT && mP >= evT && meldLast) {
        var mt0 = hudMeldText(meldLast);
        title = '识别到副露 · ' + esc(mt0.label) + ' <b>' + esc(mt0.tiles) + '</b>';
      } else if (unOrd.length) {
        var ninfo = trackUnownedNew(unOrd);
        // 只有真正新增的轨迹才说“新增识别”；否则显示“已记 N 张 · 监测中”，不再拿末尾旧牌冒充刚识别
        if (ninfo) {
          title = '新增识别 <b>' + esc(ninfo.tile) + '</b> <span class="alert-sub">· 未归属已记 ' + unOrd.length + ' 张</span>';
        } else {
          title = '未归属已记 <b>' + unOrd.length + '</b> 张 <span class="alert-sub">· 监测中（无新增）</span>';
        }
      } else if (latestEv) {
        var evTiles0 = latestEv.tiles && latestEv.tiles.length > 1 ? latestEv.tiles.join(' ') : (latestEv.tile || '');
        // 归属关闭：历史/回放事件不显示“谁打的”（不出现“上家·已打”）
        title = '最近记录 <b>' + esc(evTiles0 || '?') + '</b> <span class="alert-sub">· 未归属</span>';
      }
    } else {
      var top = Math.max(evT, lpP, mP);
      if (top >= 0) {
        if (mP >= 0 && top === mP && meldLast) {
          var mt = hudMeldText(meldLast);
          title = '<b>' + esc(meldLast.player || '?') + '</b> · ' + esc(mt.label) + ' <b>' + esc(mt.tiles) + '</b>';
        } else if (lp && lpP >= evT) {
          var guess = lp.certain === false ? '<span class="alert-guess">待确认 · </span>' : '';
          title = (lp.player ? '<b>' + esc(lp.player) + '</b> · ' : '') + guess + '已打 <b>' + esc(lp.tile || '?') + '</b>';
        } else if (latestEv) {
          var evTiles = latestEv.tiles && latestEv.tiles.length > 1 ? latestEv.tiles.join(' ') : (latestEv.tile || '');
          if (latestEv.action === 'discard' || !latestEv.action) {
            title = '<b>' + esc(latestEv.player || '?') + '</b> · 已打 <b>' + esc(evTiles || '?') + '</b>';
          } else {
            title = '<b>' + esc(latestEv.player || '?') + '</b> · ' + esc(latestEv.action_label || '出牌') + ' <b>' + esc(evTiles || '') + '</b>';
          }
        }
      }
    }
    var tags = [];
    if (meldLast) { var mtx = hudMeldText(meldLast); tags.push({cls: 'meld', html: esc((!ownerOff && meldLast.player ? meldLast.player + ' · ' : '') + mtx.short)}); }
    autoMelds.slice(-2).forEach(function(m){
      if (m === meldLast) return;
      var mx = hudMeldText(m);
      tags.push({cls: 'meld', html: esc((!ownerOff && m.player ? m.player + ' · ' : '') + mx.short)});
    });
    if (latestEv && latestEv.action && latestEv.action !== 'discard' && !meldLast) {
      var et = latestEv.tiles && latestEv.tiles.length ? latestEv.tiles.join(' ') : (latestEv.tile || '');
      var whoP = (!ownerOff && latestEv.player) ? (latestEv.player + ' · ') : '';
      tags.push({cls: 'meld', html: esc(whoP + (latestEv.action_label || latestEv.action) + ' ' + et)});
    }
    if (ownerOff) tags.push({cls: 'meld', html: '归属已关 · 只显示牌名'});
    if (!ownerOff && pending.length) tags.push({cls: 'warn clickable', action: 'show-pending', html: '待确认归属 ' + pending.length + ' 张 · 点击处理'});
    var oc = data.order_check || null;
    if (!ownerOff && oc && oc.ok === false && (oc.violations || []).length) tags.push({cls: 'danger', html: '出牌顺序不符逆时针轮转'});
    (data.opponents || []).forEach(function(p){
      if (!p || !p.name) return;
      var hint = String(p.tenpai_hint == null ? '' : p.tenpai_hint);
      if (p.inferred && hint && hint !== '—' && hint !== '-') tags.push({cls: 'warn', html: esc(p.name + ' 听牌风险 ' + hint)});
      if (p.danger_tiles && p.danger_tiles.length) tags.push({cls: 'danger', html: esc(p.name + ' 危险牌 ' + p.danger_tiles.slice(0, 3).join('、'))});
    });
    if (tags.length > 4) {
      var moreN = tags.length - 3;
      tags = tags.slice(0, 3);
      tags.push({cls: 'warn', html: '+' + moreN + ' 条状态'});
    }
    if (UI_DEMO && !tags.length) {
      tags.push({cls: 'meld', html: '碰 八万'});
      tags.push({cls: 'warn', html: '听牌风险 · 中'});
    }
    var tagEl = $('hud-alert-tags');
    if (tagEl) tagEl.innerHTML = tags.map(function(x){
      return '<span class="alert-tag ' + x.cls + '"' + (x.action ? ' data-action="' + x.action + '" title="点击展开待确认归属快捷处理条"' : '') + '>' + x.html + '</span>';
    }).join('');
    var titleEl = $('hud-alert-title'); if (titleEl) titleEl.innerHTML = title;
    var predEl = $('hud-alert-predict-val'); if (predEl) predEl.innerHTML = renderSlot('alert_predict', '');
  }
  var _unOwnedKeysPrev = null;
  var _unNewestAdded = null;   // 仅在“真的出现上一次集合里没有的 track”时记录的新增项
  var _unNewSerial = 0;
  function trackUnownedNew(unOrd){
    var cur = {};
    (unOrd || []).forEach(function(it){
      var k = (it && it.track_id != null) ? ('t' + it.track_id) : ('s' + (it && it.seq != null ? it.seq : '') + '_' + (it && it.t || 0));
      cur[k] = it;
    });
    if (_unOwnedKeysPrev === null) {
      _unOwnedKeysPrev = cur;   // 首次渲染只记集合，不把存量当新增
      return null;
    }
    var added = [];
    Object.keys(cur).forEach(function(k){ if (!_unOwnedKeysPrev[k]) added.push(cur[k]); });
    _unOwnedKeysPrev = cur;
    if (added.length) {
      var a = added[added.length - 1];
      _unNewSerial += 1;
      _unNewestAdded = {tile: a.tile || '?', count: (unOrd || []).length, serial: _unNewSerial};
    }
    return _unNewestAdded;
  }
  var HUD_ZI_SHORT = {'东风': '东', '南风': '南', '西风': '西', '北风': '北', '红中': '中', '发财': '发', '白板': '白'};
  function renderPoolCard(data){
    data = data || {};
    var groups = data.tile_groups || [];
    var order = ['万', '条', '筒', '字', '花'], byName = {};
    groups.forEach(function(g){ byName[String(g.group || '')] = g.tiles || []; });
    var parts = [];
    order.forEach(function(name){
      var tiles = byName[name];
      if (!tiles || !tiles.length) return;
      var rem = 0, tot = 0;
      tiles.forEach(function(c){ rem += Number(c.remaining || 0); tot += Number(c.total || 0); });
      parts.push('<span class="pg' + (rem <= 0 ? ' zero' : '') + '">' + esc(name) + ' <b>' + rem + '</b>/' + tot + '</span>');
    });
    var sumEl = $('hud-pool-summary');
    if (sumEl) sumEl.innerHTML = parts.length ? parts.join('<span class="pool-sep">|</span>') : '万 — | 条 — | 筒 — | 字 —';
    var zi = byName['字'] || [];
    var ziEl = $('hud-pool-zi');
    if (ziEl) {
      if (!zi.length) ziEl.innerHTML = '<span class="muted">字牌：—</span>';
      else ziEl.innerHTML = zi.map(function(c){
        var nm = HUD_ZI_SHORT[c.tile] || c.tile;
        var rem = Number(c.remaining || 0);
        return '<span class="zi-item' + (rem <= 0 ? ' rem-0' : '') + '" title="' + esc(c.tile + ' 剩余 ' + rem + ' / ' + c.total) + '">' +
          esc(nm) + '<b>' + rem + '</b></span>';
      }).join('');
    }
  }
  function renderSideCard(side, data, name){
    data = data || {};
    var rivers = data.rivers || {};
    var riv = rivers[name] || {};
    var ordered = riv.ordered || [];
    var card = $('hud-' + side + '-card');
    var st = data.state || {};
    var ownerOff = data.owner_enabled === false;
    if (card) card.classList.toggle('turn-active', !!name && st.current_player === name);
    var nmEl = $('hud-' + side + '-name'); if (nmEl) nmEl.textContent = name || '';
    var cntEl = $('hud-' + side + '-count'); if (cntEl) cntEl.textContent = ownerOff ? '归属已关' : ('已出 ' + ordered.length + ' 张');
    var riverEl = $('hud-' + side + '-river');
    if (riverEl) {
      if (ownerOff) riverEl.innerHTML = '<span class="muted">不按方位显示，见“未归属”栏</span>';
      else if (!ordered.length) riverEl.innerHTML = '<span class="muted">暂无出牌</span>';
      else riverEl.innerHTML = ordered.map(function(item){
        var tile = String(item.tile || '?');
        var auto = item.source === 'auto';
        return '<span class="river-chip ' + suitClass(tile) + (auto ? ' auto' : '') + '" title="' +
          esc(fmtT(item.t || 0) + (auto ? ' · 自动识别' : ' · 手动标记')) + '">' + esc(tile) + '</span>';
      }).join('');
    }
    var melds = [];
    if (!ownerOff) (data.melds || []).forEach(function(m){ if (m && m.action && m.player === name) melds.push({auto: true, m: m}); });
    (data.records || []).forEach(function(r){
      if (r && r.player === name && r.action && r.action !== 'discard' && r.action !== 'draw') melds.push({auto: false, m: r});
    });
    var meldEl = $('hud-' + side + '-melds');
    if (meldEl) meldEl.innerHTML = melds.map(function(x){
      var t = hudMeldText(x.m);
      return '<span class="meld-tag" title="' + esc(x.auto ? '自动识别副露（不计入牌河）' : '手动标记副露') + '">' + esc(t.short) + '</span>';
    }).join('');
    var opp = (data.opponents || []).filter(function(p){ return p && p.name === name; })[0] || null;
    var hintEl = $('hud-' + side + '-hint');
    if (hintEl) {
      var bits = [];
      if (opp && opp.inferred) {
        var h = String(opp.tenpai_hint == null ? '' : opp.tenpai_hint);
        if (h && h !== '—' && h !== '-') bits.push('<span class="hint-tag warn">听牌风险 ' + esc(h) + '</span>');
        if (opp.danger_tiles && opp.danger_tiles.length) bits.push('<span class="hint-tag danger">危险牌 ' + esc(opp.danger_tiles.slice(0, 4).join('、')) + '</span>');
      }
      hintEl.innerHTML = bits.join('');
      hintEl.style.display = bits.length ? '' : 'none';
    }
    var shapeEl = $('hud-' + side + '-shape'); if (shapeEl) shapeEl.innerHTML = renderSlot(side + '_shape', '');
    var needEl = $('hud-' + side + '-need'); if (needEl) needEl.innerHTML = renderSlot(side + '_need', '');
    // 悬停显示现有暗牌均匀先验基线（不冒充“预测牌型/可能需要”）
    var hi = (data.hidden_inference && data.hidden_inference.by_player && data.hidden_inference.by_player[name]) || null;
    var tip = '';
    if (hi && hi.top && hi.top.length) {
      tip = '暗牌均匀先验基线（未校准，仅供参考，不是预测牌型）：' +
        hi.top.slice(0, 4).map(function(x){ return x.tile + ' ' + Math.round(Number(x.prob || 0) * 100) + '%'; }).join('、');
    }
    if (card) card.title = tip;
  }
  function renderBottomStrategy(data){
    data = data || {};
    var ha = data.hand_analysis || null;
    var recEl = $('hud-strategy-rec'), subEl = $('hud-strategy-sub'), checksBtn = $('hud-strategy-checks'), riskEl = $('hud-strategy-risk');
    if (recEl) {
      if (ha && ha.available && ha.recommendations && ha.recommendations.length) {
        var r = ha.recommendations[0];
        var waits = (r.waits || []).slice(0, 4).map(function(w){ return esc(w.tile) + '(' + (w.remaining == null ? '?' : w.remaining) + ')'; }).join('、');
        recEl.innerHTML = '推荐打：<b>' + esc(r.discard) + '</b>（' + esc(r.shanten_label || ha.shanten_label || '') +
          ' · 进张 <b>' + Number(r.waits_total || 0) + '</b> 张）' +
          '<span class="rec-waits">｜推荐待留/有效牌：' + (waits || '—') + '</span>';
      } else if (ha && ha.available) {
        var ws = (ha.waits || []).slice(0, 5).map(function(w){ return esc(w.tile) + '(' + (w.remaining == null ? '?' : w.remaining) + ')'; }).join('、');
        recEl.innerHTML = '推荐待留：' + (ws || '识别手牌后自动计算') + ' <span class="muted">（' + esc(ha.shanten_label || '') + ' · 进张 ' + Number(ha.waits_total || 0) + ' 张）</span>';
      } else {
        recEl.innerHTML = '<span class="muted">推荐待留：识别手牌后自动计算</span>';
      }
    }
    if (subEl) {
      if (ha && ha.available) subEl.textContent = '当前：' + (ha.shanten_label || '—') + ' · 手牌 ' + Number(ha.hand_count || 0) + ' 张';
      else subEl.textContent = '当前处于等待手牌 / 向听分析状态';
    }
    var checks = data.checks || [];
    if (checksBtn) {
      if (!checks.length) { checksBtn.textContent = '规则检查 —'; checksBtn.className = 'mini'; }
      else {
        var nOk = checks.filter(function(c){ return c.ok === true; }).length;
        var nBad = checks.filter(function(c){ return c.ok === false; }).length;
        checksBtn.textContent = '规则检查 ✓' + nOk + (nBad ? ' ✕' + nBad : '') + ' · ' + checks.length + ' 项';
        checksBtn.className = 'mini' + (nBad ? ' has-bad' : '');
      }
    }
    var predEl = $('hud-strategy-predict-val'); if (predEl) predEl.innerHTML = renderSlot('strategy_predict', '');
    if (riskEl) {
      var danger = [];
      (data.opponents || []).forEach(function(p){
        (p && p.danger_tiles ? p.danger_tiles : []).forEach(function(t){ if (danger.indexOf(t) < 0) danger.push(t); });
      });
      var dangerReal = danger.length ? danger.slice(0, 6).join('、') : '';
      riskEl.innerHTML =
        '<span class="risk-pill safe" title="安全打：暂无精确点炮风险计算"><span class="risk-k">安全打：</span>' + renderSlot('safe_discard', '') + '</span>' +
        '<span class="risk-pill danger" title="慎打 · 点炮风险：对手危险牌来自现有手牌推演；精确点炮风险待接入"><span class="risk-k">慎打 · 点炮风险：</span>' + renderSlot('danger_discard', dangerReal) + '</span>';
    }
  }
  function renderHudModules(data){
    data = data || {};
    renderHudStatus(data);
    renderTopAlert(data);
    renderPoolCard(data);
    var names = [PLAYERS[0] || '我', PLAYERS[1] || '下家', PLAYERS[2] || '对家', PLAYERS[3] || '上家'];
    renderSideCard('left', data, names[3]);
    renderSideCard('right', data, names[1]);
    renderBottomStrategy(data);
    var n = (data.pending || []).length;
    var pc = $('pending-count'); if (pc) pc.textContent = String(n);
    var pb = $('btn-pending'); if (pb) pb.classList.toggle('hot', n > 0);
    var db = $('btn-ui-demo'); if (db) db.classList.toggle('active', UI_DEMO);
  }

  // 手牌展示顺序：有框且行数与锁定手牌一致时按画面从左到右对齐；无框/张数不齐时保持上一次显示顺序不跳不乱。
  // 仅用于展示渲染（#hand-strip / #own-hand），不改写 lastView.own_hand，保持手牌纠错索引与手牌分析语义不变。
  var lastOwnDispOrder = [];
  function orderOwnHandForDisplay(own, rows, prevOrder){
    var tl = (own || []).map(function(x){ return String(x); });
    if (!tl.length) return [];
    var prev = (prevOrder || []).map(function(x){ return String(x); });
    var n = tl.length;
    var rlist = rows || [];
    var usable = (rlist.length === n && n > 0);
    if (usable) {
      for (var i = 0; i < n; i++) {
        var b = rlist[i] && rlist[i].box;
        if (!(b && b.length >= 4)) { usable = false; break; }
      }
    }
    if (usable) {
      var sorted = rlist.map(function(r, i){
        return {cx: (Number(r.box[0]) + Number(r.box[2])) / 2.0, x0: Number(r.box[0]), i: i, tile: String(r.tile || '')};
      });
      sorted.sort(function(a, b){ return (a.cx - b.cx) || (a.x0 - b.x0) || (a.i - b.i); });
      var pool = tl.slice();
      var out = new Array(n);
      for (var j0 = 0; j0 < n; j0++) out[j0] = null;
      var defer = [];
      for (var k = 0; k < n; k++) {
        var j = pool.indexOf(sorted[k].tile);
        if (j >= 0) { out[k] = pool[j]; pool.splice(j, 1); }
        else { defer.push(k); }
      }
      for (var d = 0; d < defer.length; d++) {
        out[defer[d]] = pool.shift();
      }
      return out;
    }
    var rem = {};
    tl.forEach(function(t){ rem[t] = (rem[t] || 0) + 1; });
    var kept = [];
    prev.forEach(function(t){ if (rem[t] > 0) { kept.push(t); rem[t] -= 1; } });
    var rest = [];
    tl.forEach(function(t){ if (rem[t] > 0) { rest.push(t); rem[t] -= 1; } });
    var res = kept.concat(rest);
    return res.length === n ? res : tl.slice();
  }
  function render(data){
    lastView = data;
    var rule = data.rule || {};
    $('rule-badge').textContent = (rule.name || '玩法') + ' · ' + (rule.tile_count || '?') + ' 张';
    var rec = data.recognition || {};
    $('mode-badge').textContent = rec.label || '自动识别';
    $('mode-badge').className = 'badge ' + (rec.auto ? 'playing' : 'sync');
    var phase = data.phase || 'waiting';
    phaseChip.textContent = data.phase_label || phase;
    phaseBanner.className = 'phase-banner ' + phase;
    if (phase === 'waiting') {
      if (data.auto_status === 'off') {
        phaseBanner.innerHTML = '<b>未开启自动识别</b>当前会话为手动录入模式。' +
          '<button type="button" id="btn-enable-auto" class="primary" style="margin-top:6px">开启自动识别</button>';
      } else {
        var wt;
        if (rec.warming) {
          wt = '自动识别模型预热中（首次加载约 8~15 秒）…';
        } else if (rec.status === 'running') {
          if (rec.auto_t != null) {
            wt = '已识别 t=' + Number(rec.auto_t).toFixed(1) + 's 的画面' +
              (rec.n_dets != null ? '（检测到 ' + rec.n_dets + ' 个候选框）' : '') +
              '，但没有识别到可用的本家手牌或桌面牌（可能牌还扣着/被遮挡/角度偏，或模型漏检）';
          } else if (rec.last_t != null) {
            wt = '识别结果滞后：最近识别到 t=' + Number(rec.last_t).toFixed(1) + 's，正在追赶当前画面（暂停 1~2 秒会自动补一次完整识别）…';
          } else {
            wt = '自动识别处理中…';
          }
        } else if (rec.status === 'unavailable') {
          var why = data.auto_error || '自动识别模型不可用';
          wt = '<b style="color:#fca5a5">自动识别不可用：' + esc(why) + '</b>' +
            '<div style="margin-top:4px;line-height:1.5">按 <code>models/README.md</code> 下载 3 个 ONNX 模型并安装依赖（<code>onnxruntime</code>、<code>easydetect</code>）后，' +
            '点下方“开启自动识别”或刷新页面即可恢复；在此之前可用【录入 / 纠错】手动记牌。</div>' +
            '<button type="button" id="btn-enable-auto" class="primary" style="margin-top:6px">重试自动识别</button>';
        } else if (rec.status === 'error') {
          wt = '自动识别出错' + (data.auto_error ? '：' + esc(data.auto_error) : '');
        } else {
          wt = '尚未识别到牌面';
        }
        phaseBanner.innerHTML = '<b>等待识别</b>' + wt;
      }
    } else if (phase === 'finished') {
      phaseBanner.innerHTML = '<b>牌局结束</b>';
    } else {
      var st = data.state || {};
      if (rec.auto) {
        var staleTxt = (rec.stale_s && rec.stale_s >= 1.5) ? '｜识别滞后约 ' + Number(rec.stale_s).toFixed(1) + ' 秒' : '';
        var turn = data.turn || {};
        var pendN = (data.pending || []).length;
        var turnTxt = '';
        if (!(data.owner_enabled === false)) {
          if (pendN) turnTxt = '｜<span style="color:#fde68a;font-weight:700">' + pendN + ' 张待确认是谁打的（?）</span>';
          else if (turn.turn_certain && turn.next_player) turnTxt = '｜该 ' + esc(turn.next_player) + ' 出牌';
        }
        var ocBanner = data.order_check || null;
        if (data.owner_enabled !== false && ocBanner && ocBanner.ok === false && (ocBanner.violations || []).length){
          turnTxt += '｜<span style="color:#fca5a5;font-weight:700" title="' + esc(ocBanner.summary || '') + '">⚠ 出牌顺序不符逆时针轮转</span>';
        }
        var badges = [];
        if (rec.saved) badges.push('已保存结果');
        if (rec.hand_locked) badges.push('手牌已锁定');
        if (rec.region_locked) badges.push('区域已锁定');
        var badgeTxt = badges.length ? '（' + badges.join(' · ') + '）' : '';
        var resumeBtn = rec.saved
          ? ' <button type="button" id="btn-resume-live" class="primary" style="margin-left:10px;padding:2px 12px;font-size:12px;vertical-align:middle">恢复实时识别</button>'
          : '';
        phaseBanner.innerHTML = '<b>' + (rec.saved ? '已保存识别结果 · 该时段回放' : '自动识别中') + badgeTxt + '</b>本家手牌 ' + (data.own_hand || []).length + ' 张｜牌河 ' + (st.discard_count || 0) + ' 张' +
          '｜未见牌 ' + (st.unseen_total == null ? '—' : st.unseen_total) + ' 张' +
          (st.unseen_total != null ? '（牌墙约 ' + Math.max(0, st.unseen_total - 39) + ' 张，估算）' : '') + turnTxt + staleTxt + resumeBtn;
      } else {
        phaseBanner.innerHTML = '<b>行牌中</b>轮到 ' + esc(st.current_player || '—') + '｜牌墙剩余（按已录入事件估算）' + (st.wall_remaining == null ? '—' : st.wall_remaining) + ' 张';
      }
    }

    renderCounter(data.tile_groups || []);
    var ownRaw = data.own_hand || [];
    var handSrc = (data.recognition && data.recognition.hand_source) || '';
    var own = !ownRaw.length ? [] : (
      handSrc === 'manual' ? ownRaw.slice() : orderOwnHandForDisplay(ownRaw, data.own_hand_rows || [], lastOwnDispOrder)
    );
    lastOwnDispOrder = own.slice();
    if (own.length) {
      ownHandEl.innerHTML = own.map(function(t){ return tileChip(t, false); }).join('');
      handStripEl.innerHTML = own.map(function(t){ return tileChip(t, true); }).join('');
    } else {
      ownHandEl.innerHTML = '<span class="muted">未识别/未录入本家手牌</span>';
      handStripEl.innerHTML = '';
    }
    renderChecks(data.checks || []);
    renderHandAnalysis(data.hand_analysis || null);
    renderHidden(data.hidden_inference || null);
    renderOpponents(data.opponents || [], data);
    renderMarkedEvents(data);
    renderPlayerRivers(data);
    renderUnownedRiver(data);
    renderHudModules(data);
    syncQuickPlayer(data);
    renderQuickBar();
    renderSuggestions(data);
    syncAutoIgnore(data);
    syncSavedMode(data);
    syncOwnerMode(data);
    if (drawer && !drawer.classList.contains('hidden')) {
      renderQuickEventList(data.records || []);
    }
    notesEl.innerHTML = (data.notes || []).map(function(n){ return '<li>' + esc(n) + '</li>'; }).join('');

    // 最新一条：标记和自动识别里时间更晚的那个
    var markEv = data.latest_event || null;
    var ownerOff = data.owner_enabled === false;
    var unOrd = (ownerOff && data.rivers && data.rivers['未归属'] && data.rivers['未归属'].ordered) || [];
    var autoLast = (data.turn && data.turn.last_placed) || null;
    var pendLast = (data.pending || []).slice(-1)[0] || null;
    var latest;
    if (ownerOff && unOrd.length) {
      var ninfo2 = trackUnownedNew(unOrd);
      // 与顶部横幅共用同一套新增轨迹判定：无新轨迹时明确显示“无新增”，不再反复写“识别到 某牌”
      if (ninfo2 && lastToastUnSerial !== ninfo2.serial) {
        latest = '新增识别 ' + ninfo2.tile + '（未归属 · 共识别 ' + unOrd.length + ' 张）';
        lastToastUnSerial = ninfo2.serial;
      } else {
        latest = '未归属已记 ' + unOrd.length + ' 张（无新增 · 持续监测中）';
      }
    } else if (!ownerOff && autoLast && autoLast.player && (!markEv || Number(autoLast.t) > Number(markEv.timestamp))) {
      var howTxt = {turn: '按逆时针轮转', hand: '本家手牌少了一张', mark: '按你的标记', user: '你确认过',
        origin: '看手从哪一侧伸进来', claim: '上一张被吃碰拿走，按规则猜的', det: '按画面位置猜的'}[autoLast.source] || '自动识别';
      latest = autoLast.certain
        ? '自动识别：' + autoLast.player + ' 打 ' + autoLast.tile + '（' + howTxt + '）'
        : '新牌 ' + autoLast.tile + ' 上桌：还不确定是谁打的，点画面上方“待确认”里的人物';
    } else if (!ownerOff && !markEv && pendLast) {
      latest = '新牌 ' + pendLast.tile + ' 上桌：还不确定是谁打的，点画面上方“待确认”里的人物';
    } else if (markEv) {
      latest = markEv.text;
    } else if (phase === 'waiting') {
      latest = (rec.status === 'unavailable'
        ? '自动识别模型不可用（缺 ONNX 模型或依赖），见 models/README.md'
        : rec.status === 'error'
          ? '自动识别出错：' + (data.auto_error || '未知错误')
          : rec.auto_t != null
            ? '已识别 t=' + Number(rec.auto_t).toFixed(1) + 's，未检测到可用牌面'
            : '等待识别…（自动识别处理中）');
    } else {
      latest = (data.own_hand || []).length ? '自动识别：本家手牌 ' + data.own_hand.length + ' 张' : '等待动作…';
    }
    if (latest !== lastToast) {
      lastToast = latest;
      toast.textContent = '最新：' + latest;
    }
    if (learnMode) {
      var tipEl = $('learn-tip');
      var nAnn = Number(data.annotations_total || 0);
      if (tipEl) tipEl.textContent = '学习模式：拖拽画框标注漏掉/框错的牌，点框可纠正' + (nAnn ? '（已教 ' + nAnn + ' 张）' : '');
    }
    setDiagUi(!!data.diag_enabled);
    renderLearnBoxes(data);
    renderTableOverlay(data);
    renderDiag(data);
    maybeLearnPause(data);
  }

  // ---------------- 标记与纠错抽屉 ----------------
  var qPlayer = (PLAYERS && PLAYERS[0]) || '我';
  var qAction = 'discard';
  var qSel = [];
  var Q_ACTIONS = [
    ['discard', '出牌'], ['chi', '吃'], ['peng', '碰'], ['ming_gang', '明杠'],
    ['an_gang', '暗杠'], ['bu_gang', '补杠'], ['zimo', '自摸'], ['dianpao', '点炮胡']
  ];
  var FROM_ACTIONS = ['chi', 'peng', 'ming_gang', 'dianpao'];
  var currentTab = 'mark';
  var _tabParam = /[?&]tab=(mark|correct)/.exec(location.search);
  if (_tabParam) currentTab = _tabParam[1];

  function postJson(url, body){
    return fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)})
      .then(function(res){ return res.json().then(function(d){ return {ok: res.ok, data: d}; }); });
  }
  function nextPlayer(p){
    var i = PLAYERS.indexOf(p);
    return PLAYERS[(i + 1 + PLAYERS.length) % PLAYERS.length];
  }
  function prevPlayer(p){
    var i = PLAYERS.indexOf(p);
    return PLAYERS[(i - 1 + PLAYERS.length) % PLAYERS.length];
  }
  function actionLabelOf(a){
    for (var i = 0; i < Q_ACTIONS.length; i++) { if (Q_ACTIONS[i][0] === a) return Q_ACTIONS[i][1]; }
    return a;
  }
  function afterPost(result, msgId){
    var el = $(msgId || 'entry-msg');
    if (result.ok && result.data && result.data.view) {
      render(result.data.view);
      if (el) { el.textContent = result.data.message || '已记录'; el.style.color = '#6ee7b7'; }
      if (drawer && !drawer.classList.contains('hidden')) {
        renderTableCorrections();
        renderQuickEventList(result.data.view.records || []);
        if (currentTab === 'correct'){ loadCorrectionList(); loadAnnotationList(); }
      }
      poll();   // 暂停时不会自动轮询：立刻按当前画面时间再取一次，保证视图与画面一致
    } else if (el) {
      el.textContent = (result.data && result.data.error) || '操作失败';
      el.style.color = '#fda4af';
    }
  }

  function tileGroupOf(t){
    if (/^[1-9]万$/.test(t)) return '万';
    if (/^[1-9]筒$/.test(t)) return '筒';
    if (/^[1-9]条$/.test(t)) return '条';
    if (['东风', '南风', '西风', '北风', '红中', '发财', '白板'].indexOf(t) >= 0) return '字';
    return '花';
  }
  function buildTilePad(){
    var pad = $('q-tile-pad');
    if (!pad) return;
    var order = ['万', '筒', '条', '字', '花'], groups = {};
    TILES.forEach(function(t){ var k = tileGroupOf(t); (groups[k] = groups[k] || []).push(t); });
    pad.innerHTML = order.filter(function(k){ return groups[k] && groups[k].length; }).map(function(k){
      return '<div class="tp-group"><span class="tp-label">' + k + '</span>' + groups[k].map(function(t){
        return '<button type="button" class="tile-btn ' + suitClass(t) + '" data-tile="' + esc(t) + '">' + esc(t) + '</button>';
      }).join('') + '</div>';
    }).join('');
  }

  // ---------------- 快速记牌条：点牌面即记录当前玩家出牌（自动轮到下家） ----------------
  var qPlayerTouched = false;
  function setQbMsg(text){
    var el = $('qb-msg');
    if (el) el.textContent = text || '';
  }
  function buildQuickPad(){
    var pad = $('qb-pad');
    if (!pad) return;
    // 顺序：万(9)+字(7) 一行，筒(9)+条(9) 一行，避免条太长换行乱
    var order = ['万', '字', '筒', '条', '花'], groups = {};
    TILES.forEach(function(t){ var k = tileGroupOf(t); (groups[k] = groups[k] || []).push(t); });
    var parts = [];
    order.forEach(function(k){
      if (!groups[k] || !groups[k].length) return;
      if (parts.length) parts.push('<span class="qb-sep"></span>');
      parts.push(groups[k].map(function(t){
        return '<button type="button" class="qb-btn ' + suitClass(t) + '" data-tile="' + esc(t) + '" title="' + esc(t) + '">' + esc(t) + '</button>';
      }).join(''));
    });
    pad.innerHTML = parts.join('');
  }
  function renderQuickBar(){
    var wrap = $('qb-players');
    if (!wrap) return;
    wrap.innerHTML = PLAYERS.map(function(p){
      return '<button type="button" class="chip' + (p === qPlayer ? ' active' : '') + '" data-player="' + esc(p) + '">' + esc(p) + '</button>';
    }).join('');
  }
  // 快速记牌条的“当前玩家”跟着牌桌记忆的轮转走（标记、自动识别对齐之后该谁出牌就是谁）
  function syncQuickPlayer(data){
    if (qPlayerTouched) return;
    var turn = (data && data.turn) || {};
    if (turn.turn_certain && turn.next_player) { qPlayer = turn.next_player; return; }
    var recs = (data && data.records) || [];
    if (!recs.length) return;
    var last = recs[recs.length - 1];
    if (!last || !last.player) return;
    qPlayer = (last.action === 'discard') ? nextPlayer(last.player) : last.player;
  }
  // 记一条事件。服务端会按规则校验：同一个人不能连出两张（turn_violation → 二次确认后带 force 重发）、
  // 同一张牌重复标记（duplicate → 只提示）。
  function postEvent(payload, opts){
    opts = opts || {};
    var base = Object.assign({source: opts.source || 'manual'}, payload);
    function send(force){
      var body = force ? Object.assign({}, base, {force: true}) : base;
      // ?t= 带上当前画面时间：事件时间可能是牌落地的时刻（早于当前画面），视图仍按当前画面生成
      return postJson('/api/glasses/' + SID + '/event?t=' + tStamp(), body).then(function(res){
        var d = res.data || {};
        if (res.ok && d.view) { if (opts.onDone) opts.onDone(d); return res; }
        if (d.code === 'turn_violation' && !force && window.confirm((d.error || '') + '\n\n确定仍然这样记录吗？')) return send(true);
        if (opts.onError) opts.onError(d);
        return res;
      });
    }
    return send(false);
  }
  function quickSubmit(tile){
    var player = qPlayer;
    postEvent({t: tStamp(), player: player, action: 'discard', tile: tile}, {
      onDone: function(d){
        qPlayer = nextPlayer(player);
        qPlayerTouched = false;   // 这一条记完后，继续跟着牌桌记忆的轮转走
        render(d.view);
        renderQuickBar();
        setQbMsg('已记：' + player + ' 打 ' + tile + ' → 该 ' + qPlayer + ' 出牌');
        poll();
      },
      onError: function(d){ setQbMsg(d.error || '记录失败'); }
    }).catch(function(){ setQbMsg('网络错误'); });
  }
  // 待确认条：归属拿不准的牌，直接点是谁打的（点完这张之后的牌按轮转自动归属）；✗ = 这不是牌
  function renderSuggestions(data){
    var bar = $('suggest-bar');
    if (!bar) return;
    var rec = (data && data.recognition) || {};
    var pending = (data && data.pending) || [];
    if (!pending.length || rec.status === 'unavailable' || rec.status === 'off') {
      bar.classList.add('hidden');
      bar.innerHTML = '';
      return;
    }
    bar.classList.remove('hidden');
    var turn = data.turn || {};
    var last = turn.last_placed;
    var head = (last && last.player)
      ? '<span class="sg-chip turn">上一张 ' + esc(last.player) + ' 打 ' + esc(last.tile || '?') +
        (turn.turn_certain && turn.next_player ? ' → 该 ' + esc(turn.next_player) : '') + '</span>'
      : '';
    bar.innerHTML = head + pending.slice(-3).map(function(p){
      var btns = PLAYERS.map(function(pl){
        return '<button type="button" class="sg-p' + (p.guess === pl ? ' guess' : '') + '" data-track="' + esc(p.track_id) +
          '" data-zone="' + esc(pl) + '" data-tile="' + esc(p.tile) + '" data-t="' + esc(p.t) + '" title="是 ' + esc(pl) + ' 打的">' +
          esc(pl) + '</button>';
      }).join('');
      var guessTxt = p.guess
        ? '（猜 ' + esc(p.guess) + '）'
        : '（<b style="color:#fca5a5">?</b> 谁打的未知）';
      return '<span class="sg-chip pend">' +
        '<b>' + esc(p.tile) + '</b><small>t=' + fmtT(p.t || 0) + '</small>' + guessTxt + '是谁打的？' + btns +
        '<button type="button" class="sg-no" data-track="' + esc(p.track_id) + '" data-box="' + esc(JSON.stringify(p.box || null)) +
          '" data-tile="' + esc(p.tile) + '" data-guess="' + esc(p.guess || '') +
          '" title="这不是牌（筹码、牌背之类的误检）：忽略它，并记住它的样子">✗ 不是牌</button></span>';
    }).join('');
  }
  // 已保存识别结果开关：跟服务端状态同步；显示已保存条数
  var savedModeBusy = false;
  function syncSavedMode(data){
    var box = $('saved-mode-toggle'), info = $('saved-mode-info');
    if (!box) return;
    if (!savedModeBusy) box.checked = !!(data && data.saved_mode_enabled);
    if (info) {
      var ss = (data && data.saved_summary) || {};
      var n = Number(ss.events || 0), hs = Number(ss.hand_snapshots || 0);
      if (n || hs) {
        info.textContent = '已保存 ' + n + ' 条出牌记录（归属未知 ' + Number(ss.unknown || 0) + ' 条）' +
          (hs ? '、' + hs + ' 条手牌快照' : '') +
          (data && data.saved_mode ? '，当前时段回放' : (data && data.saved_mode_enabled ? '，当前时段实时识别' : ''));
      } else {
        info.textContent = '本视频还没有保存的识别结果';
      }
    }
  }
  // 自动忽略（负样本）开关：跟服务端状态同步；请求进行中不改 checkbox
  var autoIgnoreBusy = false;
  function syncAutoIgnore(data){
    var box = $('auto-ignore-toggle'), info = $('auto-ignore-info');
    if (!box) return;
    if (!autoIgnoreBusy) box.checked = !!(data && data.auto_ignore !== false);
    if (info) {
      var n = (data && data.turn && data.turn.auto_ignored) || 0;
      info.textContent = (data && data.auto_ignore === false)
        ? '已关闭：所有检测都会进牌桌，需要你手动忽略误检'
        : (n ? '最近已自动忽略 ' + n + ' 处' : '');
    }
  }

  // 归属（谁打的）开关：默认关，只显示牌名；用户可在顶部手动开启
  var ownerBusy = false, ownerEnabled = false, ownerToggleAllowed = true;
  function syncOwnerMode(data){
    var on = !!(data && data.owner_enabled);
    var allowed = !(data && data.owner_toggle_allowed === false);
    ownerToggleAllowed = allowed;
    if (!ownerBusy) ownerEnabled = on;
    var onNow = ownerBusy ? ownerEnabled : on;
    var ownerTitle = onNow
      ? '归属（谁打的）已开启：按轮转/副露判断每张牌是谁打的，拿不准的进“待确认”；点击关闭'
      : '归属（谁打的）已关闭（默认）：桌面牌只显示牌名，统一放在“未归属”；点击开启';
    ['btn-owner', 'btn-owner-float'].forEach(function(id){
      var b = $(id);
      if (!b) return;
      // 按用户等级裁剪界面：初级版（owner_toggle_allowed=false）不显示归属开关按钮
      b.style.display = allowed ? '' : 'none';
      b.textContent = onNow ? '归属：开' : '归属：关';
      b.classList.toggle('on', onNow);
      b.title = allowed ? ownerTitle : '当前版本不开放归属功能';
    });
    var pb = $('btn-pending');
    if (pb) pb.style.display = (allowed && on) ? '' : 'none';
  }

  function renderQuickChips(){
    var pWrap = $('q-player-chips'), aWrap = $('q-action-chips');
    if (!pWrap || !aWrap) return;
    pWrap.innerHTML = PLAYERS.map(function(p){
      return '<button type="button" class="chip' + (p === qPlayer ? ' active' : '') + '" data-player="' + esc(p) + '">' + esc(p) + '</button>';
    }).join('');
    aWrap.innerHTML = Q_ACTIONS.map(function(item){
      return '<button type="button" class="chip' + (item[0] === qAction ? ' active' : '') + '" data-action="' + item[0] + '">' + item[1] + '</button>';
    }).join('');
    var needFrom = FROM_ACTIONS.indexOf(qAction) >= 0;
    var fromRow = $('q-from-row'), fromSel = $('q-from');
    if (fromRow && fromSel) {
      fromRow.style.display = needFrom ? '' : 'none';
      if (needFrom) {
        var cur = fromSel.value;
        fromSel.innerHTML = PLAYERS.map(function(p){ return '<option value="' + esc(p) + '">' + esc(p) + '</option>'; }).join('');
        if (cur && PLAYERS.indexOf(cur) >= 0) fromSel.value = cur;
        else fromSel.value = (qAction === 'chi' && PLAYERS.indexOf('上家') >= 0) ? '上家' : prevPlayer(qPlayer);
      }
    }
    var hint = $('q-hint');
    if (hint) hint.textContent = qAction === 'chi'
      ? '吃：依次点三张牌（如 3万 4万 5万），选满三张自动记录'
      : '点下面牌面立即记录（出牌后自动轮到下家）';
    var label = $('q-current-label');
    if (label) label.textContent = '当前：' + qPlayer + ' · ' + actionLabelOf(qAction) + (qAction === 'chi' ? '（已选 ' + qSel.length + '/3）' : '');
    var selEl = $('q-selected'), clearBtn = $('q-clear-sel');
    if (selEl) selEl.textContent = (qAction === 'chi' && qSel.length) ? ('已选：' + qSel.join(' ')) : '';
    if (clearBtn) clearBtn.style.display = (qAction === 'chi' && qSel.length) ? '' : 'none';
  }

  function submitQuick(tile){
    var action = qAction, player = qPlayer;
    var payload = {t: tStamp(), player: player, action: action};
    if (action === 'chi') {
      if (qSel.length !== 3) return;
      payload.tiles = qSel.slice();
    } else {
      if (!tile) return;
      payload.tile = tile;
    }
    if (FROM_ACTIONS.indexOf(action) >= 0) {
      var from = $('q-from') ? $('q-from').value : '';
      if (!from) {
        $('entry-msg').textContent = '请选择来源玩家';
        $('entry-msg').style.color = '#fda4af';
        return;
      }
      payload.from_player = from;
    }
    postEvent(payload, {
      onDone: function(d){
        if (action === 'discard') { qPlayer = nextPlayer(player); qPlayerTouched = false; }
        else if (action === 'chi' || action === 'peng' || action === 'ming_gang' || action === 'an_gang' || action === 'bu_gang') qPlayer = player;
        qAction = 'discard';
        qSel = [];
        afterPost({ok: true, data: d}, 'entry-msg');
      },
      onError: function(d){ afterPost({ok: false, data: d}, 'entry-msg'); }
    }).catch(function(){
      $('entry-msg').textContent = '网络错误';
      $('entry-msg').style.color = '#fda4af';
    });
  }

  function renderQuickEventList(records){
    var list = $('q-event-list');
    if (!list) return;
    if (!records || !records.length) {
      list.innerHTML = '<span class="muted">暂无标记；选好玩家和动作，点上面牌面即可按顺序记录</span>';
      return;
    }
    list.innerHTML = records.slice().reverse().map(function(r){
      var tilesTxt = r.tiles ? '（' + esc(r.tiles) + '）' : '';
      var from = r.from_player ? ' ← ' + esc(r.from_player) : '';
      var issue = r.issue ? ' issue' : '';
      return '<div class="q-row' + issue + '"' + (r.issue ? ' title="' + esc(r.issue_text || '') + '"' : '') + '>' +
        '<span class="muted">' + fmt(r.timestamp) + '</span><b>' + esc(r.player) + '</b> ' +
        esc(r.action_label || r.action) + ' ' + esc(r.tile || '') + tilesTxt + from +
        (r.issue ? '<span style="color:#fda4af;font-size:10.5px">' + esc(r.issue === 'duplicate' ? '重复' : '同人连出') + '</span>' : '') +
        '<span class="muted">' + (r.is_simulated ? '模拟' : '已标记') + '</span>' +
        '<button type="button" class="mini danger q-del-btn" data-ts="' + r.timestamp + '" data-player="' + esc(r.player) +
        '" data-action="' + esc(r.action) + '" data-tile="' + esc(r.tile || '') + '">删除</button></div>';
    }).join('');
  }

  function renderTableCorrections(){
    if (!tableCorrEl) return;
    var rows = (lastView && lastView.table_tiles) ? lastView.table_tiles : [];
    if (!rows.length) {
      tableCorrEl.innerHTML = '<span class="muted">当前画面暂无自动识别的桌面牌（可先播放/暂停到有牌的画面，再点【录入】）</span>';
      return;
    }
    tableCorrEl.innerHTML = rows.map(function(r, i){
      var optsT = TILES.map(function(t){
        return '<option value="' + esc(t) + '"' + (t === r.tile ? ' selected' : '') + '>' + esc(t) + '</option>';
      }).join('');
      // 归属还没确定（待确认）的牌：默认选“待确认”，只改牌名不会把猜测的归属坐实
      var zoneNow = (r.zone && !r.zone_uncertain) ? r.zone : '';
      var optsZ = '<option value=""' + (zoneNow ? '' : ' selected') + '>待确认</option>' + PLAYERS.map(function(p){
        return '<option value="' + esc(p) + '"' + (p === zoneNow ? ' selected' : '') + '>' + esc(p) + '</option>';
      }).join('');
      // 已纠正的牌：显示“撤销纠正”并带 correction_id，点击真正删除记录；未纠正的牌：显示“忽略此牌”
      var isCorr = r.corrected && r.correction_id;
      var delBtn = isCorr
        ? '<button type="button" class="mini danger corr-undo-btn" data-id="' + esc(r.correction_id) +
          '" title="真正删除这条纠正记录，恢复自动识别">撤销纠正</button>'
        : '<button type="button" class="mini danger corr-del-btn" data-idx="' + i +
          '" title="忽略当前帧这张误检牌（写入忽略记录）">忽略此牌</button>';
      return '<div class="corr-row" data-idx="' + i + '">' +
        '<span class="muted">#' + (i + 1) + '</span>' +
        '<select class="corr-tile" title="牌名">' + optsT + '</select>' +
        '<select class="corr-zone" title="归属玩家（谁打的）">' + optsZ + '</select>' +
        delBtn +
        '<span class="muted">' + (r.predeal
          ? '开局就有（筹码、骰子盘之类）· 不算牌'
          : (r.corrected ? '已纠正' : '置信 ' + Number(r.conf || 0).toFixed(2))) + '</span>' +
        '</div>';
    }).join('');
  }

  // 已保存的纠正记录：查看 / 单条撤销 / 按类型清空（清除脏数据）
  function loadCorrectionList(){
    var list = $('cm-list');
    if (!list) return;
    list.innerHTML = '<span class="cm-empty">加载中…</span>';
    fetch('/api/glasses/' + SID + '/corrections', {cache: 'no-store'})
      .then(function(res){ return res.ok ? res.json() : null; })
      .then(function(d){
        if (!d || !d.corrections){ list.innerHTML = '<span class="cm-empty">加载失败</span>'; return; }
        var rows = d.corrections;
        if (!rows.length){ list.innerHTML = '<span class="cm-empty">本视频暂无已保存的纠正记录</span>'; return; }
        list.innerHTML = rows.map(function(r){
          var detail = [];
          if (r.predicted) detail.push('原：' + r.predicted);
          if (r.corrected) detail.push('改为：' + r.corrected);
          if (r.zone) detail.push('归属：' + r.zone);
          if (r.kind === 'table_hide') detail = ['忽略误检'];
          return '<div class="cm-row">' +
            '<span class="cm-t">' + fmt(Number(r.t)) + '</span>' +
            '<span class="cm-kind">' + esc(r.kind_label || r.kind) + '</span>' +
            '<span class="cm-val">' + esc(detail.join('，') || '—') + '</span>' +
            '<button type="button" class="mini danger cm-del" data-id="' + esc(r.id) + '">撤销</button>' +
            '</div>';
        }).join('');
      })
      .catch(function(){ list.innerHTML = '<span class="cm-empty">加载失败，请重试</span>'; });
  }

  function cmAction(action, extra){
    var body = Object.assign({t: tStamp()}, extra || {});
    var msg = $('cm-msg');
    if (msg) msg.textContent = '处理中…';
    return fetch('/api/glasses/' + SID + '/' + action, {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
    }).then(function(res){ return res.json().then(function(j){ return {ok: res.ok, data: j}; }); })
      .then(function(out){
        if (msg) msg.textContent = out.data.error || out.data.message || (out.ok ? '完成' : '失败');
        if (out.ok){ loadCorrectionList(); poll(); }
        return out;
      }).catch(function(e){ if (msg) msg.textContent = '失败：' + e; });
  }

  function showDrawerTab(name){
    currentTab = (name === 'correct') ? 'correct' : 'mark';
    var btnMark = $('tab-btn-mark'), btnCorr = $('tab-btn-correct');
    var paneMark = $('pane-mark'), paneCorr = $('pane-correct');
    if (btnMark) btnMark.classList.toggle('active', currentTab === 'mark');
    if (btnCorr) btnCorr.classList.toggle('active', currentTab === 'correct');
    if (paneMark) paneMark.classList.toggle('hidden', currentTab !== 'mark');
    if (paneCorr) paneCorr.classList.toggle('hidden', currentTab !== 'correct');
    if (currentTab === 'correct'){ loadCorrectionList(); loadAnnotationList(); }
  }

  function openEntry(){
    if (playing) setPlaying(false);
    $('hand-input').value = (lastView && lastView.own_hand ? lastView.own_hand.join(' ') : '');
    $('entry-msg').textContent = '';
    if (corrMsg) corrMsg.textContent = '';
    renderQuickChips();
    renderTableCorrections();
    renderQuickEventList(lastView && lastView.records ? lastView.records : []);
    showDrawerTab(currentTab);
    drawer.classList.remove('hidden');
    updateClock();
  }
  function closeEntry(){ drawer.classList.add('hidden'); }

  // 顺序标记：玩家 / 动作 / 牌面
  $('q-player-chips').addEventListener('click', function(e){
    var btn = e.target && e.target.closest ? e.target.closest('[data-player]') : null;
    if (!btn) return;
    qPlayer = btn.getAttribute('data-player');
    renderQuickChips();
  });
  $('q-action-chips').addEventListener('click', function(e){
    var btn = e.target && e.target.closest ? e.target.closest('[data-action]') : null;
    if (!btn) return;
    qAction = btn.getAttribute('data-action');
    qSel = [];
    renderQuickChips();
  });
  $('q-tile-pad').addEventListener('click', function(e){
    var btn = e.target && e.target.closest ? e.target.closest('.tile-btn') : null;
    if (!btn) return;
    var tile = btn.getAttribute('data-tile');
    if (qAction === 'chi') {
      if (qSel.length >= 3) qSel = [];
      qSel.push(tile);
      renderQuickChips();
      if (qSel.length === 3) submitQuick(null);
    } else {
      submitQuick(tile);
    }
  });
  $('q-clear-sel').addEventListener('click', function(){ qSel = []; renderQuickChips(); });

  // 快速记牌条：玩家切换 / 点牌记录 / 撤销上一条
  $('qb-players').addEventListener('click', function(e){
    var btn = e.target && e.target.closest ? e.target.closest('[data-player]') : null;
    if (!btn) return;
    qPlayer = btn.getAttribute('data-player');
    qPlayerTouched = true;
    renderQuickBar();
  });
  $('qb-pad').addEventListener('click', function(e){
    var btn = e.target && e.target.closest ? e.target.closest('.qb-btn') : null;
    if (!btn) return;
    quickSubmit(btn.getAttribute('data-tile'));
  });
  $('qb-undo').addEventListener('click', function(){
    var recs = (lastView && lastView.records) || [];
    var lastRec = recs.length ? recs[recs.length - 1] : null;
    postJson('/api/glasses/' + SID + '/undo', {t: tStamp()}).then(function(res){
      if (res.ok && res.data && res.data.view) {
        if (lastRec && lastRec.player && lastRec.action === 'discard') {
          qPlayer = lastRec.player;
          qPlayerTouched = true;
        }
        render(res.data.view);
        renderQuickBar();
        setQbMsg(res.data.message || '已撤销上一条');
      } else {
        setQbMsg((res.data && res.data.error) || '撤销失败');
      }
    }).catch(function(){ setQbMsg('网络错误'); });
  });

  // 待确认条：点人物 = 记“这家打的”，牌桌记忆以它为锚点、后面的牌按轮转自动归属；✗ = 这不是牌
  $('suggest-bar').addEventListener('click', function(e){
    var btn = e.target && e.target.closest ? e.target.closest('button') : null;
    if (!btn) return;
    var trackId = btn.getAttribute('data-track');
    var tile = btn.getAttribute('data-tile') || '';
    var pendRow = ((lastView && lastView.pending) || []).filter(function(p){
      return String(p.track_id) === String(trackId);
    })[0] || null;
    if (btn.classList.contains('sg-no')) {
      // 不是牌：忽略这张（写入忽略记录 + 记住它的样子，以后类似的自动忽略）
      btn.disabled = true;
      var pr = pendRow || {box: null, guess: btn.getAttribute('data-guess') || ''};
      postJson('/api/glasses/' + SID + '/correct', {
        t: tStamp(), table: [{box: pr.box || null, prev_tile: tile, prev_zone: pr.guess || '', tile: tile, zone: '', delete: true}]
      }).then(function(res){
        afterPost(res, 'qb-msg');
        if (res.ok && res.data && res.data.view) setQbMsg('已忽略 ' + tile + '（记住了它的样子，以后类似的会自动忽略）');
      }).catch(function(){ btn.disabled = false; setQbMsg('网络错误'); });
      return;
    }
    if (!btn.classList.contains('sg-p')) return;
    var zone = btn.getAttribute('data-zone');
    var t0 = Number(btn.getAttribute('data-t') || tStamp());
    var all = $('suggest-bar').querySelectorAll('button[data-track="' + trackId + '"]');
    Array.prototype.forEach.call(all, function(b){ b.disabled = true; });
    var trackRef = /^\d+$/.test(String(trackId)) ? Number(trackId) : String(trackId);
    postEvent({t: t0, player: zone, action: 'discard', tile: tile, track_id: trackRef}, {
      source: 'suggest',
      onDone: function(d){
        qPlayerTouched = false;
        render(d.view);
        setQbMsg('已记：' + zone + ' 打 ' + tile + '，后面的牌按逆时针轮转自动归属');
        poll();
      },
      onError: function(d){ setQbMsg(d.error || '记录失败'); if (lastView) renderSuggestions(lastView); }
    }).catch(function(){ setQbMsg('网络错误'); if (lastView) renderSuggestions(lastView); });
  });
  // 删除重复标记（同一个人 1 秒内重复记的同一张牌）
  function marksDedupe(){
    var btns = document.querySelectorAll('.marks-dedupe-btn');
    Array.prototype.forEach.call(btns, function(b){ b.disabled = true; });
    postJson('/api/glasses/' + SID + '/marks_dedupe', {t: tStamp()}).then(function(res){
      Array.prototype.forEach.call(btns, function(b){ b.disabled = false; });
      afterPost(res, 'entry-msg');
    }).catch(function(){ Array.prototype.forEach.call(btns, function(b){ b.disabled = false; }); });
  }
  $('btn-marks-dedupe').addEventListener('click', marksDedupe);
  $('marked-events').addEventListener('click', function(e){
    var btn = e.target && e.target.classList && e.target.classList.contains('marks-dedupe-btn') ? e.target : null;
    if (btn) marksDedupe();
  });
  // 清空本视频全部标记（需要确认）；桌面牌的改名/忽略纠正保留
  $('btn-marks-clear').addEventListener('click', function(){
    if (!window.confirm('删除本视频的全部标记（谁打了什么）？\n\n适用于旧版本自动归属出错时记下的那些。桌面牌的改名/忽略纠正不受影响；第一张牌上桌后点一下是谁打的，后面的会按轮转自动归属。')) return;
    var btn = this;
    btn.disabled = true;
    postJson('/api/glasses/' + SID + '/marks_clear', {t: tStamp()}).then(function(res){
      btn.disabled = false;
      qPlayerTouched = false;
      afterPost(res, 'entry-msg');
    }).catch(function(){ btn.disabled = false; $('entry-msg').textContent = '网络错误'; });
  });
  // 已保存识别结果：开关 / 清空（重新识别）
  $('saved-mode-toggle').addEventListener('change', function(){
    var box = this, on = !!box.checked;
    savedModeBusy = true;
    postJson('/api/glasses/' + SID + '/saved_mode', {t: tStamp(), on: on}).then(function(res){
      savedModeBusy = false;
      afterPost(res, 'corr-msg');
    }).catch(function(){ savedModeBusy = false; corrMsg.textContent = '网络错误'; if (lastView) render(lastView); });
  });
  $('btn-saved-clear').addEventListener('click', function(){
    if (!window.confirm('清空本视频已保存的识别结果（出牌记录与手牌快照）？清空后会重新实时识别。')) return;
    savedModeBusy = true;
    postJson('/api/glasses/' + SID + '/saved_clear', {t: tStamp()}).then(function(res){
      savedModeBusy = false;
      afterPost(res, 'corr-msg');
    }).catch(function(){ savedModeBusy = false; corrMsg.textContent = '网络错误'; if (lastView) render(lastView); });
  });
  $('btn-cm-purge-legacy').addEventListener('click', function(){
    if (!window.confirm('清理本视频旧版（v1）学习数据（旧版纠正/忽略/标记）？\n\n会先把数据库备份到 data/learning/backups/，新版记录保留。')) return;
    cmAction('legacy_purge', {});
  });
  // 归属（谁打的）开关：默认关；点击切换（顶部按钮与沉浸模式右上角浮动按钮共用）
  function toggleOwnerMode(){
    if (ownerBusy || !ownerToggleAllowed) return;
    ownerBusy = true;
    var want = !ownerEnabled;
    postJson('/api/glasses/' + SID + '/owner_mode', {t: tStamp(), on: want}).then(function(res){
      ownerBusy = false;
      ownerEnabled = want;
      afterPost(res, 'corr-msg');
    }).catch(function(){ ownerBusy = false; corrMsg.textContent = '网络错误'; if (lastView) render(lastView); });
  }
  ['btn-owner', 'btn-owner-float'].forEach(function(id){
    var el = $(id);
    if (el) el.addEventListener('click', toggleOwnerMode);
  });
  // 自动忽略开关（记住用户忽略过的误检样子，以后长得像的自动忽略）
  $('auto-ignore-toggle').addEventListener('change', function(){
    var box = this, on = !!box.checked;
    autoIgnoreBusy = true;
    postJson('/api/glasses/' + SID + '/auto_ignore', {t: tStamp(), on: on}).then(function(res){
      autoIgnoreBusy = false;
      afterPost(res, 'corr-msg');
    }).catch(function(){ autoIgnoreBusy = false; corrMsg.textContent = '网络错误'; if (lastView) render(lastView); });
  });
  $('q-event-list').addEventListener('click', function(e){
    var btn = e.target && e.target.classList && e.target.classList.contains('q-del-btn') ? e.target : null;
    if (!btn) return;
    btn.disabled = true;
    postJson('/api/glasses/' + SID + '/event_delete', {
      t: tStamp(), timestamp: Number(btn.getAttribute('data-ts')),
      player: btn.getAttribute('data-player'), action: btn.getAttribute('data-action'),
      tile: btn.getAttribute('data-tile') || ''
    }).then(function(res){ afterPost(res, 'entry-msg'); }).catch(function(){ btn.disabled = false; });
  });

  // 纠错识别：手牌与桌面牌
  $('btn-save-hand').addEventListener('click', function(){
    postJson('/api/glasses/' + SID + '/hand', {
      t: tStamp(), tiles: $('hand-input').value, remember: $('hand-remember') ? $('hand-remember').checked : true
    }).then(function(res){ afterPost(res, 'corr-msg'); }).catch(function(){ corrMsg.textContent = '网络错误'; });
  });
  $('btn-clear-hand').addEventListener('click', function(){
    postJson('/api/glasses/' + SID + '/hand', {t: tStamp(), tiles: ''}).then(function(res){ afterPost(res, 'corr-msg'); });
  });
  tableCorrEl.addEventListener('click', function(e){
    var el = e.target;
    if (!el || !el.classList) return;
    // 已纠正的牌：真正删除纠正记录（不是再写一条忽略记录）
    var undoBtn = el.classList.contains('corr-undo-btn') ? el : null;
    if (undoBtn){
      undoBtn.disabled = true;
      postJson('/api/glasses/' + SID + '/correction_delete', {t: tStamp(), id: Number(undoBtn.getAttribute('data-id'))})
        .then(function(res){ afterPost(res, 'corr-msg'); loadCorrectionList(); })
        .catch(function(){ undoBtn.disabled = false; corrMsg.textContent = '网络错误'; });
      return;
    }
    // 未纠正的牌：忽略当前帧这张误检
    var btn = el.classList.contains('corr-del-btn') ? el : null;
    if (!btn) return;
    var i = Number(btn.getAttribute('data-idx'));
    var rows = (lastView && lastView.table_tiles) ? lastView.table_tiles : [];
    var r = rows[i];
    if (!r) return;
    btn.disabled = true;
    postJson('/api/glasses/' + SID + '/correct', {
      t: tStamp(), table: [{box: r.box || null, prev_tile: r.tile, prev_zone: r.zone, tile: r.tile, zone: r.zone, delete: true}]
    }).then(function(res){ afterPost(res, 'corr-msg'); }).catch(function(){ btn.disabled = false; corrMsg.textContent = '网络错误'; });
  });
  $('btn-delete-all-table').addEventListener('click', function(){
    var rows = (lastView && lastView.table_tiles) ? lastView.table_tiles : [];
    if (!rows.length) {
      corrMsg.textContent = '本帧没有可删除的桌面牌识别结果';
      corrMsg.style.color = '#fcd34d';
      return;
    }
    var items = rows.map(function(r){
      return {box: r.box || null, prev_tile: r.tile, prev_zone: r.zone, tile: r.tile, zone: r.zone, delete: true};
    });
    postJson('/api/glasses/' + SID + '/correct', {t: tStamp(), table: items})
      .then(function(res){ afterPost(res, 'corr-msg'); })
      .catch(function(){ corrMsg.textContent = '网络错误'; corrMsg.style.color = '#fda4af'; });
  });
  $('btn-save-table-corr').addEventListener('click', function(){
    var rows = (lastView && lastView.table_tiles) ? lastView.table_tiles : [];
    var nodes = tableCorrEl.querySelectorAll('.corr-row');
    var items = [];
    nodes.forEach(function(node, i){
      var r = rows[i] || {};
      var tile = node.querySelector('.corr-tile').value;
      var zone = node.querySelector('.corr-zone').value;
      var zoneNow = (r.zone && !r.zone_uncertain) ? r.zone : '';
      if (tile === r.tile && zone === zoneNow) return;
      items.push({box: r.box || null, prev_tile: r.tile, prev_zone: r.zone, tile: tile, zone: zone});
    });
    if (!items.length) {
      corrMsg.textContent = '没有改动（改牌名/归属，或直接点某行的“删除”）';
      corrMsg.style.color = '#fcd34d';
      return;
    }
    postJson('/api/glasses/' + SID + '/correct', {t: tStamp(), table: items})
      .then(function(res){ afterPost(res, 'corr-msg'); })
      .catch(function(){ corrMsg.textContent = '网络错误'; corrMsg.style.color = '#fda4af'; });
  });
  $('btn-undo').addEventListener('click', function(){
    postJson('/api/glasses/' + SID + '/undo', {t: tStamp()}).then(function(res){ afterPost(res, 'entry-msg'); });
  });
  $('tab-btn-mark').addEventListener('click', function(){ showDrawerTab('mark'); });
  $('tab-btn-correct').addEventListener('click', function(){ showDrawerTab('correct'); });

  // 纠正记录管理：刷新 / 单条撤销 / 按类型清空
  $('btn-cm-refresh').addEventListener('click', loadCorrectionList);
  $('cm-list').addEventListener('click', function(e){
    var btn = e.target && e.target.classList && e.target.classList.contains('cm-del') ? e.target : null;
    if (!btn) return;
    btn.disabled = true;
    cmAction('correction_delete', {id: Number(btn.getAttribute('data-id'))});
  });
  $('btn-cm-clear-table').addEventListener('click', function(){
    if (!window.confirm('清空本视频所有“桌面牌改名/归属”与“忽略误检”纠正？此操作不可撤销。')) return;
    cmAction('correction_clear', {kinds: ['table', 'table_hide']});
  });
  $('btn-cm-clear-all').addEventListener('click', function(){
    if (!window.confirm('清空本视频全部纠正记录（含手牌纠正与学习样本）？此操作不可撤销。')) return;
    cmAction('correction_clear', {});
  });

  $('btn-entry').addEventListener('click', openEntry);
  $('btn-close-entry').addEventListener('click', closeEntry);
  $('btn-quickbar').addEventListener('click', function(){
    var bar = $('quick-bar'), sbar = $('suggest-bar');
    var hidden = bar.classList.toggle('hidden');
    if (sbar && hidden) sbar.classList.add('hidden');
    this.textContent = '⌨ 记牌条：' + (hidden ? '关' : '开');
    if (!hidden && lastView) renderSuggestions(lastView);
  });

  // 全屏观看（按钮 / F 键切换，Esc 退出）
  // 两层：① 浏览器 Fullscreen API（隐藏浏览器地址栏/任务栏）；② body.immersive 沉浸模式
  // （隐藏顶栏与播控条、只留 HUD+视频）。某些内嵌浏览器/预览面板会拒绝 requestFullscreen，
  // 这时仍会进沉浸模式，保证“全屏看”可用；进入状态记到 localStorage，刷新后保持。
  var FS_KEY = 'mahjong_glasses_immersive_v1';
  var btnFull = $('btn-fullscreen');
  var btnFullFoot = $('btn-fullscreen-foot');
  var btnExitImm = $('btn-exit-immersive');
  function isBrowserFullscreen(){
    return !!(document.fullscreenElement || document.webkitFullscreenElement);
  }
  function inImmersive(){
    return document.body.classList.contains('immersive') || isBrowserFullscreen();
  }
  function applyImmersive(on, persist){
    on = !!on;
    document.body.classList.toggle('immersive', on);
    if (btnFull) btnFull.textContent = on ? '⤢ 退出全屏' : '⛶ 全屏';
    if (btnFullFoot) btnFullFoot.textContent = on ? '⤢ 退出全屏' : '⛶ 全屏';
    if (persist !== false) {
      try { localStorage.setItem(FS_KEY, on ? '1' : '0'); } catch (e) {}
    }
    if (on) clampHudPanel();
  }
  function exitBrowserFullscreen(){
    var exit = document.exitFullscreen || document.webkitExitFullscreen;
    if (exit) { try { exit.call(document); } catch (err) {} }
  }
  function toggleFullscreen(){
    if (inImmersive()) {
      exitBrowserFullscreen();
      applyImmersive(false, true);
      return;
    }
    applyImmersive(true, true);   // 先开沉浸模式：即使 Fullscreen API 被拒绝也能全屏看
    var el = document.documentElement;
    var req = el.requestFullscreen || el.webkitRequestFullscreen;
    if (req) {
      try {
        var maybe = req.call(el);
        if (maybe && maybe.catch) maybe.catch(function(){ /* API 被拒：保留沉浸模式 */ });
      } catch (err) { /* 不支持全屏的环境：保留沉浸模式 */ }
    }
  }
  function syncFullBtn(){
    var on = inImmersive();
    if (btnFull) btnFull.textContent = on ? '⤢ 退出全屏' : '⛶ 全屏';
    if (btnFullFoot) btnFullFoot.textContent = on ? '⤢ 退出全屏' : '⛶ 全屏';
    if (on) clampHudPanel();
  }
  if (btnFull) btnFull.addEventListener('click', toggleFullscreen);
  if (btnFullFoot) btnFullFoot.addEventListener('click', toggleFullscreen);
  if (btnExitImm) btnExitImm.addEventListener('click', function(){ toggleFullscreen(); });
  document.addEventListener('fullscreenchange', function(){
    // 用户按 Esc 退出浏览器全屏时，一并退出沉浸模式
    if (!isBrowserFullscreen() && !document.body.classList.contains('immersive')) syncFullBtn();
    else if (!isBrowserFullscreen()) applyImmersive(false, true);
    else syncFullBtn();
  });
  document.addEventListener('webkitfullscreenchange', function(){
    if (!isBrowserFullscreen() && document.body.classList.contains('immersive')) applyImmersive(false, true);
    else syncFullBtn();
  });
  try {
    if (localStorage.getItem(FS_KEY) === '1') applyImmersive(true, false);
  } catch (e) {}
  // 视频区域双击切换全屏（不拦截 HUD 卡片/按钮）
  (function(){
    var stageEl = $('stage');
    if (!stageEl) return;
    stageEl.addEventListener('dblclick', function(e){
      var t = e.target;
      if (t && t.closest && t.closest('#hud-layer,button,input,select,.drawer,.recog-box')) return;
      toggleFullscreen();
    });
  })();

  phaseBanner.addEventListener('click', function(e){
    var resume = e.target && e.target.id === 'btn-resume-live' ? e.target : null;
    if (resume) {
      resume.disabled = true;
      resume.textContent = '正在恢复实时识别…';
      postJson('/api/glasses/' + SID + '/saved_mode', {t: tStamp(), on: false}).then(function(result){
        if (result.ok && result.data && result.data.view) { render(result.data.view); poll(); }
        else { resume.disabled = false; resume.textContent = '恢复实时识别'; }
      }).catch(function(){ resume.disabled = false; resume.textContent = '恢复实时识别'; });
      return;
    }
    var btn = e.target && e.target.id === 'btn-enable-auto' ? e.target : null;
    if (!btn) return;
    btn.disabled = true;
    btn.textContent = '正在开启…';
    postJson('/api/glasses/' + SID + '/auto', {t: tStamp()}).then(function(result){
      if (result.ok && result.data && result.data.view) { render(result.data.view); poll(); }
      else { btn.disabled = false; btn.textContent = '开启自动识别'; }
    }).catch(function(){ btn.disabled = false; btn.textContent = '开启自动识别'; });
  });

  btnPlay.addEventListener('click', function(){
    // 学习模式：用户主动继续播放时解除暂停锁，允许在下一段新画面再次自动暂停
    if (!playing && learnMode){ learnLock = false; learnPauseT = null; }
    setPlaying(!playing);
  });

  // 学习模式开关
  $('btn-learn').addEventListener('click', function(){ setLearnMode(!learnMode); });
  // 桌面牌名叠加层开关（普通模式，默认开）
  function syncTableOverlayBtn(){
    var b = $('btn-table-overlay');
    if (b) b.textContent = '🁢 桌面牌名：' + (tableOverlayOn ? '开' : '关');
  }
  $('btn-table-overlay').addEventListener('click', function(){
    tableOverlayOn = !tableOverlayOn;
    try { localStorage.setItem(TABLE_OVERLAY_KEY, tableOverlayOn ? '1' : '0'); } catch (e) {}
    syncTableOverlayBtn();
    renderTableOverlay(lastView || {});
  });
  syncTableOverlayBtn();
  // 仅测试钩子：URL 带 hudTestHook=1 时才暴露内部渲染入口，用于浏览器 DOM 断言；正常访问不挂载
  if (/[?&]hudTestHook=1(?:&|$)/.test(location.search)) {
    window.__hud = {
      render: render,
      setLearnMode: setLearnMode,
      isLearn: function(){ return learnMode; },
      orderOwnHandForDisplay: orderOwnHandForDisplay,
      resetOwnDispOrder: function(){ lastOwnDispOrder = []; },
      setTableOverlay: function(on){ tableOverlayOn = !!on; syncTableOverlayBtn(); renderTableOverlay(lastView || {}); },
      setTentative: function(on){ tableOverlayTentative = !!on; renderTableOverlay(lastView || {}); },
      overlayOn: function(){ return tableOverlayOn; }
    };
  }
  var learnHandToggle = $('learn-hand-toggle');
  if (learnHandToggle) learnHandToggle.addEventListener('change', function(){
    showHandBoxes = !!learnHandToggle.checked;
    if (lastView) renderLearnBoxes(lastView);
  });
  // 识别诊断开关（只旁路记录与显示中间结果，不改识别/追踪/事件判定）
  $('btn-diag').addEventListener('click', toggleDiag);
  $('diag-panel-toggle').addEventListener('click', function(){
    diagPanelOpen = !diagPanelOpen;
    if (lastView) renderDiag(lastView);
  });
  $('btn-range').addEventListener('click', function(){ $('range-box').classList.toggle('hidden'); });
  $('range-close').addEventListener('click', function(){ $('range-box').classList.add('hidden'); });
  $('btn-rivers').addEventListener('click', function(){
    var overlay = $('player-rivers');
    overlay.classList.toggle('hidden');
    this.classList.toggle('primary', !overlay.classList.contains('hidden'));
  });
  $('range-go').addEventListener('click', function(){
    var a = parseTime($('range-start').value), b = parseTime($('range-end').value);
    var msg = $('range-msg');
    if (!isFinite(a) || !isFinite(b) || b <= a){ msg.textContent = '时间格式无效，结束时间必须晚于开始时间。'; return; }
    if (a < SESSION_START || b > SESSION_END){ msg.textContent = '区间超出当前视频会话范围：' + fmt(SESSION_START) + ' ~ ' + fmt(SESSION_END); return; }
    if (playing) setPlaying(false);
    START = a; END = b; T = START;
    $('range-start').value = fmt(START); $('range-end').value = fmt(END);
    msg.textContent = '已定位并应用区间 ' + fmt(START) + ' ~ ' + fmt(END) + '。';
    updateClock(); showSnapshot(T); poll();
  });
  $('range-copy').addEventListener('click', function(){
    var note = $('range-note').value.trim();
    var text = '视频：' + (META.video_name || $('video-name').textContent || '当前视频') +
      '\\n问题时间：' + fmt(START) + ' ~ ' + fmt(END) + (note ? '\\n问题：' + note : '');
    if (navigator.clipboard && navigator.clipboard.writeText){
      navigator.clipboard.writeText(text).then(function(){ $('range-msg').textContent = '已复制时间范围和问题描述，可粘贴给我。'; })
        .catch(function(){ $('range-msg').textContent = text; });
    } else { $('range-msg').textContent = text; }
  });
  $('diag-layer').addEventListener('click', function(e){
    var box = e.target && e.target.closest ? e.target.closest('.diag-box') : null;
    if (!box || !diagMode) return;
    var raw = box.getAttribute('data-track');
    var tid = (raw != null && raw !== '' && !isNaN(Number(raw))) ? Number(raw) : raw;
    if (learnMode && lastView && lastView.diagnostics){
      var targets = lastView.diagnostics.targets || [], target = null;
      for (var i = 0; i < targets.length; i++) if (String(targets[i].track_id) === String(tid)) { target = targets[i]; break; }
      if (target && target.bbox){
        setPlaying(false); openAnnotateCard(target.bbox, e.clientX, e.clientY);
        if ($('lc-new')) $('lc-new').checked = false;
        e.stopPropagation(); return;
      }
    }
    diagSel = (String(diagSel) === String(tid)) ? null : tid;
    diagPanelOpen = true;
    e.stopPropagation();
    if (lastView) renderDiag(lastView);
  });
  // 识别框点击：弹出纠正卡片
  $('recog-layer').addEventListener('click', function(e){
    var box = e.target && e.target.closest ? e.target.closest('.recog-box') : null;
    if (!box || !learnMode) return;
    e.stopPropagation();
    openLearnCard(box.getAttribute('data-kind'), Number(box.getAttribute('data-idx')), e);
  });
  $('lc-save').addEventListener('click', function(){ saveLearnCorrection(false); });
  $('lc-delete').addEventListener('click', function(){ saveLearnCorrection(true); });
  $('lc-cancel').addEventListener('click', closeLearnCard);
  // 窗口尺寸变化时重画识别框（contain 映射随布局变化）
  window.addEventListener('resize', function(){ if (lastView) { renderLearnBoxes(lastView); renderTableOverlay(lastView); renderDiag(lastView); } });
  document.addEventListener('click', function(e){
    var card = $('learn-card');
    if (card.classList.contains('hidden')) return;
    if (e.target.closest && e.target.closest('.learn-card')) return;
    if (e.target.closest && e.target.closest('.recog-box')) return;
    closeLearnCard();
  });

  $('btn-back').addEventListener('click', function(){ seekTo(T - 5); });
  $('btn-fwd').addEventListener('click', function(){ seekTo(T + 5); });
  seek.addEventListener('input', function(){ seekDragging = true; });
  seek.addEventListener('change', function(){
    seekDragging = false;
    seekTo(START + (Number(seek.value) / 1000) * (END - START));
  });
  speedSel.addEventListener('change', function(){
    speed = Number(speedSel.value) || 1.0;
    if (playing) startStream(T);
  });
  hudToggle.addEventListener('change', function(){
    document.body.classList.toggle('hidden-hud', !hudToggle.checked);
  });
  panelToggle.addEventListener('change', function(){
    document.body.classList.toggle('clean', !panelToggle.checked);
  });

  // 诊断面板：拖标题栏移动（位置存 localStorage，刷新后仍在）
  (function(){
    var panel = $('diag-panel');
    if (!panel) return;
    var KEY = 'mahjong_diag_panel_v1';
    try {
      var s = JSON.parse(localStorage.getItem(KEY) || '{}') || {};
      if (s.left != null && s.top != null && !isNaN(s.left) && !isNaN(s.top)){
        panel.style.left = Number(s.left) + 'px';
        panel.style.top = Number(s.top) + 'px';
        panel.style.right = 'auto';
      }
    } catch (e) {}
    var dragging = false, sx = 0, sy = 0, ox = 0, oy = 0;
    panel.addEventListener('pointerdown', function(e){
      if (!e.target.closest || !e.target.closest('#diag-panel h5')) return;
      if (e.target.closest('button') || e.button !== 0) return;
      dragging = true; sx = e.clientX; sy = e.clientY;
      ox = panel.offsetLeft; oy = panel.offsetTop;
      panel.style.right = 'auto';
      panel.style.left = ox + 'px'; panel.style.top = oy + 'px';
      panel.classList.add('hud-dragging');
      try { panel.setPointerCapture(e.pointerId); } catch (err) {}
      e.preventDefault();
    });
    panel.addEventListener('pointermove', function(e){
      if (!dragging) return;
      var stage = $('stage');
      var maxL = Math.max(0, stage.clientWidth - 60), maxT = Math.max(0, stage.clientHeight - 60);
      panel.style.left = Math.max(0, Math.min(maxL, ox + e.clientX - sx)) + 'px';
      panel.style.top = Math.max(0, Math.min(maxT, oy + e.clientY - sy)) + 'px';
    });
    function endDrag(){
      if (!dragging) return;
      dragging = false;
      panel.classList.remove('hud-dragging');
      try { localStorage.setItem(KEY, JSON.stringify({
        left: Math.round(panel.offsetLeft), top: Math.round(panel.offsetTop)
      })); } catch (e) {}
    }
    panel.addEventListener('pointerup', endDrag);
    panel.addEventListener('pointercancel', endDrag);
  })();

  // 全屏/窗口尺寸变化后把拖到屏幕外的手动布局拉回可见范围
  function clampHudPanel(){
    var pnl = $('hud-panel');
    if (!pnl) return;
    var maxL = Math.max(0, window.innerWidth - 120);
    var maxT = Math.max(0, window.innerHeight - 80);
    if (pnl.style.left && pnl.style.left !== 'auto') {
      var l = parseInt(pnl.style.left, 10), t = parseInt(pnl.style.top, 10);
      if (!isNaN(l) && l > maxL) pnl.style.left = maxL + 'px';
      if (!isNaN(t) && t > maxT) pnl.style.top = maxT + 'px';
    }
  }
  window.addEventListener('resize', clampHudPanel);
  window.addEventListener('fullscreenchange', clampHudPanel);
  window.addEventListener('webkitfullscreenchange', clampHudPanel);

  // ---- 眼镜提示面板：拖拽移动 / 拉伸 / 透明度（本地保存）----
  (function(){
    var panel = $('hud-panel'), handle = $('hud-drag');
    var alphaInput = $('hud-alpha'), resetBtn = $('hud-reset');
    if (!panel || !handle) return;
    function loadLayout(){
      try { return JSON.parse(localStorage.getItem(HUD_LAYOUT_KEY) || '{}') || {}; }
      catch (e) { return {}; }
    }
    function saveLayout(){
      try {
        localStorage.setItem(HUD_LAYOUT_KEY, JSON.stringify({
          left: Math.round(panel.offsetLeft), top: Math.round(panel.offsetTop),
          width: Math.round(panel.offsetWidth), height: Math.round(panel.offsetHeight),
          alpha: alphaInput ? Number(alphaInput.value) : 55,
        }));
      } catch (e) {}
    }
    function applyAlpha(){
      var a = alphaInput ? Number(alphaInput.value) : 55;
      panel.style.setProperty('--hud-alpha', String(Math.min(0.95, Math.max(0.1, a / 100))));
    }
    function applyLayout(){
      var s = loadLayout();
      applyAlpha();
      if (s.left != null && s.top != null && !isNaN(s.left) && !isNaN(s.top)){
        panel.style.left = Number(s.left) + 'px';
        panel.style.top = Number(s.top) + 'px';
        panel.style.right = 'auto';
        panel.style.bottom = 'auto';
      }
      if (s.width != null && !isNaN(s.width)) panel.style.width = Math.max(200, Number(s.width)) + 'px';
      if (s.height != null && !isNaN(s.height)) panel.style.height = Math.max(160, Number(s.height)) + 'px';
      clampHudPanel();
    }
    applyLayout();

    // 拖拽：按住标题栏移动（不要让透明度滑块/按钮触发拖拽）
    var dragging = false, startX = 0, startY = 0, baseLeft = 0, baseTop = 0;
    handle.addEventListener('pointerdown', function(e){
      if (e.target.closest && e.target.closest('input,button')) return;
      if (e.button !== 0) return;
      dragging = true;
      startX = e.clientX; startY = e.clientY;
      baseLeft = panel.offsetLeft; baseTop = panel.offsetTop;
      // 先固定当前宽高，再解除 right/bottom 定位，避免拖动时面板高度被内容撑开
      panel.style.width = panel.offsetWidth + 'px';
      panel.style.height = panel.offsetHeight + 'px';
      panel.style.right = 'auto'; panel.style.bottom = 'auto';
      panel.classList.add('hud-dragging');
      try { handle.setPointerCapture(e.pointerId); } catch (err) {}
      e.preventDefault();
    });
    handle.addEventListener('pointermove', function(e){
      if (!dragging) return;
      var stage = $('stage');
      var maxL = stage.clientWidth - 60, maxT = stage.clientHeight - 60;
      var nl = Math.max(0, Math.min(maxL, baseLeft + (e.clientX - startX)));
      var nt = Math.max(0, Math.min(maxT, baseTop + (e.clientY - startY)));
      panel.style.left = nl + 'px'; panel.style.top = nt + 'px';
    });
    function endDrag(){
      if (!dragging) return;
      dragging = false;
      panel.classList.remove('hud-dragging');
      saveLayout();
    }
    handle.addEventListener('pointerup', endDrag);
    handle.addEventListener('pointercancel', endDrag);

    if (alphaInput){
      alphaInput.addEventListener('input', function(){ applyAlpha(); });
      alphaInput.addEventListener('change', saveLayout);
    }
    if (resetBtn){
      resetBtn.addEventListener('click', function(){
        try { localStorage.removeItem(HUD_LAYOUT_KEY); } catch (e) {}
        panel.style.left = ''; panel.style.top = ''; panel.style.right = '';
        panel.style.bottom = ''; panel.style.width = ''; panel.style.height = '';
        if (alphaInput) alphaInput.value = 55;
        applyAlpha();
      });
    }
    // 拉伸大小后记住尺寸（resize:both 由 CSS 提供）
    if (typeof ResizeObserver !== 'undefined'){
      var roTimer = null;
      var ro = new ResizeObserver(function(){
        clearTimeout(roTimer);
        roTimer = setTimeout(saveLayout, 300);
      });
      ro.observe(panel);
    }
  })();
  // ---------------- AR HUD v2 交互：详情抽屉 / 完整记牌器 / 待确认 / 演示预览 ----------------
  function toggleHudDetail(force){
    var panel = $('hud-panel'); if (!panel) return;
    var on = (force == null) ? !panel.classList.contains('open') : !!force;
    panel.classList.toggle('open', on);
  }
  var btnHudDetail = $('btn-hud-detail');
  if (btnHudDetail) btnHudDetail.addEventListener('click', function(){ toggleHudDetail(); });
  var btnStrategyDetail = $('btn-strategy-detail');
  if (btnStrategyDetail) btnStrategyDetail.addEventListener('click', function(){ toggleHudDetail(true); });
  var hudPanelClose = $('hud-panel-close');
  if (hudPanelClose) hudPanelClose.addEventListener('click', function(){ toggleHudDetail(false); });
  var btnStrategyChecks = $('hud-strategy-checks');
  if (btnStrategyChecks) btnStrategyChecks.addEventListener('click', function(){
    toggleHudDetail(true);
    var sec = $('checks-sec');
    if (sec && sec.scrollIntoView) sec.scrollIntoView({block: 'nearest'});
  });
  var poolCard = $('hud-pool-card'), poolPanel = $('counter-panel');
  if (poolCard && poolPanel) poolCard.addEventListener('click', function(e){
    if (e) e.stopPropagation();
    poolPanel.classList.toggle('open');
    var open = poolPanel.classList.contains('open');
    var ex = $('hud-pool-expand'); if (ex) ex.textContent = open ? '收起' : '展开';
  });
  var poolCloseBtn = $('hud-pool-close');
  if (poolCloseBtn && poolPanel) poolCloseBtn.addEventListener('click', function(e){
    if (e) e.stopPropagation();
    poolPanel.classList.remove('open');
    var ex = $('hud-pool-expand'); if (ex) ex.textContent = '展开';
  });
  function showPendingBar(){
    var bar = $('suggest-bar');
    if (!bar) return;
    if (bar.classList.contains('hidden') && lastView) renderSuggestions(lastView);
    bar.classList.remove('hidden');
    bar.classList.add('flash');
    setTimeout(function(){ bar.classList.remove('flash'); }, 1200);
  }
  var btnPending = $('btn-pending');
  if (btnPending) btnPending.addEventListener('click', showPendingBar);
  var topAlertEl = $('hud-top-alert');
  if (topAlertEl) topAlertEl.addEventListener('click', function(e){
    var t = e.target && e.target.closest ? e.target.closest('[data-action="show-pending"]') : null;
    if (t) showPendingBar();
  });
  var btnUiDemo = $('btn-ui-demo');
  if (btnUiDemo) btnUiDemo.addEventListener('click', function(){ setUiDemo(!UI_DEMO); });
  document.addEventListener('keydown', function(e){
    if (e.code === 'Escape' && poolPanel) poolPanel.classList.remove('open');
  });

  document.addEventListener('keydown', function(e){
    var tag = e.target && e.target.tagName;
    if (e.code === 'Space' && tag !== 'INPUT' && tag !== 'SELECT' && tag !== 'TEXTAREA') {
      e.preventDefault(); setPlaying(!playing);
    }
    if ((e.key === 'f' || e.key === 'F') && tag !== 'INPUT' && tag !== 'SELECT' && tag !== 'TEXTAREA') {
      e.preventDefault(); toggleFullscreen();
    }
    if (e.code === 'Escape' && document.body.classList.contains('immersive') && !isBrowserFullscreen()) {
      applyImmersive(false, true);
    }
    if (e.code === 'Escape') closeEntry();
  });
  document.addEventListener('visibilitychange', function(){
    if (document.hidden && playing) setPlaying(false);
  });

  $('video-name').textContent = META.video_name || '';
  $('range-start').value = fmt(START); $('range-end').value = fmt(END);
  $('t-end').textContent = fmt(END);
  buildTilePad();
  buildQuickPad();
  renderQuickChips();
  renderQuickBar();
  setUiDemo(UI_DEMO);
  // 支持 ?t=秒 直接定位到指定画面（便于回看/分享某个时刻）
  var _tParam = /[?&]t=([0-9]+(?:\.[0-9]+)?)/.exec(location.search);
  if (_tParam) {
    var _tn = Number(_tParam[1]);
    if (isFinite(_tn)) T = Math.min(END, Math.max(START, _tn));
  }
  updateClock();
  showSnapshot(T);
  poll();
  requestAnimationFrame(loop);
  // 暂停/拖动后仍持续拉取结果：识别线程通常需要 0.5~2 秒才出当前帧结果，
  // 只在播放时轮询会导致暂停画面一直停在“等待识别”。
  setInterval(function(){ if (!playing) poll(); }, 900);
  if (/[?&]autoplay=1/.test(location.search)) {
    setTimeout(function(){ if (!playing) setPlaying(true); }, 350);
  }
  if (/[?&]entry=1/.test(location.search)) {
    setTimeout(openEntry, 900);
  }
})();
</script>
</body>
</html>
"""


def render_glasses_page(session_id: str, meta: Mapping[str, Any]) -> str:
    """生成智能眼镜 HUD 页面；meta 会安全嵌入脚本。"""
    safe_meta = json.dumps(dict(meta), ensure_ascii=False).replace("</", "<\\/")
    return _GLASSES.replace("__SID__", str(session_id)).replace("__META__", safe_meta)
