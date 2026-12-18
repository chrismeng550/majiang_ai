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
    说明：自动识别由本地 ONNX 视觉模型完成（本家手牌检测 + 单张分类复核，桌面牌整帧检测并按画面区域粗略归属）。
    被手遮挡、倾斜或过小的牌会漏检，区域归属与分类也可能出错；暗牌推断为均匀先验概率基线，未结合出牌行为，仅作参考。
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
  display:flex;flex-direction:column;gap:8px}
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
.hidden-hud .hud-layer{display:none}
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
</style>
</head>
<body>
<div class="topbar">
  <div class="brand"><span class="dot"></span>MAHJONG AI · 智能眼镜模拟</div>
  <span id="rule-badge" class="badge rule">玩法加载中…</span>
  <span id="mode-badge" class="badge playing">自动识别 · 本地 ONNX 视觉模型</span>
  <span id="video-name" class="vname"></span>
  <div class="clock"><b id="t-now">00:00</b> / <span id="t-end">00:00</span></div>
</div>

<div class="stage" id="stage">
  <img id="screen" alt="第一视角画面">
  <div class="corner tl"></div><div class="corner tr"></div><div class="corner bl"></div><div class="corner br"></div>
  <div class="hud-layer" id="hud-layer">
    <aside class="panel" id="counter-panel">
      <div class="panel-title">记牌器 <span id="counter-sub">剩余张数 = 总张数 − 已见牌</span></div>
      <div id="counter-groups"><div class="muted">正在加载…</div></div>
    </aside>

    <aside class="panel" id="hud-panel">
      <div class="panel-title">眼镜提示 <span id="phase-chip">等待开局</span></div>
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
        <div class="sec-t" id="opponents-title">桌面可见牌 / 对手（自动识别，仅供参考）</div>
        <div id="opponents"><span class="muted">暂无识别结果</span></div>
      </div>
      <div class="sec">
        <div class="sec-t">已标记动作 / 牌河（按顺序标记；谁打的和数量以这里为准）</div>
        <div id="marked-events"><span class="muted">暂无标记；点【录入】→“顺序标记”按顺序点牌，会自动记住到本视频学习库</span></div>
      </div>
      <div class="sec">
        <div class="sec-t">分析提示</div>
        <ul id="notes"><li>正在加载…</li></ul>
      </div>
    </aside>

    <div class="hud-bottom">
      <div class="toast" id="latest-event">等待开局…</div>
      <div class="hand-strip" id="hand-strip"></div>
    </div>
  </div>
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
  <label class="ck"><input type="checkbox" id="hud-toggle" checked> HUD</label>
  <label class="ck"><input type="checkbox" id="panel-toggle" checked> 侧栏</label>
  <button id="btn-fullscreen" title="全屏显示（F 键切换，Esc 退出）">⛶ 全屏</button>
  <button id="btn-entry" class="warn">✎ 录入 / 纠错</button>
  <a class="btn" href="/">⟵ 选择玩法</a>
</footer>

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
        <div class="row" style="margin-bottom:6px"><button id="btn-undo">撤销最近一条</button></div>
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
          <div class="hint">保存后当前会话立即覆盖自动结果；勾选“记住这次纠正”会写入本视频学习库，以后同一视频自动按正确手牌显示；改错的牌面裁剪图会作为样本帮助后续帧纠错。点“清空”恢复自动识别。</div>
        </div>
        <div class="box">
          <div class="box-t">桌面牌纠错（认错的牌改牌名/归属；桌面上没打的牌点“删除”；保存/删除后立即生效并记住）</div>
          <div id="table-corr-list" class="corr-list"><span class="muted">当前画面暂无自动识别的桌面牌（可先播放/暂停到有牌的画面，再点【录入】）</span></div>
          <div class="row" style="margin-top:8px">
            <button id="btn-save-table-corr" class="primary">保存桌面牌纠错并学习</button>
            <button id="btn-delete-all-table" class="danger" title="把本帧自动识别到的桌面牌全部删掉（写入学习库，本帧及随后数秒不再显示）">本帧全部删除</button>
            <span id="corr-msg"></span>
          </div>
          <div class="hint">提示：如果只是想准确记录“谁打了什么、打了几张”，推荐用左侧 **⚡ 顺序标记** 页签——标记后自动识别的桌面牌会自动隐藏、记牌器也按你的标记计算，不需要在这里一张张删除。这里的删除/改名用于纠错自动识别本身（会写入学习库，本帧及随后数秒同位置不再显示）。改牌名（如 南风→北风）或改归属玩家后点“保存桌面牌纠错并学习”：以后同一视频自动按纠正显示，改过牌名的牌面截图会作为样本继续纠正后续帧的相似牌。</div>
        </div>
      </div>
    </section>
  </div>
</div>

<script>
(function(){
  "use strict";
  var SID = "__SID__";
  var META = __META__;
  var START = Number(META.start_time), END = Number(META.end_time);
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
  var lastToast = '', pollBusy = false, seekDragging = false, lastView = null;
  var pollAgain = false;

  function $(id){ return document.getElementById(id); }
  function esc(s){
    return String(s == null ? '' : s).replace(/[&<>"']/g, function(c){
      return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];
    });
  }
  function fmt(sec){
    sec = Math.max(0, Math.round(Number(sec) || 0));
    var h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
    var mm = String(m).padStart(2,'0'), ss = String(s).padStart(2,'0');
    return h > 0 ? String(h).padStart(2,'0') + ':' + mm + ':' + ss : mm + ':' + ss;
  }
  // 提交给后端的时间与轮询一致（毫秒精度），避免暂停时刚标记的事件因浮点舍入落到“未来”而被隐藏
  function tStamp(){ return Number(T.toFixed(3)); }
  function fmtT(sec){ return Number(sec).toFixed(1) + 's'; }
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
    var markedMode = !!(data && (data.river_source === 'marked' || (data.records && data.records.length)));
    if (title) {
      title.textContent = markedMode
        ? '牌河（已按你的顺序标记为准，自动桌面牌已隐藏）'
        : '桌面可见牌 / 对手（自动识别，仅供参考）';
    }
    if (markedMode) {
      opponentsEl.innerHTML = '<span class="muted">已采用你的顺序标记作为牌河和记牌依据，自动识别的桌面牌（可能有重复/误检）已隐藏、不参与记牌；牌河见下方“已标记动作 / 牌河”。</span>';
      return;
    }
    var tableByZone = (data && data.table_by_zone) || {};
    var zones = ['上家', '对家', '下家', '我'];
    var html = zones.map(function(zone){
      var tiles = tableByZone[zone] || [];
      var chips = tiles.map(function(t){ return '<span class="tile" style="min-width:22px;height:26px;font-size:11px;margin:1px">' + esc(t) + '</span>'; }).join('');
      return '<div class="opp"><b>' + esc(zone) + '</b>（' + tiles.length + ' 张）' + (chips || '<span class="muted">未识别到可见牌</span>') + '</div>';
    }).join('');
    if (opponents && opponents.length && opponents[0] && opponents[0].visible_tiles === undefined) {
      html = opponents.map(function(p){
        var danger = (p.danger_tiles || []).map(function(t){ return '<span class="danger-chip">' + esc(t) + '</span>'; }).join('');
        return '<div class="opp"><b>' + esc(p.name) + '</b>：已出 ' + p.discard_count + ' 张' +
          (p.last_discard ? '，最近 ' + esc(p.last_discard) : '') +
          '｜风险 ' + esc(p.tenpai_hint || '—') +
          '<div>' + (danger || '<span class="muted">暂无危险牌提示</span>') + '</div></div>';
      }).join('');
    }
    opponentsEl.innerHTML = html;
  }

  function renderMarkedEvents(records){
    if (!markedEl) return;
    if (!records || !records.length) {
      markedEl.innerHTML = '<span class="muted">暂无标记；点下方【录入 / 纠错】→“顺序标记”按顺序点牌，会自动记住到本视频学习库</span>';
      return;
    }
    var order = PLAYERS.slice();
    records.forEach(function(r){
      if (r && r.player && order.indexOf(r.player) < 0) order.push(r.player);
    });
    var head = '<div class="muted" style="margin-bottom:4px">共 ' + records.length + ' 条标记（谁打的和数量以此为准）</div>';
    markedEl.innerHTML = head + order.map(function(p){
      var items = records.filter(function(r){ return r && r.player === p; });
      if (!items.length) return '';
      var discards = items.filter(function(r){ return r.action === 'discard'; });
      var melds = items.filter(function(r){ return r.action !== 'discard'; });
      var chips = discards.map(function(r){ return tileChip(r.tile, false); }).join('');
      var meldHtml = melds.map(function(r){
        return '<span class="meld-chip">' + esc(r.action_label || r.action) +
          (r.tile ? ' ' + esc(r.tile) : '') + (r.from_player ? ' ←' + esc(r.from_player) : '') + '</span>';
      }).join('');
      return '<div class="river"><div class="river-h"><b>' + esc(p) + '</b> ' +
        '<span class="muted">已出 ' + discards.length + ' 张</span></div>' +
        '<div class="hand-row">' + (chips || '<span class="muted">暂无出牌</span>') + meldHtml + '</div></div>';
    }).join('');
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
        phaseBanner.innerHTML = '<b>自动识别中</b>本家手牌 ' + (data.own_hand || []).length + ' 张｜未见牌 ' + (st.unseen_total == null ? '—' : st.unseen_total) + ' 张' +
          (st.unseen_total != null ? '（牌墙约 ' + Math.max(0, st.unseen_total - 39) + ' 张，估算）' : '') + staleTxt;
      } else {
        phaseBanner.innerHTML = '<b>行牌中</b>轮到 ' + esc(st.current_player || '—') + '｜牌墙剩余（按已录入事件估算）' + (st.wall_remaining == null ? '—' : st.wall_remaining) + ' 张';
      }
    }

    renderCounter(data.tile_groups || []);
    var own = data.own_hand || [];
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
    renderMarkedEvents(data.records || []);
    if (drawer && !drawer.classList.contains('hidden')) {
      renderQuickEventList(data.records || []);
    }
    notesEl.innerHTML = (data.notes || []).map(function(n){ return '<li>' + esc(n) + '</li>'; }).join('');

    var latest = data.latest_event ? data.latest_event.text : (
      phase === 'waiting'
        ? (rec.auto_t != null ? '已识别 t=' + Number(rec.auto_t).toFixed(1) + 's，未检测到可用牌面' : '等待识别…（自动识别处理中）')
        : (own.length ? '自动识别：本家手牌 ' + own.length + ' 张' : '等待动作…')
    );
    if (latest !== lastToast) {
      lastToast = latest;
      toast.textContent = '最新：' + latest;
    }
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
      }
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
    postJson('/api/glasses/' + SID + '/event', payload).then(function(res){
      if (res.ok) {
        if (action === 'discard') qPlayer = nextPlayer(player);
        else if (action === 'chi' || action === 'peng' || action === 'ming_gang' || action === 'an_gang' || action === 'bu_gang') qPlayer = player;
        qAction = 'discard';
        qSel = [];
        renderQuickChips();
      }
      afterPost(res, 'entry-msg');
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
      return '<div class="q-row"><span class="muted">' + fmt(r.timestamp) + '</span><b>' + esc(r.player) + '</b> ' +
        esc(r.action_label || r.action) + ' ' + esc(r.tile || '') + tilesTxt + from +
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
      var optsZ = PLAYERS.map(function(p){
        return '<option value="' + esc(p) + '"' + (p === r.zone ? ' selected' : '') + '>' + esc(p) + '</option>';
      }).join('');
      return '<div class="corr-row" data-idx="' + i + '">' +
        '<span class="muted">#' + (i + 1) + '</span>' +
        '<select class="corr-tile" title="牌名">' + optsT + '</select>' +
        '<select class="corr-zone" title="归属玩家（谁打的）">' + optsZ + '</select>' +
        '<button type="button" class="mini danger corr-del-btn" data-idx="' + i + '">删除</button>' +
        '<span class="muted">' + (r.corrected ? '已纠正' : '置信 ' + Number(r.conf || 0).toFixed(2)) + '</span>' +
        '</div>';
    }).join('');
  }

  function showDrawerTab(name){
    currentTab = (name === 'correct') ? 'correct' : 'mark';
    var btnMark = $('tab-btn-mark'), btnCorr = $('tab-btn-correct');
    var paneMark = $('pane-mark'), paneCorr = $('pane-correct');
    if (btnMark) btnMark.classList.toggle('active', currentTab === 'mark');
    if (btnCorr) btnCorr.classList.toggle('active', currentTab === 'correct');
    if (paneMark) paneMark.classList.toggle('hidden', currentTab !== 'mark');
    if (paneCorr) paneCorr.classList.toggle('hidden', currentTab !== 'correct');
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
    var btn = e.target && e.target.classList && e.target.classList.contains('corr-del-btn') ? e.target : null;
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
      if (tile === r.tile && zone === r.zone) return;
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

  $('btn-entry').addEventListener('click', openEntry);
  $('btn-close-entry').addEventListener('click', closeEntry);

  // 全屏显示（按钮 / F 键切换，Esc 退出）
  var btnFull = $('btn-fullscreen');
  function toggleFullscreen(){
    if (!document.fullscreenElement) {
      var el = document.documentElement;
      var req = el.requestFullscreen || el.webkitRequestFullscreen;
      if (req) {
        try {
          var maybe = req.call(el);
          if (maybe && maybe.catch) maybe.catch(function(){});
        } catch (err) { /* 某些环境不支持全屏 */ }
      }
    } else {
      var exit = document.exitFullscreen || document.webkitExitFullscreen;
      if (exit) {
        try { exit.call(document); } catch (err) {}
      }
    }
  }
  function syncFullBtn(){
    if (!btnFull) return;
    var on = !!(document.fullscreenElement || document.webkitFullscreenElement);
    btnFull.textContent = on ? '⤢ 退出全屏' : '⛶ 全屏';
  }
  if (btnFull) btnFull.addEventListener('click', toggleFullscreen);
  document.addEventListener('fullscreenchange', syncFullBtn);
  document.addEventListener('webkitfullscreenchange', syncFullBtn);

  phaseBanner.addEventListener('click', function(e){
    var btn = e.target && e.target.id === 'btn-enable-auto' ? e.target : null;
    if (!btn) return;
    btn.disabled = true;
    btn.textContent = '正在开启…';
    postJson('/api/glasses/' + SID + '/auto', {t: tStamp()}).then(function(result){
      if (result.ok && result.data && result.data.view) { render(result.data.view); poll(); }
      else { btn.disabled = false; btn.textContent = '开启自动识别'; }
    }).catch(function(){ btn.disabled = false; btn.textContent = '开启自动识别'; });
  });

  btnPlay.addEventListener('click', function(){ setPlaying(!playing); });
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
  document.addEventListener('keydown', function(e){
    var tag = e.target && e.target.tagName;
    if (e.code === 'Space' && tag !== 'INPUT' && tag !== 'SELECT' && tag !== 'TEXTAREA') {
      e.preventDefault(); setPlaying(!playing);
    }
    if ((e.key === 'f' || e.key === 'F') && tag !== 'INPUT' && tag !== 'SELECT' && tag !== 'TEXTAREA') {
      e.preventDefault(); toggleFullscreen();
    }
    if (e.code === 'Escape') closeEntry();
  });
  document.addEventListener('visibilitychange', function(){
    if (document.hidden && playing) setPlaying(false);
  });

  $('video-name').textContent = META.video_name || '';
  $('t-end').textContent = fmt(END);
  buildTilePad();
  renderQuickChips();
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
