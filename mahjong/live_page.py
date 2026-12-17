# -*- coding: utf-8 -*-
"""实时分析大屏的 HTML 页面（内嵌 CSS/JS，由 live_server 提供）。

页面职责：
- 通过 MJPEG 流式画面流畅播放视频片段（播放/暂停/拖动/倍速/±5 秒）；
- 按虚拟时间轮询 /api/analysis 获取当前时点的四家出牌记录、牌河与实时分析；
- 支持一键导出本片段出牌记录 CSV 与分析 JSON。
"""
from __future__ import annotations

import json
from typing import Any, Mapping


_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mahjong AI 实时分析大屏</title>
<style>
:root{
  --bg:#0b1020;--panel:#121a2e;--panel2:#18223a;--line:#24304d;
  --text:#e8eefc;--muted:#8ea0c4;--accent:#5eead4;--accent2:#fbbf24;
  --danger:#fb7185;--ok:#34d399;
}
*{box-sizing:border-box}
html,body{margin:0;min-height:100%;background:var(--bg);color:var(--text);
  font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",system-ui,sans-serif}
body{display:flex;flex-direction:column;min-height:100vh}
header{display:flex;align-items:center;gap:14px;padding:10px 16px;border-bottom:1px solid var(--line);
  background:linear-gradient(90deg,#0f172a,#111c33);flex-wrap:wrap}
.brand{font-weight:800;font-size:18px;letter-spacing:.5px;display:flex;align-items:center;gap:8px}
.brand .dot{width:10px;height:10px;border-radius:50%;background:var(--accent);box-shadow:0 0 10px var(--accent)}
.badge{font-size:12px;font-weight:700;padding:3px 10px;border-radius:999px;border:1px solid transparent}
.badge.sim{background:rgba(251,191,36,.15);color:#fcd34d;border-color:rgba(251,191,36,.4)}
.badge.doc{background:rgba(94,234,212,.12);color:var(--accent);border-color:rgba(94,234,212,.4)}
#video-name{color:var(--muted);font-size:12px;max-width:420px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.clock{margin-left:auto;font-variant-numeric:tabular-nums;font-size:15px;color:#dbe7ff}
.clock b{color:var(--accent)}
main{flex:1;display:grid;grid-template-columns:minmax(0,1.55fr) minmax(330px,1fr);gap:12px;padding:12px;min-height:0}
.left{display:flex;flex-direction:column;gap:10px;min-width:0}
.stage{position:relative;background:#000;border-radius:12px;overflow:hidden;aspect-ratio:16/9;border:1px solid var(--line)}
.stage img{width:100%;height:100%;object-fit:contain;display:block;background:#000}
.overlay{position:absolute;inset:0;pointer-events:none;padding:10px;display:flex;flex-direction:column;justify-content:space-between}
.ov-top{display:flex;gap:8px;flex-wrap:wrap}
.chip{background:rgba(7,11,22,.74);border:1px solid rgba(94,234,212,.28);border-radius:999px;
  padding:4px 11px;font-size:12px;color:#dbe7ff}
.chip b{color:var(--accent);margin-left:4px}
.chip.bad b{color:var(--danger)}
.ov-bottom{display:flex;flex-direction:column;gap:6px;align-items:flex-start}
.toast{background:rgba(7,11,22,.82);border-left:3px solid var(--accent2);padding:6px 12px;border-radius:8px;
  font-size:14px;font-weight:700;color:#fff;max-width:92%}
.toast.flash{animation:flash .6s ease}
@keyframes flash{0%{background:rgba(251,191,36,.45)}100%{background:rgba(7,11,22,.82)}}
.sim-note{font-size:11px;color:#fcd34d;background:rgba(7,11,22,.72);border-radius:6px;padding:4px 8px}
.controls{display:flex;align-items:center;gap:8px;flex-wrap:wrap;background:var(--panel);
  border:1px solid var(--line);border-radius:12px;padding:8px 10px}
button{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:8px;
  padding:6px 12px;font-size:13px;cursor:pointer;transition:.15s}
button:hover{border-color:var(--accent);color:var(--accent)}
button.primary{background:linear-gradient(135deg,#0d9488,#0ea5e9);border:0;color:#fff;font-weight:800;min-width:96px}
button.primary:hover{color:#fff;filter:brightness(1.08)}
input[type=range]{flex:1;min-width:130px;accent-color:var(--accent);height:4px}
select{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:5px 8px;font-size:12px}
label.ck{display:flex;align-items:center;gap:4px;font-size:12px;color:var(--muted);cursor:pointer}
.progress-meta{display:flex;justify-content:space-between;font-size:11px;color:var(--muted);padding:0 2px;gap:10px;flex-wrap:wrap}
.players{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
.pcard{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:8px;
  display:flex;flex-direction:column;gap:6px;min-width:0;transition:border-color .2s,box-shadow .2s}
.pcard.active{border-color:var(--accent);box-shadow:0 0 0 1px rgba(94,234,212,.35),0 0 18px rgba(94,234,212,.12)}
.phead{display:flex;justify-content:space-between;align-items:center;font-size:13px;gap:4px;flex-wrap:wrap}
.pname{font-weight:800;display:flex;align-items:center;gap:6px}
.turn-dot{font-size:10px;font-weight:600;color:#062a25;background:var(--accent);border-radius:999px;padding:1px 6px}
.pmeta{color:var(--muted);font-size:11px;font-variant-numeric:tabular-nums}
.river{display:flex;flex-wrap:wrap;gap:4px;min-height:58px;align-content:flex-start}
.empty{color:#5b6c8f;font-size:12px}
.tile{display:inline-flex;align-items:center;justify-content:center;min-width:30px;height:34px;padding:0 5px;
  border-radius:6px;font-size:14px;font-weight:800;background:#f8fafc;color:#0f172a;
  border:1px solid #cbd5e1;box-shadow:0 1px 0 #94a3b8;transition:transform .2s}
.tile.wan{color:#b91c1c}.tile.tong{color:#1d4ed8}.tile.tiao{color:#15803d}.tile.zi{color:#7e22ce}
.tile.latest{outline:2px solid var(--accent2);outline-offset:1px;transform:translateY(-2px)}
.melds{display:flex;flex-wrap:wrap;gap:4px}
.meld{font-size:11px;color:#c7d2fe;background:var(--panel2);border:1px solid var(--line);border-radius:6px;padding:2px 6px}
.tags{display:flex;flex-wrap:wrap;gap:4px}
.tag2{font-size:10px;color:#a5b4fc;background:rgba(99,102,241,.14);border:1px solid rgba(99,102,241,.3);
  border-radius:999px;padding:1px 6px}
.pfoot{font-size:11px;color:var(--muted);line-height:1.55}
.pfoot b{color:var(--accent2)}
.right{display:flex;flex-direction:column;gap:10px;min-height:0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:10px 12px}
.card-title{font-size:13px;font-weight:800;margin-bottom:8px;display:flex;justify-content:space-between;
  align-items:center;color:#dbe7ff;gap:8px}
.card-title .sub{font-size:11px;color:var(--muted);font-weight:400}
#notes{margin:0;padding-left:18px;font-size:12px;line-height:1.7;color:#dbe7ff;display:flex;flex-direction:column;gap:3px}
#notes li:first-child{color:#fcd34d}
.flow-wrap{max-height:250px;overflow:auto;border-radius:8px}
table{width:100%;border-collapse:collapse;font-size:12px}
th{position:sticky;top:0;background:var(--panel);color:var(--muted);text-align:left;font-weight:600;
  padding:4px 6px;border-bottom:1px solid var(--line);z-index:1}
td{padding:4px 6px;border-bottom:1px dashed rgba(36,48,77,.75);white-space:nowrap}
tr.latest td{background:rgba(94,234,212,.08)}
@media (max-width:1100px){main{grid-template-columns:1fr}.players{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span>Mahjong AI 实时分析大屏</div>
  <span id="badge-mode" class="badge sim">模拟推演 · 演示数据</span>
  <span id="video-name"></span>
  <div class="clock"><b id="t-now">00:00</b> / <span id="t-end">00:00</span></div>
</header>
<main>
  <section class="left">
    <div class="stage">
      <img id="screen" alt="实时画面">
      <div class="overlay">
        <div class="ov-top">
          <span class="chip">虚拟时间<b id="ov-time">00:00</b></span>
          <span class="chip">当前行动<b id="ov-turn">-</b></span>
          <span class="chip">牌墙剩余<b id="ov-wall">-</b></span>
          <span class="chip" id="ov-status">守恒校验 -</span>
        </div>
        <div class="ov-bottom">
          <div class="toast" id="latest-event">等待播放…</div>
          <div class="sim-note" id="sim-note">演示模式：出牌记录与实时分析为程序模拟推演数据，不是真实视频识牌结果</div>
        </div>
      </div>
    </div>
    <div class="controls">
      <button id="btn-play" class="primary">▶ 播放</button>
      <button id="btn-back" title="后退 5 秒">⏪ -5s</button>
      <button id="btn-fwd" title="前进 5 秒">+5s ⏩</button>
      <input id="seek" type="range" min="0" max="1000" value="0" step="1">
      <select id="speed" title="播放速度">
        <option value="0.5">0.5×</option>
        <option value="1" selected>1.0×</option>
        <option value="2">2.0×</option>
        <option value="4">4.0×</option>
      </select>
      <label class="ck"><input type="checkbox" id="hud-toggle" checked> 显示叠加</label>
      <button id="btn-export-csv" title="导出本片段全部出牌记录">⬇ 导出出牌 CSV</button>
      <button id="btn-export-json" title="导出本片段全部分析记录">⬇ 导出 JSON</button>
    </div>
    <div class="progress-meta">
      <span id="events-count">已记录公开动作 0 条</span>
      <span id="hidden-count"></span>
    </div>
    <div class="players" id="players"></div>
  </section>
  <aside class="right">
    <div class="card">
      <div class="card-title">实时分析 <span class="sub">公开信息 + 启发式提示</span></div>
      <ul id="notes"><li>正在加载分析数据…</li></ul>
    </div>
    <div class="card">
      <div class="card-title">出牌流水 <span class="sub" id="discard-total">已出牌 0 张</span></div>
      <div class="flow-wrap">
        <table>
          <thead><tr><th>时间</th><th>玩家</th><th>动作</th><th>牌</th><th>来源</th></tr></thead>
          <tbody id="flow-body"></tbody>
        </table>
      </div>
    </div>
  </aside>
</main>
<script>
(function(){
  "use strict";
  var SID = "__SID__";
  var META = __META__;
  var START = META.start_time, END = META.end_time;
  var img = document.getElementById('screen');
  var btnPlay = document.getElementById('btn-play');
  var seek = document.getElementById('seek');
  var speedSel = document.getElementById('speed');
  var hudToggle = document.getElementById('hud-toggle');
  var toast = document.getElementById('latest-event');
  var notesEl = document.getElementById('notes');
  var playersEl = document.getElementById('players');
  var flowBody = document.getElementById('flow-body');
  var T = START, playing = false, speed = 1.0, lastTs = performance.now(), lastPollTs = 0;
  var lastToast = '', pollBusy = false, seekDragging = false;

  function $(id){ return document.getElementById(id); }
  function fmt(sec){
    sec = Math.max(0, Math.round(sec));
    var h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
    var mm = String(m).padStart(2, '0'), ss = String(s).padStart(2, '0');
    return h > 0 ? String(h).padStart(2, '0') + ':' + mm + ':' + ss : mm + ':' + ss;
  }
  function fmtT(sec){ return Number(sec).toFixed(1) + 's'; }
  function esc(s){
    return String(s == null ? '' : s).replace(/[&<>"']/g, function(c){
      return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];
    });
  }
  function groupOf(tile){
    if (tile === '东风' || tile === '南风' || tile === '西风' || tile === '北风'
        || tile === '红中' || tile === '发财' || tile === '白板') return 'zi';
    if (tile.slice(-1) === '万') return 'wan';
    if (tile.slice(-1) === '筒') return 'tong';
    if (tile.slice(-1) === '条') return 'tiao';
    return 'zi';
  }
  function tileChip(tile, isLatest){
    return '<span class="tile ' + groupOf(tile) + (isLatest ? ' latest' : '') + '">' + esc(tile) + '</span>';
  }

  function streamUrl(t){ return '/stream/' + SID + '?start=' + t.toFixed(3) + '&speed=' + speed + '&_=' + Date.now(); }
  function frameUrl(t){ return '/frame/' + SID + '?t=' + t.toFixed(3) + '&_=' + Date.now(); }
  function showSnapshot(t){ img.src = frameUrl(t); }
  function startStream(t){ img.src = streamUrl(t); }

  function updateClock(){
    $('t-now').textContent = fmt(T);
    $('ov-time').textContent = fmt(T);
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
    pollAnalysis();
  }

  function seekTo(t){
    T = Math.min(END, Math.max(START, t));
    updateClock();
    if (playing) startStream(T); else showSnapshot(Math.max(START, Math.min(T, END - 0.05)));
    pollAnalysis();
  }

  function loop(ts){
    var dt = Math.min(0.3, Math.max(0, (ts - lastTs) / 1000));
    lastTs = ts;
    if (playing) {
      T += dt * speed;
      if (T >= END) { T = END; setPlaying(false); return; }
      updateClock();
      if (ts - lastPollTs > 320) { lastPollTs = ts; pollAnalysis(); }
    }
    requestAnimationFrame(loop);
  }

  function pollAnalysis(){
    if (pollBusy) return;
    pollBusy = true;
    fetch('/api/analysis/' + SID + '?t=' + T.toFixed(3), {cache: 'no-store'})
      .then(function(res){ return res.ok ? res.json() : null; })
      .then(function(data){ if (data) render(data); })
      .catch(function(){ /* 忽略瞬时网络错误，下次轮询重试 */ })
      .then(function(){ pollBusy = false; });
  }

  function render(data){
    var st = data.state;
    $('ov-turn').textContent = st.status === 'finished' ? '牌局结束' : st.current_player;
    $('ov-wall').textContent = st.wall_remaining + ' 张';
    var statusEl = $('ov-status');
    statusEl.innerHTML = '守恒校验<b>' + (st.conservation_ok ? '通过' : '失败') + '</b>';
    statusEl.classList.toggle('bad', !st.conservation_ok);
    $('discard-total').textContent = '已出牌 ' + st.discard_count + ' 张';
    $('events-count').textContent = '已记录公开动作 ' + data.records.length + ' 条';
    $('hidden-count').textContent = data.future_hidden > 0
      ? ('后续还有 ' + data.future_hidden + ' 条' + (data.is_simulated ? '模拟' : '') + '事件未播放（防偷看未来）')
      : '已到片段末尾';

    notesEl.innerHTML = (data.analysis_notes || []).map(function(n){
      return '<li>' + esc(n) + '</li>';
    }).join('');

    var latestText = data.latest_event ? data.latest_event.text : '等待第一条动作…';
    if (latestText !== lastToast) {
      lastToast = latestText;
      toast.textContent = '最新动作：' + latestText;
      toast.classList.remove('flash');
      void toast.offsetWidth;
      toast.classList.add('flash');
    }

    playersEl.innerHTML = (st.players || []).map(function(p){
      var discards = p.discards || [];
      var chips = discards.map(function(d, i){
        return tileChip(d.tile, i === discards.length - 1);
      }).join('');
      var melds = (p.melds || []).map(function(m){
        return '<span class="meld">' + esc(m.label) + ' ' + esc((m.tiles || []).join(' ')) + '</span>';
      }).join('');
      var tags = (p.tags || []).map(function(t){
        return '<span class="tag2">' + esc(t) + '</span>';
      }).join('');
      var last = p.last_discard
        ? '最近出牌 ' + esc(p.last_discard.tile) + '（' + (p.last_discard.timestamp == null ? '-' : fmtT(p.last_discard.timestamp)) + '）'
        : '尚未出牌';
      var danger = p.is_observer ? '' : (
        '<div>听牌风险提示：<b>' + esc(p.tenpai_hint) + '</b>｜危险牌：' +
        esc((p.danger_tiles || []).join('、') || '暂无') + '</div>'
      );
      return '<div class="pcard' + (p.is_current ? ' active' : '') + '">' +
        '<div class="phead"><span class="pname">' + esc(p.name) +
          (p.is_current ? '<span class="turn-dot">行动中</span>' : '') + '</span>' +
          '<span class="pmeta">暗手 ' + p.hand_count + ' 张 · 已出 ' + p.discard_count + ' 张</span></div>' +
        '<div class="river">' + (chips || '<span class="empty">（暂无出牌）</span>') + '</div>' +
        (melds ? '<div class="melds">' + melds + '</div>' : '') +
        '<div class="tags">' + tags + '</div>' +
        '<div class="pfoot"><div>' + last + '</div>' + danger + '</div>' +
      '</div>';
    }).join('');

    var rows = (data.records || []).slice(-40).reverse();
    flowBody.innerHTML = rows.map(function(r, i){
      return '<tr' + (i === 0 ? ' class="latest"' : '') + '><td>' + fmtT(r.timestamp) + '</td><td>' +
        esc(r.player) + '</td><td>' + esc(r.action_label) + '</td><td>' +
        esc(r.tiles || r.tile || '') + '</td><td>' + esc(r.from_player || '-') + '</td></tr>';
    }).join('');
  }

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
    var overlays = document.querySelectorAll('.overlay');
    for (var i = 0; i < overlays.length; i++) overlays[i].style.display = hudToggle.checked ? '' : 'none';
  });
  $('btn-export-csv').addEventListener('click', function(){ window.location.href = '/export/' + SID + '.csv'; });
  $('btn-export-json').addEventListener('click', function(){ window.location.href = '/export/' + SID + '.json'; });
  document.addEventListener('keydown', function(e){
    if (e.code === 'Space' && e.target.tagName !== 'INPUT' && e.target.tagName !== 'SELECT') {
      e.preventDefault();
      setPlaying(!playing);
    }
  });
  document.addEventListener('visibilitychange', function(){
    if (document.hidden && playing) setPlaying(false);
  });

  $('video-name').textContent = META.video_name || '';
  var badge = $('badge-mode');
  if (META.is_simulated) {
    badge.textContent = '模拟推演 · 演示数据';
    badge.className = 'badge sim';
    $('sim-note').style.display = '';
  } else {
    badge.textContent = '当前牌局事件';
    badge.className = 'badge doc';
    $('sim-note').style.display = 'none';
  }
  $('t-end').textContent = fmt(END);
  seek.value = '0';
  updateClock();
  showSnapshot(T);
  pollAnalysis();
  requestAnimationFrame(loop);
  if (/[?&]autoplay=1/.test(location.search)) {
    setTimeout(function(){ if (!playing) setPlaying(true); }, 300);
  }
})();
</script>
</body>
</html>
"""


def render_live_page(session_id: str, meta: Mapping[str, Any]) -> str:
    """生成实时分析大屏 HTML；meta 会安全嵌入脚本。"""
    safe_meta = json.dumps(dict(meta), ensure_ascii=False).replace("</", "<\\/")
    return _PAGE.replace("__SID__", str(session_id)).replace("__META__", safe_meta)
