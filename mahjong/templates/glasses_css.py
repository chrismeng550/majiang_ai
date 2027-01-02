# -*- coding: utf-8 -*-
"""智能眼镜 HUD 页面 CSS 模板常量（从 glasses_html.py 逐字搬出）。

仅包含 ``hud_css``（``<style>…</style>``）；由 ``mahjong.templates.glasses_html`` 按原顺序导入拼接。
"""
from __future__ import annotations


hud_css = r"""<style>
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
/* RT 第十六轮死牌冻结显示表（接口 v2 §3）：灰边=冻结行，虚线灰边=漏检回填行（dead_refill） */
.tbox.dead_frozen{border-color:#94a3b8;background:rgba(148,163,184,.07)}
.tbox.dead_frozen .tname{background:rgba(30,41,59,.85);color:#e2e8f0}
.tbox.dead_frozen.dead_refill{border-style:dashed}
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
"""
