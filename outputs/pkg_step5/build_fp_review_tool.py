# -*- coding: utf-8 -*-
"""生成 FP 目检网页标注工具：fp_review/review.html（图片内嵌、localStorage 自动保存、导出 CSV）。"""
import csv
import json
from pathlib import Path

BASE = Path(r"D:\ai\majiang_ai\outputs\pkg_step5\fp_review")
rows = list(csv.DictReader((BASE / "fp_review.csv").open(encoding="utf-8-sig")))
data = [{"file": r["file"], "t": round(int(r["t_ms"]) / 1000, 1), "tile": r["tile"]} for r in rows]

html = """<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>FP 目检（R7 #1）</title><style>
body{font-family:system-ui;margin:0;background:#111;color:#eee;display:flex;height:100vh}
#left{width:56%;padding:12px;overflow:hidden;display:flex;flex-direction:column}
#img{flex:1;object-fit:contain;background:#000;border-radius:8px}
#right{flex:1;padding:18px;overflow:auto}
button{font-size:16px;padding:10px 16px;margin:4px;border-radius:8px;border:1px solid #555;background:#222;color:#eee;cursor:pointer}
button.on{background:#2b6b2b;border-color:#4f4}
input[type=text]{font-size:18px;padding:8px;width:180px;border-radius:6px;border:1px solid #555;background:#1c1c1c;color:#fff}
#prog{font-size:14px;color:#9cf;margin-bottom:8px}
.meta{color:#888;font-size:14px}
.tilebtn{font-size:14px;padding:6px 10px}
#done{color:#6f6}
</style></head><body>
<div id="left"><div id="prog"></div><img id="img"></div>
<div id="right">
<h3>这张图里是<b>能看清的单张牌</b>吗？</h3>
<p class="meta">模型预测：<span id="pred"></span>（<b>不要参考它</b>，只看图判断）</p>
<button onclick="mark('0')">不是牌 / 牌背 / 侧面 / 模糊 → 0</button>
<button onclick="mark('M')">是真牌但多牌粘连/看不清名 → M</button>
<div style="margin-top:10px">是单张可辨认的牌 → 填牌名：
<input type="text" id="tilein" placeholder="如 5筒 / 西风 / 白板 / 红中">
<button onclick="markTile()">确认</button></div>
<div style="margin-top:14px">
<span class="tilebtn">快捷：</span><div id="quick"></div></div>
<p style="margin-top:18px"><button onclick="prev()">← (1)</button>
<button onclick="next()">→ (3)</button>
<button onclick="jump()">跳转</button>
<button id="done" onclick="exportCsv()">导出 CSV</button></p>
<p class="meta">快捷键：0=不是牌 M=粘连 空格=跳过 1/3=翻页。进度自动保存在浏览器里，关掉再开不丢。</p>
</div>
<script>
const DATA = __DATA__;
const KEY = "fp_review_r7_v1";
let store = JSON.parse(localStorage.getItem(KEY) || "{}");
let i = 0;
const TILES = ["1万","2万","3万","4万","5万","6万","7万","8万","9万","1筒","2筒","3筒","4筒","5筒","6筒","7筒","8筒","9筒","1条","2条","3条","4条","5条","6条","7条","8条","9条","东风","南风","西风","北风","红中","发财","白板"];
const q = document.getElementById("quick");
TILES.forEach(t => { const b = document.createElement("button"); b.className="tilebtn"; b.textContent=t;
  b.onclick=()=>mark(t); q.appendChild(b); });
function render(){ const d = DATA[i];
  document.getElementById("img").src = d.file.replace(/\\\\/g,"/");
  document.getElementById("pred").textContent = d.tile;
  document.getElementById("prog").textContent =
    (i+1) + " / " + DATA.length + " · 已标 " + Object.keys(store).length +
    " · t=" + d.t + "s · " + (store[d.file]!==undefined ? ("已标: " + store[d.file]) : "未标");
  document.getElementById("tilein").value = "";
}
function mark(v){ store[DATA[i].file] = v; save(); next(); }
function markTile(){ const v = document.getElementById("tilein").value.trim(); if(v) mark(v); }
function save(){ localStorage.setItem(KEY, JSON.stringify(store)); render(); }
function next(){ if(i < DATA.length-1){ i++; render(); } }
function prev(){ if(i>0){ i--; render(); } }
function jump(){ const n = parseInt(prompt("跳到第几张(1-"+DATA.length+")","1")); if(n>=1&&n<=DATA.length){ i=n-1; render(); } }
function exportCsv(){
  let lines = ["file,t_ms,cx,cy,tile,real_tile"];
  // 保留原始行顺序与字段：从 DATA 里带出 tile，其余列由后端脚本合并，这里只导出 file->real_tile
  DATA.forEach(d => { lines.push('"' + d.file + '",,,,"' + d.tile + '","' + (store[d.file]!==undefined ? store[d.file] : "") + '"'); });
  const blob = new Blob(["\\ufeff" + lines.join("\\n")], {type:"text/csv;charset=utf-8"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "fp_review_filled.csv"; a.click();
}
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  if (e.key === "0") mark("0"); else if (e.key.toLowerCase() === "m") mark("M");
  else if (e.key === " ") { e.preventDefault(); next(); }
  else if (e.key === "1") prev(); else if (e.key === "3") next();
});
render();
</script></body></html>"""

html = html.replace("__DATA__", json.dumps(data, ensure_ascii=False))
(BASE / "review.html").write_text(html, encoding="utf-8")
print("wrote", BASE / "review.html", "rows:", len(data))
