# -*- coding: utf-8 -*-
"""R7：可见性六类标注网页工具（visibility/labels.csv + crops → review.html）。"""
import csv
import json
from pathlib import Path

BASE = Path(r"D:\ai\majiang_ai\outputs\pkg_step5\visibility")
rows = list(csv.DictReader((BASE / "labels.csv").open(encoding="utf-8-sig")))
data = [{"file": r["file"], "t": round(int(r["t_ms"]) / 1000, 1), "tile": r.get("tile", "")} for r in rows]

html = """<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>可见性六类标注（R7 #2）</title>
<style>
body{font-family:system-ui;margin:0;background:#111;color:#eee;display:flex;height:100vh}
#left{width:56%;padding:12px;display:flex;flex-direction:column}
#img{flex:1;object-fit:contain;background:#000;border-radius:8px}
#right{flex:1;padding:18px}
button{font-size:16px;padding:12px 16px;margin:5px;border-radius:8px;border:1px solid #555;background:#222;color:#eee;cursor:pointer}
#prog{color:#9cf;font-size:14px;margin-bottom:8px}
.cap{color:#888;font-size:13px}
#done{color:#6f6}
</style></head><body>
<div id="left"><div id="prog"></div><img id="img"></div>
<div id="right"><h3>这张裁片属于哪类？</h3>
<p class="cap">face=正面牌面清晰可认 / back=绿色牌背 / side=侧面(无图案白条) / occluded=被手或牌挡住大半 /
multi=框里两张及以上牌 / non_tile=根本不是牌(骰子盘/筹码/手) / unknown=拿不准</p>
<button onclick="mark('face')">face 正面牌面 (1)</button>
<button onclick="mark('back')">back 牌背 (2)</button>
<button onclick="mark('side')">side 侧面 (3)</button>
<button onclick="mark('occluded')">occluded 遮挡 (4)</button>
<button onclick="mark('multi')">multi 多牌 (5)</button>
<button onclick="mark('non_tile')">non_tile 非牌 (6)</button>
<button onclick="mark('unknown')">unknown (0)</button>
<p style="margin-top:16px"><button onclick="prev()">← (空格跳过)</button><button onclick="next()">→ </button>
<button id="done" onclick="exportCsv()">导出 CSV</button></p></div>
<script>
const DATA=__DATA__, KEY="visibility_r7_v1";
let store=JSON.parse(localStorage.getItem(KEY)||"{}"), i=0;
function render(){const d=DATA[i];
 document.getElementById("img").src=d.file;
 document.getElementById("prog").textContent=(i+1)+"/"+DATA.length+" · 已标 "+Object.keys(store).length+" · "+(store[d.file]||"未标");}
function mark(v){store[DATA[i].file]=v;localStorage.setItem(KEY,JSON.stringify(store));next();}
function next(){if(i<DATA.length-1){i++;render();}}
function prev(){if(i>0){i--;render();}}
function exportCsv(){let lines=["file,visibility"];
 DATA.forEach(d=>lines.push('"'+d.file+'","'+(store[d.file]||"")+'"'));
 const b=new Blob(["\\ufeff"+lines.join("\\n")],{type:"text/csv;charset=utf-8"});
 const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="visibility_filled.csv";a.click();}
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT")return;
 const m={"1":"face","2":"back","3":"side","4":"occluded","5":"multi","6":"non_tile","0":"unknown"};
 if(m[e.key])mark(m[e.key]); else if(e.key===" "){e.preventDefault();next();}});
render();
</script></body></html>"""

html = html.replace("__DATA__", json.dumps(data, ensure_ascii=False))
(BASE / "review.html").write_text(html, encoding="utf-8")
print("wrote", BASE / "review.html", "rows:", len(data))
