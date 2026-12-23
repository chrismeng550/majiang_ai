# -*- coding: utf-8 -*-
"""R7：batch4 归属标注网页工具——每行牌配 [t-1.2s, t-0.6s, t] 三帧全画面条 + 牌裁片，
用户看"哪侧的手放的牌"点 我/下家/对家/上家/unknown，localStorage 自动保存，导出 CSV。
先抽帧（原视频），再生成 batch4/review.html。
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402
from mahjong.video import VideoFrameReader  # noqa: E402

BASE = ROOT / "outputs" / "pkg_step5" / "batch4"
FRAMES = BASE / "frames"
FRAMES.mkdir(parents=True, exist_ok=True)
VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
OFFS = (-1.2, -0.6, 0.0)

rows = list(csv.DictReader((BASE / "labels.csv").open(encoding="utf-8-sig")))
reader = VideoFrameReader(str(VIDEO))
data = []
for idx, r in enumerate(rows):
    t = int(r["t_ms"]) / 1000.0
    strip = []
    for k, off in enumerate(OFFS):
        f = reader.read_at(max(0.0, t + off))
        if f is None:
            continue
        fh, fw = f.shape[:2]
        f = cv2.resize(f, (900, max(1, int(fh * 900.0 / fw))), interpolation=cv2.INTER_AREA)
        name = f"ev{idx:03d}_k{k}.jpg"
        cv2.imwrite(str(FRAMES / name), f, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        strip.append(name)
    data.append({"i": idx, "file": r["file"], "t": round(t, 2), "tile": r["tile"], "strip": strip})
reader.close()

html = """<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>batch4 归属标注（R7 #3）</title>
<style>
body{font-family:system-ui;margin:0;background:#111;color:#eee;display:flex;height:100vh}
#left{width:62%;padding:10px;display:flex;flex-direction:column;gap:6px;overflow:auto}
#left img{width:100%;object-fit:contain;border-radius:6px;background:#000}
#right{flex:1;padding:16px;overflow:auto}
button{font-size:17px;padding:12px 18px;margin:5px;border-radius:8px;border:1px solid #555;background:#222;color:#eee;cursor:pointer}
button:hover{background:#333}
#prog{color:#9cf;font-size:14px;margin-bottom:6px}
.cap{color:#888;font-size:13px}
#done{color:#6f6}
</style></head><body>
<div id="left"><div id="prog"></div><div id="imgs"></div></div>
<div id="right">
<h3>这张牌是谁打的？</h3>
<p class="cap">看三帧全画面：下方=我、右侧=下家、上方=对家、左侧=上家。<b>哪一侧的手把牌放进牌河的</b>；
最后一帧牌已落定、手可能已收回，重点看前两帧手的来向。看不清就 unknown，别猜。</p>
<p>牌名核对：模型/标注=<b id="tile"></b>，若图中牌名不对可改填：</p>
<input type="text" id="tilefix" placeholder="留空=不改" style="font-size:16px;padding:8px;width:160px;border-radius:6px;background:#1c1c1c;color:#fff;border:1px solid #555">
<div style="margin-top:12px">
<button onclick="mark('我')">我 (1)</button><button onclick="mark('下家')">下家 (2)</button>
<button onclick="mark('对家')">对家 (3)</button><button onclick="mark('上家')">上家 (4)</button>
<button onclick="mark('unknown')">unknown (0)</button></div>
<p style="margin-top:16px"><button onclick="prev()">← 上一张</button><button onclick="next()">下一张 →</button>
<button id="done" onclick="exportCsv()">导出 CSV</button></p>
<p class="cap">快捷键 0-4 对应五个按钮，空格=跳过。自动保存，可分次。</p>
</div><script>
const DATA=__DATA__;
const KEY="batch4_player_r7";
let store=JSON.parse(localStorage.getItem(KEY)||"{}");
let i=0;
function render(){const d=DATA[i];
 document.getElementById("prog").textContent=(i+1)+"/"+DATA.length+" · 已标 "+Object.keys(store).length+" · t="+d.t+"s · 已存:"+(store[d.file]||"无");
 document.getElementById("imgs").innerHTML=d.strip.map((s,k)=>'<img src="frames/'+s+'"><div class="cap">t'+(k===d.strip.length-1?"（牌已在此）":"-"+(1.2-0.6*k).toFixed(1))+'s</div>').join("");
 document.getElementById("tile").textContent=d.tile;
 document.getElementById("tilefix").value=(store[d.file+"_tile"]||"");
 window.scrollTo(0,0);}
function mark(v){const d=DATA[i];store[d.file]=v;
 const fx=document.getElementById("tilefix").value.trim(); if(fx) store[d.file+"_tile"]=fx;
 localStorage.setItem(KEY,JSON.stringify(store)); next();}
function next(){if(i<DATA.length-1){i++;render();}}
function prev(){if(i>0){i--;render();}}
function exportCsv(){let lines=["file,t_ms,tile,player,tile_fix"];
 DATA.forEach(d=>{lines.push('"'+d.file+'",'+Math.round(d.t*1000)+',"'+d.tile+'","'+(store[d.file]||"")+'","'+(store[d.file+"_tile"]||"")+'"');});
 const b=new Blob(["\\ufeff"+lines.join("\\n")],{type:"text/csv;charset=utf-8"});
 const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="batch4_player_filled.csv";a.click();}
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT")return;
 const m={"1":"我","2":"下家","3":"对家","4":"上家","0":"unknown"};
 if(m[e.key])mark(m[e.key]); else if(e.key===" "){e.preventDefault();next();}});
render();
</script></body></html>"""

html = html.replace("__DATA__", json.dumps(data, ensure_ascii=False))
(BASE / "review.html").write_text(html, encoding="utf-8")
print("wrote", BASE / "review.html", "events:", len(data), "frames:", len(list(FRAMES.glob('*.jpg'))))
