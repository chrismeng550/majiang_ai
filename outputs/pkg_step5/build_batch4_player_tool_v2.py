# -*- coding: utf-8 -*-
"""R7：batch4 归属标注工具 v2——在 v1 基础上解决两个问题：
  1) 三帧里分不清哪张是当前要标的牌 → 在每帧上用红框标出目标牌位置 (cx,cy)；
     帧位改为 [t-0.8s, t-0.3s, t+0.2s]（t+0.2s 即裁片取帧时刻，牌已落定）。
  2) 人工工作量大 → 按“手牌组”展示（同一手牌的多行只标一次），并显示轮转推断建议
     （来自 owner_turnchain_r7.json），用户只需确认或改。
输出：outputs/pkg_step5/batch4/review_v2.html + frames_v2/*.jpg
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402
from mahjong.video import VideoFrameReader  # noqa: E402

BASE = ROOT / "outputs" / "pkg_step5" / "batch4"
FRAMES = BASE / "frames_v2"
FRAMES.mkdir(parents=True, exist_ok=True)
VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
TURNCHAIN = ROOT / "outputs" / "pkg_step5" / "owner_turnchain_r7.json"
OFFS = (-0.8, -0.3, 0.2)


def main() -> None:
    rows = list(csv.DictReader((BASE / "labels.csv").open(encoding="utf-8-sig")))
    tc = json.loads(TURNCHAIN.read_text(encoding="utf-8"))
    groups = tc["batch4_groups"]["groups"]
    row2group = {}
    for g in groups:
        for f in g["rows"]:
            row2group[f] = g
    reader = VideoFrameReader(str(VIDEO))
    data = []
    try:
        for idx, r in enumerate(rows):
            t = int(r["t_ms"]) / 1000.0
            cx, cy = float(r["cx"]), float(r["cy"])
            strip = []
            for k, off in enumerate(OFFS):
                f = reader.read_at(max(0.0, t + off))
                if f is None:
                    continue
                fh, fw = f.shape[:2]
                sx = 900.0 / fw
                f = cv2.resize(f, (900, max(1, int(fh * sx))), interpolation=cv2.INTER_AREA)
                half = 55 * sx
                x1, y1 = int(cx * sx - half), int(cy * sx - half * 0.85)
                x2, y2 = int(cx * sx + half), int(cy * sx + half * 0.85)
                cv2.rectangle(f, (max(0, x1), max(0, y1)), (min(899, x2), min(f.shape[0] - 1, y2)), (0, 0, 255), 3)
                name = f"ev{idx:03d}_k{k}.jpg"
                cv2.imwrite(str(FRAMES / name), f, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                strip.append(name)
            g = row2group.get(r["file"], {})
            data.append({"i": idx, "file": r["file"], "t": round(t, 2), "tile": r["tile"],
                         "strip": strip,
                         "group": g.get("group"), "group_rows": g.get("n_rows"),
                         "suggest": g.get("inferred") or "", "suggest_conf": g.get("conf") or "",
                         "suggest_note": g.get("note") or ""})
    finally:
        reader.close()

    html = """<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>batch4 归属标注 v2</title>
<style>
body{font-family:system-ui;margin:0;background:#111;color:#eee;display:flex;height:100vh}
#left{width:62%;padding:10px;display:flex;flex-direction:column;gap:6px;overflow:auto}
#left img{width:100%;object-fit:contain;border-radius:6px;background:#000}
#right{flex:1;padding:16px;overflow:auto}
button{font-size:17px;padding:12px 18px;margin:5px;border-radius:8px;border:1px solid #555;background:#222;color:#eee;cursor:pointer}
button:hover{background:#333}
button.sug{border-color:#4c9;background:#143;font-weight:700}
#prog{color:#9cf;font-size:14px;margin-bottom:6px}
.cap{color:#888;font-size:13px}
.hint{color:#fc6;font-size:13px;background:#221a00;padding:8px;border-radius:6px}
</style></head><body>
<div id="left"><div id="prog"></div><div id="imgs"></div></div>
<div id="right">
<h3>这张牌是谁打的？</h3>
<p class="hint">红框 = 当前要标的这张牌。看<b>红框里这张牌落进牌河那一刻，把手伸到红框位置放牌的那一侧</b>：
前两帧或第三帧里别的手（别人刚打的上一张/下一张）不算到这张牌头上。下方=我、右侧=下家、上方=对家、左侧=上家。</p>
<p>牌名核对：模型/标注=<b id="tile"></b>，若图中牌名不对可改填：</p>
<input type="text" id="tilefix" placeholder="留空=不改" style="font-size:16px;padding:8px;width:160px;border-radius:6px;background:#1c1c1c;color:#fff;border:1px solid #555">
<p class="cap" id="sug"></p>
<div style="margin-top:12px">
<button id="b我" onclick="mark('我')">我 (1)</button><button id="b下家" onclick="mark('下家')">下家 (2)</button>
<button id="b对家" onclick="mark('对家')">对家 (3)</button><button id="b上家" onclick="mark('上家')">上家 (4)</button>
<button id="bunknown" onclick="mark('unknown')">unknown (0)</button></div>
<p style="margin-top:16px"><button onclick="prev()">← 上一张</button><button onclick="next()">下一张 →</button>
<button id="done" onclick="exportCsv()">导出 CSV</button></p>
<p class="cap">快捷键 0-4 对应五个按钮（建议项已高亮，直接按对应数字即可），空格=跳过。自动保存，可分次。</p>
</div><script>
const DATA=__DATA__;
const KEY="batch4_player_r7_v2";
let store=JSON.parse(localStorage.getItem(KEY)||"{}");
let i=0;
function render(){const d=DATA[i];
 document.getElementById("prog").textContent=(i+1)+"/"+DATA.length+" · 已标 "+Object.keys(store).length+" · t="+d.t+"s · 组"+d.group+"("+d.group_rows+"行) · 已存:"+(store[d.file]||"无");
 document.getElementById("imgs").innerHTML=d.strip.map((s,k)=>'<img src="frames_v2/'+s+'"><div class="cap">t'+(k===d.strip.length-1?"（牌已落定）":"-"+(0.2-OFFS[k]).toFixed(1)+"s")+'</div>').join("");
 document.getElementById("tile").textContent=d.tile;
 document.getElementById("tilefix").value=(store[d.file+"_tile"]||"");
 ["我","下家","对家","上家","unknown"].forEach(v=>document.getElementById("b"+v).classList.toggle("sug", v===d.suggest));
 document.getElementById("sug").textContent=d.suggest?("轮转建议："+d.suggest+"（"+d.suggest_conf+"；"+d.suggest_note+"）"):"轮转建议：无（无锚点）";
 window.scrollTo(0,0);}
const OFFS=[-0.8,-0.3,0.2];
function mark(v){const d=DATA[i];store[d.file]=v;
 const fx=document.getElementById("tilefix").value.trim(); if(fx) store[d.file+"_tile"]=fx;
 localStorage.setItem(KEY,JSON.stringify(store)); next();}
function next(){if(i<DATA.length-1){i++;render();}}
function prev(){if(i>0){i--;render();}}
function exportCsv(){let lines=["file,t_ms,tile,player,tile_fix"];
 DATA.forEach(d=>{lines.push('"'+d.file+'",'+Math.round(d.t*1000)+',"'+d.tile+'","'+(store[d.file]||"")+'","'+(store[d.file+"_tile"]||"")+'"');});
 const b=new Blob(["\\ufeff"+lines.join("\\n")],{type:"text/csv;charset=utf-8"});
 const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="batch4_player_filled_v2.csv";a.click();}
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT")return;
 const m={"1":"我","2":"下家","3":"对家","4":"上家","0":"unknown"};
 if(m[e.key])mark(m[e.key]); else if(e.key===" "){e.preventDefault();next();}});
render();
</script></body></html>"""
    html = html.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    (BASE / "review_v2.html").write_text(html, encoding="utf-8")
    print("wrote", BASE / "review_v2.html", "events:", len(data),
          "frames:", len(list(FRAMES.glob("*.jpg"))))


if __name__ == "__main__":
    main()
