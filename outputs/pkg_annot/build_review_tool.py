# -*- coding: utf-8 -*-
"""生成带缩放/隐藏预标注气泡的标注工具副本（只读 eval_bench/label_tool/index.html，不改原文件）。

新增功能：
- 鼠标滚轮在画面上缩放（1x~5x，围绕光标），顶部 `－ / 100% / ＋ / 适应` 按钮，快捷键 `+` `-` `0`；
- 空格+左键拖动 或 中键拖动 平移（放大后也可以用滚动条）；
- 「显示预标注」开关（快捷键 `H`）：隐藏浅灰预标注气泡，避免气泡把牌面挡住；
- 放大到 >=1.5x 时预标注气泡自动上移到牌面上方，不盖住牌面；
- 其余行为、schema、导出、localStorage key 与原工具完全一致。

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_annot/build_review_tool.py
"""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "outputs" / "eval_bench" / "label_tool" / "index.html"
DST = HERE / "review_tool" / "index.html"


def patch(html: str) -> str:
    def rep(old: str, new: str):
        nonlocal html
        assert html.count(old) == 1, f"片段出现 {html.count(old)} 次：{old[:60]!r}"
        html = html.replace(old, new)

    # 1) CSS：stage 可滚动 + zoomWrap
    rep(
        "  #stage{position:relative;width:100%;aspect-ratio:16/9;background:#111;overflow:hidden;border-radius:8px;cursor:crosshair}",
        "  #stage{position:relative;width:100%;aspect-ratio:16/9;background:#111;overflow:auto;border-radius:8px;cursor:crosshair}\n"
        "  #zoomWrap{position:relative;width:100%;aspect-ratio:16/9;transform-origin:0 0;background:#111}\n"
        "  #zoomWrap.zoom-hi .pred-marker{transform:translate(-50%,-135%)}\n"
        "  #stage.panning{cursor:grabbing}",
    )
    # 2) 顶部工具栏：缩放控件 + 预标注开关
    rep(
        '  <span class="spacer"></span>\n  <button id="btnPrev">上一张</button>',
        '  <button id="btnZoomOut" title="缩小 (-)">－</button>\n'
        '  <span id="zoomPct" class="pill">100%</span>\n'
        '  <button id="btnZoomIn" title="放大 (+)">＋</button>\n'
        '  <button id="btnZoomFit" title="适应窗口 (0)">适应</button>\n'
        '  <label class="pill" style="cursor:pointer"><input type="checkbox" id="chkPreds" checked style="vertical-align:-2px;margin-right:4px">显示预标注</label>\n'
        '  <span class="spacer"></span>\n  <button id="btnPrev">上一张</button>',
    )
    # 3) stage 内容包一层 #zoomWrap
    rep(
        '      <div id="stage">\n'
        '        <img id="mainImg" alt="当前帧">\n'
        '        <svg id="overlay" viewBox="0 0 1920 1080" preserveAspectRatio="none"></svg>\n'
        '        <div id="predMarkers"></div>\n'
        '        <div id="markers"></div>\n'
        '      </div>',
        '      <div id="stage">\n'
        '        <div id="zoomWrap">\n'
        '          <img id="mainImg" alt="当前帧">\n'
        '          <svg id="overlay" viewBox="0 0 1920 1080" preserveAspectRatio="none"></svg>\n'
        '          <div id="predMarkers"></div>\n'
        '          <div id="markers"></div>\n'
        '        </div>\n'
        '      </div>',
    )
    # 4) 状态变量
    rep(
        '  const stage=$("stage"),mainImg=$("mainImg"),overlay=$("overlay"),markersEl=$("markers"),predMarkersEl=$("predMarkers");',
        '  const stage=$("stage"),mainImg=$("mainImg"),overlay=$("overlay"),markersEl=$("markers"),predMarkersEl=$("predMarkers"),zoomWrap=$("zoomWrap");\n'
        '  let zoom=1,panning=null,spaceDown=false;',
    )
    # 5) evtToImg 用 zoomWrap 的矩形（缩放后坐标仍然映射回 1920×1080）
    rep(
        '  function evtToImg(e){const r=stage.getBoundingClientRect();return {x:clamp((e.clientX-r.left)/r.width*W,0,W),y:clamp((e.clientY-r.top)/r.height*H,0,H)}}',
        '  function evtToImg(e){const r=zoomWrap.getBoundingClientRect();return {x:clamp((e.clientX-r.left)/r.width*W,0,W),y:clamp((e.clientY-r.top)/r.height*H,0,H)}}\n'
        '  function setZoom(z,clientX,clientY){\n'
        '    z=clamp(Math.round(z*100)/100,1,5);\n'
        '    if(Math.abs(z-zoom)<0.001)return;\n'
        '    const sr=stage.getBoundingClientRect();\n'
        '    const sw=Math.max(1,stage.scrollWidth),sh=Math.max(1,stage.scrollHeight);\n'
        '    const ax=clientX!=null?clientX:sr.left+sr.width/2, ay=clientY!=null?clientY:sr.top+sr.height/2;\n'
        '    const fx=clamp((ax-sr.left+stage.scrollLeft)/sw,0,1), fy=clamp((ay-sr.top+stage.scrollTop)/sh,0,1);\n'
        '    zoom=z;\n'
        '    zoomWrap.style.width=(zoom*100)+"%";\n'
        '    zoomWrap.classList.toggle("zoom-hi",zoom>=1.5);\n'
        '    $("zoomPct").textContent=Math.round(zoom*100)+"%";\n'
        '    stage.scrollLeft=fx*stage.scrollWidth-(ax-sr.left);\n'
        '    stage.scrollTop=fy*stage.scrollHeight-(ay-sr.top);\n'
        '  }\n'
        '  function togglePreds(force){const c=$("chkPreds");c.checked=(force==null)?!c.checked:!!force;predMarkersEl.style.display=c.checked?"":"none"}',
    )
    # 6) 滚轮缩放 / 平移（空格+左键 或 中键）
    rep(
        '  document.addEventListener("mouseup",()=>{if(dragging){dragging=null;suppressClick=true;setTimeout(()=>{suppressClick=false},0);save();renderEditor()}});',
        '  document.addEventListener("mouseup",()=>{if(dragging){dragging=null;suppressClick=true;setTimeout(()=>{suppressClick=false},0);save();renderEditor()}});\n'
        '  stage.addEventListener("wheel",e=>{e.preventDefault();setZoom(zoom*(e.deltaY<0?1.25:0.8),e.clientX,e.clientY)},{passive:false});\n'
        '  stage.addEventListener("mousedown",e=>{\n'
        '    if(e.button===1||(e.button===0&&spaceDown)){\n'
        '      panning={x:e.clientX,y:e.clientY,sl:stage.scrollLeft,st:stage.scrollTop};\n'
        '      stage.classList.add("panning");e.preventDefault();e.stopPropagation();\n'
        '    }\n'
        '  },true);\n'
        '  document.addEventListener("mousemove",e=>{\n'
        '    if(!panning)return;\n'
        '    stage.scrollLeft=panning.sl-(e.clientX-panning.x);\n'
        '    stage.scrollTop=panning.st-(e.clientY-panning.y);\n'
        '    suppressClick=true;\n'
        '  });\n'
        '  document.addEventListener("mouseup",()=>{\n'
        '    if(!panning)return;\n'
        '    panning=null;stage.classList.remove("panning");\n'
        '    setTimeout(()=>{suppressClick=false},0);\n'
        '  });',
    )
    # 7) 按钮绑定
    rep(
        '  $("btnPrev").onclick=()=>selectImage(current-1);',
        '  $("btnZoomIn").onclick=()=>setZoom(zoom*1.25);\n'
        '  $("btnZoomOut").onclick=()=>setZoom(zoom/1.25);\n'
        '  $("btnZoomFit").onclick=()=>setZoom(1);\n'
        '  $("chkPreds").onchange=()=>togglePreds($("chkPreds").checked);\n'
        '  $("btnPrev").onclick=()=>selectImage(current-1);',
    )
    # 8) 键盘：+ - 0 H 空格
    rep(
        '    if(e.key==="Tab"){e.preventDefault();mode=mode==="center"?"corners":"center";cornerPts=[];render();return}\n    if(inInput)return;',
        '    if(e.key==="Tab"){e.preventDefault();mode=mode==="center"?"corners":"center";cornerPts=[];render();return}\n'
        '    if(inInput)return;\n'
        '    if(e.code==="Space"){e.preventDefault();spaceDown=true;return}\n'
        '    if(e.key==="+"||e.key==="="){e.preventDefault();setZoom(zoom*1.25);return}\n'
        '    if(e.key==="-"){e.preventDefault();setZoom(zoom/1.25);return}\n'
        '    if(e.key==="0"){e.preventDefault();setZoom(1);return}\n'
        '    if(e.key.toLowerCase()==="h"){e.preventDefault();togglePreds();return}',
    )
    # 9) 空格松开 + 调试用加载钩子（测试用，不影响正常操作）
    rep(
        '  $("tileList").innerHTML=TILES.map(t=>\'<option value="\'+esc(t)+\'"></option>\').join("");',
        '  document.addEventListener("keyup",e=>{if(e.code==="Space")spaceDown=false});\n'
        '  window.__loadImagesByNames=function(names){\n'
        '    images.forEach(im=>{if(im.url&&im.url.indexOf("blob:")===0)URL.revokeObjectURL(im.url)});\n'
        '    images=names.map(n=>({name:n,url:"../../eval_bench/frames/"+n,tMs:tmsFromName(n)}));\n'
        '    current=images.length?0:-1;render();\n'
        '  };\n'
        '  window.__getZoom=function(){return zoom};\n'
        '  $("tileList").innerHTML=TILES.map(t=>\'<option value="\'+esc(t)+\'"></option>\').join("");',
    )
    # 10) 页面标题/说明补一句
    rep(
        "<title>麻将评测帧标注工具（预标注版）</title>",
        "<title>麻将评测帧标注工具（预标注版 · 带缩放）</title>",
    )
    rep(
        '      <li>上一张/下一张、撤销、清空当前帧都在顶部；自动写 localStorage。</li>',
        '      <li>上一张/下一张、撤销、清空当前帧都在顶部；自动写 localStorage。</li>\n'
        '      <li><b>本副本新增：</b>鼠标滚轮缩放（1x~5x，围绕光标）；<code>空格+左键</code> 或 <code>中键</code> 拖动平移；'
        '快捷键 <code>+</code> <code>-</code> <code>0</code>（适应窗口）；<code>H</code> 隐藏/显示预标注气泡（气泡不再挡牌面）。</li>',
    )
    return html


def main():
    src = SRC.read_text(encoding="utf-8")
    out = patch(src)
    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text(out, encoding="utf-8")
    print(f"written {DST.relative_to(ROOT).as_posix()} ({len(out)} bytes)")


if __name__ == "__main__":
    main()
