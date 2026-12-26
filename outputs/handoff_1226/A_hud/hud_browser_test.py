# -*- coding: utf-8 -*-
"""A_hud 浏览器实测：用系统 Edge headless + CDP 真实渲染 glasses_page，断言未归属 chip 与桌面牌名叠加层。

- 起本地 stub 服务（仅 127.0.0.1，无外部资源），用真实 render_glasses_page 生成页面 HTML；
- /frame 提供真实抽帧（供 boxToScreen 映射）；/api 返回空体让轮询不覆盖测试注入；
- 通过 URL 门控测试钩子 window.__hud 直接驱动 render/setLearnMode/toggle，做确定性 DOM 断言；
- 记录 console 错误数与外部网络请求数（必须为 0）；输出证据 JSON + 截图到本目录。
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "handoff_1226" / "A_hud"
FRAME = OUT / "frame_t780.png"

EDGE_CAND = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
EDGE = next((p for p in EDGE_CAND if Path(p).exists()), None)

SID = "test"
META = {"start_time": 0, "end_time": 120, "players": ["我", "下家", "对家", "上家"],
        "rule": {"name": "海南麻将", "tiles": []}, "video_name": "麻将素材1.mp4"}

STATE = {"view": None}  # /api 返回空体；这里保留给需要时

# ---------- stub server ----------
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # 静音
        return

    def _send(self, code, body: bytes, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/glasses") or path.startswith("/glasses/"):
            from mahjong.glasses_page import render_glasses_page
            html = render_glasses_page(SID, META).encode("utf-8")
            self._send(200, html, "text/html; charset=utf-8")
        elif path.startswith("/frame/"):
            self._send(200, FRAME.read_bytes(), "image/png")
        elif path.startswith("/stream/"):
            self._send(200, FRAME.read_bytes(), "image/png")
        elif path.startswith("/api/glasses/"):
            # 空体：poll 里 res.json() 抛错被 catch 吞掉 → 不覆盖测试注入的渲染
            self._send(200, b"", "application/json")
        elif path == "/favicon.ico":
            self.send_response(204); self.end_headers()
        else:
            self._send(404, b"", "text/plain")


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


# ---------- CDP client (asyncio + websockets) ----------
import websockets  # noqa: E402


class CDP:
    def __init__(self, ws):
        self.ws = ws
        self.mid = 0
        self.session = None
        self.events = []

    async def send(self, method, params=None, session=None, timeout=30):
        self.mid += 1
        mid = self.mid
        msg = {"id": mid, "method": method, "params": params or {}}
        if session or self.session:
            msg["sessionId"] = session or self.session
        await self.ws.send(json.dumps(msg))
        t0 = time.time()
        while time.time() - t0 < timeout:
            raw = await asyncio.wait_for(self.ws.recv(), timeout=timeout)
            r = json.loads(raw)
            if r.get("id") == mid:
                if "error" in r:
                    raise RuntimeError(f"{method}: {r['error']}")
                return r.get("result", {})
            else:
                self.events.append(r)
        raise TimeoutError(method)

    async def eval(self, expr, awaitp=False):
        res = await self.send("Runtime.evaluate", {
            "expression": expr, "returnByValue": True, "awaitPromise": awaitp,
            "allowUnsafeEvalBlocklist": True} if False else {
            "expression": expr, "returnByValue": True, "awaitPromise": awaitp})
        if res.get("exceptionDetails"):
            raise RuntimeError("JS exception: " + json.dumps(res["exceptionDetails"], ensure_ascii=False)[:400])
        return res.get("result", {}).get("value")

    def count(self, pred):
        return sum(1 for e in self.events if pred(e))


def console_errors(cdp: CDP):
    out = []
    for e in cdp.events:
        m = e.get("method")
        p = e.get("params", {})
        if m == "Runtime.exceptionThrown":
            out.append("exception: " + json.dumps(p, ensure_ascii=False)[:200])
        elif m == "Runtime.consoleAPICalled" and p.get("type") == "error":
            txt = " ".join(str(a.get("value", a.get("description", ""))) for a in p.get("args", []))
            out.append("console.error: " + txt[:200])
        elif m == "Log.entryAdded" and p.get("entry", {}).get("level") == "error":
            out.append("log.error: " + str(p["entry"].get("text", ""))[:200])
    return out


def external_requests(cdp: CDP):
    ext = []
    for e in cdp.events:
        if e.get("method") == "Network.requestWillBeSent":
            url = e["params"].get("request", {}).get("url", "")
            if url.startswith(("http://127.0.0.1", "http://localhost", "data:", "about:", "blob:")):
                continue
            ext.append(url)
    return ext


async def wait_for(cdp: CDP, expr, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            v = await cdp.eval(expr)
            if v:
                return v
        except Exception:
            pass
        await asyncio.sleep(0.2)
    return None


async def main():
    results = {"edge": EDGE, "checks": [], "console_errors": [], "external_requests": []}

    def check(name, ok, detail=""):
        results["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + ("  " + str(detail) if detail != "" else ""), flush=True)

    if not EDGE:
        print("SKIP: 未找到 msedge.exe")
        (OUT / "browser_test.json").write_text(json.dumps({"skipped": True}, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    # 端口 + 服务
    srv_port = free_port()
    dbg_port = free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", srv_port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv_port}"

    profile = tempfile.mkdtemp(prefix="edge_ahud_")
    proc = subprocess.Popen([
        EDGE, "--headless=new", f"--remote-debugging-port={dbg_port}", f"--user-data-dir={profile}",
        "--no-first-run", "--no-default-browser-check", "--disable-extensions",
        "--window-size=1280,800", "about:blank",
    ])
    try:
        # 等 DevTools
        ws_url = None
        for _ in range(80):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{dbg_port}/json/version", timeout=1) as r:
                    ws_url = json.load(r).get("webSocketDebuggerUrl")
                    if ws_url:
                        break
            except Exception:
                pass
            await asyncio.sleep(0.25)
        check("edge devtools reachable", bool(ws_url), ws_url or "")
        if not ws_url:
            return

        async with websockets.connect(ws_url, max_size=None) as ws:
            cdp = CDP(ws)
            # 新建页面 target 并附加
            tgt = await cdp.send("Target.createTarget", {"url": "about:blank"})
            tid = tgt["targetId"]
            att = await cdp.send("Target.attachToTarget", {"targetId": tid, "flatten": True})
            cdp.session = att["sessionId"]
            await cdp.send("Page.enable")
            await cdp.send("Runtime.enable")
            await cdp.send("Log.enable")
            await cdp.send("Network.enable")

            url = f"{base}/glasses/{SID}?hudTestHook=1&table_overlay=1"
            await cdp.send("Page.navigate", {"url": url})
            await asyncio.sleep(1.0)
            have = await wait_for(cdp, "!!(window.__hud && window.__hud.render)", timeout=12)
            check("page loaded + test hook present", bool(have))
            # 等真实帧加载（boxToScreen 需要 naturalWidth）
            imgok = await wait_for(cdp, "(function(){var i=document.getElementById('screen');return i && i.complete && i.naturalWidth>0;})()", timeout=12)
            check("frame image loaded (naturalWidth>0)", bool(imgok))

            # 诊断：为何测试钩子可能缺失
            diag = await cdp.eval("JSON.stringify({href:location.href,search:location.search,hook:typeof window.__hud,btn:!!document.getElementById('btn-table-overlay'),re:/[?&]hudTestHook=1(?:&|$)/.test(location.search),hasHookSrc:(document.documentElement.innerHTML.indexOf('window.__hud')>=0)})")
            print("DIAG", diag, flush=True)
            d0 = console_errors(cdp)
            if d0:
                print("EARLY console errors:", json.dumps(d0[:5], ensure_ascii=False), flush=True)

            # ---- BEFORE：复刻原始 buggy 逻辑，证明 chip 不显示 ----
            v8_items = [{"tile": t, "t": 12 + i, "track_id": 100 + i} for i, t in
                        enumerate(["1筒", "2筒", "3条", "5万", "9万", "红中", "发财", "白板"])]
            buggy_js = """(function(items){
              var tilesEl=document.getElementById('hud-unowned-tiles'); tilesEl.innerHTML='';
              var wantKeys=items.map(function(it,idx){return String(it.track_id!=null?('t'+it.track_id):('i'+idx+'_'+(it.tile||'')+'_'+(it.t||0)));});
              var keep={}; wantKeys.forEach(function(k){keep[k]=true;});
              var prevNode=null;
              wantKeys.forEach(function(k,idx){var it=items[idx];var node=document.createElement('span');node.className='tile auto';node.dataset.ukey=k;node.textContent=String(it.tile||'?');var anchor=prevNode?prevNode.nextSibling:tilesEl.firstChild;if(node!==anchor)tilesEl.insertBefore(node,anchor);prevNode=node;});
              Array.prototype.slice.call(tilesEl.childNodes).forEach(function(n){var nk=(n.dataset&&n.dataset.ukey);if(!nk || !(nk in keep) || keep[nk]!=='used')tilesEl.removeChild(n);});
              return tilesEl.querySelectorAll('.tile.auto[data-ukey]').length;
            })(""" + json.dumps(v8_items, ensure_ascii=False) + ")"
            before_chips = await cdp.eval(buggy_js)
            check("BUG reproduced: original logic yields 0 chips", before_chips == 0, f"chips={before_chips}")
            # 让头部显示 8 张再截图（模拟真实卡片只更新计数）
            await cdp.eval("(function(){var c=document.getElementById('hud-unowned-count');if(c)c.textContent='8 张';})()")
            shot = await cdp.send("Page.captureScreenshot", {"format": "png"})
            (OUT / "before_unowned_no_chips.png").write_bytes(base64.b64decode(shot["data"]))

            # ---- A1 修复后：用真实 render 驱动序列 ----
            def view_unowned(items, owner_off=True):
                return {"owner_enabled": (not owner_off), "phase": "playing",
                        "recognition": {"auto": True, "status": "running", "frame_w": 1920, "frame_h": 1080, "auto_t": 78.0},
                        "rivers": {"未归属": {"ordered": items, "auto": [x["tile"] for x in items]}},
                        "table_tiles": []}

            async def render(view):
                await cdp.eval("window.__V=" + json.dumps(view, ensure_ascii=False) + ";window.__hud.render(window.__V);")
                await asyncio.sleep(0.15)

            async def chips():
                return await cdp.eval("(function(){var n=document.querySelectorAll('#hud-unowned-tiles .tile.auto[data-ukey]');return {count:n.length,order:Array.prototype.map.call(n,function(x){return x.textContent;}),vis:(document.getElementById('hud-unowned-river').style.display!=='none'),cnt:(document.getElementById('hud-unowned-count')||{}).textContent};})()")

            await render(view_unowned(v8_items))
            c = await chips()
            check("A1 fixed: 8 chips rendered", c["count"] == 8 and c["vis"], json.dumps(c, ensure_ascii=False))
            check("A1 fixed: order matches", c["order"] == [x["tile"] for x in v8_items], ",".join(c["order"]))
            # 节点身份：tag 首个 chip，重复渲染同 view 应复用（tag 保留）
            await cdp.eval("(function(){var n=document.querySelector('#hud-unowned-tiles .tile.auto');if(n)n.__tag=1;})()")
            await render(view_unowned(v8_items))
            tag = await cdp.eval("(function(){var n=document.querySelector('#hud-unowned-tiles .tile.auto');return n?n.__tag:null;})()")
            check("A1: same view reuses nodes (no rebuild)", tag == 1, f"tag={tag}")
            # 同 key 牌名变化应同步文本
            v8b = [dict(x) for x in v8_items]; v8b[0]["tile"] = "9条"
            await render(view_unowned(v8b))
            first = await cdp.eval("(function(){var n=document.querySelector('#hud-unowned-tiles .tile.auto');return n?n.textContent:null;})()")
            check("A1: same track_id name change syncs text", first == "9条", f"first={first}")

            # 5 张
            v5 = v8_items[:5]
            await render(view_unowned(v5))
            c = await chips()
            check("A1: shrink to 5 chips", c["count"] == 5, json.dumps(c, ensure_ascii=False))
            # 0 张 → 占位
            await render(view_unowned([]))
            ph = await cdp.eval("(function(){var n=document.querySelectorAll('#hud-unowned-tiles .tile.auto').length;var t=document.getElementById('hud-unowned-tiles').textContent;return {chips:n,placeholder:/等待识别/.test(t)};})()")
            check("A1: 0 items → placeholder, 0 chips", ph["chips"] == 0 and ph["placeholder"], json.dumps(ph, ensure_ascii=False))
            # 再 8 张（新组合，含无 track_id 回退 key）
            v8c = [{"tile": t, "t": 20 + i} for i, t in enumerate(["东", "南", "西", "北", "中", "发", "白", "1万"])]
            await render(view_unowned(v8c))
            c = await chips()
            check("A1: regrow to 8 with fallback keys", c["count"] == 8 and c["order"] == [x["tile"] for x in v8c], json.dumps(c["order"], ensure_ascii=False))
            # 归属开启 → 卡片隐藏
            await render(view_unowned(v8_items, owner_off=False))
            vis = await cdp.eval("(function(){return document.getElementById('hud-unowned-river').style.display!=='none';})()")
            check("A1: owner ON hides unowned card", vis is False, f"visible={vis}")
            # 重复 key 去重（两个同 track_id）
            vdup = v8_items[:3] + [dict(v8_items[0]), dict(v8_items[0])]
            await render(view_unowned(vdup))
            c = await chips()
            check("A1: duplicate keys don't lose/leak nodes", c["count"] == 5, json.dumps(c, ensure_ascii=False))

            # 截图：修后 chip 正常
            await render(view_unowned(v8_items))
            shot = await cdp.send("Page.captureScreenshot", {"format": "png"})
            (OUT / "after_unowned_chips.png").write_bytes(base64.b64decode(shot["data"]))

            # ---- A2 桌面牌名叠加层 ----
            ov = {"owner_enabled": True, "phase": "playing",
                  "recognition": {"auto": True, "status": "running", "frame_w": 1920, "frame_h": 1080, "auto_t": 78.0},
                  "rivers": {}, "table_tiles": [
                      {"tile": "9万", "box": [500, 480, 560, 550], "confirmed": True, "tentative": False},
                      {"tile": "白板", "box": [700, 480, 760, 550], "confirmed": True, "tentative": False},
                      {"tile": "发财", "box": [900, 480, 960, 550], "confirmed": True, "tentative": False, "meld": True},
                      {"tile": "假牌", "box": [1100, 480, 1160, 550], "confirmed": False, "tentative": True},
                      {"tile": "开局筹码", "box": [1300, 480, 1360, 550], "confirmed": True, "predeal": True},
                      {"tile": "被碰走", "box": [1300, 600, 1360, 670], "confirmed": True, "claimed": True},
                  ]}
            await cdp.eval("window.__hud.setLearnMode(false);")
            await render(ov)
            info = await cdp.eval("(function(){var n=document.querySelectorAll('#table-overlay .tbox');return {count:n.length,meld:document.querySelectorAll('#table-overlay .tbox.meld').length,names:Array.prototype.map.call(n,function(x){var l=x.querySelector('.tname');return l?l.textContent:'';}),pe:getComputedStyle(document.getElementById('table-overlay')).pointerEvents};})()")
            check("A2: overlay draws confirmed visible tiles only (2 normal + 1 meld = 3)", info["count"] == 3, json.dumps(info, ensure_ascii=False))
            check("A2: meld drawn with .meld class", info["meld"] == 1, f"meld={info['meld']}")
            check("A2: tentative/predeal/claimed excluded", info["count"] == 3 and "假牌" not in info["names"] and "开局筹码" not in info["names"] and "被碰走" not in info["names"], ",".join(info["names"]))
            check("A2: overlay pointer-events none", info["pe"] == "none", info["pe"])
            # 每个框有牌名文本
            named = await cdp.eval("(function(){var n=document.querySelectorAll('#table-overlay .tbox');return Array.prototype.every.call(n,function(x){var l=x.querySelector('.tname');return l && l.textContent.length>0;});})()")
            check("A2: every box has a tile-name label", named is True, f"named={named}")
            shot = await cdp.send("Page.captureScreenshot", {"format": "png"})
            (OUT / "after_table_overlay_on.png").write_bytes(base64.b64decode(shot["data"]))

            # 关闭叠加层
            await cdp.eval("window.__hud.setTableOverlay(false);")
            n_off = await cdp.eval("document.querySelectorAll('#table-overlay .tbox').length")
            check("A2: toggle OFF clears overlay", n_off == 0, f"n={n_off}")
            await cdp.eval("window.__hud.setTableOverlay(true);")
            n_on = await cdp.eval("document.querySelectorAll('#table-overlay .tbox').length")
            check("A2: toggle ON restores overlay", n_on == 3, f"n={n_on}")
            # 学习模式开启 → 叠加层清空让位
            await cdp.eval("window.__hud.setLearnMode(true);")
            await asyncio.sleep(0.2)
            n_learn = await cdp.eval("document.querySelectorAll('#table-overlay .tbox').length")
            is_learn = await cdp.eval("window.__hud.isLearn()")
            check("A2: learn mode clears overlay (no double boxes)", n_learn == 0 and is_learn, f"n={n_learn},learn={is_learn}")
            await cdp.eval("window.__hud.setLearnMode(false);")
            await asyncio.sleep(0.2)
            n_back = await cdp.eval("document.querySelectorAll('#table-overlay .tbox').length")
            check("A2: leaving learn mode redraws overlay", n_back == 3, f"n={n_back}")
            # 真实按钮点击：切换 + 写 localStorage 持久化
            await cdp.eval("document.getElementById('btn-table-overlay').click();")
            after = await cdp.eval("(function(){return {ls:localStorage.getItem('mahjong_table_overlay'),on:window.__hud.overlayOn(),txt:(document.getElementById('btn-table-overlay')||{}).textContent};})()")
            check("A2: real button click toggles state + persists to localStorage",
                  after["ls"] in ("0", "1") and after["on"] is False, json.dumps(after, ensure_ascii=False))

            # ---- 健康度：console 错误 / 外部请求 ----
            cerr = console_errors(cdp)
            ext = external_requests(cdp)
            results["console_errors"] = cerr
            results["external_requests"] = ext
            check("0 console errors", len(cerr) == 0, "; ".join(cerr[:5]))
            check("0 external network requests", len(ext) == 0, "; ".join(ext[:5]))

    finally:
        try:
            proc.terminate(); proc.wait(timeout=8)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        srv.shutdown()

    (OUT / "browser_test.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    npass = sum(1 for c in results["checks"] if c["ok"])
    print(f"\n==== {npass}/{len(results['checks'])} checks passed ====")
    if npass != len(results["checks"]):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
