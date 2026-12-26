# -*- coding: utf-8 -*-
"""HUD 前端回归：未归属 chip 渲染 + 普通模式桌面牌名叠加层。

用系统 Edge headless + CDP 真实渲染 glasses_page，做 DOM 断言。
无 Edge / 无 websockets 时整体 skip（不假装通过）。
"""
from __future__ import annotations

import asyncio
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

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EDGE = next((p for p in [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
] if Path(p).exists()), None)

try:
    import websockets  # noqa: F401
except Exception:  # pragma: no cover
    websockets = None

pytestmark = pytest.mark.skipif(
    EDGE is None or websockets is None,
    reason="需要系统 Edge(msedge.exe) 与 websockets 才能跑 HUD 浏览器测试",
)

SID = "test"
META = {"start_time": 0, "end_time": 120, "players": ["我", "下家", "对家", "上家"],
        "rule": {"name": "海南麻将", "tiles": []}, "video_name": "x.mp4"}

# 1920x1080 纯色帧，供 boxToScreen 有 naturalWidth
_SOLID = None


def solid_frame_path() -> str:
    global _SOLID
    if _SOLID and Path(_SOLID).exists():
        return _SOLID
    import numpy as np
    try:
        import cv2
    except Exception:
        pytest.skip("需要 cv2/numpy 生成测试帧")
    img = np.full((1080, 1920, 3), 40, dtype="uint8")
    fd, p = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    cv2.imwrite(p, img)
    _SOLID = p
    return p


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        return

    def _send(self, code, body, ctype):
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body))); self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path.startswith("/glasses/") or path == "/":
            from mahjong.glasses_page import render_glasses_page
            self._send(200, render_glasses_page(SID, META).encode("utf-8"), "text/html; charset=utf-8")
        elif path.startswith("/frame/") or path.startswith("/stream/"):
            self._send(200, Path(solid_frame_path()).read_bytes(), "image/png")
        elif path.startswith("/api/glasses/"):
            self._send(200, b"", "application/json")
        elif path == "/favicon.ico":
            self.send_response(204); self.end_headers()
        else:
            self._send(404, b"", "text/plain")


class CDP:
    def __init__(self, ws):
        self.ws = ws; self.mid = 0; self.session = None; self.events = []

    async def send(self, method, params=None, timeout=30):
        self.mid += 1; mid = self.mid; msg = {"id": mid, "method": method, "params": params or {}}
        if self.session:
            msg["sessionId"] = self.session
        await self.ws.send(json.dumps(msg)); t0 = time.time()
        while time.time() - t0 < timeout:
            r = json.loads(await asyncio.wait_for(self.ws.recv(), timeout=timeout))
            if r.get("id") == mid:
                if "error" in r:
                    raise RuntimeError(r["error"])
                return r.get("result", {})
            self.events.append(r)
        raise TimeoutError(method)

    async def eval(self, expr):
        res = await self.send("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        if res.get("exceptionDetails"):
            raise RuntimeError(json.dumps(res["exceptionDetails"], ensure_ascii=False)[:300])
        return res.get("result", {}).get("value")

    def console_errors(self):
        out = []
        for e in self.events:
            m = e.get("method"); p = e.get("params", {})
            if m == "Runtime.exceptionThrown":
                out.append("exception")
            elif m == "Runtime.consoleAPICalled" and p.get("type") == "error":
                out.append("console.error")
            elif m == "Log.entryAdded" and p.get("entry", {}).get("level") == "error":
                out.append("log.error")
        return out


def _view_unowned(items, owner_off=True):
    return {"owner_enabled": (not owner_off), "phase": "playing",
            "recognition": {"auto": True, "status": "running", "frame_w": 1920, "frame_h": 1080, "auto_t": 78.0},
            "rivers": {"未归属": {"ordered": items, "auto": [x["tile"] for x in items]}}, "table_tiles": []}


def _view_overlay(rows):
    return {"owner_enabled": True, "phase": "playing",
            "recognition": {"auto": True, "status": "running", "frame_w": 1920, "frame_h": 1080, "auto_t": 78.0},
            "rivers": {}, "table_tiles": rows}


async def _drive():
    srv_port = free_port(); dbg = free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", srv_port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    prof = tempfile.mkdtemp(prefix="edge_pytest_")
    proc = subprocess.Popen([EDGE, "--headless=new", f"--remote-debugging-port={dbg}", f"--user-data-dir={prof}",
                             "--no-first-run", "--disable-extensions", "--window-size=1280,800", "about:blank"])
    errs: list = []
    try:
        ws_url = None
        for _ in range(80):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{dbg}/json/version", timeout=1) as r:
                    ws_url = json.load(r).get("webSocketDebuggerUrl")
                if ws_url:
                    break
            except Exception:
                pass
            await asyncio.sleep(0.25)
        assert ws_url, "Edge DevTools 不可达"
        async with websockets.connect(ws_url, max_size=None) as ws:
            cdp = CDP(ws)
            tgt = await cdp.send("Target.createTarget", {"url": "about:blank"})
            att = await cdp.send("Target.attachToTarget", {"targetId": tgt["targetId"], "flatten": True})
            cdp.session = att["sessionId"]
            for m in ("Page.enable", "Runtime.enable", "Log.enable"):
                await cdp.send(m)
            await cdp.send("Page.navigate", {"url": f"http://127.0.0.1:{srv_port}/glasses/{SID}?hudTestHook=1&table_overlay=1"})

            async def wait(expr, to=12):
                t0 = time.time()
                while time.time() - t0 < to:
                    try:
                        if await cdp.eval(expr):
                            return True
                    except Exception:
                        pass
                    await asyncio.sleep(0.2)
                return False

            assert await wait("!!(window.__hud && window.__hud.render)"), "测试钩子未挂载"
            assert await wait("(function(){var i=document.getElementById('screen');return i&&i.complete&&i.naturalWidth>0;})()"), "帧未加载"

            async def render(view):
                await cdp.eval("window.__V=" + json.dumps(view, ensure_ascii=False) + ";window.__hud.render(window.__V);")
                await asyncio.sleep(0.12)

            async def chips():
                return await cdp.eval("(function(){var n=document.querySelectorAll('#hud-unowned-tiles .tile.auto[data-ukey]');return {c:n.length,o:Array.prototype.map.call(n,function(x){return x.textContent;}),v:(document.getElementById('hud-unowned-river').style.display!=='none')};})()")

            items8 = [{"tile": t, "t": 12 + i, "track_id": 100 + i} for i, t in
                      enumerate(["1筒", "2筒", "3条", "5万", "9万", "红中", "发财", "白板"])]
            await render(_view_unowned(items8))
            c = await chips()
            assert c["c"] == 8 and c["v"], c
            assert c["o"] == [x["tile"] for x in items8], c["o"]
            # 同 view 复用节点
            await cdp.eval("(function(){var n=document.querySelector('#hud-unowned-tiles .tile.auto');if(n)n.__t=1;})()")
            await render(_view_unowned(items8))
            assert (await cdp.eval("(function(){var n=document.querySelector('#hud-unowned-tiles .tile.auto');return n?n.__t:null;})()")) == 1
            # 5 → 0 → 8
            await render(_view_unowned(items8[:5]))
            assert (await chips())["c"] == 5
            await render(_view_unowned([]))
            ph = await cdp.eval("(function(){return {c:document.querySelectorAll('#hud-unowned-tiles .tile.auto').length,p:/等待识别/.test(document.getElementById('hud-unowned-tiles').textContent)};})()")
            assert ph["c"] == 0 and ph["p"], ph
            await render(_view_unowned(items8))
            assert (await chips())["c"] == 8
            # 归属开启隐藏
            await render(_view_unowned(items8, owner_off=False))
            assert (await chips())["v"] is False

            # A2 叠加层
            await cdp.eval("window.__hud.setLearnMode(false);")
            rows = [
                {"tile": "9万", "box": [500, 480, 560, 550], "confirmed": True, "tentative": False},
                {"tile": "白板", "box": [700, 480, 760, 550], "confirmed": True, "tentative": False},
                {"tile": "发财", "box": [900, 480, 960, 550], "confirmed": True, "tentative": False, "meld": True},
                {"tile": "假牌", "box": [1100, 480, 1160, 550], "confirmed": False, "tentative": True},
                {"tile": "筹码", "box": [1300, 480, 1360, 550], "confirmed": True, "predeal": True},
                {"tile": "被碰", "box": [1300, 600, 1360, 670], "confirmed": True, "claimed": True},
            ]
            await render(_view_overlay(rows))
            info = await cdp.eval("(function(){var n=document.querySelectorAll('#table-overlay .tbox');return {c:n.length,m:document.querySelectorAll('#table-overlay .tbox.meld').length,nm:Array.prototype.map.call(n,function(x){var l=x.querySelector('.tname');return l?l.textContent:'';}),pe:getComputedStyle(document.getElementById('table-overlay')).pointerEvents};})()")
            assert info["c"] == 3 and info["m"] == 1, info
            assert "假牌" not in info["nm"] and "筹码" not in info["nm"] and "被碰" not in info["nm"], info["nm"]
            assert info["pe"] == "none", info
            # 开关 + 学习模式让位
            await cdp.eval("window.__hud.setTableOverlay(false);")
            assert (await cdp.eval("document.querySelectorAll('#table-overlay .tbox').length")) == 0
            await cdp.eval("window.__hud.setTableOverlay(true);")
            assert (await cdp.eval("document.querySelectorAll('#table-overlay .tbox').length")) == 3
            await cdp.eval("window.__hud.setLearnMode(true);")
            await asyncio.sleep(0.15)
            assert (await cdp.eval("document.querySelectorAll('#table-overlay .tbox').length")) == 0
            await cdp.eval("window.__hud.setLearnMode(false);")
            await asyncio.sleep(0.15)
            assert (await cdp.eval("document.querySelectorAll('#table-overlay .tbox').length")) == 3

            errs = cdp.console_errors()
        return errs
    finally:
        try:
            proc.terminate(); proc.wait(timeout=8)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        srv.shutdown()


def test_hud_unowned_and_overlay():
    errs = asyncio.run(_drive())
    assert not errs, f"浏览器控制台存在错误: {errs[:5]}"


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
