# -*- coding: utf-8 -*-
"""A_hud_r2 浏览器 DOM 断言：注入乱序 own_hand + 带 box own_hand_rows，验证底部手牌标签按画面左→右排列。

- 系统 Edge headless（不下载浏览器），本地 127.0.0.1 stub 服务，页面离线无 CDN；
- 用真实 build_glasses_view 生成底座 view，再覆盖注入乱序 own_hand / 自定义 own_hand_rows；
- 验证 #hand-strip 与 #own-hand 标签顺序、无框/张数不齐不跳、摸打碰后顺序、纠错输入不被改写；
- 控制台 0 错误、外部请求 0；输出证据 JSON 与前后对比截图。
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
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
OUT = ROOT / "outputs" / "handoff_1226" / "A_hud_r2"
OUT.mkdir(parents=True, exist_ok=True)
FRAME = ROOT / "outputs" / "handoff_1226" / "A_hud" / "frame_t780.png"
if not FRAME.exists():
    FRAME = ROOT / "outputs" / "handoff_1226" / "A_hud" / "frame_t816.png"

EDGE_CAND = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
EDGE = next((p for p in EDGE_CAND if Path(p).exists()), None)

SID = "handordertest"
META = {"start_time": 0, "end_time": 120, "players": ["我", "下家", "对家", "上家"],
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136,
                 "tile_set": "basic_136", "tiles": []}, "video_name": "麻将素材1.mp4"}


def build_base_view(own_tiles, hand_rows):
    from mahjong.rules import load_rules
    from mahjong.game_io import GameDocument
    from mahjong.live import LiveAnalysisSession, SYNC_MODE
    from mahjong.glasses import build_glasses_view

    rules = load_rules(ROOT / "config" / "hainan_rules.json")
    doc = GameDocument.create_new(rules)
    sess = LiveAnalysisSession(doc, 0.0, 120.0, mode=SYNC_MODE, video_name="麻将素材1.mp4")
    auto = {
        "ok": True, "t": 75.0, "input_t": 75.0, "hand_tiles": list(own_tiles),
        "hand": [dict(r) for r in hand_rows], "table": [], "melds": [],
        "hand_locked": True, "turn": {}, "region": None,
    }
    meta = dict(META, session_id=SID, mode=SYNC_MODE, is_simulated=False)
    view = build_glasses_view(doc, rules, sess.analysis_at(75.0), [], 75.0, meta,
                              auto_result=auto, owner_enabled=False)
    view["own_hand"] = list(own_tiles)
    view["own_hand_rows"] = [dict(r) for r in hand_rows]
    return view


def box_rows_sorted_x(physical_tiles, x0=120, gap=110):
    return [{"tile": t, "box": [x0 + i * gap, 740.0, x0 + i * gap + 80.0, 960.0], "conf": 0.9}
            for i, t in enumerate(physical_tiles)]


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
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
        elif path.startswith("/frame/") or path.startswith("/stream/"):
            self._send(200, FRAME.read_bytes(), "image/png")
        elif path.startswith("/api/"):
            self._send(200, b"", "application/json")
        elif path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self._send(404, b"", "text/plain")

    def do_POST(self):
        self._send(200, b'{"ok": true}', "application/json")


import websockets  # noqa: E402


class CDP:
    def __init__(self, ws):
        self.ws = ws
        self.mid = 0
        self.session = None
        self.events = []

    async def send(self, method, params=None, timeout=30):
        self.mid += 1
        mid = self.mid
        msg = {"id": mid, "method": method, "params": params or {}}
        if self.session:
            msg["sessionId"] = self.session
        await self.ws.send(json.dumps(msg))
        t0 = time.time()
        while time.time() - t0 < timeout:
            raw = await asyncio.wait_for(self.ws.recv(), timeout=timeout)
            r = json.loads(raw)
            if r.get("id") == mid:
                if "error" in r:
                    raise RuntimeError(f"{method}: {r['error']}")
                return r.get("result", {})
            self.events.append(r)
        raise TimeoutError(method)

    async def eval(self, expr):
        res = await self.send("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        if res.get("exceptionDetails"):
            raise RuntimeError("JS exception: " + json.dumps(res["exceptionDetails"], ensure_ascii=False)[:400])
        return res.get("result", {}).get("value")


def console_errors(cdp):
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


def external_requests(cdp):
    ext = []
    for e in cdp.events:
        if e.get("method") == "Network.requestWillBeSent":
            url = e["params"].get("request", {}).get("url", "")
            if url.startswith(("http://127.0.0.1", "http://localhost", "data:", "about:", "blob:")):
                continue
            ext.append(url)
    return ext


async def wait_for(cdp, expr, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if await cdp.eval(expr):
                return True
        except Exception:
            pass
        await asyncio.sleep(0.2)
    return False


def read_dom_tiles():
    return ("({strip: Array.from(document.querySelectorAll('#hand-strip .tile')).map(function(e){return e.textContent;}), "
            "own: Array.from(document.querySelectorAll('#own-hand .tile')).map(function(e){return e.textContent;})})")


async def shot_full(cdp):
    s = await cdp.send("Page.captureScreenshot", {"format": "png"})
    return base64.b64decode(s["data"])


async def main():
    from PIL import Image, ImageDraw
    from mahjong.glasses import order_own_hand_for_display

    results = {"edge": EDGE, "checks": [], "console_errors": [], "external_requests": []}

    def check(name, ok, detail=""):
        results["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + ("  " + str(detail)[:160] if detail != "" else ""), flush=True)

    srv_port = free_port()
    dbg_port = free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", srv_port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv_port}"

    profile = tempfile.mkdtemp(prefix="edge_ahudr2_")
    proc = subprocess.Popen([
        EDGE, "--headless=new", f"--remote-debugging-port={dbg_port}", f"--user-data-dir={profile}",
        "--no-first-run", "--no-default-browser-check", "--disable-extensions",
        "--window-size=1600,900", "about:blank",
    ])
    try:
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
        check("Edge DevTools 可连接", bool(ws_url))

        async with websockets.connect(ws_url, max_size=None) as ws:
            cdp = CDP(ws)
            tgt = await cdp.send("Target.createTarget", {"url": "about:blank"})
            att = await cdp.send("Target.attachToTarget", {"targetId": tgt["targetId"], "flatten": True})
            cdp.session = att["sessionId"]
            for dom in ("Page", "Runtime", "Log", "Network"):
                await cdp.send(f"{dom}.enable")
            await cdp.send("Emulation.setDeviceMetricsOverride",
                           {"width": 1600, "height": 900, "deviceScaleFactor": 1, "mobile": False})
            await cdp.send("Page.navigate", {"url": f"{base}/glasses/{SID}?hudTestHook=1"})
            ok_hook = await wait_for(cdp, "!!(window.__hud && window.__hud.render)", timeout=15)
            check("页面加载完成且 __hud 测试钩子就绪", ok_hook)
            await wait_for(cdp, "(function(){var i=document.getElementById('screen');return i && i.complete && i.naturalWidth>0;})()", timeout=10)

            # ---- 场景数据：物理画面左→右 14 张，其中刚摸的 9筒 插在左数第 4 位；
            # own_hand 为锁定/内部顺序（9筒 在末尾，其余也乱序），rows 列表也打乱顺序只有 box 位置正确 ----
            phys14 = ["1万", "3万", "5万", "9筒", "7筒", "2条", "4条", "6条", "8条", "东风", "南风", "红中", "红中", "白板"]
            own_shuffled = ["红中", "1万", "白板", "东风", "3万", "5万", "7筒", "2条", "4条", "6条", "南风", "8条", "红中", "9筒"]
            rows_phys = box_rows_sorted_x(phys14)
            rows_shuf = [rows_phys[i] for i in [9, 2, 13, 5, 0, 11, 7, 3, 12, 4, 1, 10, 6, 8]]

            # ---- 1) 修复前截图（按旧代码原样渲染 data.own_hand）----
            v0 = build_base_view(own_shuffled, rows_shuf)
            await cdp.eval("(function(v){ window.__hud.resetOwnDispOrder(); window.__hud.render(v); })(%s)" % json.dumps(v0, ensure_ascii=False))
            # 强制用旧逻辑覆盖显示旧顺序（截图对比专用）
            await cdp.eval("""(function(){
              var raw = %s;
              var h1=document.getElementById('own-hand'), h2=document.getElementById('hand-strip');
              function chip(t,big){ return '<span class="tile'+(big?' big':'')+'">'+t+'</span>'; }
              h1.innerHTML = raw.map(function(t){return chip(t,false);}).join('');
              h2.innerHTML = raw.map(function(t){return chip(t,true);}).join('');
            })()""" % json.dumps(own_shuffled, ensure_ascii=False))
            before_dom = await cdp.eval(read_dom_tiles())
            check("复现旧渲染：底部标签顺序 == 乱序 own_hand（不等于画面顺序）",
                  before_dom["strip"] == own_shuffled and before_dom["strip"] != phys14,
                  str(before_dom["strip"]))
            before_png = await shot_full(cdp)
            (OUT / "before_order.png").write_bytes(before_png)

            # ---- 2) 修复后首次 render：对齐到画面左→右 ----
            v1 = build_base_view(own_shuffled, rows_shuf)
            await cdp.eval("window.__hud.resetOwnDispOrder()")
            # 保存 v1 引用以校验未被改动
            await cdp.eval("window.__v1 = %s; window.__hud.render(window.__v1);" % json.dumps(v1, ensure_ascii=False))
            after_dom = await cdp.eval(read_dom_tiles())
            check("DOM #hand-strip 底部手牌标签顺序 == 按 box x 排序后的牌名序列",
                  after_dom["strip"] == phys14, str(after_dom["strip"]))
            check("DOM #own-hand 详情手牌标签顺序一致", after_dom["own"] == phys14, str(after_dom["own"]))
            check("刚摸的 9筒 排在画面第 4 位而非最后", after_dom["strip"][3] == "9筒" and after_dom["strip"][-1] != "9筒")
            v_unmutated = await cdp.eval("window.__v1.own_hand")
            check("未改写输入 view.own_hand（纠错索引不变）", v_unmutated == own_shuffled)
            after_png = await shot_full(cdp)
            (OUT / "after_order.png").write_bytes(after_png)

            # 裁剪 #hand-strip 区域做前后对比拼图
            rect = await cdp.eval("(function(){var r=document.getElementById('hand-strip').getBoundingClientRect();return {x:r.x,y:r.y,w:r.width,h:r.height};})()")
            im_b = Image.open(io.BytesIO(before_png))
            im_a = Image.open(io.BytesIO(after_png))
            box = (max(0, int(rect["x"])), max(0, int(rect["y"]) - 8), min(im_b.width, int(rect["x"] + rect["w"] + 10)), int(rect["y"] + rect["h"]) + 8)
            cb = im_b.crop(box)
            ca = im_a.crop(box)
            canvas = Image.new("RGB", (max(cb.width, ca.width), cb.height + ca.height + 64), (24, 24, 28))
            canvas.paste(cb, (0, 28))
            canvas.paste(ca, (0, cb.height + 64))
            dr = ImageDraw.Draw(canvas)
            dr.text((8, 6), "BEFORE (own_hand order, mismatched to screen)", fill=(255, 150, 120))
            dr.text((8, cb.height + 40), "AFTER (left-to-right by box x)", fill=(120, 255, 170))
            canvas.save(OUT / "compare_hand_strip.png")

            # ---- 3) 无框 / 张数不一致连续帧：不跳不乱 ----
            v_no_rows = build_base_view(list(reversed(own_shuffled)), [])
            await cdp.eval("window.__hud.render(%s)" % json.dumps(v_no_rows, ensure_ascii=False))
            dom_nr = await cdp.eval(read_dom_tiles())
            check("无 hand_rows 时保持上一次左→右顺序不跳", dom_nr["strip"] == phys14, str(dom_nr["strip"]))

            v_short_rows = build_base_view(own_shuffled, rows_phys[:12])
            await cdp.eval("window.__hud.render(%s)" % json.dumps(v_short_rows, ensure_ascii=False))
            dom_sr = await cdp.eval(read_dom_tiles())
            check("张数不一致（14 vs 12 行）时保持上一次顺序", dom_sr["strip"] == phys14, str(dom_sr["strip"]))

            # ---- 4) 理牌：own_hand 仍是旧锁定顺序，但画面玩家把手牌左右调换（box 位置变了）→ 跟随画面新顺序 ----
            phys_rearranged = ["5万", "3万", "1万", "9筒", "7筒", "2条", "4条", "6条", "8条", "白板", "红中", "红中", "南风", "东风"]
            v_re = build_base_view(own_shuffled, box_rows_sorted_x(phys_rearranged))
            await cdp.eval("window.__hud.render(%s)" % json.dumps(v_re, ensure_ascii=False))
            dom_re = await cdp.eval(read_dom_tiles())
            check("玩家理牌换位置后底部标签立即跟随画面新左→右顺序", dom_re["strip"] == phys_rearranged, str(dom_re["strip"]))

            # ---- 5) 打牌后 + 碰牌后 ----
            phys_disc = [t for t in phys_rearranged if t != "1万"]  # 打 1万 → 13 张
            own_disc = [t for t in own_shuffled if t != "1万"]
            await cdp.eval("window.__hud.render(%s)" % json.dumps(build_base_view(own_disc, box_rows_sorted_x(phys_disc)), ensure_ascii=False))
            dom_d = await cdp.eval(read_dom_tiles())
            check("打牌后顺序 = 画面左→右且无该牌", dom_d["strip"] == phys_disc and "1万" not in dom_d["strip"])

            phys_meld = [t for t in phys_disc if t != "红中"]  # 碰红中 → 11 张
            own_meld = [t for t in own_disc if t != "红中"]
            await cdp.eval("window.__hud.render(%s)" % json.dumps(build_base_view(own_meld, box_rows_sorted_x(phys_meld)), ensure_ascii=False))
            dom_m = await cdp.eval(read_dom_tiles())
            check("碰牌后顺序 = 画面左→右", dom_m["strip"] == phys_meld)

            # ---- 6) Python 与 JS 纯函数跨语言一致性（40 组随机向量）----
            import random
            rng = random.Random(2026)
            pool_t = ["1万", "2万", "3筒", "5筒", "8条", "东风", "红中", "白板"]
            mism = 0
            for _ in range(40):
                k = rng.randint(1, 14)
                o = [rng.choice(pool_t) for _ in range(k)]
                p = list(o)
                rng.shuffle(p)
                rs = box_rows_sorted_x(p)
                rng.shuffle(rs)
                prev = [rng.choice(pool_t) for _ in range(rng.choice([0, k]))]
                py_out = order_own_hand_for_display(o, rs, prev_order=prev)
                js_out = await cdp.eval(
                    "window.__hud.orderOwnHandForDisplay(%s, %s, %s)"
                    % (json.dumps(o, ensure_ascii=False), json.dumps(rs, ensure_ascii=False), json.dumps(prev, ensure_ascii=False))
                )
                if py_out != js_out:
                    mism += 1
            check("Python / JS 对齐算法 40 组随机向量结果完全一致", mism == 0, f"mismatch={mism}")

            # ---- 7) 现有桌面叠加层开关与学习模式切换不回归 ----
            v_ov = build_base_view(own_meld, box_rows_sorted_x(phys_meld))
            v_ov["recognition"]["frame_w"] = 1920
            v_ov["recognition"]["frame_h"] = 1080
            v_ov["table_tiles"] = [{"tile": "3条", "box": [500, 300, 580, 420], "confirmed": True,
                                   "tentative": False, "zone": "", "owner_hidden": True}]
            ov_check = await cdp.eval("""(function(v){
              window.__hud.render(v);
              window.__hud.setTableOverlay(true);
              var nOn = document.querySelectorAll('#table-overlay .tbox').length;
              window.__hud.setLearnMode(true);
              var nLearn = document.querySelectorAll('#table-overlay .tbox').length;
              window.__hud.setLearnMode(false);
              return {nOn: nOn, nLearn: nLearn};
            })(%s)""" % json.dumps(v_ov, ensure_ascii=False))
            check("桌面叠加层与学习模式切换互不干扰（原有 HUD 功能不回归）",
                  ov_check.get("nOn", 0) >= 1 and ov_check.get("nLearn") == 0, str(ov_check))

            cerr = console_errors(cdp)
            ext = external_requests(cdp)
            results["console_errors"] = cerr
            results["external_requests"] = ext
            check("控制台 0 错误", len(cerr) == 0, "; ".join(cerr[:3]))
            check("外部网络请求 0", len(ext) == 0, "; ".join(ext[:3]))

    finally:
        try:
            proc.terminate()
            proc.wait(timeout=8)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        srv.shutdown()

    (OUT / "browser_dom_test.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    npass = sum(1 for c in results["checks"] if c["ok"])
    print(f"\n==== DOM {npass}/{len(results['checks'])} checks passed ====")
    if npass != len(results["checks"]):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
