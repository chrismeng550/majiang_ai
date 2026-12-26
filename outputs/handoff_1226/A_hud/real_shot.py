# -*- coding: utf-8 -*-
"""A2 真实帧口径对比 + 截图：复用已跑好的生产 GPU 实时结果（含 box/confirmed/tentative），
不重新跑识别（不抢锁）；在浏览器里用真实画面渲染“仅已确认” vs “含未确认”两种叠加层口径并截图，
并用 labels_v4 判定每个框是真牌还是假框。"""
from __future__ import annotations
import asyncio, base64, json, socket, subprocess, sys, tempfile, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1"); sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "handoff_1226" / "A_hud"
RAW = Path(r"E:\QwenWork\2026-12-24\my1ka3eqiczz2hdc\work\out\metrics_prod_gpu_40_100_40_100_raw.json")
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl"
FRAMES = {78: OUT / "frame_t780.png", 82: OUT / "frame_t816.png"}
EDGE = next((p for p in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                         r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"] if Path(p).exists()), None)
SID = "test"
META = {"start_time": 0, "end_time": 120, "players": ["我", "下家", "对家", "上家"],
        "rule": {"name": "海南麻将", "tiles": []}, "video_name": "麻将素材1.mp4"}
CUR = {"t": 78.0}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): return
    def _send(self, code, body, ctype):
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body))); self.end_headers()
        if body: self.wfile.write(body)
    def do_GET(self):
        from urllib.parse import urlparse, parse_qs
        path = self.path.split("?")[0]
        if path.startswith("/glasses/") or path == "/":
            from mahjong.glasses_page import render_glasses_page
            self._send(200, render_glasses_page(SID, META).encode("utf-8"), "text/html; charset=utf-8")
        elif path.startswith("/frame/"):
            q = parse_qs(urlparse(self.path).query); t = float((q.get("t") or ["0"])[0])
            key = 82 if t >= 80 else 78
            self._send(200, FRAMES[key].read_bytes(), "image/png")
        elif path.startswith("/api/glasses/"):
            self._send(200, b"", "application/json")
        elif path == "/favicon.ico":
            self.send_response(204); self.end_headers()
        else:
            self._send(404, b"", "text/plain")


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def load_gt():
    rows = []
    for line in LABELS.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line: rows.append(json.loads(line))
    return rows


def gt_verdict(box, t, tile, gt):
    times = sorted({round(float(g["t_ms"]) / 1000.0, 2) for g in gt})
    near = [x for x in times if abs(x - t) <= 0.6]
    if not near: return "unknown"
    tm = min(near, key=lambda x: abs(x - t))
    cx = (float(box[0]) + float(box[2])) / 2.0; cy = (float(box[1]) + float(box[3])) / 2.0
    best, bd = None, 45.0
    for g in gt:
        if abs(float(g["t_ms"]) / 1000.0 - tm) > 0.01 or str(g.get("zone")) == "我手牌": continue
        d = ((float(g["cx"]) - cx) ** 2 + (float(g["cy"]) - cy) ** 2) ** 0.5
        if d <= bd: bd, best = d, g
    if best is None: return "false_positive"
    return "real_same_name" if str(best.get("tile")) == tile else "real_wrong_name"


def calibers(rows, t, gt):
    out = {}
    for name, incl in (("confirmed", False), ("all", True)):
        n = real = fp = unk = 0; names = []
        for r in rows:
            if not isinstance(r, dict) or r.get("predeal") or r.get("claimed"): continue
            box = r.get("box") or []
            if not box or len(box) < 4: continue
            confirmed = bool(r.get("confirmed")) or not bool(r.get("tentative"))
            if not incl and not confirmed: continue
            n += 1; tile = str(r.get("tile") or "")
            names.append(tile)
            v = gt_verdict(box, t, tile, gt)
            if v == "false_positive": fp += 1
            elif v == "unknown": unk += 1
            else: real += 1
        out[name] = {"框数": n, "真牌": real, "假框": fp, "未知": unk, "names": names}
    return out


# CDP
import websockets
class CDP:
    def __init__(self, ws): self.ws = ws; self.mid = 0; self.session = None; self.events = []
    async def send(self, method, params=None, timeout=30):
        self.mid += 1; mid = self.mid; msg = {"id": mid, "method": method, "params": params or {}}
        if self.session: msg["sessionId"] = self.session
        await self.ws.send(json.dumps(msg)); t0 = time.time()
        while time.time() - t0 < timeout:
            r = json.loads(await asyncio.wait_for(self.ws.recv(), timeout=timeout))
            if r.get("id") == mid:
                if "error" in r: raise RuntimeError(r["error"])
                return r.get("result", {})
            self.events.append(r)
        raise TimeoutError(method)
    async def eval(self, expr):
        res = await self.send("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        if res.get("exceptionDetails"): raise RuntimeError(json.dumps(res["exceptionDetails"], ensure_ascii=False)[:300])
        return res.get("result", {}).get("value")


async def run_browser(view_by_key):
    srv_port = free_port(); dbg = free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", srv_port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv_port}"
    prof = tempfile.mkdtemp(prefix="edge_shot_")
    proc = subprocess.Popen([EDGE, "--headless=new", f"--remote-debugging-port={dbg}", f"--user-data-dir={prof}",
                             "--no-first-run", "--disable-extensions", "--window-size=1280,800", "about:blank"])
    shots = {}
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
        async with websockets.connect(ws_url, max_size=None) as ws:
            cdp = CDP(ws)
            tgt = await cdp.send("Target.createTarget", {"url": "about:blank"})
            att = await cdp.send("Target.attachToTarget", {"targetId": tgt["targetId"], "flatten": True})
            cdp.session = att["sessionId"]
            for m in ("Page.enable", "Runtime.enable", "Log.enable"): await cdp.send(m)
            await cdp.send("Page.navigate", {"url": f"{base}/glasses/{SID}?hudTestHook=1&table_overlay=1"})
            for _ in range(60):
                if await cdp.eval("!!(window.__hud && window.__hud.render)"): break
                await asyncio.sleep(0.2)
            await cdp.eval("window.__hud.setLearnMode(false);")
            for key, (t, rows) in view_by_key.items():
                await cdp.eval(f"document.getElementById('screen').src='/frame/{SID}?t={t}&_={int(time.time()*1000)}';")
                for _ in range(40):
                    if await cdp.eval("(function(){var i=document.getElementById('screen');return i&&i.complete&&i.naturalWidth>0;})()"): break
                    await asyncio.sleep(0.15)
                view = {"owner_enabled": True, "phase": "playing",
                        "recognition": {"auto": True, "status": "running", "frame_w": 1920, "frame_h": 1080, "auto_t": t},
                        "rivers": {}, "table_tiles": rows}
                await cdp.eval("window.__V=" + json.dumps(view, ensure_ascii=False) + ";window.__hud.render(window.__V);")
                for cal, tent in (("confirmed", False), ("all", True)):
                    await cdp.eval(f"window.__hud.setTentative({str(tent).lower()});")
                    await asyncio.sleep(0.1)
                    cnt = await cdp.eval("document.querySelectorAll('#table-overlay .tbox').length")
                    shot = await cdp.send("Page.captureScreenshot", {"format": "png"})
                    fn = f"real_overlay_t{key}_{cal}.png"
                    (OUT / fn).write_bytes(base64.b64decode(shot["data"]))
                    shots[f"{key}_{cal}"] = {"file": fn, "boxes": cnt}
    finally:
        try: proc.terminate(); proc.wait(timeout=8)
        except Exception:
            try: proc.kill()
            except Exception: pass
        srv.shutdown()
    return shots


def main():
    if not EDGE:
        print("SKIP: no edge"); return
    d = json.loads(RAW.read_text(encoding="utf-8"))
    res = d.get("results") or []
    gt = load_gt()
    ev = {}
    view_by_key = {}
    for key, target in (("78", 78.0), ("816", 81.6)):
        best = min(res, key=lambda r: abs(float(r.get("t", 0)) - target))
        t = float(best.get("t")); rows = best.get("rows") or []
        ev[f"t{key}"] = {"result_t": t, "table_rows": len(rows), "caliber": calibers(rows, t, gt)}
        view_by_key[key if key != "816" else "816"] = (t, rows)
    # run_browser 需要 key 与截图文件名一致：用 78 / 816，但 stub 帧映射按 t>=80
    shots = asyncio.run(run_browser({"78": view_by_key["78"], "816": view_by_key["816"]}))
    ev["screenshots"] = shots
    (OUT / "calibers_real.json").write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")
    for k in ("t78", "t816"):
        print(f"\n[{k}] result_t={ev[k]['result_t']} 桌面行={ev[k]['table_rows']}")
        for c in ("confirmed", "all"):
            cc = ev[k]["caliber"][c]
            print(f"   {c:9s}: 框数={cc['框数']:2d} 真牌={cc['真牌']:2d} 假框={cc['假框']:2d} 未知={cc['未知']:2d}")
    print("\nscreenshots:", json.dumps(shots, ensure_ascii=False))


if __name__ == "__main__":
    main()
