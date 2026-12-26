# -*- coding: utf-8 -*-
"""A2 口径实测：跑真实识别线程（CPU，拿互斥锁）抓 t≈78 与 t≈81.6 的桌面行，
对比"仅已确认" vs "含未确认(tentative)"两种叠加层口径的框数与真牌/假框，并用浏览器截图。"""
from __future__ import annotations
import contextlib, json, os, shutil, socket, subprocess, sys, tempfile, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1"); sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "handoff_1226" / "A_hud"
VIDEO = ROOT / "data" / "uploads" / "麻将素材1.mp4"
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl"
FRAME78 = OUT / "frame_t780.png"; FRAME816 = OUT / "frame_t816.png"

LOCK = Path("D:/AI-Projects/mahjong_ai_v1/outputs/pkg_live/_rt_locks/heavy_eval.lockdir")

@contextlib.contextmanager
def heavy_lock(role, timeout_s=3600):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            os.mkdir(LOCK)
            (LOCK / "owner.json").write_text(json.dumps({"role": role, "pid": os.getpid(), "t0": t0}, ensure_ascii=False), encoding="utf-8")
            break
        except FileExistsError:
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"重活锁等待超时（未强删）: {LOCK}")
            time.sleep(5)
    try:
        yield
    finally:
        for f in LOCK.glob("*"):
            f.unlink()
        LOCK.rmdir()


class _StubDoc:
    setup = {"dealer": "我"}
    def __init__(self, rules): self._rules = rules
    def effective_rules(self): return self._rules


def capture_moments():
    os.environ["MAHJONG_ORT_EP"] = "cpu"  # 不需 GPU，避免与并行模型抢显卡；CPU 足够取真实行
    from mahjong.glasses import load_ruleset_config
    from mahjong.live_server import LiveSessionRecord, _auto_worker
    from mahjong.vision_auto import get_vision_engine
    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    ld = tempfile.mkdtemp(prefix="ahud_cap_")
    rec = LiveSessionRecord(session_id="ahud", video_path=str(VIDEO), start_time=0.0, end_time=82.0,
                            doc=_StubDoc(rules), mode="doc", video_name=VIDEO.name, analysis=None)
    rec.learning_dir = ld; rec.target_t = 0.0; rec.auto_enabled = True
    w = threading.Thread(target=_auto_worker, args=(rec,), daemon=True); w.start()
    tw = time.monotonic()
    while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic() - tw < 120:
        time.sleep(0.1)
    if rec.auto_status != "running":
        raise SystemExit(f"识别线程未启动：{rec.auto_status} {rec.auto_error}")
    wall0 = time.monotonic(); stop = threading.Event(); got = {}
    def clock():
        while not stop.is_set():
            ct = (time.monotonic() - wall0)
            if ct >= 82.0: rec.target_t = 82.0; break
            rec.target_t = ct; time.sleep(0.05)
    def grab():
        while not stop.is_set():
            with rec.auto_lock:
                res = rec.auto_result
                if isinstance(res, dict):
                    rt = float(res.get("t", 0.0))
                    if "m78" not in got and rt >= 77.5:
                        got["m78"] = json.loads(json.dumps(res, ensure_ascii=False, default=str))
                    if "m816" not in got and rt >= 81.0:
                        got["m816"] = json.loads(json.dumps(res, ensure_ascii=False, default=str))
            if len(got) >= 2: break
            time.sleep(0.1)
    tc = threading.Thread(target=clock, daemon=True); tg = threading.Thread(target=grab, daemon=True)
    tc.start(); tg.start(); tc.join(timeout=112); stop.set(); tg.join(timeout=3)
    rec.auto_stop.set(); w.join(timeout=10); eng.analyze_frame = eng.analyze_frame
    shutil.rmtree(ld, ignore_errors=True)
    return got


def load_gt():
    rows = []
    for line in LABELS.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line: rows.append(json.loads(line))
    return rows

def gt_verdict(box, t, gt):
    if not box or len(box) < 4: return "unknown", None
    times = sorted({round(float(g["t_ms"])/1000.0,2) for g in gt})
    near = [x for x in times if abs(x - t) <= 0.6]
    if not near: return "unknown", None
    tm = min(near, key=lambda x: abs(x - t))
    cx = (float(box[0])+float(box[2]))/2; cy=(float(box[1])+float(box[3]))/2
    best, bd = None, 45.0
    for g in gt:
        if abs(float(g["t_ms"])/1000.0 - tm) > 0.01 or str(g.get("zone"))=="我手牌": continue
        d=((float(g["cx"])-cx)**2+(float(g["cy"])-cy)**2)**0.5
        if d<=bd: bd,best=d,g
    if best is None: return "false_positive", None
    return ("real_same_name" if str(best.get("tile"))=="" else ("real_same_name" if str(best.get("tile"))==str(box[4] if len(box)>4 else "") else "real_wrong_name")), str(best.get("tile"))


def caliber_counts(rows, t, gt):
    """返回 {confirmed:{...}, all:{...}}，每类含 框数/真牌/假框/未知/牌名。"""
    out = {}
    for name, include_tent in (("confirmed", False), ("all", True)):
        drawn = 0; real = 0; fp = 0; unk = 0; names = []
        for r in rows:
            if not isinstance(r, dict): continue
            if r.get("predeal") or r.get("claimed"): continue
            confirmed = bool(r.get("confirmed")) or not bool(r.get("tentative"))
            if not include_tent and not confirmed: continue
            box = r.get("box") or []
            if not box or len(box) < 4: continue
            drawn += 1
            tile = str(r.get("tile") or "")
            names.append(tile + ("(副露)" if r.get("meld") else ""))
            # GT 判定：把 tile 通过第5位传进 gt_verdict 的 hack 不稳定，这里单独判
            v, gt_tile = gt_verdict2(box, t, tile, gt)
            if v == "false_positive": fp += 1
            elif v == "unknown": unk += 1
            else: real += 1
        out[name] = {"框数": drawn, "真牌": real, "假框": fp, "未知": unk, "names": names}
    return out

def gt_verdict2(box, t, tile, gt):
    if not box or len(box) < 4: return "unknown", None
    times = sorted({round(float(g["t_ms"])/1000.0,2) for g in gt})
    near = [x for x in times if abs(x - t) <= 0.6]
    if not near: return "unknown", None
    tm = min(near, key=lambda x: abs(x - t))
    cx = (float(box[0])+float(box[2]))/2; cy=(float(box[1])+float(box[3]))/2
    best, bd = None, 45.0
    for g in gt:
        if abs(float(g["t_ms"])/1000.0 - tm) > 0.01 or str(g.get("zone"))=="我手牌": continue
        d=((float(g["cx"])-cx)**2+(float(g["cy"])-cy)**2)**0.5
        if d<=bd: bd,best=d,g
    if best is None: return "false_positive", None
    return ("real_same_name" if str(best.get("tile"))==tile else "real_wrong_name"), str(best.get("tile"))


def main():
    print("capturing real rows under CPU lock ...", flush=True)
    with heavy_lock("A_hud_realframe"):
        got = capture_moments()
    gt = load_gt()
    if not got:
        raise SystemExit("未抓到任何时刻")
    ev = {}
    for key, t in (("m78", 78.0), ("m816", 81.6)):
        res = got.get(key)
        if not res:
            print("missing", key); continue
        rows = [r for r in (res.get("table") or []) if isinstance(r, dict)]
        hist = [r for r in (res.get("table_history") or []) if isinstance(r, dict)]
        fw = res.get("frame_w") or 1920; fh = res.get("frame_h") or 1080
        cal = caliber_counts(rows, t, gt)
        # 未归属列表（真实）
        ordered = [{"tile": str(r.get("tile")), "t": float(r.get("t") or r.get("first_t") or t),
                    "track_id": r.get("track_id")} for r in hist if str(r.get("tile") or "") not in ("", "?")]
        ev[key] = {"result_t": res.get("t"), "frame_w": fw, "frame_h": fh,
                   "table_rows": len(rows), "hist_rows": len(ordered), "caliber": cal}
        (OUT / f"real_rows_{key}.json").write_text(json.dumps({"table": rows, "history": ordered,
            "frame_w": fw, "frame_h": fh}, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "calibers.json").write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in ev.items():
        print(f"\n[{k}] result_t={v['result_t']} table行={v['table_rows']} 未归属chip={v['hist_rows']}")
        for c in ("confirmed", "all"):
            cc = v["caliber"][c]
            print(f"   口径 {c:9s}: 框数={cc['框数']:2d} 真牌={cc['真牌']:2d} 假框={cc['假框']:2d} 未知={cc['未知']:2d}  {','.join(cc['names'])}")
    print("\nwrote calibers.json + real_rows_*.json")
    return ev


if __name__ == "__main__":
    main()
