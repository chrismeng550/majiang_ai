# -*- coding: utf-8 -*-
"""Task B 1x 验证：强制 CPU（MAHJONG_ORT_EP=cpu）让 worker 落后产生 fast 帧，复现"西风→北风"，
再开候选B(MAHJONG_FAST_WIND_FULL)看是否修回西风。GPU 无关，但属重活，拿 safe_lock。"""
from __future__ import annotations
import os, sys, json, time, threading, tempfile, shutil
from pathlib import Path
ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "mahjong")); sys.path.insert(0, str(ROOT / "outputs/handoff_1226"))
OUT = ROOT / "outputs/handoff_1226/C_perception_r4"
from safe_lock import safe_lock  # noqa
VIDEO = ROOT / "data/uploads/麻将素材1.mp4"
SEG = (54.0, 64.0)
WEST = (970, 368)


class _StubDoc:
    setup = {"dealer": "我"}
    def __init__(self, rules): self._rules = rules
    def effective_rules(self): return self._rules


def run(fast_wind_full):
    os.environ["MAHJONG_ORT_EP"] = "cpu"          # 强制 CPU → worker 落后 → 触发 fast 帧
    os.environ["MAHJONG_FAST_WIND_FULL"] = "1" if fast_wind_full else "0"
    os.environ["MAHJONG_WHITE_FIX"] = "0"          # 隔离候选B，先不叠白板门
    from mahjong.glasses import load_ruleset_config
    from mahjong.live_server import LiveSessionRecord, _auto_worker
    from mahjong.vision_auto import get_vision_engine
    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine()
    if not eng.warmup(): raise SystemExit(eng.load_error)
    ld = tempfile.mkdtemp(prefix="r4_fw_")
    rec = LiveSessionRecord(session_id="fw", video_path=str(VIDEO), start_time=SEG[0], end_time=SEG[1],
                            doc=_StubDoc(rules), mode="doc", video_name=VIDEO.name, analysis=None)
    rec.learning_dir = ld; rec.target_t = SEG[0]; rec.auto_enabled = True
    w = threading.Thread(target=_auto_worker, args=(rec,), daemon=True); w.start()
    tw = time.monotonic()
    while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic()-tw < 120:
        time.sleep(0.1)
    wall0 = time.monotonic(); stop = threading.Event(); seen = set()
    west_seq = []; n_fast = 0; n_res = 0

    def clock():
        while not stop.is_set():
            ct = SEG[0] + (time.monotonic()-wall0)
            if ct >= SEG[1]: rec.target_t = SEG[1]; break
            rec.target_t = ct; time.sleep(0.05)

    def sampler():
        nonlocal n_fast, n_res
        while not stop.is_set():
            with rec.auto_lock:
                res = rec.auto_result
                if isinstance(res, dict) and res.get("t") is not None:
                    rt = round(float(res["t"]), 2)
                    if rt in seen:
                        time.sleep(0.1); continue
                    seen.add(rt); n_res += 1
                    if res.get("fast"): n_fast += 1
                    for x in (res.get("table") or []):
                        b = x.get("box") or []
                        if len(b) < 4: continue
                        cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
                        if abs(cx-WEST[0]) <= 75 and abs(cy-WEST[1]) <= 60:
                            west_seq.append({"t": rt, "tile": x.get("tile"), "det_tile": x.get("det_tile"),
                                             "cls_source": x.get("cls_source"), "fast": bool(res.get("fast"))})
            time.sleep(0.15)

    tc = threading.Thread(target=clock, daemon=True); ts = threading.Thread(target=sampler, daemon=True)
    tc.start(); ts.start(); tc.join(timeout=(SEG[1]-SEG[0])+40); time.sleep(1.5)
    stop.set(); ts.join(timeout=3); rec.auto_stop.set(); w.join(timeout=10)
    shutil.rmtree(ld, ignore_errors=True)
    os.environ.pop("MAHJONG_ORT_EP", None)
    tiles = [x["tile"] for x in west_seq]
    return {"fast_wind_full": fast_wind_full, "n_results": n_res, "n_fast_results": n_fast,
            "west_seen": len(west_seq), "北风_count": tiles.count("北风"), "西风_count": tiles.count("西风"),
            "seq": west_seq}


def main():
    out = {"seg": list(SEG), "runs": []}
    with safe_lock("C_perc_r4_fastwind_1x", 1800):
        for fwf in (False, True, True, False):
            r = run(fwf)
            out["runs"].append(r)
            print(f"候选B={r['fast_wind_full']}: 结果帧={r['n_results']} fast帧={r['n_fast_results']} "
                  f"西风出现={r['西风_count']} 北风出现={r['北风_count']}")
    (OUT / "fast_wind_1x.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote fast_wind_1x.json")


if __name__ == "__main__":
    main()
