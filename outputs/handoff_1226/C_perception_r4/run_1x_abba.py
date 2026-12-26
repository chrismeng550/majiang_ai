# -*- coding: utf-8 -*-
"""Task A：1x 真实 _auto_worker 回放 + ABBA，核对默认项（白板抑制 / 手牌顺序）与账本 correct/更新率。
用法：python run_1x_abba.py  （GPU，需 safe_lock；机器需空闲以免污染时序）"""
from __future__ import annotations
import os, sys, json, time, threading, tempfile, shutil
from pathlib import Path
ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "mahjong")); sys.path.insert(0, str(ROOT / "outputs/handoff_1226"))
OUT = ROOT / "outputs/handoff_1226/C_perception_r4"
from safe_lock import safe_lock  # noqa
LABELS = ROOT / "outputs/pkg_annot/labels_v4.jsonl"
VIDEO = ROOT / "data/uploads/麻将素材1.mp4"
SEG = (40.0, 70.0)
MATCH_PX = 45.0
TABLE_ZONES = ("中间出牌区", "上家副露带", "下家副露带", "我副露带")


class _StubDoc:
    setup = {"dealer": "我"}
    def __init__(self, rules): self._rules = rules
    def effective_rules(self): return self._rules


def load_gt_snaps():
    gt = [json.loads(l) for l in LABELS.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    by = {}
    for r in gt:
        by.setdefault(round(float(r["t_ms"])/1000.0, 2), []).append(r)
    snaps = {}
    for t, rs in by.items():
        if not SEG[0]-1 <= t <= SEG[1]+1: continue
        riv = [r for r in rs if str(r.get("zone")) in TABLE_ZONES and str(r.get("tile")) not in ("", "未知")]
        if riv: snaps[t] = riv
    return snaps


def run_once(white_fix):
    os.environ["MAHJONG_WHITE_FIX"] = "1" if white_fix else "0"
    from mahjong.glasses import load_ruleset_config, build_glasses_view
    from mahjong.live_server import LiveSessionRecord, _auto_worker
    from mahjong.vision_auto import get_vision_engine
    rules = load_ruleset_config("hainan_mahjong")
    eng = get_vision_engine()
    if not eng.warmup(): raise SystemExit(eng.load_error)
    ld = tempfile.mkdtemp(prefix="r4_1x_")
    rec = LiveSessionRecord(session_id="r4", video_path=str(VIDEO), start_time=SEG[0], end_time=SEG[1],
                            doc=_StubDoc(rules), mode="doc", video_name=VIDEO.name, analysis=None)
    rec.learning_dir = ld; rec.target_t = SEG[0]; rec.auto_enabled = True
    w = threading.Thread(target=_auto_worker, args=(rec,), daemon=True); w.start()
    tw = time.monotonic()
    while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic()-tw < 120:
        time.sleep(0.1)
    wall0 = time.monotonic(); stop = threading.Event(); snaps = load_gt_snaps()
    seen = set(); n_results = 0
    # 记录：55s 附近未归属是否含白板/西风；60s 附近西风位置牌名；账本 correct 计数（GT 快照对齐）
    log = {"t55": [], "t60": [], "correct_snap": 0, "gt_snap_total": 0, "snap_n": 0, "hand_order_examples": []}

    def clock():
        while not stop.is_set():
            ct = SEG[0] + (time.monotonic()-wall0)
            if ct >= SEG[1]: rec.target_t = SEG[1]; break
            rec.target_t = ct; time.sleep(0.05)

    def sampler():
        nonlocal n_results
        while not stop.is_set():
            with rec.auto_lock:
                res = rec.auto_result
                if isinstance(res, dict) and res.get("t") is not None:
                    rt = round(float(res["t"]), 2)
                    if rt not in seen:
                        seen.add(rt); n_results += 1
                        hist = [x for x in (res.get("table_history") or []) if isinstance(x, dict)]
                        names = [str(x.get("tile")) for x in hist if str(x.get("tile") or "") not in ("", "?")]
                        # 未归属（走 view 构建）
                        try:
                            view = build_glasses_view(rec.doc, rules, {}, [], rt, rec.meta() if hasattr(rec,'meta') else {}, auto_result=res, owner_enabled=False)
                            un = (view.get("rivers") or {}).get("未归属") or {}
                            un_names = [x.get("tile") for x in (un.get("ordered") or [])]
                        except Exception:
                            un_names = names
                        if 54.0 <= rt <= 56.3:
                            log["t55"].append({"t": rt, "unowned": un_names, "白板": "白板" in un_names, "西风": "西风" in un_names})
                        if 58.6 <= rt <= 61.0:
                            log["t60"].append({"t": rt, "unowned": un_names, "西风": "西风" in un_names, "北风": "北风" in un_names})
                        # 手牌顺序（画面 x 序 vs 展示序）
                        hand = [x for x in (res.get("hand") or []) if isinstance(x, dict) and x.get("box")]
                        if hand and len(log["hand_order_examples"]) < 3:
                            disp = [str(x.get("tile")) for x in hand]
                            xsorted = [str(x.get("tile")) for x in sorted(hand, key=lambda x: (x["box"][0]+x["box"][2])/2)]
                            log["hand_order_examples"].append({"t": rt, "det_order": disp, "left_to_right": xsorted})
                        # 账本 correct 对齐 GT 快照
                        near = [t for t in snaps if abs(t-rt) <= 0.45]
                        if near:
                            tm = min(near, key=lambda x: abs(x-rt))
                            glist = snaps[tm]
                            used = set(); corr = 0
                            for x in hist:
                                b = x.get("box") or []
                                if len(b) < 4 or str(x.get("tile") or "") in ("", "?"): continue
                                cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
                                bj, bd = None, MATCH_PX
                                for j, g in enumerate(glist):
                                    if j in used: continue
                                    dd = ((float(g["cx"])-cx)**2+(float(g["cy"])-cy)**2)**0.5
                                    if dd <= bd: bd, bj = dd, j
                                if bj is not None:
                                    used.add(bj)
                                    if str(glist[bj]["tile"]) == str(x.get("tile")): corr += 1
                            log["correct_snap"] += corr; log["gt_snap_total"] += len(glist); log["snap_n"] += 1
            time.sleep(0.2)

    tc = threading.Thread(target=clock, daemon=True); ts = threading.Thread(target=sampler, daemon=True)
    tc.start(); ts.start(); tc.join(timeout=(SEG[1]-SEG[0])+20); time.sleep(1.0)
    stop.set(); ts.join(timeout=3); rec.auto_stop.set(); w.join(timeout=10)
    shutil.rmtree(ld, ignore_errors=True)
    dur = SEG[1]-SEG[0]
    return {"white_fix": white_fix, "n_results": n_results, "fps": round(n_results/dur, 3),
            "ledger_update_rate_per_s": round(n_results/dur, 3),
            "correct_total": log["correct_snap"], "gt_total": log["gt_snap_total"],
            "ledger_correct_rate": round(log["correct_snap"]/max(1, log["gt_snap_total"]), 4),
            "snap_n": log["snap_n"],
            "t55_白板_any": any(x["白板"] for x in log["t55"]),
            "t55_西风_any": any(x["西风"] for x in log["t55"]),
            "t55_samples": log["t55"][:6],
            "t60_西风_any": any(x["西风"] for x in log["t60"]),
            "t60_北风_any": any(x["北风"] for x in log["t60"]),
            "hand_order_examples": log["hand_order_examples"]}


def main():
    out = {"seg": list(SEG), "providers": None, "runs": []}
    with safe_lock("C_perc_r4_1x", 1800):
        from mahjong.vision_auto import get_vision_engine
        eng = get_vision_engine(); eng.warmup(); out["providers"] = list(eng._classifier.get_providers())
        for white in (True, False, False, True):   # ABBA
            r = run_once(white)
            out["runs"].append(r)
            print(f"white_fix={r['white_fix']}: fps={r['fps']} 账本correct={r['ledger_correct_rate']} "
                  f"55s白板={r['t55_白板_any']} 55s西风={r['t55_西风_any']} 60s西风={r['t60_西风_any']} 60s北风={r['t60_北风_any']}")
    (OUT / "abba_1x.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("providers:", out["providers"])
    print("hand order sample:", json.dumps(out["runs"][0]["hand_order_examples"], ensure_ascii=False)[:400])
    print("wrote abba_1x.json")


if __name__ == "__main__":
    main()
