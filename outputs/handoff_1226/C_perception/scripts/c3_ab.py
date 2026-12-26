# -*- coding: utf-8 -*-
"""C3：同口径 A/B（单帧 40-100s + 账本稠密/稀疏双口径），持重活锁运行。"""
from __future__ import annotations
import contextlib, hashlib, json, os, statistics, sys, time
from collections import Counter
from pathlib import Path

ROOT = Path(r"D:/AI-Projects/mahjong_ai_v1")
OUT = ROOT / "outputs/handoff_1226/C_perception"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs/pkg_live"))

import cv2
import numpy as np
from mahjong.glasses import load_ruleset_config
from mahjong.table_memory import estimate_motion
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import get_vision_engine, _box_in_known
import eval_dynamic_ab as E
import dead_ledger_eval_lib as L

LOCK = ROOT / "outputs/pkg_live/_rt_locks/heavy_eval.lockdir"
VIDEO = ROOT / "data/uploads/麻将素材1.mp4"
FRAME_DIR = OUT / "cache_frames"
MATCH_PX = 45.0
SEG = (40.0, 100.0)


@contextlib.contextmanager
def heavy_lock(role: str, timeout_s: float = 3600):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            os.mkdir(LOCK)
            (LOCK / "owner.json").write_text(
                json.dumps({"role": role, "pid": os.getpid(), "t0": t0}, ensure_ascii=False), encoding="utf-8")
            break
        except FileExistsError:
            owner = json.loads((LOCK / "owner.json").read_text(encoding="utf-8")) if (LOCK / "owner.json").exists() else {}
            print("waiting lock held by", owner, flush=True)
            if time.time() - t0 > timeout_s:
                raise TimeoutError("lock timeout")
            time.sleep(5)
    try:
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            for f in LOCK.glob("*"):
                f.unlink()
            LOCK.rmdir()


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ensure_frames(times):
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    for t in sorted(set(round(x, 3) for x in times)):
        fp = FRAME_DIR / f"f_{t:08.3f}.jpg"
        if fp.exists():
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, img = cap.read()
        if ok:
            cv2.imwrite(str(fp), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cap.release()


def pair_stats(rows, grows):
    used = set(); pairs = []
    for gi, g in enumerate(grows):
        gx, gy = float(g["cx"]), float(g["cy"])
        bj, bd = None, MATCH_PX
        for j, r in enumerate(rows):
            if j in used or len(r.get("box") or []) < 4:
                continue
            b = r["box"]
            d = ((b[0] + b[2]) / 2.0 - gx) ** 2 + ((b[1] + b[3]) / 2.0 - gy) ** 2
            d = d ** 0.5
            if d <= bd:
                bj, bd = j, d
        if bj is not None:
            used.add(bj)
            pairs.append((gi, bj))
    ok = {(gi, str(grows[gi]["tile"])) for gi, bj in pairs if str(rows[bj].get("tile") or "") == str(grows[gi]["tile"])}
    fp = len(rows) - len(used)
    return pairs, ok, fp


def main():
    os.environ["MAHJONG_ORT_EP"] = "auto"
    eng = get_vision_engine()
    assert eng.warmup(), eng.load_error
    rules = load_ruleset_config("hainan_mahjong")
    gt = L.gt_snapshots()
    dense = [round(40.0 + i * 0.3, 3) for i in range(201)]
    sparse = [round(40.0 + i * 0.9, 3) for i in range(67)]
    gt_times = sorted(round(k / 1000.0, 3) for k in gt if SEG[0] - 0.45 <= k / 1000.0 <= SEG[1] + 0.45)
    ensure_frames(dense + sparse + gt_times)
    img_cache = {}
    def get_img(t):
        if t not in img_cache:
            img_cache[t] = cv2.imread(str(FRAME_DIR / f"f_{t:08.3f}.jpg"))
        return img_cache[t]

    # 预先算 dense/sparse 的 motion（与 dead_ledger_eval_lib.baseline_frames 同法）
    motions = {}
    for name, ts in (("dense", dense), ("sparse", sparse)):
        prev = None
        for t in ts:
            img = get_img(t)
            gray = cv2.cvtColor(cv2.resize(img, (640, max(1, int(round(img.shape[0] * 640.0 / img.shape[1]))))), cv2.COLOR_BGR2GRAY)
            m = None
            if prev is not None:
                with contextlib.suppress(Exception):
                    m = estimate_motion(prev, gray, orig_size=(img.shape[1], img.shape[0]))
            motions[(name, t)] = m
            prev = gray

    variants = [
        ("baseline", {}),
        ("rot4_gate", {"MAHJONG_PERC_ROT4_GATE": "1"}),
        ("fast1_gate", {"MAHJONG_PERC_FAST1_GATE": "1"}),
        ("both", {"MAHJONG_PERC_ROT4_GATE": "1", "MAHJONG_PERC_FAST1_GATE": "1"}),
    ]
    base_ok = set()
    results = {}
    for vname, env in variants:
        for k, v in env.items():
            os.environ[k] = v
        for k in ("MAHJONG_PERC_ROT4_GATE", "MAHJONG_PERC_FAST1_GATE"):
            if k not in env:
                os.environ.pop(k, None)
        t0 = time.perf_counter()
        times_ms = []
        # 1) 单帧 GT 精确时刻
        single = {}
        gt_ok = set()
        for t in gt_times:
            k = int(round(t * 1000))
            grows = [g for g in gt.get(k, []) if str(g.get("zone") or "") != "区域外"]
            if not grows:
                continue
            a = time.perf_counter()
            res = eng.analyze_frame(get_img(t), rules, fast=False, roi=True, cluster_duplicates=True)
            times_ms.append((time.perf_counter() - a) * 1000.0)
            rows = res.get("table") or []
            pairs, ok, fp = pair_stats(rows, grows)
            single[k] = {"gt": len(grows), "pred": len(rows), "matched": len(pairs),
                         "correct": len(ok), "fp": fp, "wrong_pairs": [(grows[gi]["tile"], rows[bj]["tile"]) for gi, bj in pairs if (gi, grows[gi]["tile"]) not in ok]}
            gt_ok |= ok
        gt_total = sum(v["gt"] for v in single.values())
        gt_corr = sum(v["correct"] for v in single.values())
        gt_matched = sum(v["matched"] for v in single.values())
        gt_fp = sum(v["fp"] for v in single.values())
        fixed = len(gt_ok - base_ok) if vname != "baseline" else 0
        broken = len(base_ok - gt_ok) if vname != "baseline" else 0
        if vname == "baseline":
            base_ok = set(gt_ok)

        # 2) 账本稠密/稀疏双口径（与 baseline_frames 同开关口径）
        ledger = {}
        for name, ts in (("dense", dense), ("sparse", sparse)):
            mem = E.make_memory(
                row_box_mode="current", refresh_moved=True, strong_refresh=True,
                strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
            )
            frames = []
            for t in ts:
                a = time.perf_counter()
                res = eng.analyze_frame(get_img(t), rules, fast=False, roi=True, cluster_duplicates=True)
                times_ms.append((time.perf_counter() - a) * 1000.0)
                rows = res.get("table") or []
                hand = res.get("hand_tiles") or []
                motion = motions[(name, t)]
                ids = mem.pick_recheck_ids(t, 4)
                known = mem.locked_boxes(motion, exclude_ids=ids)
                rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
                mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
                h = mem.history_rows()
                all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
                h = L._drop_stale_occluded_history(h, all_tr, max_misses=8)
                h = L._filter_hand_band_history(h, [], 1920, 1080)
                rr = [{"tile": str(r.get("tile") or ""), "box": list(r["box"]), "track_id": r.get("track_id")}
                      for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
                frames.append((float(t), L.filter_output_rows(rr)))
            ledger[name] = L.eval_frames(frames, SEG)

        s = sorted(times_ms)
        results[vname] = {
            "env": env,
            "single": {"gt": gt_total, "matched": gt_matched, "correct": gt_corr, "fp": gt_fp,
                       "all_acc": round(gt_corr / max(1, gt_total), 4),
                       "recall45": round(gt_matched / max(1, gt_total), 4),
                       "pair_top1": round(gt_corr / max(1, gt_matched), 4),
                       "fixed": fixed, "broken": broken},
            "ledger": ledger,
            "timing_ms": {"n": len(s), "mean": round(statistics.mean(s), 1),
                          "median": round(statistics.median(s), 1),
                          "p95": round(s[int(len(s) * 0.95)], 1), "max": round(s[-1], 1)},
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        print(vname, json.dumps({"single": results[vname]["single"],
                                 "dense": {k: ledger["dense"][k] for k in ("precision", "recall", "top1")},
                                 "sparse": {k: ledger["sparse"][k] for k in ("precision", "recall", "top1")},
                                 "mean_ms": results[vname]["timing_ms"]["mean"]}, ensure_ascii=False), flush=True)

    ref = {}
    for name, cname in (("dense", "cache_dyn_40_100_s3_v5.pkl"), ("sparse", "cache_dyn_40_100_v5.pkl")):
        r = L.eval_frames(L.baseline_frames(cname), SEG)
        ref[name] = {k: r[k] for k in ("precision", "recall", "top1", "correct", "gt_rows", "pred_rows")}
    meta = {
        "providers_cls": eng._classifier.get_providers(),
        "table_memory_sha256": sha256(ROOT / "mahjong/table_memory.py"),
        "vision_auto_sha256": sha256(ROOT / "mahjong/vision_auto.py"),
        "gt_file": str(ROOT / "outputs/pkg_annot/labels_v4.jsonl"),
        "seg": list(SEG), "match_px": MATCH_PX,
        "v5_cache_reference": ref,
    }
    (OUT / "out/c3_ab.json").write_text(json.dumps({"meta": meta, "variants": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("C3 DONE", json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    with heavy_lock("C_perc_c3_ab"):
        main()
