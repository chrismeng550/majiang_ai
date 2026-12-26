# -*- coding: utf-8 -*-
"""C3 单帧精确 GT 时刻 A/B（使用 c3_ab 已缓存的帧），持锁运行。"""
from __future__ import annotations
import json, os, sys, time, statistics
from pathlib import Path
ROOT = Path(r"D:/AI-Projects/mahjong_ai_v1")
OUT = ROOT / "outputs/handoff_1226/C_perception"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "outputs/pkg_live"))
import cv2
from mahjong.glasses import load_ruleset_config
from mahjong.vision_auto import get_vision_engine
import dead_ledger_eval_lib as L
from scripts_helper import heavy_lock  # noqa

os.environ["MAHJONG_ORT_EP"] = "auto"
FRAME_DIR = OUT / "cache_frames"


def pair_stats(rows, grows):
    used = set(); pairs = []
    for gi, g in enumerate(grows):
        gx, gy = float(g["cx"]), float(g["cy"])
        bj, bd = None, 45.0
        for j, r in enumerate(rows):
            if j in used or len(r.get("box") or []) < 4:
                continue
            b = r["box"]
            d = (((b[0]+b[2])/2.0-gx)**2 + ((b[1]+b[3])/2.0-gy)**2)**0.5
            if d <= bd: bj, bd = j, d
        if bj is not None:
            used.add(bj); pairs.append((gi, bj))
    ok = {(gi, str(grows[gi]["tile"])) for gi, bj in pairs
          if str(rows[bj].get("tile") or "") == str(grows[gi]["tile"])}
    return pairs, ok, len(rows) - len(used)


def main():
    eng = get_vision_engine(); assert eng.warmup(), eng.load_error
    rules = load_ruleset_config("hainan_mahjong")
    gt = L.gt_snapshots()
    times = sorted(round(k, 3) for k in gt if 40.0 <= k <= 100.0)
    cap = cv2.VideoCapture(str(ROOT / "data/uploads/麻将素材1.mp4"))
    fps_v = cap.get(cv2.CAP_PROP_FPS)
    imgs = {}
    for t in times:
        fp = FRAME_DIR / f"f_{t:08.3f}.jpg"
        im = cv2.imread(str(fp)) if fp.exists() else None
        if im is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps_v)))
            ok, im = cap.read()
            if ok:
                cv2.imwrite(str(fp), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if im is not None:
            imgs[t] = im
    cap.release()
    variants = [("baseline", {}), ("rot4_gate", {"MAHJONG_PERC_ROT4_GATE": "1"}),
                ("fast1_gate", {"MAHJONG_PERC_FAST1_GATE": "1"}),
                ("both", {"MAHJONG_PERC_ROT4_GATE": "1", "MAHJONG_PERC_FAST1_GATE": "1"})]
    base_ok = set(); out = {}
    for vname, env in variants:
        for k, v in env.items(): os.environ[k] = v
        for k in ("MAHJONG_PERC_ROT4_GATE", "MAHJONG_PERC_FAST1_GATE"):
            if k not in env: os.environ.pop(k, None)
        gt_n = corr = matched = fp = 0; ok_all = set(); errs = []; ms = []
        for t, img in sorted(imgs.items()):
            a = time.perf_counter()
            res = eng.analyze_frame(img, rules, fast=False, roi=True, cluster_duplicates=True)
            ms.append((time.perf_counter() - a) * 1000.0)
            rows = res.get("table") or []
            grows = [g for g in gt[t] if str(g.get("zone") or "") != "区域外"]
            pairs, ok, f = pair_stats(rows, grows)
            gt_n += len(grows); matched += len(pairs); corr += len(ok); fp += f
            ok_all |= ok
            for gi, bj in pairs:
                if (gi, grows[gi]["tile"]) not in ok:
                    errs.append({"t": t, "gt": grows[gi]["tile"], "pred": rows[bj].get("tile"),
                                 "det": rows[bj].get("det_tile"), "src": rows[bj].get("cls_source")})
        fixed = len(ok_all - base_ok) if vname != "baseline" else 0
        broken = len(base_ok - ok_all) if vname != "baseline" else 0
        if vname == "baseline": base_ok = set(ok_all)
        out[vname] = {"gt": gt_n, "matched": matched, "correct": corr, "fp": fp,
                      "all_acc": round(corr/max(1,gt_n),4), "recall45": round(matched/max(1,gt_n),4),
                      "pair_top1": round(corr/max(1,matched),4), "fixed": fixed, "broken": broken,
                      "mean_ms": round(statistics.mean(ms),1), "wrong": errs}
        print(vname, json.dumps({k: out[vname][k] for k in ("gt","correct","wrong","fp","all_acc","recall45","pair_top1","fixed","broken","mean_ms")}, ensure_ascii=False), flush=True)
    (OUT / "out/c3_single.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    with heavy_lock("C_perc_c3_single"):
        main()
