# -*- coding: utf-8 -*-
"""C1：0~78s GPU 基线逐帧取证 + 错名裁图拼图（持重活锁运行）。"""
from __future__ import annotations
import contextlib, csv, json, math, os, statistics, sys, time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:/AI-Projects/mahjong_ai_v1")
OUT = ROOT / "outputs/handoff_1226/C_perception"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs/pkg_live"))

import cv2
import numpy as np
from PIL import Image, ImageDraw
from mahjong.glasses import load_ruleset_config
from mahjong.vision_auto import (get_vision_engine, _crop_region, _to_cls_tensor,
                                 _top3_probs, class_to_tile, CLS_ORDER)
import eval_dynamic_ab as E

LOCK = ROOT / "outputs/pkg_live/_rt_locks/heavy_eval.lockdir"
GT_FILE = ROOT / "outputs/pkg_annot/labels_v4.jsonl"
VIDEO = ROOT / "data/uploads/麻将素材1.mp4"
END = 78.0
STEP = 0.3
MATCH_PX = 45.0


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
        for f in LOCK.glob("*"):
            f.unlink()
        LOCK.rmdir()


def row_dict(r):
    return {
        "tile": str(r.get("tile") or ""), "conf": r.get("conf"),
        "det_tile": str(r.get("det_tile") or ""), "det_conf": r.get("det_conf"),
        "cls_tile": str(r.get("cls_tile") or ""), "cls_conf": r.get("cls_conf"),
        "class_top3": r.get("class_top3"), "cls_source": str(r.get("cls_source") or ""),
        "box": [round(float(v), 1) for v in (r.get("box") or [])[:4]],
        "zone": str(r.get("zone") or ""), "roi": str(r.get("roi") or ""),
        "tentative": bool(r.get("tentative")), "confirmed": bool(r.get("confirmed")),
        "source": str(r.get("source") or ""), "track_id": r.get("track_id"),
        "meld": bool(r.get("meld")), "claimed": bool(r.get("claimed")),
        "predeal": bool(r.get("predeal")), "quality": r.get("quality"),
        "sharpness": r.get("sharpness"), "det_id": r.get("det_id"),
    }


def match_pairs(rows, grows):
    used = set()
    pairs = []
    for gi, g in enumerate(grows):
        gx, gy = float(g["cx"]), float(g["cy"])
        bj, bd = None, MATCH_PX
        for j, r in enumerate(rows):
            if j in used or len(r["box"]) < 4:
                continue
            cx, cy = (r["box"][0] + r["box"][2]) / 2.0, (r["box"][1] + r["box"][3]) / 2.0
            d = math.hypot(cx - gx, cy - gy)
            if d <= bd:
                bj, bd = j, d
        if bj is not None:
            used.add(bj)
            pairs.append((gi, bj, round(bd, 1)))
    missed = [i for i in range(len(grows)) if i not in {p[0] for p in pairs}]
    fp = [j for j in range(len(rows)) if j not in used]
    return pairs, missed, fp


def main():
    os.environ["MAHJONG_ORT_EP"] = "auto"
    eng = get_vision_engine()
    assert eng.warmup(), eng.load_error
    providers_cls = eng._classifier.get_providers()
    providers_hand = eng._hand_detector.get_providers() if eng._hand_detector is not None else []
    det_sess = getattr(getattr(eng._detector, "predictor", None), "session", None)
    providers_det = det_sess.get_providers() if det_sess is not None and hasattr(det_sess, "get_providers") else []
    ov_cls = getattr(eng, "_ov_cls", None)
    meta = {
        "ep": "auto", "providers_cls_ort": providers_cls, "providers_det": providers_det,
        "providers_hand_yolo": providers_hand, "openvino_classifier_active": ov_cls is not None,
        "classifier_path": str(eng.classifier_path), "detector_path": str(eng.detector_path),
        "segment": [0.0, END], "step_s": STEP, "match_px": MATCH_PX,
    }
    print("PROVIDERS", json.dumps(meta, ensure_ascii=False), flush=True)

    rules = load_ruleset_config("hainan_mahjong")
    gt = defaultdict(list)
    for line in GT_FILE.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["t_ms"] / 1000.0 <= END:
            gt[int(r["t_ms"])].append(r)
    gt = dict(gt)

    times = sorted(set([round(i * STEP, 3) for i in range(int(END / STEP) + 1)]
                       + [k / 1000.0 for k in gt]))
    cap = cv2.VideoCapture(str(VIDEO))
    fps_v = cap.get(cv2.CAP_PROP_FPS)
    frames = {}
    timings = []
    for i, t in enumerate(times):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps_v)))
        ok, img = cap.read()
        if not ok:
            continue
        a = time.perf_counter()
        res = eng.analyze_frame(img, rules, fast=False, roi=True, cluster_duplicates=True)
        ms = (time.perf_counter() - a) * 1000.0
        timings.append(ms)
        rows = [row_dict(r) for r in (res.get("table") or [])]
        frames[round(t, 3)] = {"t": round(t, 3), "frame_idx": int(round(t * fps_v)),
                               "analyze_ms": round(ms, 1), "rows": rows,
                               "hand_tiles": [str(x) for x in (res.get("hand_tiles") or [])],
                               "img": img}
        if (i + 1) % 50 == 0:
            print(f"captured {i+1}/{len(times)} t={t:.1f}s mean={statistics.mean(timings):.0f}ms", flush=True)
    cap.release()

    def tstat(vals):
        s = sorted(vals)
        return {"n": len(s), "mean_ms": round(statistics.mean(s), 1),
                "median_ms": round(statistics.median(s), 1),
                "p95_ms": round(s[int(len(s) * 0.95)], 1), "max_ms": round(s[-1], 1)}

    # ---- 单帧准确率（精确 GT 时刻）----
    total = corr = matched = 0
    err_samples = []
    conf_all = Counter()
    miss_tiles = Counter()
    for k, grows in sorted(gt.items()):
        ft = round(k / 1000.0, 3)
        if ft not in frames:
            continue
        rows = frames[ft]["rows"]
        g = [x for x in grows if str(x.get("zone") or "") != "区域外"]
        pairs, missed, fp = match_pairs(rows, g)
        total += len(g); matched += len(pairs)
        for gi, bj, dist in pairs:
            gt_tile = str(g[gi]["tile"]); pred = rows[bj]
            if pred["tile"] == gt_tile:
                corr += 1
            else:
                conf_all[(gt_tile, pred["tile"])] += 1
                err_samples.append({
                    "t": ft, "gt_tile": gt_tile, "gt_box": [g[gi]["cx"], g[gi]["cy"]],
                    "dist": dist, "gt_zone": str(g[gi].get("zone") or ""),
                    "gt_orient": str(g[gi].get("orient") or ""),
                    "gt_occluded": str(g[gi].get("occluded") or ""),
                    "row": pred, "frame_idx": frames[ft]["frame_idx"],
                })
        for gi in missed:
            miss_tiles[str(g[gi]["tile"])] += 1

    single = {
        "gt": total, "matched": matched, "correct": corr, "missed": total - matched,
        "wrong": matched - corr, "fp_rows": sum(len(frames[round(k/1000.0,3)]["rows"]) - len(match_pairs(frames[round(k/1000.0,3)]["rows"], [x for x in grows if str(x.get("zone") or "")!="区域外"])[0]) for k, grows in gt.items() if round(k/1000.0,3) in frames),
        "all_acc": round(corr / max(1, total), 4),
        "recall45": round(matched / max(1, total), 4),
        "pair_top1": round(corr / max(1, matched), 4),
        "conf_top": conf_all.most_common(12), "miss_top": miss_tiles.most_common(10),
        "timing": tstat(timings),
    }

    # ---- 错名裁图拼图：原框上下文 + 实际 stretch 0/90/180 + Top1 ----
    crop_dir = OUT / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    per_rot = []
    for idx, s in enumerate(err_samples):
        fr = frames[s["t"]]["img"]
        b = s["row"]["box"]
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        pad = 12
        ctx = fr[max(0, y0 - pad):min(fr.shape[0], y1 + pad), max(0, x0 - pad):min(fr.shape[1], x1 + pad)]
        if ctx.size == 0:
            continue
        ctx_im = Image.fromarray(cv2.cvtColor(ctx, cv2.COLOR_BGR2RGB))
        rots = (0, 90, 180, 270)
        letters = []
        for ang in rots:
            c = _crop_region(fr, b, trim_x=0.06, pad_y=0.0, rot_k=ang // 90)
            if c is None:
                letters.append(None)
                continue
            letters.append(Image.fromarray(cv2.cvtColor(cv2.resize(c, (224, 224)), cv2.COLOR_BGR2RGB)))
            # 用真实模型输入张量推 Top1
        tensors = []
        for ang in rots:
            c = _crop_region(fr, b, trim_x=0.06, pad_y=0.0, rot_k=ang // 90)
            if c is not None:
                tensors.append(_to_cls_tensor(c, mode="stretch"))
        probs = eng._classify_tensors(tensors)
        top1 = []
        pi = 0
        for ang in rots:
            c = _crop_region(fr, b, trim_x=0.06, pad_y=0.0, rot_k=ang // 90)
            if c is None:
                top1.append({"angle": ang, "tile": "", "conf": 0.0})
                continue
            p = probs[pi]; pi += 1
            top1.append({"angle": ang, "tile": class_to_tile(CLS_ORDER[int(np.argmax(p))]),
                         "conf": round(float(p.max()), 3),
                         "top3": [(class_to_tile(CLS_ORDER[j]), round(float(p[j]), 3)) for j in np.argsort(p)[::-1][:3]]})
        s["rot_top1"] = top1
        s["idx"] = idx
        s["img_path"] = f"crops/err_{idx:03d}.jpg"
        # 拼图：5 列（上下文 + 4 方向），每格 160x160，下方文字
        cell = 160; bar = 34
        sheet = Image.new("RGB", (cell * 5, cell + bar), (25, 25, 25))
        d = ImageDraw.Draw(sheet)
        ctx_thumb = ctx_im.copy(); ctx_thumb.thumbnail((cell - 4, cell - 4))
        sheet.paste(ctx_thumb, (2, 2))
        for j, im in enumerate(letters):
            if im is not None:
                im = im.resize((cell - 4, cell - 4))
                sheet.paste(im, (cell * (j + 1) + 2, 2))
        title = f"#{idx:03d} t={s['t']:.1f} GT={s['gt_tile']} PRED={s['row']['tile']} det={s['row']['det_tile']} src={s['row']['cls_source']}"
        sub = "  ".join(f"{x['angle']}:{x['tile']} {x['conf']:.2f}" for x in top1)
        d.text((3, cell + 2), title[:108], fill=(255, 255, 160))
        d.text((3, cell + 17), sub[:108], fill=(150, 255, 190))
        sheet.save(crop_dir / f"err_{idx:03d}.jpg", quality=90)
        per_rot.append(s)

    # 每 12 个错例拼一张大图方便逐张看
    sheet_files = []
    cols, rows_n = 1, 12
    for start in range(0, len(per_rot), rows_n):
        chunk = per_rot[start:start + rows_n]
        w = cell * 5; h = cell + bar
        big = Image.new("RGB", (w, h * len(chunk)), (20, 20, 20))
        for i, s in enumerate(chunk):
            im = Image.open(crop_dir / f"err_{s['idx']:03d}.jpg")
            big.paste(im, (0, i * h))
        fp = crop_dir / f"sheet_{start // rows_n + 1:02d}.jpg"
        big.save(fp, quality=88)
        sheet_files.append(str(fp.relative_to(ROOT)))

    out = {"meta": meta, "single": single, "n_error_samples": len(err_samples),
           "error_samples": per_rot, "sheets": sheet_files}
    (OUT / "out/c1_errors.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    # 保存帧结果摘要（不含图像）
    with (OUT / "out/c1_frames.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "frame_idx", "analyze_ms", "n_rows", "rows"])
        for t, d in sorted(frames.items()):
            w.writerow([t, d["frame_idx"], d["analyze_ms"], len(d["rows"]),
                        json.dumps(d["rows"], ensure_ascii=False)])
    print("C1 DONE", json.dumps({k: single[k] for k in ("gt", "correct", "wrong", "missed", "all_acc", "pair_top1", "timing")}, ensure_ascii=False),
          "errors", len(err_samples), "sheets", sheet_files, flush=True)


if __name__ == "__main__":
    with heavy_lock("C_perc_c1_capture"):
        main()
