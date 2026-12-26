# -*- coding: utf-8 -*-
"""C1 补充：长期错名轨迹（账本删除主因）裁图取证。"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(r"D:/AI-Projects/mahjong_ai_v1")
OUT = ROOT / "outputs/handoff_1226/C_perception"
sys.path.insert(0, str(ROOT))
from mahjong.vision_auto import (get_vision_engine, _crop_region, _to_cls_tensor,
                                 class_to_tile, CLS_ORDER)
from mahjong.glasses import load_ruleset_config

os.environ["MAHJONG_ORT_EP"] = "auto"
CASES = [
    ("tid17_1tong_dice", 61.09, [791.6, 360.6, 971.2, 434.1], "GT=北风/9万", "1筒", "probe_t78 29次删除, det_conf=0.122"),
    ("tid69_baiban_ghost", 74.759, [849.4, 339.5, 914.0, 364.4], "GT=9万", "白板", "probe_t78 3次删除, det_conf=0.108"),
    ("tid10_1tong_ghost", 69.16, [1093.5, 298.2, 1189.7, 425.9], "GT=1条", "1筒", "probe_t78 1次删除, det_conf=0.466"),
]

def main():
    eng = get_vision_engine(); assert eng.warmup(), eng.load_error
    rules = load_ruleset_config("hainan_mahjong")
    cap = cv2.VideoCapture(str(ROOT / "data/uploads/麻将素材1.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cell, bar = 160, 46
    sheet = Image.new("RGB", (cell * 5, (cell + bar) * len(CASES)), (25, 25, 25))
    rows_out = []
    for idx, (name, t, box, gt, pred, note) in enumerate(CASES):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, fr = cap.read()
        if not ok:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        pad = 12
        ctx = fr[max(0, y0-pad):min(fr.shape[0], y1+pad), max(0, x0-pad):min(fr.shape[1], x1+pad)]
        ctx_im = Image.fromarray(cv2.cvtColor(ctx, cv2.COLOR_BGR2RGB))
        ctx_im.thumbnail((cell-4, cell-4))
        sheet.paste(ctx_im, (2, idx*(cell+bar)+2))
        rots = (0, 90, 180, 270)
        tensors = []
        for ang in rots:
            c = _crop_region(fr, box, trim_x=0.06, pad_y=0.0, rot_k=ang // 90)
            if c is not None:
                tensors.append(_to_cls_tensor(c, mode="stretch"))
        probs = eng._classify_tensors(tensors)
        top1 = []
        pi = 0
        for ang in rots:
            c = _crop_region(fr, box, trim_x=0.06, pad_y=0.0, rot_k=ang // 90)
            if c is None:
                top1.append({"angle": ang, "tile": "", "conf": 0.0})
                continue
            p = probs[pi]; pi += 1
            top1.append({"angle": ang, "tile": class_to_tile(CLS_ORDER[int(np.argmax(p))]), "conf": round(float(p.max()), 3)})
            im = Image.fromarray(cv2.cvtColor(cv2.resize(c, (224, 224)), cv2.COLOR_BGR2RGB)).resize((cell-4, cell-4))
            sheet.paste(im, (cell*(pi)+2, idx*(cell+bar)+2))
        d = ImageDraw.Draw(sheet)
        y = idx*(cell+bar)+cell+2
        d.text((3, y), f"{name} t={t} {gt} pred={pred} | {note}", fill=(255,255,160))
        d.text((3, y+18), "  ".join(f"{x['angle']}:{x['tile']} {x['conf']:.2f}" for x in top1), fill=(150,255,190))
        rows_out.append({"name": name, "t": t, "box": box, "gt": gt, "pred": pred, "note": note, "rot_top1": top1})
    cap.release()
    fp = OUT / "crops/chronic_tracks_sheet.jpg"
    sheet.save(fp, quality=90)
    (OUT / "out/c1_chronic.json").write_text(json.dumps(rows_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", fp)

if __name__ == "__main__":
    main()
