# -*- coding: utf-8 -*-
"""分类器微调实验：特征提取（现有 ONNX 分类器倒数第二层 1024 维）。

只读 labels / dump / frames；只写本目录（features.npz、rows.csv）。
特征模型（多暴露一个 /net/Flatten_output_0 输出）写到系统临时目录，不落仓库。

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_finetune/build_features.py
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVAL = ROOT / "outputs" / "eval_bench"
LABELS = EVAL / "labels.jsonl"
DUMP = EVAL / "dump" / "labeled_recovery_off-500_-250_0_250_500.jsonl"
FRAMES = EVAL / "frames"
CLS_MODEL = ROOT / "models" / "mahjong-cls-ed-s-224.onnx"
FEAT_NAME = "/net/Flatten_output_0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EVAL))

import score as score_mod  # noqa: E402
from mahjong.vision_auto import (  # noqa: E402
    CLS_ORDER, _crop_region, _to_cls_tensor, class_to_tile,
)

TILE_CLASSES = [class_to_tile(c) or "" for c in CLS_ORDER]
JITTER_DEG = (-15.0, 0.0, 15.0)


def imread_u(p: Path):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def load_jsonl(p: Path):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def feat_session() -> ort.InferenceSession:
    tmp = Path(tempfile.gettempdir()) / "_mahjong_cls_feat.onnx"
    if not tmp.exists():
        m = onnx.load(str(CLS_MODEL))
        m.graph.output.append(onnx.helper.make_tensor_value_info(FEAT_NAME, onnx.TensorProto.FLOAT, None))
        onnx.save(m, str(tmp))
    return ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])


def warp_angle(crop: np.ndarray, deg: float) -> np.ndarray:
    if abs(deg) < 1e-3:
        return crop
    h, w = crop.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 1.0)
    return cv2.warpAffine(crop, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main():
    labels = load_jsonl(LABELS)
    all_frames = load_jsonl(DUMP)
    frames = [f for f in all_frames if str(f.get("offset_ms")) in ("0", "0.0")]
    frames.sort(key=lambda x: str(x["frame"]))
    preds, meta = [], []
    for fr in frames:
        f = str(fr["frame"])
        for kind in ("table", "hand"):
            for row in fr.get(kind, []):
                b = row.get("box") or [0, 0, 0, 0]
                preds.append({"frame": f, "tile_pred": str(row.get("tile") or ""),
                              "cx": (b[0] + b[2]) / 2, "cy": (b[1] + b[3]) / 2})
                meta.append((kind, row))
    matched, missed, _ = score_mod.match_labels_preds(labels, preds)
    pred_by_label = {li: pj for li, pj, _ in matched}

    med = {}
    for fr in frames:
        f = str(fr["frame"])
        for kind in ("table", "hand"):
            wh = [(r["box"][2] - r["box"][0], r["box"][3] - r["box"][1])
                  for r in fr.get(kind, []) if r.get("box")]
            med[(f, kind)] = (statistics.median([w for w, _ in wh]) if wh else None,
                              statistics.median([h for _, h in wh]) if wh else None)

    # 帧级 4 折：按 (t_ms, frame) 排序，fold = i % 4
    uniq = sorted({(str(fr["frame"]), fr.get("t_ms", 0)) for fr in frames}, key=lambda x: (x[1], x[0]))
    fold_of = {f: i % 4 for i, (f, _) in enumerate(uniq)}

    sess = feat_session()
    frame_cache = {}
    rows = []
    feats, probs_all, var_meta = [], [], []
    for li, lab in enumerate(labels):
        f = str(lab["frame"])
        if f not in frame_cache:
            frame_cache[f] = imread_u(FRAMES / f)
        img = frame_cache[f]
        pj = pred_by_label.get(li)
        kind, row = meta[pj] if pj is not None else (None, None)
        row = row or {}
        if row.get("box") and len(row["box"]) == 4:
            box = [float(v) for v in row["box"]]
            source = kind
        else:
            gkind = "hand" if "手牌" in str(lab.get("zone") or "") else "table"
            mw, mh = med.get((f, gkind), (None, None))
            if mw is None:
                mw, mh = med.get((f, "table"), (110.0, 50.0))
            mw, mh = mw or 110.0, mh or 50.0
            box = [float(lab["cx"]) - mw / 2, float(lab["cy"]) - mh / 2,
                   float(lab["cx"]) + mw / 2, float(lab["cy"]) + mh / 2]
            source = "est"
            kind = gkind
        tile = str(lab.get("tile") or "")
        rows.append({
            "li": li, "frame": f, "t_ms": lab.get("t_ms"), "tile": tile,
            "orient": str(lab.get("orient") or ""), "zone": str(lab.get("zone") or ""),
            "kind": kind, "source": source, "fold": fold_of.get(f, 0),
            "cx": lab.get("cx"), "cy": lab.get("cy"),
        })

        # 生产同款裁剪（取原始裁剪，旋转/抖动在裁剪图上做）
        base = _crop_region(img, box, trim_x=(0.06 if kind == "table" else 0.0),
                            pad_y=(0.0 if kind == "table" else 0.04), rot_k=0)
        if base is None:
            base = np.zeros((16, 16, 3), dtype=np.uint8)
        rots = (0, 90, 180, 270) if kind == "table" else (0, 180)
        mode = "stretch" if kind == "table" else "letter"
        ts, vm = [], []
        for rot in rots:
            c = np.ascontiguousarray(np.rot90(base, rot // 90))
            for deg in JITTER_DEG:
                ts.append(_to_cls_tensor(warp_angle(c, deg), mode=mode))
                vm.append((rot, deg))
        batch = np.stack(ts).astype(np.float32)
        out = sess.run(None, {"image": batch})
        p = np.asarray(out[0], dtype=np.float32)
        ft = np.asarray(out[1], dtype=np.float32)
        for j, (rot, deg) in enumerate(vm):
            var_meta.append((li, rot, deg))
        feats.append(ft)
        probs_all.append(p)
        if (li + 1) % 50 == 0:
            print("feat", li + 1, flush=True)

    F = np.concatenate(feats, axis=0)
    P = np.concatenate(probs_all, axis=0)
    VM = np.asarray(var_meta, dtype=np.int32)
    np.savez_compressed(HERE / "features.npz", F=F, P=P, VM=VM)
    with open(HERE / "rows.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved", F.shape, P.shape, "rows", len(rows))


if __name__ == "__main__":
    main()
