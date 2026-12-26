# -*- coding: utf-8 -*-
"""构建"是否牌面"数据集 v2（修正版，避免合成框泄漏）：
正样本 = 稠密缓存里与 GT 桌面/副露牌 45px 匹配的检测框（真实牌框、真实行特征）；
负样本 = ①稠密缓存里在 GT 覆盖时刻不与任何 GT 匹配的框（伪负，含噪声）②学习库 table_hide 非牌裁剪。
特征 = 行字段直接可复算的 5 个手工特征（face_fraction, aspect, sharpness, brightness, contrast），
与运行时 analyze_frame 产出的行完全一致（不再用合成框、不再用会稀释的 34 维 softmax）。
按时间分 2 折防泄漏。纯 CPU（缓存行已含特征），不需 GPU/锁。"""
from __future__ import annotations
import sys, json, pickle, sqlite3
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1"); sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "mahjong"))
OUT = ROOT / "outputs" / "handoff_1226" / "C_perception_r2"
LABELS = ROOT / "outputs/pkg_annot/labels_v4.jsonl"
CACHE = ROOT / "outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl"
DB = ROOT / "data/learning/corrections.db"
T_LO, T_HI = 40.0, 100.0
FOLD_SPLIT = 72.0
MATCH_PX = 45.0
TABLE_ZONES = ("中间出牌区", "上家副露带", "下家副露带", "我副露带")


def feats_from_row(row):
    box = row.get("box") or []
    if len(box) < 4:
        return None
    bw = max(1.0, float(box[2]) - float(box[0])); bh = max(1.0, float(box[3]) - float(box[1]))
    return np.array([
        float(row.get("face_score") or 0.0),
        bw / bh,
        float(row.get("sharpness") or 0.0) / 1000.0,
        float(row.get("brightness") or 0.0) / 255.0,
        float(row.get("contrast") or 0.0) / 255.0,
    ], np.float32)


def main():
    import cv2
    from vision_auto import tile_face_fraction, _crop_quality

    gt = [json.loads(l) for l in LABELS.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    gt_table: dict[float, list] = {}
    for r in gt:
        t = round(float(r["t_ms"]) / 1000.0, 2)
        if str(r.get("zone")) in TABLE_ZONES and str(r.get("tile")) not in ("", "未知", "None"):
            gt_table.setdefault(t, []).append(r)
    gt_times = sorted(gt_table.keys())

    with open(CACHE, "rb") as f:
        cache = pickle.load(f)

    X, y, fold, meta = [], [], [], []
    n_pos = n_neg = 0
    for fr in cache:
        t = round(float(fr["t"]), 2)
        if not (T_LO <= t <= T_HI):
            continue
        near = [tt for tt in gt_times if abs(tt - t) <= 0.6]
        if not near:
            continue  # 无 GT 覆盖，无法判定真假，丢弃避免污染
        tm = min(near, key=lambda x: abs(x - t))
        gtrs = gt_table[tm]
        for r in fr.get("rows") or []:
            box = r.get("box") or []
            if len(box) < 4:
                continue
            f = feats_from_row(r)
            if f is None:
                continue
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            matched = any((float(g["cx"]) - cx) ** 2 + (float(g["cy"]) - cy) ** 2 <= MATCH_PX ** 2
                          for g in gtrs)
            if matched:
                lab = 1; src = "gt_match"; n_pos += 1
            else:
                lab = 0; src = "pseudo"; n_neg += 1
            X.append(f); y.append(lab); fold.append(0 if t < FOLD_SPLIT else 1)
            meta.append({"t": t, "src": src, "label": lab})

    # 学习库确证非牌（负样本），从裁剪图复算同一套特征
    conn = sqlite3.connect(str(DB)); conn.row_factory = sqlite3.Row
    n_learn = 0
    for r in conn.execute("SELECT t, crop_path FROM corrections WHERE kind='table_hide' AND crop_path<>''"):
        cp = Path(r["crop_path"])
        if not cp.exists():
            continue
        buf = np.fromfile(str(cp), dtype=np.uint8)
        crop = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
        if crop is None or crop.size == 0:
            continue
        h, w = crop.shape[:2]; box = [0, 0, w, h]
        q = _crop_quality(crop, box)
        f = np.array([float(tile_face_fraction(crop, box)), w / max(1.0, h),
                      q["sharpness"] / 1000.0, q["brightness"] / 255.0, q["contrast"] / 255.0], np.float32)
        X.append(f); y.append(0); tt = float(r["t"] or 0)
        fold.append(0 if tt < FOLD_SPLIT else 1); meta.append({"t": tt, "src": "learning", "label": 0})
        n_learn += 1
    conn.close()

    X = np.stack(X).astype(np.float32); y = np.array(y, np.int32); fold = np.array(fold, np.int32)
    np.savez_compressed(OUT / "dataset.npz", X=X, y=y, fold=fold,
                        meta=np.array(json.dumps(meta, ensure_ascii=False)))
    audit = {"n_pos": n_pos, "n_neg_pseudo": n_neg, "n_neg_learn": n_learn, "total": int(len(y)),
             "fold0": int((fold == 0).sum()), "fold1": int((fold == 1).sum()),
             "pos_by_fold": [int(((y == 1) & (fold == 0)).sum()), int(((y == 1) & (fold == 1)).sum())],
             "neg_by_fold": [int(((y == 0) & (fold == 0)).sum()), int(((y == 0) & (fold == 1)).sum())],
             "feat_names": ["face_fraction", "aspect", "sharpness", "brightness", "contrast"],
             "feat_dim": int(X.shape[1])}
    (OUT / "dataset_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("AUDIT", json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
