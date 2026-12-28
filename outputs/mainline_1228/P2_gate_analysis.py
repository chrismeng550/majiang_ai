# -*- coding: utf-8 -*-
"""并行 P2：牌名级混淆矩阵 + 骰盅负样本对 tile_gate 的特征可分离性实证（默认只读，不改生产）。

阶段：
  --self-test    纯合成数据自检（AUC、逻辑回归、45px 匹配、时间块防泄漏切分）
  --stage A      任务 A：det_tile / cls_tile 混淆矩阵 + 单帧上限 vs 账本后（纯读 pkl）
  --stage Bcrop  15 张已核实骰盅内碗裁片的特征提取（只读 50KB JPG，不解码视频）
  --stage Bvideo 补算缓存行 face_score（需持有 P2.lock 且槽内无其它锁）+ 负样本表 + 候选叠图
  --stage Beval  GroupKFold（按时间块防相邻帧泄漏）AUC 与高保留拒绝率 + 15 裁片增益对比
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "outputs" / "pkg_live"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import dead_ledger_eval_lib as L  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402

CACHES = {
    "dense": ("cache_dyn_40_100_s3.pkl", (40.0, 100.0)),
    "sparse": ("cache_dyn_40_100.pkl", (40.0, 100.0)),
}
NEG_CROP_DIR = ROOT / "outputs" / "proposal_eval_1227" / "dice_bowl_negatives"
OUT_A = HERE / "P2_taskA_confusion.json"
OUT_CROP = HERE / "P2_crop_features.json"
OUT_FEAT = HERE / "P2_features.json"
OUT_ALL_ROWS = HERE / "P2_all_rows_face.json"
OUT_B = HERE / "P2_taskB_separability.json"
OUT_MODEL_CAND = HERE / "P2_tile_gate_model_cand.json"

F1_NAMES = ["face_fraction", "aspect", "sharpness", "brightness", "contrast"]
F2_NAMES = F1_NAMES + ["conf", "det_conf", "cls_conf"]


# ---------------------------------------------------------------------------
# 纯函数（自检覆盖）
# ---------------------------------------------------------------------------

def auc_score(y_true: list[int], y_score: list[float]) -> float:
    """Mann-Whitney U（并列取平均秩）。"""
    pos = sum(y_true)
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    order = sorted(range(len(y_score)), key=lambda i: y_score[i])
    ranks = [0.0] * len(y_score)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and y_score[order[j]] == y_score[order[i]]:
            j += 1
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg
        i = j
    sum_ranks_pos = sum(r for r, y in zip(ranks, y_true) if y == 1)
    return (sum_ranks_pos - pos * (pos + 1) / 2.0) / (pos * neg)


def fit_logreg(X: np.ndarray, y: np.ndarray, *, l2: float = 0.05, epochs: int = 600, lr: float = 0.05) -> dict:
    """标准化 + 类别平衡权重的 L2 逻辑回归（numpy Adam，确定性）。"""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    Z = (X - mu) / sd
    Z = np.hstack([Z, np.ones((len(Z), 1))])
    npos, nneg = max(1.0, float(y.sum())), max(1.0, float((1 - y).sum()))
    cw = np.where(y == 1, 0.5 / npos, 0.5 / nneg) * len(y)
    w = np.zeros(Z.shape[1])
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for step in range(1, epochs + 1):
        z = Z @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        grad = (Z.T @ ((p - y) * cw)) / len(y)
        grad[:-1] += l2 * w[:-1]
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * (grad * grad)
        mh = m / (1 - b1 ** step)
        vh = v / (1 - b2 ** step)
        w -= lr * mh / (np.sqrt(vh) + eps)
    return {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist()}


def predict_logreg(model: dict, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mu = np.asarray(model["mu"])
    sd = np.asarray(model["sd"])
    w = np.asarray(model["w"])
    Z = (X - mu) / sd
    z = Z @ w[:-1] + w[-1]
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def row_features(row: dict) -> list[float]:
    b = row["box"]
    bw, bh = max(1.0, float(b[2]) - float(b[0])), max(1.0, float(b[3]) - float(b[1]))
    return [
        float(row.get("face_score") or 0.0),
        bw / bh,
        float(row.get("sharpness") or 0.0) / 1000.0,
        float(row.get("brightness") or 0.0) / 255.0,
        float(row.get("contrast") or 0.0) / 255.0,
    ]


def row_features_v2(row: dict) -> list[float]:
    f1 = row_features(row)
    return f1 + [
        float(row.get("conf") or 0.0),
        float(row.get("det_conf") if row.get("det_conf") is not None else row.get("conf") or 0.0),
        float(row.get("cls_conf") if row.get("cls_conf") is not None else (row.get("conf") or 0.0)),
    ]


def make_time_folds(times: list[float], n_folds: int = 5) -> np.ndarray:
    """按唯一时间戳连续分块（同一时刻所有行同 fold、绝不切分同一时刻；避免 quantile 平局产生空折）。"""
    arr = np.asarray(times, dtype=np.float64)
    u = np.unique(arr)
    uf = (np.arange(len(u)) * int(n_folds)) // max(1, len(u))
    mapping = {float(t): int(f) for t, f in zip(u, uf)}
    return np.array([mapping[float(x)] for x in arr], dtype=int)


def make_frame_stratified_folds(pos: list[dict], neg: list[dict], n_folds: int = 5) -> np.ndarray:
    """以「同一帧时刻 t」为 group 做平衡分配：同帧行永不跨 train/test，同时尽量让每折都有正负两类。
    注意：相邻帧外观相关，本 CV 只能作为偏乐观上限参考（报告中明确标注）。
    """
    records = [(float(r["t"]), 1) for r in pos] + [(float(r["t"]), 0) for r in neg]
    groups: dict[float, list[int]] = {}
    for i, (t, _y) in enumerate(records):
        groups.setdefault(round(t, 4), []).append(i)
    # 先放大组，再贪心分到当前失衡度最小的 fold
    fold_p = [0] * n_folds
    fold_n = [0] * n_folds
    assign = [0] * len(records)
    g_items = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    for gk, idxs in g_items:
        gp = sum(records[i][1] for i in idxs)
        gn = len(idxs) - gp
        best_k = min(range(n_folds), key=lambda k: (fold_p[k] + gp) * 1.0 / max(1, (len(pos) / n_folds)) + (fold_n[k] + gn) * 1.0 / max(1, (len(neg) / n_folds)))
        fold_p[best_k] += gp
        fold_n[best_k] += gn
        for i in idxs:
            assign[i] = best_k
    return np.array(assign, dtype=int)


def match_greedy_45(rows: list[dict], glist: list[dict], px: float = 45.0):
    """与 L.eval_frames 完全相同的贪心匹配（按 rows 顺序，每个预测行找最近的未占用 GT）。"""
    used = set()
    pairs = []
    for idx, p in enumerate(rows):
        b = p.get("box") or []
        if len(b) < 4:
            continue
        px_c = (float(b[0]) + float(b[2])) / 2.0
        py_c = (float(b[1]) + float(b[3])) / 2.0
        bj, bd = None, px
        for j, g in enumerate(glist):
            if j in used:
                continue
            d = math.hypot(px_c - float(g["cx"]), py_c - float(g["cy"]))
            if d <= bd:
                bj, bd = j, d
        if bj is not None:
            used.add(bj)
            pairs.append((idx, bj, bd))
    return pairs, used


def nearest_gt_dist(box: list, glist: list[dict]) -> float:
    cx = (float(box[0]) + float(box[2])) / 2.0
    cy = (float(box[1]) + float(box[3])) / 2.0
    return min((math.hypot(cx - float(g["cx"]), cy - float(g["cy"])) for g in glist), default=9999.0)


def self_test() -> None:
    # 1) AUC
    assert abs(auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) - 1.0) < 1e-9
    assert abs(auc_score([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) - 0.0) < 1e-9
    assert abs(auc_score([0, 1], [0.5, 0.5]) - 0.5) < 1e-9
    # 2) 逻辑回归收敛
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (40, 2)), rng.normal(4, 1, (40, 2))])
    y = np.array([0] * 40 + [1] * 40)
    m = fit_logreg(X, y, epochs=300)
    p = predict_logreg(m, X)
    assert auc_score(y.tolist(), p.tolist()) > 0.95
    # 3) 时间块切分：同一 fold 内时间不相交且全覆盖
    ts = list(range(40, 100, 1))
    f = make_time_folds(ts, 5)
    assert len(f) == len(ts) and int(f.max()) == 4
    for k in range(5):
        tr_t = [t for t, fk in zip(ts, f) if fk != k]
        te_t = [t for t, fk in zip(ts, f) if fk == k]
        assert te_t and tr_t, "每折都必须非空"
        assert not (set(tr_t) & set(te_t))
        # 折与折之间严格按时间先后排列、不交错
        for j in range(k + 1, 5):
            assert max(te_t) < min([t for t, fk in zip(ts, f) if fk == j])
    # 4) 45px 贪心匹配一对一
    rows = [{"box": [0, 0, 10, 10]}, {"box": [5, 5, 15, 15]}]
    gt = [{"cx": 5.0, "cy": 5.0, "tile": "红中"}]
    pairs, used = match_greedy_45(rows, gt, 45.0)
    assert len(pairs) == 1 and len(used) == 1 and pairs[0][0] == 0
    print("self-test OK (5 groups)")


# ---------------------------------------------------------------------------
# 任务 A：牌名混淆矩阵（纯读 pkl + labels_v4）
# ---------------------------------------------------------------------------

def confusion_of(pairs_idx: list[tuple[dict, dict]], label_key_fn) -> dict:
    mat = collections.defaultdict(int)
    conf_buckets = collections.Counter()
    conf_err = collections.Counter()
    src_cnt = collections.Counter()
    wrong = collections.Counter()
    for row, g in pairs_idx:
        gt = str(g["tile"])
        pred = str(label_key_fn(row) or "")
        mat[(gt, pred)] += 1
        c = row.get("cls_conf")
        if label_key_fn is not None and c is not None:
            bkt = ">=0.9" if c >= 0.9 else ("0.7~0.9" if c >= 0.7 else "<0.7")
            conf_buckets[bkt] += 1
            if pred != gt:
                conf_err[bkt] += 1
        src = str(row.get("cls_source") or ("det_only" if not row.get("cls_tile") else "unknown"))
        src_cnt[src] += 1
        if pred != gt:
            wrong[(gt, pred)] += 1
    tot = sum(mat.values())
    corr = sum(v for (g, p), v in mat.items() if g == p)
    top = [{"gt": g, "pred": p, "n": n} for (g, p), n in wrong.most_common(20)]
    # 对称热错对（A->B 与 B->A 合计）
    sym = collections.Counter()
    for (g, p), n in wrong.items():
        sym[tuple(sorted((g, p)))] += n
    sym_top = [{"pair": list(k), "n": v} for k, v in sym.most_common(10)]
    mat_rows = {}
    for (g, p), n in sorted(mat.items(), key=lambda kv: -kv[1]):
        if g != p:
            mat_rows.setdefault(g, {})[p] = n
    return {
        "n_matched": tot, "correct": corr, "top1": round(corr / max(1, tot), 4),
        "wrong_matrix_by_gt": mat_rows,
        "top_wrong_directed": top[:10], "top_confused_pairs_sym": sym_top,
        "errors_by_cls_conf": {k: {"n": conf_buckets[k], "err": conf_err[k], "err_rate": round(conf_err[k] / max(1, conf_buckets[k]), 4)}
                               for k in conf_buckets},
        "cls_source_dist": dict(src_cnt),
    }


def stage_A() -> None:
    out = {}
    gt_snaps = {t: g for t, g in L.gt_snapshots().items() if 40 - L.TOL_S <= t <= 100 + L.TOL_S}
    for cn, (fname, seg) in CACHES.items():
        items = pickle.loads((LIVE / fname).read_bytes())
        ts = [float(it["t"]) for it in items]
        pairs_det, pairs_cls = [], []
        for tg, glist in sorted(gt_snaps.items()):
            i = min(range(len(ts)), key=lambda k: abs(ts[k] - tg))
            if abs(ts[i] - tg) > L.TOL_S:
                continue
            # 与 L.filter_output_rows 完全相同的过滤条件，但保留全部原始字段（det_tile/cls_tile/cls_conf 等）
            rows = [r for r in items[i]["rows"]
                    if str(r.get("tile") or "") not in ("", "?") and len(r.get("box") or []) >= 4
                    and not meld_zone_of_box(r["box"], 1920, 1080)]
            matched, _ = match_greedy_45(rows, glist, L.MATCH_PX)
            for ri, gi, _d in matched:
                r = dict(rows[ri])
                if r.get("tile") == str(glist[gi]["tile"]):
                    # 原 row 的 cls_conf 匹配就行；这里不筛牌名一致性，全量匹配样本都算
                    pass
                pairs_det.append((r, glist[gi]))
        # det / cls 分别的混淆矩阵（cls 标签来源与 vision_analyze 一致：cls_tile 或 tile）
        m_det = confusion_of(pairs_det, lambda r: r.get("det_tile") or r.get("tile"))
        m_cls = confusion_of(pairs_det, lambda r: r.get("cls_tile") or r.get("tile"))
        # ③ 单帧原始输入直接评测（不经过 TableMemory）
        single_frames = [(float(it["t"]), it["rows"]) for it in items]
        s_eval = L.eval_frames(single_frames, seg)
        # ④ 账本后（OFF 基线，已验证与 official_eval 对齐）：稠密已知 0.8631/0.8287/0.9644；稀疏现算
        sys.path.insert(0, str(HERE))
        import replay_official as RO  # noqa: E402
        pres = RO.run_replay(items, fname, mode="prod_no_strict", recheck_n=4, use_bowl=False, use_stab=False)
        l_eval = RO.summarize(pres, seg)
        out[cn] = {
            "n_snapshots_total": len(gt_snaps), "n_matched_pairs": len(pairs_det),
            "det_confusion": m_det, "cls_confusion": m_cls,
            "single_frame_input_ceiling": {
                "P": s_eval["precision"], "R": s_eval["recall"], "Top1": s_eval["top1"],
                "pos_R": s_eval["pos_recall"], "pred_rows": s_eval["pred_rows"], "gt_rows": s_eval["gt_rows"],
            },
            "ledger_after_off": l_eval,
        }
        print(f"[{cn}] 匹配对={m_cls['n_matched']}  det Top1={m_det['top1']}  cls/row Top1={m_cls['top1']}  "
              f"单帧原始 P={s_eval['precision']} R={s_eval['recall']} Top1={s_eval['top1']}  "
              f"账本后 P={l_eval['P']} R={l_eval['R']} Top1={l_eval['Top1']}", flush=True)
        print(f"   分类高置信(>=0.9)错误率: {m_cls['errors_by_cls_conf'].get('>=0.9')}", flush=True)
        print(f"   对称高频混淆对 Top8: {json.dumps(m_cls['top_confused_pairs_sym'][:8], ensure_ascii=False)}", flush=True)
    OUT_A.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT_A)


# ---------------------------------------------------------------------------
# 任务 B（前半）：15 张纯内碗裁片特征（只读磁盘小 JPG）
# ---------------------------------------------------------------------------

def crop_feature_dict(img, src_tag: str, box_rel=None, t_for_split: float = 0.0) -> dict:
    from mahjong.vision_features import _crop_quality, tile_face_fraction

    if box_rel is None:
        h, w = img.shape[:2]
        box = [0.0, 0.0, float(w), float(h)]
    else:
        box = box_rel
    face_s = round(float(tile_face_fraction(img, box)), 3)
    q = _crop_quality(img, box)
    x1, y1, x2, y2 = box
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    # 裁片是裁切图，宽高比按真实裁片框大小；conf 类字段裁片本身没有（记 None 并另作说明）
    return {
        "src": src_tag, "face_score": face_s, "bw": round(bw, 1), "bh": round(bh, 1), "aspect": round(bw / bh, 3),
        "sharpness": float(q["sharpness"]), "brightness": float(q["brightness"]), "contrast": float(q["contrast"]),
        "conf": None, "det_conf": None, "cls_conf": None, "t": t_for_split, "box": box,
    }


def stage_B_crop() -> None:
    import cv2

    feats = []
    for p in sorted(NEG_CROP_DIR.glob("*.jpg")):
        img = cv2.imread(str(p))
        if img is None:
            continue
        d = crop_feature_dict(img, "N1_crop:" + p.name)
        feats.append(d)
    for p in sorted(NEG_CROP_DIR.glob("*.png")):
        img = cv2.imread(str(p))
        if img is None:
            continue
        feats.append(crop_feature_dict(img, "N1_crop:" + p.name))
    OUT_CROP.write_text(json.dumps(feats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT_CROP}: {len(feats)} 张纯内碗裁片特征")
    for d in feats[:5]:
        print("  ", d["src"], "face=", d["face_score"], "aspect=", d["aspect"], "sharp=", round(d["sharpness"], 1))


# ---------------------------------------------------------------------------
# 任务 B（视频部分）：补算 face_score（需持 P2.lock 且无其它锁）
# ---------------------------------------------------------------------------

def check_video_slot() -> bool:
    slot = LIVE / "_cpu_slot"
    if not slot.exists():
        return True
    others = [p.name for p in slot.iterdir() if p.name != "P2.lock"]
    return len(others) == 0


def stage_B_video(allow_orphan_lock: bool = False) -> None:
    if not allow_orphan_lock and not check_video_slot():
        raise SystemExit("slot 内存在其它模型锁（P1 等），按规则不跑视频解码")

    import cv2
    from mahjong.river_ledger import BowlViewGate
    from mahjong.vision_features import _crop_quality, tile_face_fraction
    from mahjong.video import VideoFrameReader

    lock_p = LIVE / "_cpu_slot" / "P2.lock"
    lock_p.parent.mkdir(parents=True, exist_ok=True)
    lock_p.write_text("P2 tile_gate separability video decode + face_score, pkl+cv2 only no ONNX\n", encoding="utf-8")

    reader = None
    try:
        video = ROOT / "data" / "uploads" / "麻将素材1.mp4"
        reader = VideoFrameReader(str(video))
        gt_snaps = {t: g for t, g in L.gt_snapshots().items() if 40 - L.TOL_S <= t <= 100 + L.TOL_S}
        all_rows_records = []
        bowl_circles: dict[tuple[str, float], tuple[float, float, float]] = {}
        pos_rows, n1_rows, n2_rows = [], [], []
        meta_check = {}

        bvg = BowlViewGate()
        for cn, (fname, _seg) in CACHES.items():
            items = pickle.loads((LIVE / fname).read_bytes())
            ts = [float(it["t"]) for it in items]
            sharp_mad, face_vals = [], []
            for it in items:
                t = float(it["t"])
                frame = reader.read_at(round(t, 4))
                if frame is None:
                    continue
                bowl_box = bvg.locate(frame)
                if bowl_box:
                    ex = bvg.exclude_circle(bowl_box)
                    if ex:
                        bowl_circles[(cn, round(t, 4))] = (float(ex[0]), float(ex[1]), float(ex[2]))
                # 无阈值 NCC 定位（含 NCC<0.78 门失效帧）：复用 BowlViewGate 同款模板与搜索窗
                raw_cx = raw_cy = None
                raw_ncc = None
                if bvg._ensure_template(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)):
                    g2 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    hh, ww = g2.shape[:2]
                    tw, th = bvg._tpl_gray.shape[1], bvg._tpl_gray.shape[0]
                    sx0 = int(max(0, min(ww - 1, bvg.search_norm[0] * ww)))
                    sy0 = int(max(0, min(hh - 1, bvg.search_norm[1] * hh)))
                    sx1 = min(ww, max(sx0 + tw + 1, int(bvg.search_norm[2] * ww)))
                    sy1 = min(hh, max(sy0 + th + 1, int(bvg.search_norm[3] * hh)))
                    roi = g2[sy0:sy1, sx0:sx1]
                    if roi.shape[0] > th and roi.shape[1] > tw:
                        res = cv2.matchTemplate(roi, bvg._tpl_gray, cv2.TM_CCOEFF_NORMED)
                        _, mv, _, ml = cv2.minMaxLoc(res)
                        raw_ncc = round(float(mv), 4)
                        raw_cx = sx0 + ml[0] + tw / 2.0
                        raw_cy = sy0 + ml[1] + th / 2.0
                for row in it["rows"]:
                    b = row.get("box")
                    if not b or len(b) < 4 or row.get("tile") in ("", "?", None):
                        continue
                    if meld_zone_of_box(b, 1920, 1080):
                        continue
                    fs = round(float(tile_face_fraction(frame, b)), 3)
                    face_vals.append(fs)
                    q = _crop_quality(frame, b)
                    if row.get("sharpness"):
                        sharp_mad.append(abs(float(q["sharpness"]) - float(row["sharpness"])))
                    all_rows_records.append({
                        "cache": cn, "t": t, "zone": str(row.get("zone") or ""),
                        "tile": str(row.get("tile") or ""), "det_tile": str(row.get("det_tile") or ""),
                        "cls_tile": str(row.get("cls_tile") or ""), "cls_conf": row.get("cls_conf"),
                        "conf": row.get("conf"), "det_conf": row.get("det_conf"),
                        "sharpness": row.get("sharpness"), "brightness": row.get("brightness"),
                        "contrast": row.get("contrast"), "face_score": fs,
                        "box": [float(x) for x in b],
                        "bowl_ncc": raw_ncc,
                        "bowl_dist_px": (round(math.hypot((b[0]+b[2])/2 - raw_cx, (b[1]+b[3])/2 - raw_cy), 1)
                                         if raw_cx is not None else None),
                        "bare_gate_on": bool(bowl_box),
                    })

            fmap = {(r["cache"], round(r["t"], 4), tuple(round(x, 1) for x in r["box"])): r for r in all_rows_records}
            # 阳性 & N2（只在 GT 快照帧上取，保证真值完整）
            n_pos_c = n_n2_c = 0
            for tg, glist in sorted(gt_snaps.items()):
                i = min(range(len(ts)), key=lambda k: abs(ts[k] - tg))
                if abs(ts[i] - tg) > L.TOL_S:
                    continue
                t = ts[i]
                frame_rows = [r for r in items[i]["rows"]
                              if str(r.get("tile") or "") not in ("", "?") and len(r.get("box") or []) >= 4
                              and not meld_zone_of_box(r["box"], 1920, 1080)]
                matched, _ = match_greedy_45(frame_rows, glist, L.MATCH_PX)
                matched_idx = {ri for ri, _gi, _d in matched}
                for ri, gi, _d in matched:
                    r = dict(frame_rows[ri])
                    full = fmap.get((cn, round(t, 4), tuple(round(x, 1) for x in r["box"])))
                    if full and str(r.get("tile")) == str(glist[gi]["tile"]):
                        pos_rows.append({**full, "kind": "pos"})
                        n_pos_c += 1
                for ri, r in enumerate(frame_rows):
                    if ri in matched_idx:
                        continue
                    b = r.get("box") or []
                    if nearest_gt_dist(b, glist) > 60.0:
                        full = fmap.get((cn, round(t, 4), tuple(round(x, 1) for x in b)))
                        if full:
                            n2_rows.append({**full, "kind": "N2_river_unmatched"})
                            n_n2_c += 1
            # N1_rows：裸碗帧里中心落入内碗 52px 禁区的行（纯内碗误检）
            n_n1_c = 0
            for r in all_rows_records:
                if r["cache"] != cn:
                    continue
                circ = bowl_circles.get((cn, round(r["t"], 4)))
                if not circ:
                    continue
                b = r["box"]
                cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
                if math.hypot(cx - circ[0], cy - circ[1]) <= circ[2]:
                    # 排除与 GT 匹配的（保险）
                    n1_rows.append({**r, "kind": "N1_bowl_row"})
                    n_n1_c += 1
            meta_check[cn] = {
                "n_pos": n_pos_c, "n_N1_bowl_rows": n_n1_c, "n_N2_river_unmatched": n_n2_c,
                "n_bare_bowl_frames": sum(1 for k in bowl_circles if k[0] == cn),
                "sharpness_median_abs_diff_vs_cache": round(float(np.median(sharp_mad)), 3) if sharp_mad else None,
                "face_score_median": round(float(np.median(face_vals)), 3) if face_vals else None,
            }
            print("video feature check", cn, json.dumps(meta_check[cn], ensure_ascii=False), flush=True)

        OUT_FEAT.write_text(json.dumps({
            "pos": pos_rows, "n1_rows": n1_rows, "n2_rows": n2_rows, "meta_check": meta_check,
        }, ensure_ascii=False), encoding="utf-8")
        OUT_ALL_ROWS.write_text(json.dumps({"rows": all_rows_records}, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {OUT_FEAT} and {OUT_ALL_ROWS} (all rows={len(all_rows_records)})")
    finally:
        if reader is not None:
            reader.close()
        lock_p.unlink(missing_ok=True)


def crop_vector_f1(rec: dict) -> list[float]:
    if "bw" in rec:  # 裁片来源
        return [rec["face_score"], rec["aspect"], rec["sharpness"] / 1000.0,
                rec["brightness"] / 255.0, rec["contrast"] / 255.0]
    return row_features(rec)


def crop_vector_f2(rec: dict) -> list[float]:
    if "bw" in rec:
        return crop_vector_f1(rec) + [0.9, 0.7, 0.9]  # 裁片无模型置信度：仅做占位；主评估只在行样本上算 F2，裁片只用于 F1
    return row_features_v2(rec)


def group_kfold_eval(pos: list[dict], neg: list[dict], vec_fn, n_folds: int = 5,
                     extra_train_neg: list[dict] | None = None, folds: np.ndarray | None = None) -> dict:
    """GroupKFold：extra_train_neg（如 15 裁片）只加入训练集、永不进测试集；folds 可外部指定。"""
    times = [float(r["t"]) for r in pos] + [float(r["t"]) for r in neg]
    y = [1] * len(pos) + [0] * len(neg)
    X = [vec_fn(r) for r in pos] + [vec_fn(r) for r in neg]
    if folds is None:
        folds = make_time_folds(times, n_folds)
    oof = np.full(len(y), np.nan, dtype=float)
    fold_aucs = []
    skipped = []
    for k in range(n_folds):
        tr = np.where(folds != k)[0]
        te = np.where(folds == k)[0]
        if len(te) == 0 or len(tr) == 0 or len({y[i] for i in tr}) < 2:
            skipped.append(k)
            continue
        Xtr = [X[i] for i in tr]
        ytr = [y[i] for i in tr]
        if extra_train_neg:
            Xtr = Xtr + [vec_fn(r) for r in extra_train_neg]
            ytr = ytr + [0] * len(extra_train_neg)
        m = fit_logreg(np.array(Xtr, dtype=float), np.array(ytr, dtype=float))
        oof[te] = predict_logreg(m, np.array([X[i] for i in te], dtype=float))
        ya = [y[i] for i in te]
        if len(set(ya)) == 2:
            fold_aucs.append(round(auc_score(ya, oof[te].tolist()), 4))
    ok_mask = ~np.isnan(oof)
    ok_y = [y[i] for i in np.where(ok_mask)[0]]
    ok_oof = oof[ok_mask]
    op = [oof[i] for i in range(len(pos)) if ok_mask[i]]
    on = [oof[i] for i in range(len(pos), len(y)) if ok_mask[i]]
    if not op or not on or len(set(ok_y)) < 2:
        return {"auc_oof": None, "note": "有效样本不足，未产生评分", "skipped_folds": skipped,
                "n_pos_used": len(op), "n_neg_used": len(on)}
    thr95 = float(np.percentile(op, 5))
    return {
        "auc_oof": round(auc_score(ok_y, ok_oof.tolist()), 4),
        "fold_aucs": fold_aucs, "skipped_folds": skipped,
        "thr_at_pos_retain_95": round(thr95, 4),
        "neg_reject_at_pos95": round(float(np.mean(np.array(on) < thr95)), 4),
        "at_thr_0.30_neg_reject": round(float(np.mean(np.array(on) < 0.30)), 4),
        "at_thr_0.30_pos_retain": round(float(np.mean(np.array(op) >= 0.30)), 4),
        "n_pos": len(pos), "n_neg": len(neg), "n_pos_scored": len(op), "n_neg_scored": len(on),
    }


def stage_B_eval() -> None:
    feat = json.loads(OUT_FEAT.read_text(encoding="utf-8"))
    crops = json.loads(OUT_CROP.read_text(encoding="utf-8"))
    pos, n1r, n2r = feat["pos"], feat["n1_rows"], feat["n2_rows"]
    out = {"meta_check": feat.get("meta_check"), "n_crops_extra_train": len(crops)}

    # ---- 1) N2（出牌区残余误检，与阳性同处 64–99s）→ 标准时间块 GroupKFold，15 裁片前 vs 后 ----
    n2_res = {}
    for tag, fn in (("F1_5特征", crop_vector_f1),):
        n2_res[tag] = {
            "不加15裁片": group_kfold_eval(pos, n2r, fn, n_folds=5),
            "加15裁片(只进训练)": group_kfold_eval(pos, n2r, fn, n_folds=5, extra_train_neg=crops),
        }
    n2_res["F2_加置信度8特征"] = {
        "不加15裁片": group_kfold_eval(pos, n2r, crop_vector_f2, n_folds=5),
    }
    # 逐特征剔除消融（对 N2，F1）
    loo_n2 = {}
    for drop_i, fname in enumerate(F1_NAMES):
        fn = (lambda i: lambda r: [v for j, v in enumerate(crop_vector_f1(r)) if j != i])(drop_i)
        loo_n2[f"去掉_{fname}"] = group_kfold_eval(pos, n2r, fn, n_folds=5)
    out["N2_时间块CV"] = {**n2_res, "逐特征剔除": loo_n2}
    print("=== N2 时间块 CV ===")
    print(json.dumps(n2_res, ensure_ascii=False))
    for k, v in loo_n2.items():
        print("  ", k, v.get("auc_oof"), v.get("neg_reject_at_pos95"))

    # ---- 2) N1（裸碗内碗负样本）---- 时间高度偏 40–60s：分别做「重叠时间窗」与「同帧成组平衡 CV」 ----
    ov_pos = [r for r in pos if 63.5 <= float(r["t"]) <= 67.5]
    ov_neg = [r for r in n1r if 63.5 <= float(r["t"]) <= 67.5]
    n1_res = {"时间分布": {
        "pos_range": [min(r["t"] for r in pos), max(r["t"] for r in pos)],
        "n1_range": [min(r["t"] for r in n1r), max(r["t"] for r in n1r)],
        "overlap_63.5_67.5_counts": {"pos": len(ov_pos), "neg": len(ov_neg)},
    }}
    # (a) 重叠窗：时间块 CV（不泄漏相邻帧，但样本量小如实报告）+ 同帧成组 CV
    if ov_pos and ov_neg:
        n1_res["重叠窗63.5-67.5_时间块CV"] = {
            "不加裁片": group_kfold_eval(ov_pos, ov_neg, crop_vector_f1, n_folds=3),
            "加15裁片": group_kfold_eval(ov_pos, ov_neg, crop_vector_f1, n_folds=3, extra_train_neg=crops),
        }
        n1_res["重叠窗63.5-67.5_同帧成组CV(偏乐观)"] = {
            "F1_不加裁片": group_kfold_eval(ov_pos, ov_neg, crop_vector_f1, n_folds=4,
                                        folds=make_frame_stratified_folds(ov_pos, ov_neg, 4)),
            "F2_不加裁片": group_kfold_eval(ov_pos, ov_neg, crop_vector_f2, n_folds=4,
                                        folds=make_frame_stratified_folds(ov_pos, ov_neg, 4)),
        }
    # (b) 全量同帧成组平衡 CV（明确标注：正负时间分布不同，可能借时间相关特征，偏乐观）
    folds_n1 = make_frame_stratified_folds(pos, n1r, 5)
    n1_res["全量_同帧成组CV(标注：存在时间混杂风险)"] = {
        "F1_不加裁片": group_kfold_eval(pos, n1r, crop_vector_f1, folds=folds_n1),
        "F1_加15裁片": group_kfold_eval(pos, n1r, crop_vector_f1, extra_train_neg=crops, folds=folds_n1),
        "F2_不加裁片": group_kfold_eval(pos, n1r, crop_vector_f2, folds=folds_n1),
        "F2_加15裁片(裁片conf用F1等效?不参与)": None,
    }
    del n1_res["全量_同帧成组CV(标注：存在时间混杂风险)"]["F2_加15裁片(裁片conf用F1等效?不参与)"]
    loo_n1 = {}
    for drop_i, fname in enumerate(F1_NAMES):
        fn = (lambda i: lambda r: [v for j, v in enumerate(crop_vector_f1(r)) if j != i])(drop_i)
        loo_n1[f"去掉_{fname}"] = group_kfold_eval(pos, n1r, fn, folds=folds_n1)
    n1_res["全量_逐特征剔除"] = loo_n1
    # 单特征单独 AUC（非 CV 模型，仅看单变量区分度）：F1 各列直接用原始值算 AUC（自动取方向）
    sf = {}
    for i, fname in enumerate(F1_NAMES):
        s_pos = [crop_vector_f1(r)[i] for r in pos]
        s_n1 = [crop_vector_f1(r)[i] for r in n1r]
        a1 = auc_score([1] * len(s_pos) + [0] * len(s_n1), s_pos + s_n1)
        sf[fname] = {"auc_raw": round(a1, 4), "auc_best_dir": round(max(a1, 1 - a1), 4),
                     "pos_mean": round(float(np.mean(s_pos)), 4), "n1_mean": round(float(np.mean(s_n1)), 4)}
    n1_res["单特征AUC与均值"] = sf

    # 15 裁片本身的特征分布与内碗行的差异
    out["crop15_summary"] = {
        "face_mean": round(float(np.mean([c["face_score"] for c in crops])), 4),
        "aspect_mean": round(float(np.mean([c["aspect"] for c in crops])), 4),
        "sharp_mean": round(float(np.mean([c["sharpness"] for c in crops])), 1),
        "n1_rows_face_mean": round(float(np.mean([r["face_score"] for r in n1r])), 4) if n1r else None,
        "n1_rows_aspect_mean": round(float(np.mean([(r["box"][2] - r["box"][0]) / max(1, r["box"][3] - r["box"][1]) for r in n1r])), 4) if n1r else None,
    }
    out["N1_结果"] = n1_res

    print("=== N1 时间分布与重叠窗 ===")
    print(json.dumps(n1_res["时间分布"], ensure_ascii=False))
    print("重叠窗结果:", json.dumps({k: v for k, v in n1_res.items() if k.startswith("重叠窗")}, ensure_ascii=False))
    print("单特征 AUC:", json.dumps(sf, ensure_ascii=False))
    print("裁片对比:", json.dumps(out["crop15_summary"], ensure_ascii=False))

    # 选择用于写候选模型的最佳验证配置（N2 时间块 CV 加裁片）
    best = n2_res["F1_5特征"]["加15裁片(只进训练)"]
    Xall = [crop_vector_f1(r) for r in pos] + [crop_vector_f1(r) for r in n2r] + [crop_vector_f1(r) for r in crops]
    yall = [1] * len(pos) + [0] * (len(n2r) + len(crops))
    mfull = fit_logreg(np.array(Xall, dtype=float), np.array(yall, dtype=float))
    thr_use = best.get("thr_at_pos_retain_95") or 0.5
    cand = {
        "version": "P2_candidate_v1",
        "candidate_only": True,
        "default_enabled": False,
        "feat_names": F1_NAMES,
        "mu": mfull["mu"], "sd": mfull["sd"], "w": mfull["w"],
        "threshold": thr_use,
        "feature_source": "recovered face_score from tile_face_fraction",
        "oof_summary_for_N2": best,
        "note": "纯候选实验文件；未验证端到端账本 A/B 与 GPU 1x，绝不接入生产",
    }
    OUT_MODEL_CAND.write_text(json.dumps(cand, ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_B.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT_B, "and candidate-only model", OUT_MODEL_CAND)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage", default="")
    ap.add_argument("--allow-orphan-lock", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    if args.stage == "A":
        stage_A()
    elif args.stage == "Bcrop":
        stage_B_crop()
    elif args.stage == "Bvideo":
        stage_B_video(allow_orphan_lock=("--allow-orphan-lock" in sys.argv))
    elif args.stage == "Beval":
        stage_B_eval()
