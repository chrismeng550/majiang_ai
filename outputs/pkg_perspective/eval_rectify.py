# -*- coding: utf-8 -*-
"""透视/旋转矫正离线评测（294 条标注 / 59 帧，只读共享数据）。

用法：.venv/Scripts/python.exe -X utf8 outputs/pkg_perspective/eval_rectify.py

对每条标注：
- 从 recovery dump 的 offset=0 帧里按 45px 最近邻取检测框（找不到用标注中心+同帧中位宽高估算）；
- 基线：生产同款裁剪（桌面 4 方向 stretch + 收紧 6%；手牌 letter + 上下扩 4%）；
- 矫正：rectify.py 分割牌面 → minAreaRect/四点 warpPerspective 拉正 → 同样四方向分类；
- 对比分类器 top1、生产判定模拟（桌面按 det_conf/投票/remap 复算，手牌在分类器被采用处替换）。
"""
from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVAL = ROOT / "outputs" / "eval_bench"
LABELS = EVAL / "labels.jsonl"
DUMP = EVAL / "dump" / "labeled_recovery_off-500_-250_0_250_500.jsonl"
DUMP_META = DUMP.with_suffix(".meta.json")
FRAMES = EVAL / "frames"
CLS_MODEL = ROOT / "models" / "mahjong-cls-ed-s-224.onnx"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EVAL))

import score as score_mod  # noqa: E402
from mahjong.vision_auto import (  # noqa: E402
    CLS_ORDER, TABLE_CLS_ACCEPT, TABLE_CLS_MIN, TABLE_CLS_STRONG, TABLE_TRUST_CONF,
    _crop_region, _to_cls_tensor, class_to_tile,
)
from mahjong.label_calibration import remap_trusted_det  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from eval_temporal_vote import prod_table_tile  # noqa: E402
from rectify import canonical_orient, rectify_tile  # noqa: E402

TILE_CLASSES = [class_to_tile(c) or "" for c in CLS_ORDER]
ROTATIONS = (0, 90, 180, 270)


def imread_u(p: Path):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def load_jsonl(p: Path):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def safe(s):
    return re.sub(r'[\\/:*?"<>|]', "_", str(s))


def classify(sess, tensors, batch=16):
    out = []
    for i in range(0, len(tensors), batch):
        batch_x = np.stack(tensors[i:i + batch]).astype(np.float32)
        out.extend(np.asarray(r, dtype=np.float32) for r in sess.run(None, {"image": batch_x})[0])
    return out


def vote(probs_list, allowed=None):
    """生产同款方向投票：返回 (top_tile, votes, best_conf, mean_probs, accepted)。"""
    if not probs_list:
        return "", 0, 0.0, None, False
    mean_p = np.mean(np.stack(probs_list), axis=0)
    preds = []
    for p in probs_list:
        idx = int(np.argmax(p))
        tile = class_to_tile(CLS_ORDER[idx])
        if allowed is None or tile in allowed:
            preds.append((tile, float(p[idx])))
    if not preds:
        return "", 0, 0.0, mean_p, False
    cnt = Counter(t for t, _ in preds)
    top_tile, votes = cnt.most_common(1)[0]
    best_conf = max(c for t, c in preds if t == top_tile)
    accepted = (votes >= 3 and best_conf >= TABLE_CLS_MIN) or (votes >= 2 and best_conf >= TABLE_CLS_ACCEPT)
    return top_tile, votes, best_conf, mean_p, accepted


def mean_top1(probs_list):
    if not probs_list:
        return "", 0.0
    m = np.mean(np.stack(probs_list), axis=0)
    idx = int(np.argmax(m))
    return class_to_tile(CLS_ORDER[idx]) or "", float(m[idx])


def table_decision(det_tile, det_conf, top_tile, votes, best_conf, n_rot, top_probs):
    """复刻 vision_auto._refine_table_rows 的桌面判定（不含 P2 bias，enabled=false）。"""
    det_tile = str(det_tile or "")
    trusted = det_conf >= TABLE_TRUST_CONF
    if trusted:
        if votes >= n_rot and best_conf >= TABLE_CLS_STRONG:
            return top_tile
        new_tile, _ = remap_trusted_det(det_tile, det_conf, top_tile, votes, best_conf)
        return new_tile if new_tile else det_tile
    if (votes >= 3 and best_conf >= TABLE_CLS_MIN) or (votes >= 2 and best_conf >= TABLE_CLS_ACCEPT):
        return top_tile
    return det_tile


def main():
    labels = load_jsonl(LABELS)
    meta_json = json.loads(DUMP_META.read_text(encoding="utf-8"))
    tiles_order = [str(t) for t in meta_json["cls_tiles"]]
    tiles_allowed = set(tiles_order)
    all_frames = load_jsonl(DUMP)
    frames = [f for f in all_frames if str(f.get("offset_ms")) in ("0", "0.0")]
    frames.sort(key=lambda x: str(x["frame"]))
    print(f"labels={len(labels)} frames(offset0)={len(frames)}")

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

    sess = ort.InferenceSession(str(CLS_MODEL), providers=["CPUExecutionProvider"])
    frame_cache = {}
    recs = []
    base_tensors, rect_tensors = [], []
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
        orient = str(lab.get("orient") or "")
        zone = str(lab.get("zone") or "")

        # 基线 tensors
        b_ts = []
        if kind == "table":
            for rot in ROTATIONS:
                c = _crop_region(img, box, trim_x=0.06, pad_y=0.0, rot_k=rot // 90)
                if c is not None:
                    b_ts.append(_to_cls_tensor(c, mode="stretch"))
        else:
            c = _crop_region(img, box, trim_x=0.0, pad_y=0.04, rot_k=0)
            if c is not None:
                b_ts.append(_to_cls_tensor(c, mode="letter"))
        b_start = len(base_tensors)
        base_tensors.extend(b_ts)
        b_end = len(base_tensors)

        # 矫正 tensors
        rect_img, info = rectify_tile(img, box)
        r_ts = []
        if rect_img is not None:
            if kind == "table":
                cc = canonical_orient(rect_img, vertical=False)
                for rot in ROTATIONS:
                    r_ts.append(_to_cls_tensor(np.ascontiguousarray(np.rot90(cc, rot // 90)), mode="stretch"))
            else:
                cc = canonical_orient(rect_img, vertical=True)
                for rot in ROTATIONS:
                    r_ts.append(_to_cls_tensor(np.ascontiguousarray(np.rot90(cc, rot // 90)), mode="letter"))
        r_start = len(rect_tensors)
        rect_tensors.extend(r_ts)
        r_end = len(rect_tensors)

        recs.append({
            "li": li, "frame": f, "tile": tile, "orient": orient, "zone": zone,
            "kind": kind or "", "source": source or "", "box": box,
            "prod_pred": ((prod_table_tile(row, tiles_order)[0] if kind == "table" else str(row.get("tile") or "")) if pj is not None else ""),
            "det_tile": str(row.get("det_tile") or ""), "det_conf": float(row.get("det_conf") or 0.0),
            "cls_tile": str(row.get("cls_tile") or ""), "cls_conf": float(row.get("cls_conf") or 0.0),
            "matched": pj is not None,
            "b_span": (b_start, b_end), "r_span": (r_start, r_end),
            "rect_done": info.ok, "rect_method": info.method, "rect_reason": info.reason,
            "rect_angle": round(info.angle, 1), "rect_area_frac": round(info.area_frac, 3),
            "rect_wh": info.rect_wh, "box_wh": info.box_wh,
            "rect_crop": rect_img,
        })
        if len(recs) % 50 == 0:
            print("prepared", len(recs))

    print(f"tensors base={len(base_tensors)} rect={len(rect_tensors)}")
    base_probs = classify(sess, base_tensors)
    rect_probs = classify(sess, rect_tensors)

    # 汇总统计
    stats = defaultdict(lambda: [0, 0])  # key -> [base_ok, rect_ok]（分类器 top1，mean-prob argmax）
    vote_stats = defaultdict(lambda: [0, 0])
    pipe = defaultdict(lambda: [0, 0])   # [prod_ok, sim_ok]
    fus = defaultdict(lambda: [0, 0])    # [base_ok, fusion_ok]
    simf = defaultdict(lambda: [0, 0])   # [prod_ok, sim_fuse_ok]
    strc = defaultdict(lambda: [0, 0])   # [base_ok, strict_ok]
    detail = []
    for r in recs:
        bp = base_probs[r["b_span"][0]:r["b_span"][1]]
        rp = rect_probs[r["r_span"][0]:r["r_span"][1]]
        b_top, b_p = mean_top1(bp)
        r_top, r_p = mean_top1(rp) if rp else ("", 0.0)
        b_vote = vote(bp, tiles_allowed)
        r_vote = vote(rp, tiles_allowed) if rp else ("", 0, 0.0, None, False)
        bv_tile = b_vote[0] if b_vote[4] else b_top
        rv_tile = r_vote[0] if r_vote[4] else (r_top or bv_tile)
        done = bool(r["rect_done"])
        # 混合：倾斜且矫正成功 → 用矫正结果；否则保持基线
        hy_top = r_top if done else b_top
        hy_vote = rv_tile if done else bv_tile
        hy_probs = rp if done else bp
        tile = r["tile"]
        r["base_top"] = b_top; r["base_p"] = round(b_p, 3)
        r["rect_top"] = r_top; r["rect_p"] = round(r_p, 3)
        r["base_vote"] = bv_tile; r["rect_vote"] = rv_tile
        r["rect_votes"] = r_vote[1]; r["rect_vconf"] = round(r_vote[2], 3)
        r["hy_top"] = hy_top; r["hy_vote"] = hy_vote
        # 变体 F：基线与矫正 probs 逐方向取平均（只在矫正成功时）
        if done and rp:
            fp_ = [((bp[i] if i < len(bp) else bp[-1]) + rp[i]) / 2.0 for i in range(min(len(bp), len(rp)))]
            fu_top, _ = mean_top1(fp_)
            fu_v = vote(fp_, tiles_allowed)
            fu_tile = fu_v[0] if fu_v[4] else fu_top
        else:
            fu_top, fu_tile = b_top, bv_tile
        r["fu_top"] = fu_top; r["fu_vote"] = fu_tile
        # 变体 S：严格版——仅桌面牌且倾斜 >= 15° 才矫正
        strict = done and r["kind"] == "table" and float(r.get("rect_angle") or 0.0) >= 15.0
        r["strict"] = strict
        st_top, st_tile = (r_top, rv_tile) if strict else (b_top, bv_tile)
        st_probs = rp if strict else bp
        # 融合 probs（部署候选：倾斜且矫正成功时，基线与矫正逐方向平均；否则基线）
        if done and rp:
            fu_probs = [((bp[i] if i < len(bp) else bp[-1]) + rp[i]) / 2.0 for i in range(min(len(bp), len(rp)))]
        else:
            fu_probs = bp
        r["base_ok"] = int(b_top == tile)
        r["rect_ok"] = int(r_top == tile)
        r["bv_ok"] = int(bv_tile == tile)
        r["rv_ok"] = int(rv_tile == tile)
        r["hy_ok"] = int(hy_top == tile)
        r["fu_ok"] = int(fu_top == tile); r["fv_ok"] = int(fu_tile == tile)
        r["st_ok"] = int(st_top == tile); r["sv_ok"] = int(st_tile == tile)
        r["hv_ok"] = int(hy_vote == tile)
        r["prod_ok"] = int(r["matched"] and r["prod_pred"] == tile)
        # 生产判定模拟：倾斜且矫正成功用矫正后的四方向 probs，否则用基线 probs
        hy_v = vote(hy_probs, tiles_allowed) if hy_probs else ("", 0, 0.0, None, False)
        sim_tile = r["prod_pred"]
        if r["matched"]:
            if r["kind"] == "table":
                sim_tile = table_decision(r["det_tile"], r["det_conf"], hy_v[0], hy_v[1],
                                          hy_v[2], len(hy_probs), hy_v[3])
            else:
                # 手牌：只有当生产输出等于基线分类器 top1（说明分类器起了作用）时才替换
                if r["prod_pred"] == b_top and hy_top:
                    sim_tile = hy_top
        r["sim_pred"] = sim_tile
        r["sim_ok"] = int(r["matched"] and sim_tile == tile)
        # 融合 probs 的生产判定模拟
        fv = vote(fu_probs, tiles_allowed) if fu_probs else ("", 0, 0.0, None, False)
        fu_vote_tile = fv[0] if fv[4] else fu_top
        sim_f = r["prod_pred"]
        if r["matched"]:
            if r["kind"] == "table":
                sim_f = table_decision(r["det_tile"], r["det_conf"], fv[0], fv[1], fv[2], len(fu_probs), fv[3])
            else:
                if r["prod_pred"] == b_top and fu_top:
                    sim_f = fu_top
        r["sim_fuse"] = sim_f
        r["sim_fuse_ok"] = int(r["matched"] and sim_f == tile)
        detail.append(r)

    def add(d, k, a, b):
        d[k][0] += a
        d[k][1] += b

    for r in detail:
        for k in ("ALL", r["kind"], r["orient"], r["zone"]):
            add(stats, k, r["base_ok"], r["hy_ok"])
            add(vote_stats, k, r["bv_ok"], r["hv_ok"])
            add(pipe, k, r["prod_ok"], r["sim_ok"])
            add(fus, k, r["base_ok"], r["fu_ok"])
            add(strc, k, r["base_ok"], r["st_ok"])
            add(simf, k, r["prod_ok"], r["sim_fuse_ok"])

    n = len(detail)
    n_rect_done = sum(1 for r in detail if r["rect_done"])
    tilted = [r for r in detail if r["rect_method"] in ("quad", "rect")]
    print(f"\n矫正执行 {n_rect_done}/{n}；方法分布 {Counter(r['rect_method'] for r in detail)}")
    print("未矫正原因", Counter(r["rect_reason"] for r in detail if not r["rect_done"]))
    print("\n[分类器 top1（mean-prob argmax）] 混合=倾斜且矫正成功用矫正结果，其余保持基线")
    for k in ("ALL", "table", "hand", "正", "横", "斜", "倒"):
        if k in stats:
            a, b = stats[k]
            tot = sum(1 for r in detail if k == "ALL" or r.get(k) == k or r["kind"] == k or r["orient"] == k)
            print(f"  {k:6s} base={a} hybrid={b}  delta={b - a:+d}  (n={tot})")
    print("\n[仅倾斜且矫正成功的子集] 基线 vs 矫正")
    for key, lab in (("base_top", "top1"), ("rect_top", "top1"), ("bv_tile", "vote"), ("rv_tile", "vote")):
        pass
    sub_b = sum(r["base_ok"] for r in tilted); sub_r = sum(r["rect_ok"] for r in tilted)
    sub_bv = sum(r["bv_ok"] for r in tilted); sub_rv = sum(r["rv_ok"] for r in tilted)
    print(f"  n={len(tilted)}  top1: base={sub_b} rect={sub_r} delta={sub_r - sub_b:+d} | vote: base={sub_bv} rect={sub_rv} delta={sub_rv - sub_bv:+d}")
    print("\n[变体 F 融合 probs（基线4向 + 矫正4向 平均，仅矫正成功时）] base -> fusion top1")
    for k in ("ALL", "table", "hand", "正", "横", "斜", "倒"):
        if k in fus:
            a, b = fus[k]
            print(f"  {k:6s} base={a} fusion={b}  delta={b - a:+d}")
    print("\n[变体 S 严格版（仅桌面牌且倾斜>=15°）] base -> strict top1")
    for k in ("ALL", "table", "hand", "正", "横", "斜", "倒"):
        if k in strc:
            a, b = strc[k]
            print(f"  {k:6s} base={a} strict={b}  delta={b - a:+d}")
    print(f"  strict 触发数={sum(1 for r in detail if r['strict'])}")
    print("\n[生产口径模拟 · 融合 probs] prod -> sim_fuse")
    for k in ("ALL", "table", "hand", "正", "横", "斜", "倒"):
        if k in simf:
            a, b = simf[k]
            print(f"  {k:6s} prod={a} sim_fuse={b}  delta={b - a:+d}")
    print("\n[生产口径模拟] prod -> sim（只改分类器输入，其余判定逻辑不变）")
    for k in ("ALL", "table", "hand", "正", "横", "斜", "倒"):
        if k in pipe:
            a, b = pipe[k]
            tot = sum(1 for r in detail if k == "ALL" or r.get(k) == k or r["kind"] == k or r["orient"] == k)
            print(f"  {k:6s} prod={a} sim={b}  delta={b - a:+d}  (n={tot})")

    # 写 cases.csv
    cols = ["li", "frame", "tile", "orient", "zone", "kind", "source", "matched", "prod_pred", "sim_pred",
            "det_tile", "det_conf", "cls_tile", "cls_conf", "base_top", "base_p", "rect_top", "rect_p",
            "base_vote", "rect_vote", "rect_votes", "rect_vconf", "rect_done", "rect_method", "rect_reason",
            "rect_angle", "rect_area_frac", "box_wh", "rect_wh", "prod_ok", "sim_ok", "base_ok", "rect_ok",
            "hy_top", "hy_vote", "hy_ok", "hv_ok", "sim_pred", "fu_top", "fu_vote", "fu_ok", "fv_ok", "strict", "st_ok", "sv_ok", "sim_fuse", "sim_fuse_ok"]
    with open(HERE / "cases.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in detail:
            row = {k: r.get(k, "") for k in cols}
            row["box_wh"] = f"{r['box_wh'][0]:.0f}x{r['box_wh'][1]:.0f}"
            row["rect_wh"] = f"{r['rect_wh'][0]:.0f}x{r['rect_wh'][1]:.0f}"
            w.writerow(row)

    # 汇总 json 供 report 使用
    summary = {
        "n": n, "rect_done": n_rect_done, "tilted": len(tilted),
        "tilted_subset": {"top1_base": sub_b, "top1_rect": sub_r, "vote_base": sub_bv, "vote_rect": sub_rv},
        "methods": dict(Counter(r["rect_method"] for r in detail)),
        "reasons": dict(Counter(r["rect_reason"] for r in detail if not r["rect_done"])),
        "cls_top1": {k: v for k, v in stats.items()},
        "cls_vote": {k: v for k, v in vote_stats.items()},
        "pipe": {k: v for k, v in pipe.items()},
        "fusion": {k: v for k, v in fus.items()},
        "sim_fuse": {k: v for k, v in simf.items()},
        "sim_fuse_fixed": [f"{r['frame']} {r['tile']}({r['orient']},{r['zone']}) {r['prod_pred']}->{r['sim_fuse']}"
                           for r in detail if r["matched"] and not r["prod_ok"] and r["sim_fuse_ok"]],
        "sim_fuse_broken": [f"{r['frame']} {r['tile']}({r['orient']},{r['zone']}) {r['prod_pred']}->{r['sim_fuse']}"
                            for r in detail if r["matched"] and r["prod_ok"] and not r["sim_fuse_ok"]],
        "strict": {k: v for k, v in strc.items()},
        "strict_n": sum(1 for r in detail if r["strict"]),
        "fixed_by_rect": [f"{r['frame']} {r['tile']}({r['orient']},{r['zone']}) base={r['base_top']}->rect={r['rect_top']}"
                          for r in detail if (not r["base_ok"]) and r["rect_ok"] and r["rect_done"]],
        "broken_by_rect": [f"{r['frame']} {r['tile']}({r['orient']},{r['zone']}) base={r['base_top']}->rect={r['rect_top']}"
                           for r in detail if r["base_ok"] and not r["rect_ok"] and r["rect_done"]],
        "pipe_fixed": [f"{r['frame']} {r['tile']}({r['orient']},{r['zone']}) {r['prod_pred']}->{r['sim_pred']}"
                       for r in detail if r["matched"] and not r["prod_ok"] and r["sim_ok"]],
        "pipe_broken": [f"{r['frame']} {r['tile']}({r['orient']},{r['zone']}) {r['prod_pred']}->{r['sim_pred']}"
                        for r in detail if r["matched"] and r["prod_ok"] and not r["sim_ok"]],
    }
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    # 可视化样例：基线裁剪 vs 矫正后裁剪
    out_dir = HERE / "crops_sample"
    out_dir.mkdir(exist_ok=True)
    shown = 0
    for r in detail:
        if not r["rect_done"] or r["rect_crop"] is None:
            continue
        if shown >= 24:
            break
        f = r["frame"]
        img = frame_cache[f]
        x1, y1, x2, y2 = [int(round(v)) for v in r["box"]]
        crop0 = img[max(0, y1):y2, max(0, x1):x2]
        c0 = cv2.resize(crop0, (224, 224))
        c1 = cv2.resize(r["rect_crop"], (224, 224))
        canvas = np.full((224, 224 * 2 + 8, 3), 255, dtype=np.uint8)
        canvas[:, :224] = c0
        canvas[:, 224 + 8:] = c1
        name = f"{shown:02d}_{safe(Path(f).stem)}_{safe(r['tile'])}_{r['orient']}_{r['rect_method']}.jpg"
        cv2.imencode(".jpg", canvas)[1].tofile(str(out_dir / name))
        shown += 1
    print(f"sample crops: {shown} -> {out_dir}")
    print("summary.json / cases.csv written")


if __name__ == "__main__":
    main()
