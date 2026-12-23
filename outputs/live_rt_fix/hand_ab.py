import sys, json, time, statistics
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from mahjong.video import VideoFrameReader
from mahjong import vision_auto as va
from mahjong.rules import load_rules, get_tile_spec

eng = va.get_vision_engine(); eng.warmup()
print("hand_detector 已加载:", getattr(eng, "_hand_detector", None) is not None)
rules = load_rules("config/hainan_rules.json")
allowed = set(get_tile_spec(rules).tiles)

gt_rows = [json.loads(l) for l in open("outputs/pkg_annot/labels_v4.jsonl", encoding="utf-8") if l.strip()]
hand_gt = [r for r in gt_rows if r.get("zone") == "我手牌"]
byf = {}
for r in hand_gt:
    byf.setdefault(r["frame"], []).append(r)
# 选取 GT>=6 的帧做评测
frames_sel = sorted([f for f, v in byf.items() if len(v) >= 6],
                    key=lambda f: min(r["t_ms"] for r in byf[f]))
print("评测帧数(GT>=6):", len(frames_sel), "GT 总条数:", sum(len(byf[f]) for f in frames_sel))

def match(pred_boxes_tiles, gt_list, tol=45.0):
    # 贪心按中心距离匹配
    pairs = []
    for i, (tile, b) in enumerate(pred_boxes_tiles):
        cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
        for j, g in enumerate(gt_list):
            d = ((cx-g["cx"])**2 + (cy-g["cy"])**2) ** 0.5
            if d <= tol:
                pairs.append((d, i, j))
    pairs.sort()
    used_p, used_g, correct = set(), set(), 0
    for d, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i); used_g.add(j)
        if pred_boxes_tiles[i][0] == gt_list[j]["tile"]:
            correct += 1
    return correct, len(used_g), len(pred_boxes_tiles), len(gt_list)

# 方案 A：现有完整流程（含 YOLO 刚装上）
def run_A(frame):
    res = eng.analyze_frame(frame, rules, fast=False, roi=False)
    return [(r["tile"], r["box"]) for r in res["hand"]], res.get("hand_tiles")

# 方案 B：相邻中点裁剪 + 行高对齐的自定义手牌分类
def hand_effective_boxes(clusters):
    reps = [max(cl, key=lambda c: float(c.get("conf") or 0.0)) for cl in clusters]
    n = len(reps)
    centers = [(r["box"][0]+r["box"][2])/2.0 for r in reps]
    ws = sorted(r["box"][2]-r["box"][0] for r in reps)
    hs = sorted(r["box"][3]-r["box"][1] for r in reps)
    y1s = sorted(r["box"][1] for r in reps)
    y2s = sorted(r["box"][3] for r in reps)
    med_w = ws[n//2]; med_h = hs[n//2]
    med_y1 = y1s[n//2]; med_y2 = y2s[n//2]
    gaps = sorted(centers[i+1]-centers[i] for i in range(n-1) if centers[i+1]-centers[i] > 0.4*med_w)
    med_gap = gaps[len(gaps)//2] if gaps else med_w*1.15
    out = []
    for i, b in enumerate(reps):
        x1, y1, x2, y2 = b["box"]
        # 左右边界：与邻框中心的中点（端点外推），同时不超出原框宽度太多
        if i > 0:
            lx = (centers[i-1] + centers[i]) / 2.0
        else:
            lx = centers[i] - med_gap * 0.5
        if i < n - 1:
            rx = (centers[i+1] + centers[i]) / 2.0
        else:
            rx = centers[i] + med_gap * 0.5
        # 限制宽度在合理范围
        eff_w = min(max(rx - lx, med_w * 0.6), med_gap * 1.15)
        nx1, nx2 = centers[i] - eff_w/2.0, centers[i] + eff_w/2.0
        # 高度：偏离中位太多的框用行中位高度对齐
        if abs(y1 - med_y1) > 0.14 * med_h or abs((y2 - y1) - med_h) > 0.2 * med_h:
            ny1, ny2 = med_y1, med_y2
        else:
            ny1, ny2 = y1, y2
        out.append([nx1, ny1, nx2, ny2])
    return out

def run_B(frame, do_tta=True, use_yolo=False):
    dets = eng._detect(frame)
    cands = eng._hand_candidates(frame, dets, allowed)
    if not use_yolo:
        # 关掉 YOLO 候选（模拟无 YOLO 对照）
        cands = [c for c in cands if c.get("src") != "yolo"]
    clusters = eng._cluster_candidates(cands)
    clusters.sort(key=lambda cl: -max(float(c.get("conf") or 0.0) for c in cl))
    clusters = clusters[:14]
    clusters.sort(key=lambda cl: min(float(c["box"][0]) for c in cl))
    eff = hand_effective_boxes(clusters)
    # stage1：用有效框裁剪
    tensors, spans = [], []
    for cl, eb in zip(clusters, eff):
        crop = va._crop_region(frame, eb, trim_x=0.0, pad_y=0.04)
        st = len(tensors)
        if crop is not None:
            tensors.append(va._to_cls_tensor(crop, mode="letter"))
        spans.append((st, len(tensors)))
    probs = eng._classify_tensors(tensors)
    cprobs = []
    for s, e in spans:
        cprobs.append(np.mean(np.stack(probs[s:e]), axis=0) if e > s else None)
    # TTA（与线上一致的条件）
    tt, tspans = [], []
    for i, (cl, eb) in enumerate(zip(clusters, eff)):
        p = cprobs[i]
        if p is not None and float(p.max()) >= va.HAND_TTA_CONF or not do_tta:
            continue
        # 用有效框做多裁剪 TTA
        for trim_x, pad_y in va.HAND_CROP_VARIANTS:
            base = va._crop_region(frame, eb, trim_x=trim_x, pad_y=pad_y)
            if base is not None:
                tt.append(va._to_cls_tensor(base, mode="letter"))
                tt.append(va._to_cls_tensor(va.cv2.flip(base, 1), mode="letter"))
        tspans.append((i, len(tt) - 6*0, len(tt)))  # 占位
    # 简化：重算 TTA 张数映射
    if tt:
        ttp = eng._classify_tensors(tt)
        # 按顺序分配
        idx = 0
        for i, cl in enumerate(clusters):
            p = cprobs[i]
            if p is not None and float(p.max()) >= va.HAND_TTA_CONF or not do_tta:
                continue
            chunk = ttp[idx:idx+6]; idx += 6
            if chunk:
                cprobs[i] = np.mean(np.stack(chunk), axis=0)
    hand_rows = []
    for cl, p, eb in zip(clusters, cprobs, eff):
        best = max(cl, key=lambda c: float(c.get("conf") or 0.0))
        if p is None:
            tile, conf = str(best["tile"]), float(best.get("conf") or 0.0)
        else:
            ti = int(np.argmax(p)); conf = float(p[ti])
            tile = va.class_to_tile(va.CLS_ORDER[ti]) or str(best["tile"])
            if conf < va.HAND_CLS_MIN:
                tile, conf = str(best["tile"]), float(best.get("conf") or 0.0)
        if tile not in allowed:
            continue
        # 展示框仍用原簇并集（与线上兼容）
        xs1 = min(float(c["box"][0]) for c in cl); ys1 = min(float(c["box"][1]) for c in cl)
        xs2 = max(float(c["box"][2]) for c in cl); ys2 = max(float(c["box"][3]) for c in cl)
        hand_rows.append({"tile": tile, "conf": round(conf, 3), "box": [round(xs1,1), round(ys1,1), round(xs2,1), round(ys2,1)]})
    hand_rows.sort(key=lambda r: r["box"][0])
    hand_rows, _ = eng._repair_hand_rows(frame, hand_rows, allowed)
    hand_rows.sort(key=lambda r: r["box"][0])
    return [(r["tile"], r["box"]) for r in hand_rows], [r["tile"] for r in hand_rows]

reader = VideoFrameReader("data/uploads/麻将素材1.mp4")
import re
res_acc = {"A_线上(含YOLO)": [0,0,0,0], "B_中点裁剪(无YOLO)": [0,0,0,0], "B2_中点裁剪(含YOLO)": [0,0,0,0], "A2_线上无YOLO": [0,0,0,0]}
per_frame = []
t0 = time.perf_counter()
for f in frames_sel:
    tms = int(re.search(r"_(\d+)ms_", f).group(1))
    frame = reader.read_at(tms / 1000.0)
    gt = byf[f]
    a, at = run_A(frame)
    # A2: 无 YOLO 时线上结果（_hand_candidates 强制跳过 YOLO）
    saved_y = eng._hand_detector
    eng._hand_detector = None
    a2, a2t = run_A(frame)
    b, bt = run_B(frame, do_tta=True, use_yolo=False)
    b2, b2t = run_B(frame, do_tta=True, use_yolo=True)
    eng._hand_detector = saved_y
    for key, r in (("A_线上(含YOLO)", a), ("A2_线上无YOLO", a2), ("B_中点裁剪(无YOLO)", b), ("B2_中点裁剪(含YOLO)", b2)):
        c, m, pn, gn = match(r, gt)
        res_acc[key][0] += c; res_acc[key][1] += m; res_acc[key][2] += pn; res_acc[key][3] += gn
    per_frame.append((tms/1000.0, a, b, gt))
print(f"\n=== 手牌 GT 评测（{len(frames_sel)}帧，耗时{time.perf_counter()-t0:.0f}s）===")
for k, (c, m, pn, gn) in res_acc.items():
    print(f"{k:24s}: 正确={c}/{gn}(recall {c/gn*100:.1f}%) 精确率={c}/{pn}({(c/pn*100 if pn else 0):.1f}%) 匹配数={m}")
