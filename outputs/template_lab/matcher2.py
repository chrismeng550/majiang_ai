# -*- coding: utf-8 -*-
"""模板配准 v2：对每个旋转角做 亮区最大连通域 -> minAreaRect -> 透视拉正 -> 边缘NCC。"""
import cv2, numpy as np
TW, TH = 72, 104

def _feat(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (TW, TH), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    e = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    e = cv2.GaussianBlur(e, (3, 3), 0)
    e = (e - e.mean()) / (e.std() + 1e-6)
    return e.reshape(-1)

def _warp_quad(rot, mask_big):
    cnts, _ = cv2.findContours(mask_big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 400: return None
    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect)
    # order points: TL,TR,BR,BL
    s = box.sum(axis=1); d = np.diff(box, axis=1).reshape(-1)
    tl = box[np.argmin(s)]; br = box[np.argmax(s)]; tr = box[np.argmin(d)]; bl = box[np.argmax(d)]
    src = np.float32([tl, tr, br, bl]); dst = np.float32([[0, 0], [TW, 0], [TW, TH], [0, TH]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(rot, M, (TW, TH))

def canon_v2(crop, theta):
    h, w = crop.shape[:2]; s = int(np.hypot(w, h)) + 6
    canvas = np.zeros((s, s, 3), np.uint8); y0, x0 = (s - h) // 2, (s - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = crop
    M = cv2.getRotationMatrix2D((s / 2.0, s / 2.0), theta, 1.0)
    rot = cv2.warpAffine(canvas, M, (s, s), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    g = cv2.cvtColor(rot, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(g, 85, 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return _warp_quad(rot, m)

class Matcher2:
    def __init__(self, npz_path):
        z = np.load(npz_path, allow_pickle=True)
        self.tiles = [str(t) for t in z["tiles"]]
        self.feats = np.stack([_feat(im) for im in z["imgs"]])
        self.feats = self.feats / (np.linalg.norm(self.feats, axis=1, keepdims=True) + 1e-6)

    def match(self, crop, angles=(0, 15, 30, 345, 330, 45, 315)):
        best = None; per = {}
        for th in angles:
            c = canon_v2(crop, th)
            if c is None: continue
            f = _feat(c); f = f / (np.linalg.norm(f) + 1e-6)
            sims = self.feats @ f; i = int(np.argmax(sims)); s = float(sims[i]); tile = self.tiles[i]
            if best is None or s > best[1]: best = (tile, s, th)
            if tile not in per or s > per[tile][0]: per[tile] = (s, th)
        if best is None: return {"tile": "", "score": 0, "angle": 0, "top3": []}
        ranked = sorted(per.items(), key=lambda kv: -kv[1][0])[:3]
        return {"tile": best[0], "score": round(best[1], 3), "angle": int(best[2]), "top3": [(k, round(v[0], 3), int(v[1])) for k, v in ranked]}
