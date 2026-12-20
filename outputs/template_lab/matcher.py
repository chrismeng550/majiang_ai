# -*- coding: utf-8 -*-
"""旋转搜索的模板配准匹配器（原型）：给定帧内 bbox，返回最像的牌名 / 分数 / 角度。"""
import cv2, numpy as np

TW, TH = 72, 104

def _features(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (TW, TH), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    e = cv2.magnitude(gx, gy); e = cv2.GaussianBlur(e, (3, 3), 0)
    e = (e - e.mean()) / (e.std() + 1e-6)
    return e.reshape(-1)

def _canon(crop, theta):
    h, w = crop.shape[:2]; s = int(np.hypot(w, h)) + 6
    canvas = np.zeros((s, s, 3), np.uint8)
    y0, x0 = (s - h) // 2, (s - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = crop
    M = cv2.getRotationMatrix2D((s / 2.0, s / 2.0), theta, 1.0)
    rot = cv2.warpAffine(canvas, M, (s, s), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    g = cv2.cvtColor(rot, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(g > 90)
    if len(xs) < 80: return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    if x1 - x0 < 12 or y1 - y0 < 12: return None
    return rot[y0:y1 + 1, x0:x1 + 1]

class TemplateMatcher:
    def __init__(self, npz_path):
        z = np.load(npz_path, allow_pickle=True)
        self.tiles = [str(t) for t in z["tiles"]]
        self.feats = np.stack([_features(im) for im in z["imgs"]])
        self.feats = self.feats / (np.linalg.norm(self.feats, axis=1, keepdims=True) + 1e-6)

    def match(self, crop, step=12, angles=None):
        angles = angles if angles is not None else range(0, 360, step)
        best = None; per_tile = {}
        for th in angles:
            c = _canon(crop, th)
            if c is None: continue
            f = _features(c); f = f / (np.linalg.norm(f) + 1e-6)
            sims = self.feats @ f
            i = int(np.argmax(sims)); s = float(sims[i]); tile = self.tiles[i]
            if best is None or s > best[1]:
                best = (tile, s, th)
            if tile not in per_tile or s > per_tile[tile][0]:
                per_tile[tile] = (s, th)
        ranked = sorted(per_tile.items(), key=lambda kv: -kv[1][0])[:3]
        return {"tile": best[0], "score": round(best[1], 3), "angle": int(best[2]),
                "top3": [(k, round(v[0], 3), int(v[1])) for k, v in ranked]}
