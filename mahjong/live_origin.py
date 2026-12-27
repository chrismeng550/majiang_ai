# -*- coding: utf-8 -*-
"""RT_arch R5 —— 手来向估计 / 归属侧别纯函数簇（逐字搬自 live_server 模块级，零逻辑改动）。

职责：从“出牌瞬间的密帧/追拍帧”估计这张牌来自哪一侧（手来向 origin），以及把侧别映射到玩家
（bottom=我 / left=上家 / top=对家 / right=下家）：
- `_origin_hint_usable` / `_origin_v2_enabled` / `_origin_calib_enabled`：入口与开关（纯读 env，默认值原样）；
- `_side_from_origin_vector`：位移向量 → 四侧（几何判定，无状态）；
- `_origin_moving_skin_blobs` / `_origin_skin_blobs` / `_origin_pick_samples`：手区肤色团提取与多帧采样；
- `_estimate_origin_enhanced`：v2 主估计（形状门槛 + 跨帧投票）；
- Step 5A-R2 校准层：`_origin_blob_side_prior` / `_origin_window_frames` / `_origin_calib_conf` /
  `_origin_predict_window` / `_estimate_origin_calibrated`：侧别先验归一、多窗口投票、conf 校准映射、A/B 窗否决。

本簇全部为“输入 frames/参数 → 输出估计结果”的纯函数：AST 审计（r5_audit.py）确认 13 个函数
零模块全局写、零 `global` 声明、零共享可变对象变异（无缓存 dict/list 被就地改写）。

导入说明（与 live_routes/live_worker 同一循环安全模式）：顶层只 `from . import live_server as _LS`
（不取名字）；函数体内所有非内建自由名——阈值常量（ORIGIN_*）、`_env_flag`、`skin_mask`、`math`、
以及同簇互引——在调用时经 `_LS.<name>` 从 live_server 命名空间运行时解析，与搬运前在同一 globals
里查找完全等价：测试对 live_server 属性（含 _env_flag/常量的 monkeypatch）继续生效。
live_server 尾部按模块 import 本模块（本簇 def 的默认参数需 live_server 常量已定义，且双向 import
顺序都要求顶层只按模块名绑定）；13 个原名由本模块尾部回填进 live_server globals（见下方回填注释），
所有调用点一字未改。
"""
from typing import Any, Optional

from collections.abc import Sequence

from . import live_server as _LS  # 仅模块对象引用，无初始化顺序依赖


# ---------------------------------------------------------------------------
# Step 5A：手来向 v2（放牌后回收窗口也能判来向）——本簇函数逐字搬自 live_server（原 docstring 随迁）
# ---------------------------------------------------------------------------


def _origin_hint_usable(origin: Any) -> bool:
    """手来向证据达到记忆层的最低采信门限；强弱归属仍由 TableMemory 再判定。

    校准结果（calib=True）经多窗口投票，允许 1 个样本（旧语义对非校准结果不变：仍要 >=2）。"""
    try:
        min_samples = 1 if origin.get("calib") else _LS.ORIGIN_CAPTURE_MIN_SAMPLES
        return bool(
            origin.get("player")
            and int(origin.get("samples") or 0) >= min_samples
            and float(origin.get("confidence") or 0.0) >= _LS.ORIGIN_CAPTURE_MIN_CONF
            and not origin.get("ambiguous")
        )
    except Exception:
        return False


def _origin_v2_enabled() -> bool:
    """动态链路是否启用手来向 v2 增强（默认开；MAHJONG_ORIGIN_V2=0 回退旧 detect_hand_origin）。"""
    return _LS._env_flag("MAHJONG_ORIGIN_V2")


def _origin_calib_enabled() -> bool:
    """是否启用 v2.1 校准层（侧别先验/形状门槛/多窗口投票/conf 映射；默认开，=0 回退 v2 原值）。"""
    return _LS._env_flag("MAHJONG_ORIGIN_CALIB")


def _side_from_origin_vector(dx: float, dy: float, nx: float, ny: float,
                             short_side: float, min_frac: float = 0.035) -> str:
    """由手部位移向量判断来向侧别；向量太小退回手位置最靠哪条画面边（中心附近返回 ""）。"""
    if max(abs(dx), abs(dy)) >= min_frac * max(1.0, float(short_side)):
        if abs(dx) >= abs(dy):
            return "right" if dx > 0 else "left"
        return "top" if dy < 0 else "bottom"
    dists = {"top": ny, "bottom": 1.0 - ny, "left": nx, "right": 1.0 - nx}
    s = min(dists, key=dists.get)
    return "" if dists[s] >= 0.45 else s


def _origin_moving_skin_blobs(frames: Sequence[tuple[float, Any]],
                              tile_center: tuple[float, float],
                              min_area_frac: float) -> list[list[dict[str, Any]]]:
    """逐帧提取“运动中的肤色块”（相对前一帧变化 >12 的肤色像素），聚成按帧的 blob 列表。

    blob = dict(t,cx,cy,x1,y1,x2,y2,area,dist,edges,nx,ny,w,h)；离落点超过 0.75 对角线的丢弃。
    """
    import cv2
    import numpy as np

    per_frame: list[list[dict[str, Any]]] = []
    prev_gray = None
    for tt, img in frames:
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blobs: list[dict[str, Any]] = []
        if prev_gray is not None:
            mask = _LS.skin_mask(img)
            diff = cv2.absdiff(gray, prev_gray)
            _, mv = cv2.threshold(diff, 12, 255, cv2.THRESH_BINARY)
            moving = cv2.bitwise_and(mask, mv)
            moving = cv2.dilate(moving, np.ones((5, 5), np.uint8), iterations=1)
            cs, _ = cv2.findContours(moving, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            diag = _LS.math.hypot(w, h)
            for c in cs:
                a = float(cv2.contourArea(c))
                if a < min_area_frac * w * h:
                    continue
                x, y, bw, bh = cv2.boundingRect(c)
                cx, cy = x + bw / 2.0, y + bh / 2.0
                dist = _LS.math.hypot(cx - tile_center[0], cy - tile_center[1])
                if dist > 0.75 * diag:
                    continue
                edges = []
                if y + bh >= h - 3:
                    edges.append("bottom")
                if x <= 3:
                    edges.append("left")
                if y <= 3:
                    edges.append("top")
                if x + bw >= w - 3:
                    edges.append("right")
                blobs.append({"t": float(tt), "cx": cx, "cy": cy, "x1": x, "y1": y,
                              "x2": x + bw, "y2": y + bh, "area": a, "dist": dist,
                              "edges": edges, "nx": cx / max(1.0, float(w)),
                              "ny": cy / max(1.0, float(h)), "w": bw, "h": bh})
        per_frame.append(blobs)
        prev_gray = gray
    return per_frame


def _origin_pick_samples(per_frame: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """每帧选离落点最近的运动肤色块作为“手”样本（多只手时先取最近的那只）。"""
    samples: list[dict[str, Any]] = []
    for blobs in per_frame:
        if not blobs:
            continue
        samples.append(min(blobs, key=lambda b: b["dist"]))
    return samples


def _origin_skin_blobs(frames: Sequence[tuple[float, Any]],
                       tile_center: tuple[float, float],
                       min_area_frac: float) -> list[list[dict[str, Any]]]:
    """逐帧提取静态肤色块（不要求运动差分；v2.1 校准窗口的帧里手臂可能全程在场）。

    blob 结构同 _origin_moving_skin_blobs。
    """
    import cv2

    per_frame: list[list[dict[str, Any]]] = []
    for tt, img in frames:
        h, w = img.shape[:2]
        mask = _LS.skin_mask(img)
        diag = _LS.math.hypot(w, h)
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs: list[dict[str, Any]] = []
        for c in cs:
            a = float(cv2.contourArea(c))
            if a < min_area_frac * w * h:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            cx, cy = x + bw / 2.0, y + bh / 2.0
            dist = _LS.math.hypot(cx - tile_center[0], cy - tile_center[1])
            if dist > 0.75 * diag:
                continue
            edges = []
            if y + bh >= h - 3:
                edges.append("bottom")
            if x <= 3:
                edges.append("left")
            if y <= 3:
                edges.append("top")
            if x + bw >= w - 3:
                edges.append("right")
            blobs.append({"t": float(tt), "cx": cx, "cy": cy, "x1": x, "y1": y,
                          "x2": x + bw, "y2": y + bh, "area": a, "dist": dist,
                          "edges": edges, "nx": cx / max(1.0, float(w)),
                          "ny": cy / max(1.0, float(h)), "w": bw, "h": bh})
        per_frame.append(blobs)
    return per_frame


def _estimate_origin_enhanced(frames: Sequence[tuple[float, Any]], tile_box: Optional[Sequence[float]],
                              min_area_frac: float = _LS.ORIGIN_MIN_AREA_FRAC) -> dict[str, Any]:
    """手来向 v2：不要求手“单调接近”牌——放牌后回收窗口（t→t+0.3→t+0.6）也能判来向。

    与 detect_hand_origin 同 schema（player/side/confidence/samples/votes/ambiguous）：
    1) 逐帧取“运动中的肤色块”，每帧选离落点最近的作为手样本；
    2) 向量票：离落点最近样本（放置时刻）→更早样本=伸手向量（1.0）、→更晚样本=收手向量（0.85）；
    3) 手区位置票：最早/最晚样本位置最靠哪条边（各 0.35）；
    4) confidence = share × sample_q × shape_q（2 样本 3 帧窗口校准到 0.663，可用但非强证据）；
       第二名票 >= 0.35×总票 → ambiguous，且 conf 打 8 折（低于可用线，交给轮转兜底）。
    """
    empty = {"player": "", "side": "", "confidence": 0.0, "samples": 0, "votes": {}, "ambiguous": False}
    if not frames or tile_box is None or len(frames) < 2:
        return empty
    h0, w0 = frames[0][1].shape[:2]
    tcx = (float(tile_box[0]) + float(tile_box[2])) / 2.0
    tcy = (float(tile_box[1]) + float(tile_box[3])) / 2.0
    per_frame = _LS._origin_moving_skin_blobs(frames, (tcx, tcy), min_area_frac)
    samples = _LS._origin_pick_samples(per_frame)
    if len(samples) < 2:
        return empty
    k = min(range(len(samples)), key=lambda i: samples[i]["dist"])
    kk = samples[k]
    votes: dict[str, float] = {}

    def add(side: str, weight: float) -> None:
        p = _LS._ORIGIN_SIDE_TO_PLAYER.get(side or "")
        if p and weight > 0:
            votes[p] = votes.get(p, 0.0) + weight

    if k > 0:
        s0 = samples[0]
        add(_LS._side_from_origin_vector(s0["cx"] - kk["cx"], s0["cy"] - kk["cy"],
                                     s0["nx"], s0["ny"], h0), 1.0)
    if k < len(samples) - 1:
        s1 = samples[-1]
        add(_LS._side_from_origin_vector(s1["cx"] - kk["cx"], s1["cy"] - kk["cy"],
                                     s1["nx"], s1["ny"], h0), 0.85)
    for b in (samples[0], samples[-1]):
        dists = {"top": b["ny"], "bottom": 1.0 - b["ny"], "left": b["nx"], "right": 1.0 - b["nx"]}
        add(min(dists, key=dists.get), 0.35)
    if not votes:
        return {**empty, "samples": len(samples)}
    total = sum(votes.values())
    ranked = sorted(votes.items(), key=lambda kv: -kv[1])
    player, top = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    share = top / total
    ambiguous = second >= 0.35 * total
    sample_q = min(1.0, 0.78 + 0.22 * (len(samples) - 2))
    shape_q = 1.0 if 0 < k < len(samples) - 1 else 0.85
    conf = share * sample_q * shape_q
    if ambiguous:
        conf *= 0.8
    side = (min(kk["edges"], key=lambda s: ("bottom", "left", "top", "right").index(s))
            if kk["edges"]
            else min({"top": kk["ny"], "bottom": 1.0 - kk["ny"], "left": kk["nx"],
                      "right": 1.0 - kk["nx"]}, key=lambda s: {"top": kk["ny"], "bottom": 1.0 - kk["ny"],
                                                               "left": kk["nx"], "right": 1.0 - kk["nx"]}[s]))
    return {"player": player, "side": side, "confidence": round(conf, 3),
            "samples": len(samples), "votes": {p: round(v, 2) for p, v in votes.items()},
            "ambiguous": ambiguous}


# ---------------------------------------------------------------------------
# Step 5A-R2：v2.1 校准层（侧别先验归一 / 形状门槛 / 多窗口投票 / conf 校准映射）
# ---------------------------------------------------------------------------


def _origin_calib_conf(raw: float) -> float:
    """raw 证据分 → 校准 conf（分箱线性插值，使 conf>=0.72 箱真实精度 >=80%）。"""
    x = max(0.0, min(1.0, float(raw)))
    for (x0, y0), (x1, y1) in zip(_LS.ORIGIN_CALIB_TABLE, _LS.ORIGIN_CALIB_TABLE[1:]):
        if x <= x1:
            return round(y0 + (y1 - y0) * (x - x0) / (x1 - x0), 3)
    return _LS.ORIGIN_CALIB_TABLE[-1][1]


def _origin_window_frames(frames: Any, t: float, lo: float, hi: float) -> list:
    """取 [t+lo, t+hi] 窗口内的帧（含边界），按时间升序。"""
    _eps = 1e-6
    try:
        got = [x for x in (frames or []) if lo - _eps <= float(x[0]) - float(t) <= hi + _eps]
    except (TypeError, ValueError):
        return []
    return sorted(got, key=lambda x: float(x[0]))


def _origin_blob_side_prior(b: dict) -> dict[str, float]:
    """运动肤色块的几何侧别先验（第一视角：底=我、左=上家、顶=对家、右=下家）。

    针对 v2 可用样本“偏下家/右侧”的系统性偏置做归一：
    - 贴底大臂（>=2 万像素）→ 我 3.2（近景本人大臂）；
    - 贴底小臂 → 右下玩家手臂为主（right 0.8 > bottom 0.6）；
    - 同时贴底+顶（横跨画面的近景手臂）或 贴顶+右且巨大（从右下伸到上方的长臂）→ 我 2.6；
    - 贴顶长条（宽高比 >=1.5 且偏左）→ 上家横伸手臂；贴顶短条 → 对家；
    - 未贴边 → 按中心最靠的边给 0.5 弱票。
    """
    w: dict[str, float] = {}
    e = set(b.get("edges") or [])
    try:
        area = float(b.get("area") or 0.0)
        bw = max(1.0, float(b.get("w") or 1.0))
        bh = max(1.0, float(b.get("h") or 1.0))
        nx = float(b.get("nx") if b.get("nx") is not None else 0.5)
        ny = float(b.get("ny") if b.get("ny") is not None else 0.5)
    except (TypeError, ValueError):
        return w
    ar = bw / bh
    if {"bottom", "top"} <= e:
        return {"bottom": 2.6}
    if "top" in e and "right" in e and area >= 20000.0:
        return {"bottom": 2.6}
    if "bottom" in e:
        if area >= 20000.0:
            w["bottom"] = 3.2
        else:
            w["right"] = 0.8
            w["bottom"] = 0.6
    if "left" in e:
        w["left"] = w.get("left", 0.0) + 1.3
    if "top" in e:
        if "left" in e or (ar >= 1.5 and nx < 0.75):
            w["left"] = w.get("left", 0.0) + 1.1
        else:
            w["top"] = w.get("top", 0.0) + 1.1
    if "right" in e and "bottom" not in e:
        w["right"] = w.get("right", 0.0) + 1.2
    if not e:
        dists = {"top": ny, "bottom": 1.0 - ny, "left": nx, "right": 1.0 - nx}
        s = min(dists, key=dists.get)
        w[s] = w.get(s, 0.0) + 0.5
    return w


def _origin_predict_window(frames: Sequence[tuple[float, Any]], tile_box: Optional[Sequence[float]],
                           min_area_frac: float = _LS.ORIGIN_MIN_AREA_FRAC) -> dict[str, Any]:
    """v2.1 单窗口估计：几何先验票（blob_side_prior×面积权重）+ 向量票 + 位置票。

    返回 player/side/raw/samples/share/votes/ambiguous/shape_full；
    raw = share × shape(0<k<n-1 完整接近-回收形状 1.0 否则 0.8) × sample_q(>=2 样本 1.0 否则 0.7)。
    """
    empty = {"player": "", "side": "", "raw": 0.0, "share": 0.0, "samples": 0,
             "votes": {}, "ambiguous": True, "shape_full": False}
    if not frames or tile_box is None or len(frames) < 2:
        return empty
    h0, w0 = frames[0][1].shape[:2]
    tcx = (float(tile_box[0]) + float(tile_box[2])) / 2.0
    tcy = (float(tile_box[1]) + float(tile_box[3])) / 2.0
    per_frame = _LS._origin_skin_blobs(frames, (tcx, tcy), min_area_frac)
    # 跨帧把 blob 聚成手部轨迹（位移 <=48px 关联），每条轨迹独立投票前先选“放牌手”轨迹
    tracks: list[list[dict]] = []
    active: list[list[dict]] = []
    for blobs in per_frame:
        used = set()
        new_active: list[list[dict]] = []
        for tr in active:
            last = tr[-1]
            best, bd = None, _LS.ORIGIN_LINK_PX
            for i, b in enumerate(blobs):
                if i in used:
                    continue
                d = _LS.math.hypot(b["cx"] - last["cx"], b["cy"] - last["cy"])
                if d < bd:
                    best, bd = i, d
            if best is not None:
                used.add(best)
                tr.append(dict(blobs[best]))
                new_active.append(tr)
            else:
                tracks.append(tr)
        for i, b in enumerate(blobs):
            if i in used:
                continue
            new_active.append([dict(b)])
        active = new_active
    tracks.extend(active)
    cands = []
    for tr in tracks:
        if not tr:
            continue
        k = min(range(len(tr)), key=lambda i: tr[i]["dist"])
        amax = max(b["area"] for b in tr)
        score = (amax ** 0.5) / (20.0 + tr[k]["dist"]) * (0.6 + 0.4 * min(1.0, len(tr) / 3.0))
        cands.append((score, tr, k))
    if not cands:
        return empty
    cands.sort(key=lambda x: -x[0])
    _score, tr, k = cands[0]
    votes: dict[str, float] = {}

    def add(side: str, weight: float) -> None:
        p = _LS._ORIGIN_SIDE_TO_PLAYER.get(side or "")
        if p and weight > 0:
            votes[p] = votes.get(p, 0.0) + weight

    kk = tr[k]
    if k > 0:
        s0 = tr[0]
        add(_LS._side_from_origin_vector(s0["cx"] - kk["cx"], s0["cy"] - kk["cy"],
                                     s0["nx"], s0["ny"], h0), 1.0)
    if k < len(tr) - 1:
        s1 = tr[-1]
        add(_LS._side_from_origin_vector(s1["cx"] - kk["cx"], s1["cy"] - kk["cy"],
                                     s1["nx"], s1["ny"], h0), 0.85)
    for b in tr:
        wt = min(1.2, 0.5 + b["area"] / 20000.0)
        for side, sw in _LS._origin_blob_side_prior(b).items():
            add(side, sw * wt)
    for b in (tr[0], tr[-1]):
        dists = {"top": b["ny"], "bottom": 1.0 - b["ny"], "left": b["nx"], "right": 1.0 - b["nx"]}
        add(min(dists, key=dists.get), 0.35)
    if not votes:
        return {**empty, "samples": len(tr)}
    total = sum(votes.values())
    ranked = sorted(votes.items(), key=lambda kv: -kv[1])
    player, top = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    share = top / total
    ambiguous = second >= 0.35 * total
    shape_full = len(tr) >= 2 and 0 < k < len(tr) - 1
    sample_q = 1.0 if len(tr) >= 2 else 0.7
    raw = round(share * (1.0 if shape_full else 0.8) * sample_q, 3)
    side = (min(kk["edges"], key=lambda s: ("bottom", "left", "top", "right").index(s))
            if kk.get("edges") else "")
    return {"player": player, "side": side, "raw": raw, "share": round(share, 3),
            "samples": len(tr), "votes": {p: round(v, 2) for p, v in votes.items()},
            "ambiguous": ambiguous, "shape_full": shape_full}


def _estimate_origin_calibrated(frames_a: Sequence[tuple[float, Any]],
                                frames_b: Sequence[tuple[float, Any]],
                                tile_box: Optional[Sequence[float]]) -> dict[str, Any]:
    """v2.1 多窗口投票 + conf 校准：A=t±0.4 全帧窗口为主，B=t→t+0.3/0.6 追拍窗口确认/否决。

    - 两窗口一致：raw=0.5*(rA+rB)+0.15（升）；
    - 冲突且 B 强（>=0.65）：整窗 ambiguous（否决，不给玩家）；
    - 冲突且 B 弱：取 A，raw 打 0.85 折；
    - 单窗口可用：A 折 0.9、B 折 0.7（A 窗口证据更完整）；
    - 最终 confidence = _origin_calib_conf(raw)。
    """
    empty = {"player": "", "side": "", "confidence": 0.0, "samples": 0, "votes": {},
             "ambiguous": False, "calib": True, "raw_conf": 0.0}
    if tile_box is None:
        return empty
    pA = _LS._origin_predict_window(frames_a, tile_box) if frames_a else {"player": "", "raw": 0.0, "ambiguous": True}
    pB = _LS._origin_predict_window(frames_b, tile_box) if frames_b else {"player": "", "raw": 0.0, "ambiguous": True}
    rA = float(pA.get("raw") or 0.0)
    rB = float(pB.get("raw") or 0.0)
    uA = bool(pA.get("player")) and not pA.get("ambiguous") and rA >= 0.45
    uB = bool(pB.get("player")) and not pB.get("ambiguous") and rB >= 0.45
    if uA and uB and pA["player"] == pB["player"]:
        raw, player, amb, agree, single = min(1.0, 0.5 * (rA + rB) + 0.15), pA["player"], False, True, None
    elif uA and uB:
        if rB >= _LS.ORIGIN_B_VETO:
            raw, player, amb, agree, single = round(0.55 * max(rA, rB), 3), "", True, False, None
        else:
            raw, player, amb, agree, single = round(rA * 0.85, 3), pA["player"], False, False, None
    elif uA:
        raw, player, amb, agree, single = round(rA * 0.9, 3), pA["player"], False, False, "A"
    elif uB:
        raw, player, amb, agree, single = round(rB * 0.7, 3), pB["player"], False, False, "B"
    else:
        return empty
    src = pA if (uA and (not uB or pA["player"] == pB["player"] or single is None)) else pB
    if uA and uB and pA["player"] != pB["player"]:
        src = pA
    samples = int((src or {}).get("samples") or 0)
    return {"player": player, "side": str((src or {}).get("side") or ""),
            "confidence": _LS._origin_calib_conf(raw), "samples": samples,
            "votes": dict((src or {}).get("votes") or {}), "ambiguous": amb,
            "calib": True, "agree": agree, "single": single,
            "raw_conf": round(float(raw), 3), "rA": rA, "rB": rB}

# 回填 live_server globals（等效 re-export，见模块头“导入说明”）。顺序约束决定不能用
# live_server 顶层 `from .live_origin import (...)`：
#  (1) _estimate_origin_enhanced/_origin_predict_window 的默认参数 ORIGIN_MIN_AREA_FRAC 在 def 期求值；
#  (2) 先 import live_origin 时，其 line 26 会触发 live_server 完整执行到尾部，那时本模块函数尚未定义，
#      live_server 侧顶层按名 import 必然拿不到属性。回填写入的正是 live_server.__dict__，与搬运前
#      名字就在 live_server globals 的解析槽位完全相同（调用点 LOAD_GLOBAL / 测试 setattr 均不变）。
_LS._origin_hint_usable = _origin_hint_usable
_LS._origin_v2_enabled = _origin_v2_enabled
_LS._origin_calib_enabled = _origin_calib_enabled
_LS._side_from_origin_vector = _side_from_origin_vector
_LS._origin_moving_skin_blobs = _origin_moving_skin_blobs
_LS._origin_pick_samples = _origin_pick_samples
_LS._origin_skin_blobs = _origin_skin_blobs
_LS._estimate_origin_enhanced = _estimate_origin_enhanced
_LS._origin_calib_conf = _origin_calib_conf
_LS._origin_window_frames = _origin_window_frames
_LS._origin_blob_side_prior = _origin_blob_side_prior
_LS._origin_predict_window = _origin_predict_window
_LS._estimate_origin_calibrated = _estimate_origin_calibrated
