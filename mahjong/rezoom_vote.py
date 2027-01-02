"""中央河牌二次识别线（DS 第十五轮）：裁剪放大 + 多帧投票，治感知错牌名。

治理目标：感知错牌名（7条≠7筒、1筒→1万 类）——整帧 640 宽检测输入下小牌分辨率不足。
本模块把中央区检测框裁剪放大 zoom 倍后送分类器二次识别，并按行身份（row_key）维护
多帧投票史，票数达 ``agree_need`` 的牌名才允许改判。

接口冻结：outputs/handoff_1400/DS/r15_rezoom_interface.md（v1）。
- 公共 API：``CentralRezoomVoter``（update/history/forget_before）+ ``rezoom_classify_once``。
- 开关：``MAHJONG_CENTRAL_REZOOM``（总开关，默认关=生产零消费点逐字节等价）、
  ``MAHJONG_REZOOM_DEBUG_VIEW``（验收画面字段，默认关）。
- 本模块**不进**现有识别主链热路径：生产消费侧（live_server/离线重放）仅在开关开启时
  显式调用；默认关时本模块零调用零影响。
- 别名表排除的感知错由本线感知侧补救——本模块不做别名归一（归一属对账口径，r13 表）。
"""
from __future__ import annotations

import os
from typing import Any, Optional, Sequence

import numpy as np


def rezoom_enabled() -> bool:
    """总开关：MAHJONG_CENTRAL_REZOOM="1" 才开；默认关。"""
    return str(os.environ.get("MAHJONG_CENTRAL_REZOOM") or "").strip() == "1"


def rezoom_debug_view() -> bool:
    """验收画面开关：MAHJONG_REZOOM_DEBUG_VIEW="1" 时输出诊断字段；默认关。"""
    return str(os.environ.get("MAHJONG_REZOOM_DEBUG_VIEW") or "").strip() == "1"


def _crop_zoom(frame: np.ndarray, box: Sequence[float], zoom: float) -> Optional[np.ndarray]:
    """按框裁剪并放大 zoom 倍（双线性）；框越界/退化返回 None。"""
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in box[:4])
    except (TypeError, ValueError, IndexError):
        return None
    h, w = frame.shape[:2]
    # 外扩 8% 保留牌边框纹理（纯框内裁剪会切掉牌面边缘特征）
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    px1 = max(0, int(round(x1 - bw * 0.08)))
    py1 = max(0, int(round(y1 - bh * 0.08)))
    px2 = min(w, int(round(x2 + bw * 0.08)))
    py2 = min(h, int(round(y2 + bh * 0.08)))
    if px2 - px1 < 8 or py2 - py1 < 8:
        return None
    crop = frame[py1:py2, px1:px2]
    if crop.size == 0:
        return None
    z = float(zoom)
    if z <= 1.001:
        return crop
    try:
        import cv2

        return cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_LINEAR)
    except Exception:
        return None


def _vote_winner(votes: Sequence[dict[str, Any]], agree_need: int) -> tuple[str, float, int]:
    """按票统计出赢家：(牌名, 平均置信, 该名票数)。无票返回 ("", 0.0, 0)。

    平票规则：平均置信高者优先；仍平则先达 agree_need 者优先（投票史时间序）。
    """
    if not votes:
        return ("", 0.0, 0)
    buckets: dict[str, list[float]] = {}
    order: dict[str, int] = {}
    for i, v in enumerate(votes):
        tile = str(v.get("tile") or "")
        if not tile:
            continue
        buckets.setdefault(tile, []).append(float(v.get("conf") or 0.0))
        order.setdefault(tile, i)
    if not buckets:
        return ("", 0.0, 0)
    best_tile = ""
    best_key: tuple[int, float, int] = (-1, -1.0, -1)
    for tile, confs in buckets.items():
        avg = sum(confs) / len(confs)
        key = (len(confs), avg, -order[tile])   # 票多 > 票均高 > 先出现
        if key > best_key:
            best_key = key
            best_tile = tile
    confs = buckets[best_tile]
    return (best_tile, sum(confs) / len(confs), len(confs))


class CentralRezoomVoter:
    """中央河牌二次识别 + 多帧投票器（按 row_key 挂票史）。

    参数（冻结默认见接口文档 §1.3）：
    - ``zoom``：裁剪放大倍率（>1 才放大）；
    - ``vote_win_s``：投票史时间窗（秒）——只统计 t ≥ 当前 t - vote_win_s 的票；
    - ``vote_hist_max``：单行投票史保留条数上限（时间升序，超出丢最旧）；
    - ``min_conf``：单帧二次识别置信低于该值不入票（防低质票污染）；
    - ``agree_need``：赢家票数低于该值不改判（只返回原牌名）。
    """

    def __init__(
        self,
        *,
        zoom: float = 2.0,
        vote_win_s: float = 2.0,
        vote_hist_max: int = 12,
        min_conf: float = 0.30,
        agree_need: int = 2,
    ) -> None:
        self.zoom = float(zoom)
        self.vote_win_s = float(vote_win_s)
        self.vote_hist_max = int(vote_hist_max)
        self.min_conf = float(min_conf)
        self.agree_need = int(agree_need)
        self._hist: dict[str, list[dict[str, Any]]] = {}

    def _clean(self, row_key: str, t_now: float) -> list[dict[str, Any]]:
        hist = self._hist.get(row_key) or []
        keep = [v for v in hist if float(v.get("t") or 0.0) >= t_now - self.vote_win_s]
        if len(keep) > self.vote_hist_max:
            keep = keep[-self.vote_hist_max:]
        self._hist[row_key] = keep
        return keep

    def update(
        self,
        frame: np.ndarray,
        box: Sequence[float],
        t: float,
        row_key: str,
        prior_tile: str = "",
        prior_conf: float = 0.0,
        *,
        engine: Any = None,
    ) -> dict[str, Any]:
        """对一帧一框做二次识别并入票，返回投票后结果（接口文档 §1.2）。

        ``engine``：GlassesVision 实例（须有 _classify_probs）；缺省惰性取共享引擎。
        二次识别失败/低置信不入票——结果原样返回输入牌名（conf 原样、n_votes 现有票数）。
        """
        t = float(t)
        key = str(row_key)
        cls_tile, cls_conf = "", 0.0
        if engine is None:
            from mahjong.vision_auto import get_vision_engine

            engine = get_vision_engine()
        crop = _crop_zoom(frame, box, self.zoom)
        if crop is not None:
            try:
                probs = engine._classify_probs([crop])
                if probs:
                    import numpy as _np

                    arr = _np.asarray(probs[0], dtype=_np.float32)
                    from mahjong.vision_auto import CLS_ORDER, class_to_tile

                    idx = int(_np.argmax(arr))
                    cls_tile = class_to_tile(CLS_ORDER[idx])
                    cls_conf = float(arr[idx])
            except Exception:
                cls_tile, cls_conf = "", 0.0
        hist = self._clean(key, t)
        if cls_tile and cls_conf >= self.min_conf:
            hist.append({"t": t, "tile": cls_tile, "conf": cls_conf})
            if len(hist) > self.vote_hist_max:
                hist = hist[-self.vote_hist_max:]
            self._hist[key] = hist
        win_tile, win_conf, win_n = _vote_winner(hist, self.agree_need)
        out_tile = prior_tile or ""
        out_conf = float(prior_conf)
        changed = False
        if win_tile and win_n >= self.agree_need:
            if not out_tile or win_tile != out_tile:
                changed = True
                out_conf = win_conf
            out_tile = win_tile
        return {
            "row_key": key,
            "tile": out_tile,
            "conf": out_conf,
            "n_votes": len(hist),
            "vote_hist": [dict(v) for v in hist],
            "changed": changed,
            "source": "rezoom_vote_v1",
            "cls_tile": cls_tile,
            "cls_conf": cls_conf,
        }

    def history(self, row_key: str) -> list:
        """只读：该行投票史副本（时间升序）。"""
        return [dict(v) for v in (self._hist.get(str(row_key)) or [])]

    def forget_before(self, t_keep: float) -> int:
        """时间窗清理：丢 t < t_keep - vote_win_s 的票（全部行），返回删除条数。"""
        cut = float(t_keep) - self.vote_win_s
        removed = 0
        for key in list(self._hist.keys()):
            keep = [v for v in self._hist[key] if float(v.get("t") or 0.0) >= cut]
            removed += len(self._hist[key]) - len(keep)
            if keep:
                self._hist[key] = keep
            else:
                self._hist.pop(key, None)
        return removed


def rezoom_classify_once(
    engine: Any, frame: np.ndarray, box: Sequence[float], *, zoom: float = 2.0
) -> tuple[str, float]:
    """无状态单帧直判：裁剪放大 → 分类器 → (牌名, 置信)。失败返回 ("", 0.0)。"""
    crop = _crop_zoom(frame, box, float(zoom))
    if crop is None:
        return ("", 0.0)
    try:
        probs = engine._classify_probs([crop])
        if not probs:
            return ("", 0.0)
        import numpy as _np

        arr = _np.asarray(probs[0], dtype=_np.float32)
        from mahjong.vision_auto import CLS_ORDER, class_to_tile

        idx = int(_np.argmax(arr))
        return (class_to_tile(CLS_ORDER[idx]), float(arr[idx]))
    except Exception:
        return ("", 0.0)
