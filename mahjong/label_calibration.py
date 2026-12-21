# -*- coding: utf-8 -*-
"""桌面牌牌名的可配置后处理校准（P2）。

设计边界
--------
- 纯函数、零副作用：只根据配置对给定的分类概率做 logit 偏置，返回修正后的牌名/置信度。
- **只影响桌面牌**：手牌流程绝不调用本模块。
- ``enabled=false`` 或配置缺失时完全直通（输入什么返回什么），保证默认行为零风险。

配置见 ``config/label_calibration.json``：``bias`` 是每类 logit 偏置 ``b_c``，
``score' = log(p) + b_c``。离线依据见 ``outputs/calib/report.md``。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional

_DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "label_calibration.json"
_CACHE: Optional[dict[str, Any]] = None


def load_config(path: Optional[Any] = None) -> dict[str, Any]:
    """加载配置；文件缺失或 JSON 损坏时返回 ``enabled=false`` 的直通配置。"""
    global _CACHE
    if path is None:
        if _CACHE is not None:
            return _CACHE
        path = _DEFAULT_CONFIG
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("配置不是对象")
    except (OSError, ValueError):
        data = {"enabled": False, "bias": {}}
    data.setdefault("enabled", False)
    data.setdefault("bias", {})
    if path == _DEFAULT_CONFIG:
        _CACHE = data
    return data


def reset_cache() -> None:
    """测试用：清空配置缓存。"""
    global _CACHE
    _CACHE = None


def calibrate(
    tile: str,
    conf: float,
    probs: Any,
    classes: Any,
    config: Optional[Mapping[str, Any]] = None,
) -> tuple[str, float]:
    """对一次桌面牌分类结论做可配置的后处理。

    ``probs`` 是 34 维（或 4×34）概率，``classes`` 是对应的牌名序列；
    返回 ``(牌名, 置信度)``。开关关闭 / 配置缺失 / 概率无效时原样直通。
    """
    cfg = dict(config) if config is not None else load_config()
    if not cfg.get("enabled"):
        return tile, conf
    bias = cfg.get("bias") or {}
    if not isinstance(bias, dict) or not bias:
        return tile, conf
    try:
        import numpy as np

        p = np.asarray(probs, dtype=float)
        if p.ndim == 2:
            p = p.mean(axis=0)
        if p.size == 0 or p.size != len(classes):
            return tile, conf
        logits = np.log(np.clip(p, 1e-12, 1.0))
        cls = list(classes)
        for name, b in bias.items():
            if name in cls:
                logits[cls.index(name)] += float(b)
        idx = int(np.argmax(logits))
        new_tile = str(cls[idx])
        new_conf = float(p[idx])
        return new_tile, new_conf
    except Exception:
        return tile, conf
