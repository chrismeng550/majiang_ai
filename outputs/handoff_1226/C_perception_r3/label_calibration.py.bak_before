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


def remap_trusted_det(
    det_tile: str,
    det_conf: float,
    cls_tile: str = "",
    cls_votes: int = 0,
    cls_conf: float = 0.0,
    config: Optional[Mapping[str, Any]] = None,
) -> tuple[str, float]:
    """可信检测标签的定向混淆校正（纯函数，配置驱动；默认关闭时直通）。

    背景（2026-12-21，294 条标注）：桌面牌高置信检测标签 ``南风``（det_conf>=0.65）中，
    真值是 ``西风`` 的有 14 条、真值 ``南风`` 只有 3 条；其中真 ``南风`` 的四方向分类器
    都有较强支持（>=2 票且最高置信 >=0.55），而误判为 ``南风`` 的 ``西风`` 大多分类器不支持。
    因此配置一条规则：``from=南风, to=西风, min_det_conf=0.65``，若分类器 top=南风 且
    票数 >=2、置信 >=0.55 则保留南风，否则改成西风。

    配置位于 ``config/label_calibration.json`` 的 ``det_remap`` 段（与上面的 ``bias``
    独立开关）；段缺失/``enabled=false`` 时完全直通。
    """
    cfg = dict(config) if config is not None else load_config()
    spec = cfg.get("det_remap") or {}
    if not isinstance(spec, Mapping) or not spec.get("enabled"):
        return det_tile, float(det_conf)
    rules = spec.get("rules") or []
    if not isinstance(rules, list):
        return det_tile, float(det_conf)
    for rule in rules:
        if not isinstance(rule, Mapping):
            continue
        if str(rule.get("from") or "") != str(det_tile):
            continue
        try:
            if float(det_conf) < float(rule.get("min_det_conf", 0.0)):
                continue
        except (TypeError, ValueError):
            continue
        keep = rule.get("keep_if") or {}
        if isinstance(keep, Mapping) and keep:
            keep_tile = str(keep.get("tile") or "")
            if keep_tile and str(cls_tile) == keep_tile:
                votes_ok = int(cls_votes) >= int(keep.get("min_votes", 1))
                conf_ok = float(cls_conf) >= float(keep.get("min_conf", 0.0))
                # 单方向但置信度很高（>= single_vote_conf，默认 2.0 表示不启用）也保留
                single_ok = int(cls_votes) >= 1 and float(cls_conf) >= float(keep.get("single_vote_conf", 2.0))
                if (votes_ok and conf_ok) or single_ok:
                    continue
        to_tile = str(rule.get("to") or "")
        if to_tile:
            return to_tile, float(det_conf)
    return det_tile, float(det_conf)
