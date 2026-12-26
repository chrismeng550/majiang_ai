# -*- coding: utf-8 -*-
"""开放集"是否牌面"拒绝门（C_perc_r2）。

给每个桌面候选行一个 p(是牌面)，低于阈值则判为"不是麻将牌"，用于治"把牌墙白侧面/立牌/手/杂物
识别成麻将"。特征只用 analyze_frame 已产出的行字段（face_score / box 宽高比 / sharpness /
brightness / contrast），因此无需再跑分类器、无需读画面，成本可忽略。

- 开关：环境变量 ``MAHJONG_TILE_GATE``（默认 ``0`` 关闭）。仅当离线双口径验收通过才改默认 1。
- 模型：同目录 ``tile_gate_model.json``（小 json，非权重）。缺失/损坏 → 自动禁用，不报错。
- 阈值：可用 ``MAHJONG_TILE_GATE_THR`` 覆盖模型内置阈值。
- 只新增 ``tile_gate_p`` 字段与"整行丢弃"，不改动原 34 类牌名/conf/box 语义。
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

_HERE = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = _HERE / "tile_gate_model.json"
_FEATURES = ("face_fraction", "aspect", "sharpness", "brightness", "contrast")

_cache: dict[str, Any] = {"path": None, "model": None, "loaded": False}


def _env_flag(name: str, default: str = "0") -> bool:
    return str(os.environ.get(name, default)).strip().lower() not in ("0", "false", "off", "no", "")


def enabled() -> bool:
    """门是否启用（默认关）。"""
    return _env_flag("MAHJONG_TILE_GATE", "0")


def threshold(model: Mapping[str, Any]) -> float:
    ov = str(os.environ.get("MAHJONG_TILE_GATE_THR", "") or "").strip()
    if ov:
        try:
            return float(ov)
        except ValueError:
            pass
    return float(model.get("threshold", 0.5))


def load(path: Optional[str] = None) -> Optional[dict]:
    """加载模型 json；缺失/损坏返回 None（调用方据此禁用，不抛错）。进程内缓存。"""
    p = Path(path) if path else DEFAULT_MODEL_PATH
    if _cache["loaded"] and _cache["path"] == str(p):
        return _cache["model"]
    model: Optional[dict] = None
    try:
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            need = ("mu", "sd", "w", "feat_names")
            if all(k in raw for k in need) and len(raw["mu"]) == len(raw["w"]) - 1 == len(raw["feat_names"]):
                model = raw
    except Exception:
        model = None
    _cache["path"] = str(p); _cache["model"] = model; _cache["loaded"] = True
    return model


def features_from_row(row: Mapping[str, Any]) -> Optional[list[float]]:
    box = row.get("box") or []
    if len(box) < 4:
        return None
    try:
        bw = max(1.0, float(box[2]) - float(box[0]))
        bh = max(1.0, float(box[3]) - float(box[1]))
        return [
            float(row.get("face_score") or 0.0),
            bw / bh,
            float(row.get("sharpness") or 0.0) / 1000.0,
            float(row.get("brightness") or 0.0) / 255.0,
            float(row.get("contrast") or 0.0) / 255.0,
        ]
    except (TypeError, ValueError):
        return None


def score_row(row: Mapping[str, Any], model: Mapping[str, Any]) -> Optional[float]:
    """返回 p(是牌面)；特征不可算返回 None（视为放行，不误杀）。"""
    f = features_from_row(row)
    if f is None:
        return None
    mu = model["mu"]; sd = model["sd"]; w = model["w"]
    if len(mu) != len(f):
        return None
    z = 0.0
    for i, v in enumerate(f):
        s = sd[i] if abs(sd[i]) > 1e-6 else 1.0
        z += ((v - mu[i]) / s) * w[i]
    z += w[-1]  # 偏置
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def gate_rows(rows: Sequence[Mapping[str, Any]], model: Optional[Mapping[str, Any]] = None,
              thr: Optional[float] = None) -> tuple[list, int]:
    """按门过滤：保留 p>=thr 的行，丢弃 p<thr；给保留行写入 tile_gate_p。
    model 缺失 → 原样返回（禁用）。返回 (kept, n_rejected)。"""
    if model is None:
        model = load()
    if not model:
        return list(rows), 0
    t = threshold(model) if thr is None else float(thr)
    kept: list = []
    rej = 0
    for r in rows:
        p = score_row(r, model)
        if p is None or p >= t:
            try:
                r["tile_gate_p"] = round(float(p), 4) if p is not None else None
            except Exception:
                pass
            kept.append(r)
        else:
            rej += 1
    return kept, rej
