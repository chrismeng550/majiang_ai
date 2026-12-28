# -*- coding: utf-8 -*-
"""P1 关联参数候选纯函数（默认关、零生产文件改动、不写死任何时间戳/坐标→牌名）。

2026-12-28 实跑结论（P1_bridge_1x_results.json / P1_attribution_results.json）：
- 未发现能在低帧率模拟与原生稀疏（以及稠密 0.3s）上“同时显著提升 P 和 R”的 (occlude_after, assoc_margin) 组合。
- 因此本模块只提供参数构造/实例覆盖的纯函数原语与默认关包装，所有实验 preset 默认均不可直接上线；
  调用方必须显式 enabled=True 才会返回非空覆盖，默认调用返回 {} / 原实例不变。
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

_WHITELIST = {
    "occlude_after": int,
    "lock_min_hits": int,
    "assoc_margin": float,
}

# 实跑测过的单参数实验档位（仅作可复现实验记录，非上线推荐；各自在稠密或部分步长上有 R 损失）
EXPERIMENTAL_PROFILES: dict[str, dict[str, Any]] = {
    "occl3_lowfps": {"occlude_after": 3},
    "occl2_lowfps": {"occlude_after": 2},
    "off": {},
}


def make_assoc_overrides(
    *,
    occlude_after: Optional[int] = None,
    assoc_margin: Optional[float] = None,
    lock_min_hits: Optional[int] = None,
    enabled: bool = False,
) -> dict[str, Any]:
    """纯函数：生成关联参数覆盖字典。enabled=False（默认）时恒返回空字典 {}。"""
    if not enabled:
        return {}
    out: dict[str, Any] = {}
    raw = {"occlude_after": occlude_after, "assoc_margin": assoc_margin, "lock_min_hits": lock_min_hits}
    for k, v in raw.items():
        if v is None:
            continue
        if k not in _WHITELIST:
            raise ValueError(f"unsupported key: {k}")
        if k in ("occlude_after", "lock_min_hits"):
            iv = int(v)
            if iv < 1:
                raise ValueError(f"{k} must be >= 1")
            out[k] = iv
        else:
            fv = float(v)
            if fv < 0.0:
                raise ValueError("assoc_margin must be >= 0")
            out[k] = fv
    return out


def candidate_from_profile(profile: str = "off", *, enabled: bool = False) -> dict[str, Any]:
    """从预设实验档位取覆盖参数（纯函数，默认 enabled=False → {}）。"""
    if profile not in EXPERIMENTAL_PROFILES:
        raise KeyError(f"unknown profile: {profile}")
    if not enabled or profile == "off":
        return {}
    return dict(EXPERIMENTAL_PROFILES[profile])


def apply_assoc_overrides(memory: Any, overrides: Optional[Mapping[str, Any]] = None, *, enabled: bool = False) -> Any:
    """把白名单参数只写到传入的实例上（默认 enabled=False 时完全不写实例，也不碰类属性）。"""
    if not enabled or not overrides:
        return memory
    for k, v in overrides.items():
        if k not in _WHITELIST:
            raise ValueError(f"override key not in whitelist: {k}")
        setattr(memory, k, _WHITELIST[k](v))
    return memory
