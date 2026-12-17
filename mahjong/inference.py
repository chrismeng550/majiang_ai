# -*- coding: utf-8 -*-
"""剩余牌池统计与约束随机抽样基线。

本模块只解决“在公开信息和牌张数量约束下，未知牌有哪些组合可能”，
**不是**对手行为预测器，也不输出未经校准的真实持牌概率。
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Any, Iterable, Mapping, Optional

from .errors import TileConservationError
from .rules import _as_config, get_tile_spec
from .tiles import tile_counts


def remaining_tile_counts(
    visible_tiles: Iterable[str],
    rules: Any,
    strict: bool = True,
) -> dict[str, int]:
    """从规则牌池中扣除已公开牌张，返回每种牌的剩余数量。

    参数:
        visible_tiles: 已公开/已识别的牌张列表（可重复）。
        rules: 规则字典或 RuleSet。
        strict: 为 True 时，若出现未知牌名或某种牌超过规则张数，抛出 TileConservationError；
                为 False 时将剩余数量截断到 0。
    """
    cfg = _as_config(rules)
    spec = get_tile_spec(cfg)
    used = tile_counts(visible_tiles)
    unknown = [tile for tile in used if tile not in spec.copies]
    overflow = {
        tile: n for tile, n in used.items()
        if tile in spec.copies and n > spec.copies[tile]
    }
    if strict and (unknown or overflow):
        parts = []
        if unknown:
            parts.append(f"不在当前牌集合 {spec.set_id} 中的牌：{'、'.join(unknown)}")
        if overflow:
            parts.append(
                "超过规则张数的牌：" + "、".join(f"{t}×{n}" for t, n in overflow.items())
            )
        raise TileConservationError("剩余牌池统计失败：" + "；".join(parts))

    result: dict[str, int] = {}
    for tile in spec.tiles:
        remaining = spec.copies[tile] - used.get(tile, 0)
        result[tile] = max(0, remaining) if not strict else remaining
    return result


def unknown_pool_counts(
    state: Any,
    rules: Any,
    own_hand: Optional[Iterable[str]] = None,
    strict: bool = True,
) -> dict[str, int]:
    """计算“对手暗手 + 牌墙”的未知牌池。

    参数:
        state: GameState 实例，使用其 ``public_tiles``。
        rules: 规则配置。
        own_hand: 观察者自己的暗手牌（可选）。公开信息 + 自己手牌 = 观察者已知信息。
        strict: 是否严格检查牌张超限。
    """
    known: list[str] = list(state.public_tiles)
    if own_hand:
        known.extend(own_hand)
    return remaining_tile_counts(known, rules, strict=strict)


def sample_unknown_hands(
    counts: Mapping[str, int],
    hand_sizes: Mapping[str, int],
    n_samples: int = 500,
    seed: int = 7,
    wall_size: Optional[int] = None,
) -> list[dict[str, list[str]]]:
    """从剩余牌池无放回随机分配各玩家暗手，返回候选样本列表。

    参数:
        counts: 每种牌的剩余数量。
        hand_sizes: 玩家 -> 暗手张数，例如 ``{"下家": 13, "对家": 13, "上家": 13}``。
        n_samples: 生成样本数。
        seed: 随机种子，保证可复现。
        wall_size: 可选，要求牌池在发完这些暗手后至少还要剩下 ``wall_size`` 张作为牌墙。

    返回:
        样本列表；每个样本是“玩家 -> 排序后的牌名列表”。
        若牌池不足以满足约束，返回空列表（由调用方决定如何提示）。
    """
    if n_samples < 0:
        raise ValueError("n_samples 不能为负数")
    if wall_size is not None and wall_size < 0:
        raise ValueError("wall_size 不能为负数")
    for tile, count in counts.items():
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"牌 {tile} 的剩余数量必须是非负整数，收到：{count!r}")
    for player, size in hand_sizes.items():
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ValueError(f"玩家 {player} 的手牌张数必须是非负整数，收到：{size!r}")

    pool: list[str] = [tile for tile, count in counts.items() for _ in range(count)]
    need = sum(hand_sizes.values())
    if len(pool) < need + (wall_size or 0):
        return []
    if n_samples == 0 or need == 0:
        return [{} for _ in range(n_samples)] if need == 0 else []

    rng = random.Random(seed)
    samples: list[dict[str, list[str]]] = []
    players = list(hand_sizes.keys())
    for _ in range(n_samples):
        draw = pool[:]
        rng.shuffle(draw)
        offset = 0
        sample: dict[str, list[str]] = {}
        for player in players:
            size = hand_sizes[player]
            sample[player] = sorted(draw[offset:offset + size])
            offset += size
        samples.append(sample)
    return samples


def summarize_unknown_pool(
    counts: Mapping[str, int],
    hand_sizes: Mapping[str, int],
    wall_size: Optional[int] = None,
) -> dict[str, Any]:
    """汇总未知牌池约束，便于界面展示和诊断。"""
    pool_size = sum(counts.values())
    need = sum(hand_sizes.values())
    return {
        "pool_size": pool_size,
        "hand_need": need,
        "wall_size": wall_size if wall_size is not None else pool_size - need,
        "feasible": pool_size >= need + (wall_size or 0),
        "remaining_by_tile": dict(counts),
        "hand_sizes": dict(hand_sizes),
    }
