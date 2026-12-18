# -*- coding: utf-8 -*-
"""手牌分析：向听数、进张（有效牌）、推荐打牌，以及暗牌概率推断。

说明
----
- 向听/进张只做**通用牌型**分析：标准型（4 面子 + 1 将）与七小对，不含番种限制
  （海南麻将“有番才能胡”的番种约束、齐齐哈尔听牌准入条件在其它模块单独检查）。
- 暗牌推断使用**均匀先验基线**：对手暗牌视为从“未见牌池”中随机抽取，按超几何分布
  计算某张牌出现在对手暗牌中的概率。它不结合出牌行为，只是可解释的基线概率，
  界面会明确标注“未校准基线”。
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from math import comb
from typing import Any, Mapping, Optional, Sequence

from .rules import get_tile_spec
from .tiles import tile_rank, tile_suit

SUITS = ("万", "筒", "条")


# ---------------------------------------------------------------------------
# 向听数（标准型 + 七小对）
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _suit_options(state: tuple[int, ...]) -> frozenset[tuple[int, int]]:
    """返回一个花色（9 个点数计数）能拆出的全部 (面子数, 搭子数) 组合。"""
    try:
        first = next(i for i, c in enumerate(state) if c > 0)
    except StopIteration:
        return frozenset({(0, 0)})
    results: set[tuple[int, int]] = set()
    counts = list(state)

    def _collect(delta_m: int, delta_t: int) -> None:
        for m, t in _suit_options(tuple(counts)):
            results.add((m + delta_m, t + delta_t))

    # 1) 弃掉这张牌不用
    counts[first] -= 1
    _collect(0, 0)
    counts[first] += 1
    # 2) 刻子
    if state[first] >= 3:
        counts[first] -= 3
        _collect(1, 0)
        counts[first] += 3
    # 3) 顺子
    if first <= 6 and state[first + 1] > 0 and state[first + 2] > 0:
        counts[first] -= 1
        counts[first + 1] -= 1
        counts[first + 2] -= 1
        _collect(1, 0)
        counts[first] += 1
        counts[first + 1] += 1
        counts[first + 2] += 1
    # 4) 对子当搭子
    if state[first] >= 2:
        counts[first] -= 2
        _collect(0, 1)
        counts[first] += 2
    # 5) 两面/边张搭子
    if first <= 7 and state[first + 1] > 0:
        counts[first] -= 1
        counts[first + 1] -= 1
        _collect(0, 1)
        counts[first] += 1
        counts[first + 1] += 1
    # 6) 坎张搭子
    if first <= 6 and state[first + 2] > 0:
        counts[first] -= 1
        counts[first + 2] -= 1
        _collect(0, 1)
        counts[first] += 1
        counts[first + 2] += 1
    return frozenset(results)


def _split_suits(counts: Mapping[str, int], tiles: Sequence[str]) -> tuple[list[tuple[int, ...]], list[int]]:
    suit_arrays: list[tuple[int, ...]] = []
    for suit in SUITS:
        suit_arrays.append(tuple(int(counts.get(f"{r}{suit}", 0)) for r in range(1, 10)))
    honors = [int(counts.get(t, 0)) for t in tiles if tile_rank(t) is None]
    return suit_arrays, honors


def _standard_shanten(counts: Mapping[str, int], tiles: Sequence[str], melds: int = 0) -> int:
    suit_arrays, honors = _split_suits(counts, tiles)
    honor_options = {(0, 0)}
    for c in honors:
        m, rem = divmod(c, 3)
        t = 1 if rem >= 2 else 0
        honor_options = {(om + m, ot + t) for om, ot in honor_options}
    suit_opts = [_suit_options(arr) for arr in suit_arrays]

    best = 8

    def evaluate(pair_bonus: int) -> None:
        nonlocal best
        combined = honor_options
        for opts in suit_opts:
            combined = {(m1 + m2, t1 + t2) for m1, t1 in combined for m2, t2 in opts}
        for m, t in combined:
            total_m = melds + m
            if total_m > 4:
                continue
            t_eff = min(t, 4 - total_m)
            shanten = 8 - 2 * total_m - t_eff - pair_bonus
            if shanten < best:
                best = shanten

    # 不指定将牌
    evaluate(0)
    # 枚举将牌（从手牌里拿掉一对）
    for tile, c in counts.items():
        if c >= 2:
            reduced = dict(counts)
            reduced[tile] = c - 2
            suit_arrays2, honors2 = _split_suits(reduced, tiles)
            honor_opts2 = {(0, 0)}
            for hc in honors2:
                m, rem = divmod(hc, 3)
                t = 1 if rem >= 2 else 0
                honor_opts2 = {(om + m, ot + t) for om, ot in honor_opts2}
            combined = honor_opts2
            for arr in suit_arrays2:
                opts = _suit_options(arr)
                combined = {(m1 + m2, t1 + t2) for m1, t1 in combined for m2, t2 in opts}
            for m, t in combined:
                total_m = melds + m
                if total_m > 4:
                    continue
                t_eff = min(t, 4 - total_m)
                shanten = 8 - 2 * total_m - t_eff - 1
                if shanten < best:
                    best = shanten
    return best


def _seven_pairs_shanten(counts: Mapping[str, int]) -> int:
    pairs = sum(c // 2 for c in counts.values())
    kinds = sum(1 for c in counts.values() if c > 0)
    return 6 - pairs + max(0, 7 - kinds)


def shanten(hand: Sequence[str], rules: Mapping[str, Any], melds: int = 0) -> int:
    """返回手牌的最小向听数（-1 表示已和牌，0 表示听牌）。"""
    spec = get_tile_spec(rules)
    counts = Counter(t for t in hand if t in spec.copies)
    standard = _standard_shanten(counts, spec.tiles, melds=melds)
    seven = _seven_pairs_shanten(counts) if melds == 0 else 99
    return int(min(standard, seven))


# ---------------------------------------------------------------------------
# 进张 / 推荐打牌
# ---------------------------------------------------------------------------

def effective_tiles(
    hand: Sequence[str],
    remaining: Mapping[str, int],
    rules: Mapping[str, Any],
    melds: int = 0,
) -> tuple[int, list[dict[str, Any]]]:
    """计算当前手牌的有效牌（摸到后能降低向听数的牌）与剩余张数。"""
    spec = get_tile_spec(rules)
    base = shanten(hand, rules, melds=melds)
    result: list[dict[str, Any]] = []
    for tile in spec.tiles:
        if int(remaining.get(tile, 0)) <= 0:
            continue
        new_hand = list(hand) + [tile]
        if shanten(new_hand, rules, melds=melds) < base:
            result.append({"tile": tile, "remaining": int(remaining.get(tile, 0))})
    result.sort(key=lambda item: (-item["remaining"], item["tile"]))
    return base, result


def _melds_from_hand_size(n: int) -> Optional[int]:
    """根据本家手牌张数推断已副露的面子数（13 张制：1/4/7/10/13 或 2/5/8/11/14）。"""
    if n <= 0:
        return None
    if n % 3 == 1 and n <= 13:
        return (13 - n) // 3
    if n % 3 == 2 and n <= 14:
        return (14 - n) // 3
    return None


def analyze_hand(
    hand: Sequence[str],
    remaining: Mapping[str, int],
    rules: Mapping[str, Any],
    top_n: int = 3,
) -> dict[str, Any]:
    """分析手牌：向听数、进张、推荐打牌（仅标准型 + 七小对，不含番种限制）。

    支持带副露的手牌：根据手牌张数推断已副露面子数（如 7 张 = 2 组副露、11 张 = 1 组副露）。
    """
    spec = get_tile_spec(rules)
    tiles = [t for t in hand if t in spec.copies]
    n = len(tiles)
    melds = _melds_from_hand_size(n)
    if melds is None:
        return {
            "available": False,
            "hand_count": n,
            "note": f"手牌识别为 {n} 张（不符合 13/14 张制的手牌结构），暂不做向听/进张分析。",
        }
    base = shanten(tiles, rules, melds=melds)
    shanten_label = "已和牌" if base < 0 else ("听牌" if base == 0 else f"{base} 向听")
    if n % 3 == 1:  # 13 张制听牌前的手牌：直接算进张
        _, waits = effective_tiles(tiles, remaining, rules, melds=melds)
        return {
            "available": True,
            "hand_count": n,
            "melds": melds,
            "shanten": base,
            "shanten_label": shanten_label,
            "waits": waits,
            "waits_total": sum(w["remaining"] for w in waits),
            "recommendations": [],
            "note": "向听/进张基于标准型 + 七小对通用牌型（已按手牌张数推断副露数），未叠加番种或听牌准入限制。",
        }
    # 14 张制：枚举打出一张后的向听与进张
    recommendations: list[dict[str, Any]] = []
    for discard in sorted(set(tiles)):
        rest = list(tiles)
        rest.remove(discard)
        s = shanten(rest, rules, melds=melds)
        _, waits = effective_tiles(rest, remaining, rules, melds=melds)
        recommendations.append({
            "discard": discard,
            "shanten": s,
            "shanten_label": "已和牌" if s < 0 else ("听牌" if s == 0 else f"{s} 向听"),
            "waits": waits,
            "waits_total": sum(w["remaining"] for w in waits),
        })
    recommendations.sort(key=lambda r: (r["shanten"], -r["waits_total"]))
    return {
        "available": True,
        "hand_count": n,
        "melds": melds,
        "shanten": base,
        "shanten_label": shanten_label,
        "waits": [],
        "waits_total": 0,
        "recommendations": recommendations[:max(1, int(top_n))],
        "note": "向听/进张基于标准型 + 七小对通用牌型（已按手牌张数推断副露数），未叠加番种或听牌准入限制。",
    }


# ---------------------------------------------------------------------------
# 暗牌概率推断（均匀先验基线）
# ---------------------------------------------------------------------------

def presence_probability(unseen_total: int, count: int, hand_size: int) -> float:
    """从 U 张未见牌中抽 n 张，某张牌（池中 c 张）至少出现 1 张的概率。"""
    if unseen_total <= 0 or count <= 0 or hand_size <= 0:
        return 0.0
    n = min(int(hand_size), int(unseen_total))
    if n <= 0:
        return 0.0
    if count >= unseen_total:
        return 1.0
    try:
        return 1.0 - comb(unseen_total - count, n) / comb(unseen_total, n)
    except (ValueError, ZeroDivisionError):
        return 0.0


def infer_hidden_tiles(
    remaining: Mapping[str, int],
    hand_size: int = 13,
    top_n: int = 6,
    exclude: Sequence[str] = (),
) -> dict[str, Any]:
    """根据未见牌池推断一组暗牌（如某对手 13 张手牌）最可能包含哪些牌。"""
    excluded = set(exclude)
    pool = {t: int(c) for t, c in remaining.items() if int(c) > 0 and t not in excluded}
    unseen_total = sum(pool.values())
    n = min(int(hand_size), unseen_total)
    rows = []
    for tile, c in pool.items():
        rows.append({
            "tile": tile,
            "remaining": c,
            "prob": round(presence_probability(unseen_total, c, n), 4),
            "single_prob": round(c / unseen_total, 4) if unseen_total else 0.0,
        })
    rows.sort(key=lambda r: (-r["prob"], -r["remaining"], r["tile"]))
    return {
        "hand_size": n,
        "unseen_total": unseen_total,
        "top": rows[:max(1, int(top_n))],
        "single_top": sorted(rows, key=lambda r: (-r["single_prob"], r["tile"]))[:max(1, int(top_n))],
        "method": "uniform_hypergeometric_baseline",
        "note": "均匀先验基线：假设暗牌从未见牌池随机抽取，未结合出牌行为；仅作概率参考，不是校准概率。",
    }
