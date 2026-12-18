# -*- coding: utf-8 -*-
"""麻将牌基础模型：标准牌名、牌张集合、编码与校验工具。

设计原则
--------
1. 内部统一使用中文标准牌名（例如 "1万"、"东风"、"红中"、"春"），便于人工标注和阅读。
2. 基础 34 种牌（万/筒/条各 9 张 + 7 张字牌）始终可用；花牌单独定义，
   是否启用由规则配置中的 ``tile_set`` 决定，不把某一种玩法写死在代码里。
3. 所有牌名进入事件或状态前，都必须经过 :func:`parse_tile` 规范化。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Sequence

# ---------------------------------------------------------------------------
# 常量定义
# ---------------------------------------------------------------------------

# 数牌花色
SUITS = ("万", "筒", "条")

# 数牌：1万~9万、1筒~9筒、1条~9条，共 27 种
NUMBER_TILES = tuple(f"{n}{s}" for s in SUITS for n in range(1, 10))

# 字牌：四风 + 三元牌，共 7 种
HONOR_TILES = ("东风", "南风", "西风", "北风", "红中", "发财", "白板")
WINDS = ("东风", "南风", "西风", "北风")
DRAGONS = ("红中", "发财", "白板")

# 基础 34 种牌（不含花牌）
BASIC_TILE_NAMES = NUMBER_TILES + HONOR_TILES

# 向后兼容：旧版本中的 TILE_NAMES 表示基础 34 种牌
TILE_NAMES = BASIC_TILE_NAMES

# 常见 8 张花牌（是否使用由规则决定）
FLOWER_TILE_NAMES = ("春", "夏", "秋", "冬", "梅", "兰", "竹", "菊")

# 全部可识别的牌名（含花牌）
ALL_TILE_NAMES = BASIC_TILE_NAMES + FLOWER_TILE_NAMES

# 中文数字别名，用于把 "一万" 规范化为 "1万"
_CN_DIGITS = {"一": "1", "二": "2", "三": "3", "四": "4", "五": "5",
              "六": "6", "七": "7", "八": "8", "九": "9"}
_ALIASES = {f"{cn}{s}": f"{num}{s}" for cn, num in _CN_DIGITS.items() for s in SUITS}
# 常见字牌简写
_ALIASES.update({"东": "东风", "南": "南风", "西": "西风", "北": "北风",
                 "中": "红中", "发": "发财", "白": "白板"})

# 牌张排序索引
_TILE_ORDER = {name: idx for idx, name in enumerate(ALL_TILE_NAMES)}


# ---------------------------------------------------------------------------
# 牌张集合定义
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TileSetSpec:
    """一种牌张集合的定义。

    属性:
        set_id: 集合标识，写入规则配置的 ``tile_set`` 字段。
        tiles: 牌种顺序（不含重复牌）。
        copies: 每种牌对应的物理张数。
        flowers: 花牌列表。
        total: 物理牌总张数。
    """

    set_id: str
    tiles: tuple[str, ...]
    copies: dict[str, int]
    flowers: tuple[str, ...]
    total: int

    def pool(self) -> list[str]:
        """生成包含重复张数的完整牌池列表。"""
        return [tile for tile in self.tiles for _ in range(self.copies[tile])]


def _make_spec(set_id: str, flowers: Sequence[str] = ()) -> TileSetSpec:
    """构造牌张集合定义。花牌每种 1 张，基础牌每种 4 张。"""
    tiles = tuple(BASIC_TILE_NAMES) + tuple(flowers)
    copies = {tile: 4 for tile in BASIC_TILE_NAMES}
    for tile in flowers:
        copies[tile] = 1
    total = sum(copies.values())
    return TileSetSpec(set_id=set_id, tiles=tiles, copies=copies,
                       flowers=tuple(flowers), total=total)


def _make_custom_spec(
    set_id: str,
    tiles: Sequence[str],
    copies: int = 4,
    flowers: Sequence[str] = (),
) -> TileSetSpec:
    """构造自定义牌张集合：基础牌每种 copies 张，花牌每种 1 张。"""
    base_tiles = tuple(tiles)
    flower_tiles = tuple(flowers)
    copy_map = {tile: copies for tile in base_tiles}
    for flower in flower_tiles:
        copy_map[flower] = 1
    return TileSetSpec(
        set_id=set_id,
        tiles=base_tiles + flower_tiles,
        copies=copy_map,
        flowers=flower_tiles,
        total=sum(copy_map.values()),
    )


# 当前支持的牌集合：
# - basic_136：34 种基础牌 × 4 张；
# - basic_136_plus_flowers_144：基础牌 + 8 花（每种 1 张）；
# - basic_108_plus_zhong_112：齐齐哈尔麻将，万/筒/条 27 种 × 4 + 红中 × 4（无风牌、无花牌）。
TILE_SETS: dict[str, TileSetSpec] = {
    "basic_136": _make_spec("basic_136"),
    "basic_136_plus_flowers_144": _make_spec("basic_136_plus_flowers_144", FLOWER_TILE_NAMES),
    "basic_108_plus_zhong_112": _make_custom_spec(
        "basic_108_plus_zhong_112", NUMBER_TILES + ("红中",)
    ),
}


def get_tile_set(set_id: str) -> TileSetSpec:
    """按标识获取牌张集合；未知标识抛出中文异常。"""
    if set_id not in TILE_SETS:
        supported = "、".join(TILE_SETS)
        raise ValueError(f"未知牌张集合：{set_id}（当前支持：{supported}）")
    return TILE_SETS[set_id]


def build_tile_pool(set_id: str = "basic_136") -> list[str]:
    """生成完整物理牌池列表（每种牌按规则张数重复）。"""
    return get_tile_set(set_id).pool()


# ---------------------------------------------------------------------------
# 牌名解析与属性
# ---------------------------------------------------------------------------

def normalize_tile_name(name: str) -> str:
    """把用户输入规范化为标准牌名，不校验是否属于某个牌集合。"""
    if not isinstance(name, str):
        raise ValueError(f"牌名必须是字符串，收到：{type(name).__name__}")
    text = name.strip().replace(" ", "")
    if not text:
        raise ValueError("牌名不能为空")
    text = _ALIASES.get(text, text)
    if text not in _TILE_ORDER:
        raise ValueError(f"不支持的牌名：{name!r}")
    return text


def parse_tile(name: str, allowed_tiles: Optional[Iterable[str]] = None) -> str:
    """校验牌名并返回标准字符串。

    参数:
        name: 待校验牌名，支持 "一万" -> "1万" 等常见别名。
        allowed_tiles: 可选，限定牌必须属于该集合（如规则配置的牌池）。
    """
    canonical = normalize_tile_name(name)
    if allowed_tiles is not None and canonical not in set(allowed_tiles):
        raise ValueError(f"牌 {canonical} 不在当前规则允许的牌集合中")
    return canonical


def parse_tiles(names: Iterable[str], allowed_tiles: Optional[Iterable[str]] = None) -> list[str]:
    """批量规范化牌名。"""
    return [parse_tile(name, allowed_tiles) for name in names]


def is_flower_tile(name: str) -> bool:
    """判断是否为花牌。"""
    return normalize_tile_name(name) in FLOWER_TILE_NAMES


def is_number_tile(name: str) -> bool:
    """判断是否为数牌（万/筒/条）。"""
    return normalize_tile_name(name) in NUMBER_TILES


def is_honor_tile(name: str) -> bool:
    """判断是否为字牌（风牌/三元牌）。"""
    return normalize_tile_name(name) in HONOR_TILES


def tile_suit(name: str) -> str:
    """返回牌的花色分类：万/筒/条/风/箭/花。"""
    tile = normalize_tile_name(name)
    if tile in NUMBER_TILES:
        return tile[-1]
    if tile in WINDS:
        return "风"
    if tile in DRAGONS:
        return "箭"
    return "花"


def tile_rank(name: str) -> Optional[int]:
    """数牌返回 1~9 的点数；字牌和花牌返回 None。"""
    tile = normalize_tile_name(name)
    if tile in NUMBER_TILES:
        return int(tile[0])
    return None


def tile_sort_key(name: str) -> int:
    """按标准牌序返回排序键（万 -> 筒 -> 条 -> 风 -> 箭 -> 花）。"""
    return _TILE_ORDER[normalize_tile_name(name)]


def sort_tiles(tiles: Iterable[str]) -> list[str]:
    """按标准牌序排列牌名列表。"""
    return sorted((normalize_tile_name(t) for t in tiles), key=tile_sort_key)


def tile_counts(tiles: Iterable[str]) -> Counter:
    """统计牌名出现次数，返回 Counter。"""
    return Counter(normalize_tile_name(t) for t in tiles)


def format_tiles(tiles: Iterable[str], sep: str = " ") -> str:
    """把牌名列表格式化为一行文本，便于日志与界面展示。"""
    return sep.join(sort_tiles(tiles))
