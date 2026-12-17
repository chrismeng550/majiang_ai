# -*- coding: utf-8 -*-
"""规则配置加载、结构校验与事件规则校验。

重要说明
--------
本模块**不是**完整的海南麻将规则引擎，也不会在规则未核实前编造胡牌/计分逻辑。
它负责：
1. 读取并校验 ``config/hainan_rules.json`` 的结构；
2. 把“程序运行所需的工作假设”和“尚未核实的规则项”明确区分开；
3. 对事件做与规则相关的结构与牌张校验；
4. 为后续独立规则引擎提供统一的牌池、座位、动作配置入口。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping, Optional

from .errors import RuleConfigError
from .events import (
    ACTIONS,
    ACTION_LABELS,
    CLAIM_ACTIONS,
    CONCEALED_ACTIONS,
    Event,
    MELD_ACTIONS,
    PLAYERS,
    SINGLE_TILE_ACTIONS,
    WIN_ACTIONS,
)
from .tiles import (
    TILE_SETS,
    TileSetSpec,
    get_tile_set,
    is_number_tile,
    tile_rank,
    tile_suit,
)

# 规则配置中必须存在的顶层字段
REQUIRED_FIELDS = (
    "name",
    "players",
    "tile_set",
    "copies_per_tile",
    "initial_hand_size",
    "allowed_actions",
)


def _as_config(rules: Any) -> dict[str, Any]:
    """接受 dict 或 RuleSet，统一返回规则字典。"""
    if isinstance(rules, RuleSet):
        return rules.config
    if isinstance(rules, Mapping):
        return dict(rules)
    raise TypeError("rules 必须是规则字典或 RuleSet 对象")


# ---------------------------------------------------------------------------
# 规则对象
# ---------------------------------------------------------------------------

class RuleSet:
    """规则配置的面向对象封装，供界面和后续规则引擎使用。"""

    def __init__(self, config: Mapping[str, Any]) -> None:
        cfg = copy.deepcopy(dict(config))
        errors = validate_rules_config(cfg)
        if errors:
            raise RuleConfigError("规则配置错误：" + "；".join(errors))
        self.config: dict[str, Any] = cfg

    @classmethod
    def from_dict(cls, config: Mapping[str, Any]) -> "RuleSet":
        return cls(config)

    @classmethod
    def load(cls, path: str | Path) -> "RuleSet":
        return cls(load_rules(path))

    # ------------------------------------------------------------------ 基本属性
    @property
    def rule_id(self) -> str:
        return str(self.config.get("rule_id", "unnamed"))

    @property
    def name(self) -> str:
        return str(self.config.get("name", "未命名规则"))

    @property
    def tile_set_id(self) -> str:
        return str(self.config["tile_set"])

    @property
    def tile_spec(self) -> TileSetSpec:
        return get_tile_set(self.tile_set_id)

    @property
    def total_tiles(self) -> int:
        return self.tile_spec.total

    @property
    def initial_hand_size(self) -> int:
        return int(self.config["initial_hand_size"])

    @property
    def players(self) -> int:
        return int(self.config["players"])

    @property
    def seats(self) -> tuple[str, ...]:
        return tuple(self.config.get("seats") or PLAYERS)

    @property
    def turn_order(self) -> tuple[str, ...]:
        return tuple(self.config.get("turn_order") or self.seats)

    @property
    def allowed_actions(self) -> tuple[str, ...]:
        return tuple(self.config.get("allowed_actions", []))

    @property
    def verification_status(self) -> str:
        return str(self.config.get("verification_status", "pending"))

    @property
    def is_verified(self) -> bool:
        """所有 verification 项都为 confirmed 时才认为规则已核实。"""
        if self.verification_status != "confirmed":
            return False
        verification = self.config.get("verification") or {}
        return all(
            isinstance(item, Mapping) and item.get("status") == "confirmed"
            for item in verification.values()
        )

    # ------------------------------------------------------------------ 查询
    def copies_of(self, tile: str) -> int:
        """返回某种牌在物理牌池中的张数。"""
        spec = self.tile_spec
        if tile not in spec.copies:
            raise ValueError(f"牌 {tile} 不在当前牌集合 {spec.set_id} 中")
        return spec.copies[tile]

    def tile_pool(self) -> list[str]:
        """返回完整物理牌池（含重复张数）。"""
        return self.tile_spec.pool()

    def pending_items(self) -> list[dict[str, Any]]:
        """返回尚未确认的规则项列表。"""
        items: list[dict[str, Any]] = []
        verification = self.config.get("verification") or {}
        if isinstance(verification, Mapping):
            for key, value in verification.items():
                if not isinstance(value, Mapping):
                    items.append({"field": key, "status": "pending", "note": "", "source": None})
                elif value.get("status") != "confirmed":
                    items.append({
                        "field": key,
                        "status": value.get("status", "pending"),
                        "note": value.get("note", ""),
                        "source": value.get("source"),
                    })
        return items

    def pending_questions(self) -> list[dict[str, Any]]:
        """返回尚未回答的规则核实问题。"""
        questions = self.config.get("pending_questions") or []
        result = []
        for q in questions:
            if not isinstance(q, Mapping):
                continue
            if q.get("status") != "confirmed" and q.get("answer") in (None, ""):
                result.append(dict(q))
        return result

    def summary(self) -> dict[str, Any]:
        """返回适合 CLI/界面展示的规则状态摘要。"""
        questions = self.config.get("pending_questions") or []
        answered = sum(
            1 for q in questions
            if isinstance(q, Mapping) and (q.get("status") == "confirmed" or q.get("answer"))
        )
        return {
            "rule_id": self.rule_id,
            "name": self.name,
            "verification_status": self.verification_status,
            "is_verified": self.is_verified,
            "tile_set": self.tile_set_id,
            "total_tiles": self.total_tiles,
            "initial_hand_size": self.initial_hand_size,
            "players": self.players,
            "turn_order": list(self.turn_order),
            "allowed_actions": list(self.allowed_actions),
            "pending_fields": [item["field"] for item in self.pending_items()],
            "pending_questions": len(questions) - answered,
            "total_questions": len(questions),
            "answered_questions": answered,
            "notes": list(self.config.get("notes") or []),
        }


# ---------------------------------------------------------------------------
# 加载与结构校验
# ---------------------------------------------------------------------------

def load_rules(path: str | Path, validate: bool = True) -> dict[str, Any]:
    """从 JSON 文件加载规则配置。

    参数:
        path: 规则 JSON 文件路径。
        validate: 是否执行结构校验；默认 True。
    """
    file_path = Path(path)
    if not file_path.exists():
        raise RuleConfigError(f"规则配置文件不存在：{file_path}")
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            config = json.load(f)
    except json.JSONDecodeError as exc:
        raise RuleConfigError(f"规则 JSON 解析失败：{exc}") from exc
    except OSError as exc:
        raise RuleConfigError(f"无法读取规则文件：{exc}") from exc
    if not isinstance(config, dict):
        raise RuleConfigError("规则 JSON 顶层必须是对象")
    if validate:
        errors = validate_rules_config(config)
        if errors:
            raise RuleConfigError("规则配置错误：" + "；".join(errors))
    return config


def validate_rules_config(config: Mapping[str, Any]) -> list[str]:
    """检查规则配置的结构合法性，返回中文错误列表（空列表表示合法）。

    只校验程序运行所需的结构，不判断“海南麻将到底该怎么玩”。
    """
    errors: list[str] = []
    if not isinstance(config, Mapping):
        return ["规则配置必须是 JSON 对象"]

    for key in REQUIRED_FIELDS:
        if key not in config:
            errors.append(f"缺少必需字段：{key}")
    if errors:
        return errors

    # 玩家与座位
    if config.get("players") != 4:
        errors.append("当前版本仅支持 4 人麻将（players 必须为 4）")

    seats = config.get("seats", list(PLAYERS))
    if not isinstance(seats, (list, tuple)) or len(seats) != 4:
        errors.append("seats 必须是包含 4 个座位的数组")
    elif set(seats) != set(PLAYERS):
        errors.append(f"seats 必须恰好包含：{'、'.join(PLAYERS)}")

    turn_order = config.get("turn_order", seats)
    if not isinstance(turn_order, (list, tuple)) or len(turn_order) != 4:
        errors.append("turn_order 必须是包含 4 个座位的数组")
    elif set(turn_order) != set(PLAYERS):
        errors.append("turn_order 必须恰好包含四个座位且不重复")

    # 牌张集合
    tile_set_id = config.get("tile_set")
    if tile_set_id not in TILE_SETS:
        errors.append(
            f"未知 tile_set：{tile_set_id!r}（当前支持：{'、'.join(TILE_SETS)}）"
        )
    else:
        spec = TILE_SETS[tile_set_id]
        copies = config.get("copies_per_tile")
        if not isinstance(copies, int) or isinstance(copies, bool) or copies < 1 or copies > 4:
            errors.append("copies_per_tile 必须是 1~4 的整数")
        else:
            basic_copies = spec.copies["1万"]
            if copies != basic_copies:
                errors.append(
                    f"copies_per_tile={copies} 与牌集合 {tile_set_id} 的基础牌张数 {basic_copies} 不一致"
                )
        flowers_cfg = config.get("flowers")
        if isinstance(flowers_cfg, Mapping) and "enabled" in flowers_cfg:
            enabled = flowers_cfg.get("enabled")
            if not isinstance(enabled, bool):
                errors.append("flowers.enabled 必须是 true 或 false（未知请用 null 放在其他规则项中）")
            elif enabled and not spec.flowers:
                errors.append("flowers.enabled=true，但 tile_set 不包含花牌；请改用含花牌的牌集合")
            elif not enabled and spec.flowers:
                errors.append("tile_set 包含花牌，但 flowers.enabled=false；两者不一致")

    # 起手张数
    hand_size = config.get("initial_hand_size")
    if not isinstance(hand_size, int) or isinstance(hand_size, bool) or not 1 <= hand_size <= 14:
        errors.append("initial_hand_size 必须是 1~14 的整数")

    # 动作配置
    allowed = config.get("allowed_actions")
    if not isinstance(allowed, (list, tuple)) or not allowed:
        errors.append("allowed_actions 必须是非空数组")
    else:
        unknown = [a for a in allowed if a not in ACTIONS]
        if unknown:
            errors.append(f"allowed_actions 包含未知动作：{'、'.join(map(str, unknown))}")
        if len(set(allowed)) != len(allowed):
            errors.append("allowed_actions 存在重复动作")

    # 可选结构检查
    for key in ("dealer", "flowers", "wildcards", "meld_rules", "win_rules",
                "special_rules", "scoring", "verification", "source_video"):
        if key in config and not isinstance(config[key], Mapping):
            errors.append(f"{key} 必须是对象")
    if "pending_questions" in config:
        questions = config["pending_questions"]
        if not isinstance(questions, list):
            errors.append("pending_questions 必须是数组")
        else:
            ids = []
            for idx, q in enumerate(questions):
                if not isinstance(q, Mapping) or "id" not in q or "question" not in q:
                    errors.append(f"pending_questions[{idx}] 缺少 id 或 question")
                    continue
                ids.append(q["id"])
            if len(ids) != len(set(ids)):
                errors.append("pending_questions 的 id 不能重复")

    if "verification_status" in config and not isinstance(config["verification_status"], str):
        errors.append("verification_status 必须是字符串")
    return errors


def config_warnings(config: Mapping[str, Any]) -> list[str]:
    """返回不影响运行、但需要提醒用户的规则配置警告。"""
    cfg = _as_config(config)
    warnings: list[str] = []
    if cfg.get("verification_status") != "confirmed":
        warnings.append("规则配置尚未核实（verification_status != confirmed），当前仅可用于记录、复盘和测试。")
    if "gang" in (cfg.get("allowed_actions") or []):
        warnings.append("allowed_actions 仍包含旧版通用动作 gang，建议后续只使用 ming_gang / an_gang / bu_gang。")
    verification = cfg.get("verification") or {}
    if isinstance(verification, Mapping):
        pending = [k for k, v in verification.items()
                   if not isinstance(v, Mapping) or v.get("status") != "confirmed"]
        if pending:
            warnings.append(f"仍有 {len(pending)} 项规则待确认：{'、'.join(pending)}。")
    questions = cfg.get("pending_questions") or []
    unanswered = [q for q in questions if isinstance(q, Mapping) and q.get("status") != "confirmed"]
    if unanswered:
        warnings.append(f"规则核实清单中仍有 {len(unanswered)} 个问题未回答。")
    return warnings


def get_tile_spec(rules: Any) -> TileSetSpec:
    """获取规则对应的牌张集合定义。"""
    return get_tile_set(str(_as_config(rules).get("tile_set", "basic_136")))


def get_tile_pool(rules: Any) -> list[str]:
    """获取规则对应的完整物理牌池。"""
    return get_tile_spec(rules).pool()


def get_allowed_tiles(rules: Any) -> tuple[str, ...]:
    """获取规则允许出现的牌种（不含重复张数）。"""
    return get_tile_spec(rules).tiles


def get_initial_hand_size(rules: Any) -> int:
    """获取起手牌张数。"""
    return int(_as_config(rules).get("initial_hand_size", 13))


def get_turn_order(rules: Any) -> tuple[str, ...]:
    """获取摸打轮转顺序。"""
    cfg = _as_config(rules)
    return tuple(cfg.get("turn_order") or cfg.get("seats") or PLAYERS)


def rule_status(config: Any) -> dict[str, Any]:
    """返回规则状态摘要（供 CLI/界面使用）。"""
    return RuleSet(_as_config(config)).summary()


def pending_rule_items(config: Any) -> list[dict[str, Any]]:
    """返回未确认的规则字段列表。"""
    return RuleSet(_as_config(config)).pending_items()


# ---------------------------------------------------------------------------
# 事件规则校验
# ---------------------------------------------------------------------------

def _is_consecutive_run(tiles: list[str]) -> bool:
    """判断 3 张数牌是否为同花色连续顺子。"""
    if len(tiles) != 3 or not all(is_number_tile(t) for t in tiles):
        return False
    suits = {tile_suit(t) for t in tiles}
    if len(suits) != 1:
        return False
    ranks = sorted(tile_rank(t) for t in tiles if tile_rank(t) is not None)
    return len(ranks) == 3 and ranks == [ranks[0], ranks[0] + 1, ranks[0] + 2]


def validate_event_errors(event: Event, rules: Any) -> list[str]:
    """校验事件是否符合当前规则配置，返回全部错误（中文）。"""
    if not isinstance(event, Event):
        raise TypeError("validate_event_errors 只接受 Event 对象")
    cfg = _as_config(rules)
    errors: list[str] = []

    allowed_actions = cfg.get("allowed_actions") or list(ACTIONS)
    if event.action not in allowed_actions:
        errors.append(
            f"当前规则配置未启用动作：{event.action}（{ACTION_LABELS.get(event.action, event.action)}）"
        )

    spec = get_tile_spec(cfg)
    allowed_tiles = set(spec.tiles)
    action = event.action
    tiles = event.tiles

    # 先检查 flower 动作本身，给出更明确的中文提示
    if action == "flower":
        if not spec.flowers:
            errors.append("当前牌集合未启用花牌，不能记录 flower 事件")
        elif event.tile not in spec.flowers:
            errors.append(f"flower 事件必须使用花牌，收到：{event.tile}")
        flowers_cfg = cfg.get("flowers") or {}
        if isinstance(flowers_cfg, Mapping) and flowers_cfg.get("enabled") is False:
            errors.append("规则配置 flowers.enabled=false，当前不应记录补花事件")

    for tile in event.tiles:
        if tile not in allowed_tiles:
            errors.append(f"牌 {tile} 不在当前牌集合 {spec.set_id} 中")
    # 如果牌名不在牌池中，后续组合检查没有意义，直接返回已有错误
    if any("不在当前牌集合" in e for e in errors):
        return errors

    # 花牌只能通过 flower 事件记录
    if action != "flower" and any(t in spec.flowers for t in tiles):
        errors.append("花牌只能通过 flower（补花）事件记录")

    # 副露牌张组合
    if action == "chi":
        if len(tiles) != 3:
            errors.append(f"吃牌需要填写完整 3 张牌，当前为 {len(tiles)} 张")
        elif not _is_consecutive_run(tiles):
            errors.append(f"吃牌必须是同花色连续 3 张数牌，收到：{'、'.join(tiles)}")
        if event.tile is not None and event.tile not in tiles:
            errors.append("吃牌的关键牌 tile 必须是所吃的那张弃牌，并包含在 tiles 中")
    elif action == "peng":
        if len(tiles) != 3 or len(set(tiles)) != 1:
            errors.append(f"碰牌需要 3 张相同的牌，收到：{'、'.join(tiles)}")
    elif action in ("ming_gang", "an_gang", "bu_gang"):
        if len(tiles) != 4 or len(set(tiles)) != 1:
            errors.append(f"{ACTION_LABELS[action]}需要 4 张相同的牌，收到：{'、'.join(tiles)}")
    elif action == "gang":
        if len(tiles) != 4 or len(set(tiles)) != 1:
            errors.append("旧版 gang 需要填写完整 4 张相同的牌；建议改用 ming_gang / an_gang / bu_gang")

    # 来源玩家约束
    if action in ("an_gang", "bu_gang") and event.from_player is not None:
        errors.append(f"{ACTION_LABELS[action]}是自身动作，不能填写 from_player")
    if action == "zimo" and event.from_player is not None:
        errors.append("自摸事件不能填写放炮者 from_player")
    if action == "dianpao" and event.from_player is None:
        errors.append("点炮事件必须填写放炮者 from_player")
    # 明杠允许省略 from_player，由状态机根据最近弃牌推断（事件提醒中会说明）

    # 花牌/字牌/数牌的其他约束
    if action in SINGLE_TILE_ACTIONS and action != "flower" and event.tile in spec.flowers:
        errors.append("花牌只能通过 flower（补花）事件记录")

    return errors


def validate_event(event: Event, rules: Any) -> Optional[str]:
    """校验事件；合法返回 None，否则返回第一条中文错误。"""
    errors = validate_event_errors(event, rules)
    return errors[0] if errors else None


def event_warnings(event: Event, rules: Any) -> list[str]:
    """返回事件的非致命提醒（不阻止事件记录）。"""
    cfg = _as_config(rules)
    warnings: list[str] = []
    if not event.confirmed:
        warnings.append("事件尚未人工确认，不会进入牌局状态。")
    if event.confidence < 0.80:
        warnings.append("置信度低于 0.80，建议人工复核后再确认。")
    if event.action in CLAIM_ACTIONS and event.from_player is None:
        warnings.append("未填写来源玩家，状态机将尝试按上一家/最近弃牌推断。")
    if event.action == "gang":
        warnings.append("旧版 gang 动作语义不明确，建议拆分为 ming_gang / an_gang / bu_gang。")
    meld_rules = cfg.get("meld_rules") or {}
    if isinstance(meld_rules, Mapping) and event.action in meld_rules:
        rule = meld_rules.get(event.action)
        if isinstance(rule, Mapping) and rule.get("allowed") is None:
            warnings.append(f"规则配置中 {event.action} 是否允许尚未确认（pending）。")
    if event.action in WIN_ACTIONS:
        win_rules = cfg.get("win_rules") or {}
        if isinstance(win_rules, Mapping) and win_rules.get("status") != "confirmed":
            warnings.append("胡牌/番型规则尚未核实，当前只记录事件，不判断是否合法胡牌或计分。")
    return warnings
