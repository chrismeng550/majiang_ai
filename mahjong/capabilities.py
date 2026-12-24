# -*- coding: utf-8 -*-
"""能力（模块功能）与用户等级（权益）统一注册中心 —— 架构地基（R8-ARCH0）。

设计目的：
1. 把「按用户等级开放功能」的权限规则收敛到**唯一一处**（本文件），不让各模块自己判断用户等级。
2. 硬顶原则：用户等级/标记决定的是**能力上限（entitlement）**。初级版用户即便改环境变量或点 HUD 按钮，
   也不能越权开启未开放的模块（例如中级才开放的「打牌归属玩家」）。
3. 零行为变更桥接：本模块是纯配置层，不 import 任何视觉/识别重模块；现有代码通过 `to_table_memory_kwargs()`
   这类显式适配方法逐步接入，旧调用完全不受影响。

能力-等级映射（对应产品规划）：
- 初级版 BASIC：`dynamic_tiles`（动态麻将牌识别/记牌）、`own_hand`（本家手牌）、`melds`（副牌/副露识别）；
  以及基础体验保障 `gaze_guard`（视线离开账本保护）。
- 中级版 INTERMEDIATE：在初级基础上开放 `player_ownership`（打牌归属：哪个玩家打的；含其附属的轮转归属子能力）。
- 高级版 ADVANCED：预留未来高级功能（如牌局策略/危险牌提示等扩展位，当前仅为枚举与映射，不激活任何现有逻辑）。
- 内部版 ADMIN：内部调试/研发全开（不受权益硬顶限制，供评测与排障）。

环境变量读取约定：新增代码**禁止**自行 `os.environ["MAHJONG_*"]`，统一走 `RuntimeConfig.env`（通过 `env_flags` 读取），
方便排查「这个开关到底谁改的」。存量 39 个环境变量在后续阶段 1 逐步迁移到 `env_flags`（见架构方案文档）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import os
from typing import Any, Mapping, Optional


class Tier(str, Enum):
    """用户等级档位。"""

    BASIC = "basic"                 # 初级版
    INTERMEDIATE = "intermediate"   # 中级版
    ADVANCED = "advanced"           # 高级版
    ADMIN = "admin"                 # 内部/管理调试（全开）

    @property
    def rank(self) -> int:
        return _TIER_RANK[self]

    @property
    def label_cn(self) -> str:
        return _TIER_LABEL_CN[self]


_TIER_RANK: dict[Tier, int] = {
    Tier.BASIC: 1,
    Tier.INTERMEDIATE: 2,
    Tier.ADVANCED: 3,
    Tier.ADMIN: 99,
}
_TIER_LABEL_CN: dict[Tier, str] = {
    Tier.BASIC: "初级版",
    Tier.INTERMEDIATE: "中级版",
    Tier.ADVANCED: "高级版",
    Tier.ADMIN: "内部版",
}


class Capability(str, Enum):
    """可被按等级开放/关闭的功能能力。"""

    DYNAMIC_TILES = "dynamic_tiles"          # 动态牌桌麻将牌识别与记牌（基础核心）
    OWN_HAND = "own_hand"                    # 本家手牌识别与锁定
    MELDS = "melds"                          # 副牌/副露识别与计数
    GAZE_GUARD = "gaze_guard"                # 眼镜视线离开-回来的账本冻结保护（基础体验保障）

    PLAYER_OWNERSHIP = "player_ownership"    # 打牌归属玩家（哪个玩家打的）——中级版
    TURN_CHAIN = "turn_chain"                # 归属所依赖的轮转/推轮转链（归属模块内部子能力）

    # 预留：未来按等级扩展位（当前代码无对应实现，纯占位，不影响现有逻辑）
    DANGER_HINT = "danger_hint"              # 预留：危险牌/剩余牌提示（未来高级）


_BASIC_CAPS: frozenset[Capability] = frozenset({
    Capability.DYNAMIC_TILES,
    Capability.OWN_HAND,
    Capability.MELDS,
    Capability.GAZE_GUARD,
})
_INTERMEDIATE_CAPS: frozenset[Capability] = _BASIC_CAPS | frozenset({
    Capability.PLAYER_OWNERSHIP,
    Capability.TURN_CHAIN,
})
_ADVANCED_CAPS: frozenset[Capability] = _INTERMEDIATE_CAPS | frozenset({
    Capability.DANGER_HINT,
})
_ALL_CAPS: frozenset[Capability] = frozenset(Capability)


TIER_CAPABILITIES: dict[Tier, frozenset[Capability]] = {
    Tier.BASIC: _BASIC_CAPS,
    Tier.INTERMEDIATE: _INTERMEDIATE_CAPS,
    Tier.ADVANCED: _ADVANCED_CAPS,
    Tier.ADMIN: _ALL_CAPS,
}


# 未来用户数值等级 → 档位的默认映射（1 初级、2 中级、3 高级；>=99 或 admin_tag 视为内部）
DEFAULT_LEVEL_TO_TIER: tuple[tuple[int, Tier], ...] = (
    (3, Tier.ADVANCED),
    (2, Tier.INTERMEDIATE),
    (1, Tier.BASIC),
)

# 已知的环境变量开关登记（便于集中审计；存量逐步迁移，不在这里改变任何默认值语义）
KNOWN_ENV_FLAGS: tuple[str, ...] = (
    "MAHJONG_OWNER_ENABLED",
    "MAHJONG_HAND_ORDER_STABLE",
    "MAHJONG_FAST_TABLE_MODE",
    "MAHJONG_FAST_ROI_GAP",
    "MAHJONG_CHASE_LAG",
    "MAHJONG_AUTO_FAST_LAG",
    "MAHJONG_KEYFRAME_GATE",
    "MAHJONG_CLS_MODEL",
    "MAHJONG_CLS_BACKEND",
    "MAHJONG_LIVE_TRACKING",
    "MAHJONG_HIST_DEDUP",
    "MAHJONG_QUALITY_WEIGHTING",
    "MAHJONG_STRONG_REFRESH",
    "MAHJONG_REFRESH_MOVED",
    "MAHJONG_ROW_BOX",
)


@dataclass(frozen=True)
class CapabilitySpec:
    capability: Capability
    label_cn: str
    min_tier: Tier                       # 开放该能力所需的最低档位
    module_path: str                     # 归属的模块/未来包路径
    enabled_in_runtime: bool = True      # False 表示仅为未来预留占位，不会驱动现有开关


CAPABILITY_SPECS: tuple[CapabilitySpec, ...] = (
    CapabilitySpec(Capability.DYNAMIC_TILES, "动态麻将牌识别与记牌", Tier.BASIC, "mahjong.ledger (规划中; 当前 table_memory.py)", True),
    CapabilitySpec(Capability.OWN_HAND, "本家手牌识别", Tier.BASIC, "mahjong.ledger.hand (规划中; 当前 HandLock/live_server)", True),
    CapabilitySpec(Capability.MELDS, "副牌/副露识别", Tier.BASIC, "mahjong.ledger.meld (规划中; 当前 table_memory 副露逻辑)", True),
    CapabilitySpec(Capability.GAZE_GUARD, "视线离开账本保护", Tier.BASIC, "mahjong.table_memory (gaze_guard)", True),
    CapabilitySpec(Capability.PLAYER_OWNERSHIP, "打牌归属玩家", Tier.INTERMEDIATE, "mahjong.ownership (未来独立包; 当前 table_memory ownership 分支)", True),
    CapabilitySpec(Capability.TURN_CHAIN, "归属轮转链（归属子能力）", Tier.INTERMEDIATE, "mahjong.ownership.turns (规划)", True),
    CapabilitySpec(Capability.DANGER_HINT, "危险牌/余牌提示（预留）", Tier.ADVANCED, "mahjong.advisor (预留未实现)", False),
)


def resolve_tier(
    tier: Optional[str | Tier] = None,
    *,
    user_level: Optional[int] = None,
    user_tag: Optional[str] = None,
) -> Tier:
    """统一把「等级字符串 / 数值等级 / 用户标记」解析成唯一 Tier。显式 tier 参数优先。

    规则：显式传入 `tier` 时以它为准；其次若 `user_tag == 'admin'` 或 `user_level >= 99` → ADMIN；
    再次按 `user_level`（默认 1=初级、2=中级、3=高级）映射；都没传时回退 BASIC（最安全默认：少开放不越权）。
    """
    if tier is not None:
        return Tier(tier)
    if (user_tag or "").strip().lower() == "admin":
        return Tier.ADMIN
    if user_level is not None:
        lv = int(user_level)
        if lv >= 99:
            return Tier.ADMIN
        for threshold, t in DEFAULT_LEVEL_TO_TIER:
            if lv >= threshold:
                return t
    return Tier.BASIC


def env_flag(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    v = env.get(name)
    if v is None:
        return bool(default)
    return str(v).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class RuntimeConfig:
    """一次运行会话的权限与开关快照（纯数据，不可变）。"""

    tier: Tier
    requested_owner_enabled: bool = False   # 产品/用户“希望”是否开归属（如 HUD 按钮点击、env 默认）
    requested_gaze_guard: bool = True       # 产品/用户希望是否开视线守卫
    env_flags: Mapping[str, Any] = field(default_factory=dict)
    policy_version: int = 1

    @property
    def capabilities(self) -> frozenset[Capability]:
        return TIER_CAPABILITIES[self.tier]

    def has(self, cap: Capability) -> bool:
        """是否拥有某项能力（按等级上限判断，尚未叠加用户手动开关意愿）。"""
        return cap in self.capabilities

    def hud_owner_enabled(self) -> bool:
        """HUD 归属功能是否实际可用/开启：必须同时满足 ① 等级有归属权益 ② 用户/产品打开了开关。"""
        return self.has(Capability.PLAYER_OWNERSHIP) and bool(self.requested_owner_enabled)

    def gaze_guard_enabled(self) -> bool:
        return self.has(Capability.GAZE_GUARD) and bool(self.requested_gaze_guard)

    def owner_toggle_allowed(self) -> bool:
        """HUD 上的「归属开关」按钮是否应当显示/允许点击（初级版直接 False，连按钮都不该让用户去点）。"""
        return self.has(Capability.PLAYER_OWNERSHIP)

    def to_table_memory_kwargs(self) -> dict[str, Any]:
        """桥接现有 `TableMemory` 构造参数的最小子集（不改动其它识别参数，保持默认行为兼容）。"""
        return {
            "ownership": self.hud_owner_enabled(),
            "gaze_guard": self.gaze_guard_enabled(),
        }

    def effective_flags(self) -> dict[str, bool]:
        """下发给上层（live_server / glasses 视图）的生效开关快照。"""
        return {
            "owner_enabled": self.hud_owner_enabled(),
            "owner_toggle_allowed": self.owner_toggle_allowed(),
            "gaze_guard": self.gaze_guard_enabled(),
        }


def build_runtime_config(
    tier: Optional[str | Tier] = None,
    *,
    user_level: Optional[int] = None,
    user_tag: Optional[str] = None,
    owner_requested: Optional[bool] = None,     # 上层用户/产品请求（HUD 按钮状态）；None 时看环境变量
    gaze_guard_requested: Optional[bool] = None,
    env: Optional[Mapping[str, str]] = None,
) -> RuntimeConfig:
    """构造一次运行的 RuntimeConfig。

    优先级：**用户等级权益硬顶 > 显式传入的用户/产品意愿（如 HUD 按钮） > 环境变量默认 > 出厂默认**。
    举例：初级版用户即使 `MAHJONG_OWNER_ENABLED=1` 或手动点 HUD 归属开关，`owner_requested=True` 也会被等级硬顶成 False。
    """
    resolved = resolve_tier(tier, user_level=user_level, user_tag=user_tag)
    e: Mapping[str, str] = os.environ if env is None else env
    if owner_requested is None:
        owner_requested = env_flag(e, "MAHJONG_OWNER_ENABLED", default=False)
    if gaze_guard_requested is None:
        gaze_guard_requested = True
    known = {k: e[k] for k in KNOWN_ENV_FLAGS if k in e}
    return RuntimeConfig(
        tier=resolved,
        requested_owner_enabled=bool(owner_requested),
        requested_gaze_guard=bool(gaze_guard_requested),
        env_flags=known,
    )
