# -*- coding: utf-8 -*-
"""概率推演模块的接口定义与“均匀随机”基线实现。

当前只实现了一个诚实的基线：
- 在公开牌张、各家暗手张数和牌墙数量的约束下，对所有未知牌做均匀无放回随机分配；
- 输出每个对手“至少持有 1 张某牌”的边际概率和期望张数；
- 明确标记 ``calibrated=False``，不声称这是经过真实牌局验证的预测准确率。

后续的行为模型、贝叶斯更新/粒子滤波、听牌概率、出牌风险分析都应实现这里的抽象接口，
而不是把策略假设硬编码进状态机。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

from .inference import remaining_tile_counts, sample_unknown_hands
from .rules import _as_config, get_tile_spec

# ---------------------------------------------------------------------------
# 请求与输出数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InferenceRequest:
    """一次隐藏手牌推断的输入。

    字段:
        rules: 规则配置（dict 或 RuleSet）。
        public_tiles: 所有公开牌张（牌河 + 公开副露 + 花牌）。
        hand_counts: 对手（或需要一起采样的玩家）的暗手张数。
        own_hand: 观察者自己的暗手牌面；提供后可从未知牌池中精确扣除。
        observer: 观察者座位，默认“我”。
        opponents: 需要输出概率的对手座位；为空时取 ``hand_counts`` 中除观察者外的玩家。
        wall_remaining: 状态机给出的牌墙剩余张数，仅用于一致性检查。
        observer_hand_size: 观察者暗手张数；未提供 own_hand 时用于把观察者暗手一起纳入均匀采样。
        information_set: 推断使用的信息视角：
            - ``"system"``（默认）：使用状态机的 ``identified_tiles``（含已录入的暗杠牌面）；
            - ``"public"``：只使用 ``public_tiles``，暗杠牌面视为未知（更接近对手可见信息，
              但此时牌墙数量一致性检查可能出现提示）。
        metadata: 额外上下文（回测时点、牌局 ID 等），不参与计算。
        seed: 随机种子。
    """

    rules: Any
    public_tiles: tuple[str, ...]
    hand_counts: Mapping[str, int]
    own_hand: tuple[str, ...] = ()
    observer: str = "我"
    opponents: tuple[str, ...] = ()
    wall_remaining: Optional[int] = None
    observer_hand_size: Optional[int] = None
    information_set: str = "system"
    metadata: Mapping[str, Any] = field(default_factory=dict)
    seed: int = 7

    @classmethod
    def from_state(
        cls,
        state: Any,
        rules: Any,
        own_hand: Optional[Iterable[str]] = None,
        seed: int = 7,
        information_set: str = "system",
    ) -> "InferenceRequest":
        """从 GameState 构造请求；默认只把对手暗手列为采样对象。

        ``information_set="system"`` 使用状态机已识别的全部牌张（含暗杠牌面）；
        ``information_set="public"`` 只使用公开牌张，不利用暗杠的具体牌面。
        """
        if information_set not in ("system", "public"):
            raise ValueError("information_set 只能是 'system' 或 'public'")
        observer = state.observer
        opponents = tuple(p for p in state.players if p != observer)
        hand_counts = {p: int(state.hand_counts[p]) for p in opponents}
        known_tiles = state.identified_tiles if information_set == "system" else state.public_tiles
        return cls(
            rules=rules,
            public_tiles=tuple(known_tiles),
            hand_counts=hand_counts,
            own_hand=tuple(own_hand) if own_hand else (),
            observer=observer,
            opponents=opponents,
            wall_remaining=state.wall_remaining,
            observer_hand_size=int(state.hand_counts[observer]),
            information_set=information_set,
            metadata={
                "dealer": state.dealer,
                "round_wind": state.round_wind,
                "status": state.status,
                "applied_event_count": len(state.applied_event_ids),
                "information_set": information_set,
            },
            seed=seed,
        )


@dataclass(frozen=True)
class TileBelief:
    """对“某玩家是否持有某张牌”的边际估计。"""

    p_present: float       # P(该玩家至少持有 1 张)
    expected_count: float  # E[该玩家持有该牌的张数]
    p_none: float          # P(该玩家不持有该牌)

    def to_dict(self) -> dict[str, float]:
        return {
            "p_present": round(self.p_present, 6),
            "expected_count": round(self.expected_count, 6),
            "p_none": round(self.p_none, 6),
        }


@dataclass
class HandPrediction:
    """隐藏手牌预测结果。

    ``calibrated=False`` 表示这些概率尚未用真实牌局标签做校准，
    只能作为组合约束下的参考，不能解释为真实对手持牌事实。
    """

    method: str
    calibrated: bool
    assumptions: list[str]
    opponents: dict[str, dict[str, TileBelief]]
    n_samples: int
    wall_remaining: int
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 可序列化字典。"""
        return {
            "method": self.method,
            "calibrated": self.calibrated,
            "assumptions": list(self.assumptions),
            "n_samples": self.n_samples,
            "wall_remaining": self.wall_remaining,
            "warnings": list(self.warnings),
            "opponents": {
                player: {tile: belief.to_dict() for tile, belief in tiles.items()}
                for player, tiles in self.opponents.items()
            },
        }

    def top_tiles(self, player: str, n: int = 10) -> list[tuple[str, TileBelief]]:
        """按“至少持有 1 张”的概率降序返回前 n 种牌。"""
        beliefs = self.opponents.get(player, {})
        return sorted(beliefs.items(), key=lambda item: item[1].p_present, reverse=True)[:n]


# ---------------------------------------------------------------------------
# 抽象接口
# ---------------------------------------------------------------------------


class HiddenHandPredictor(ABC):
    """隐藏手牌预测器接口。"""

    @abstractmethod
    def predict(self, request: InferenceRequest) -> HandPrediction:
        """根据推断请求返回对手隐藏手牌的边际分布。"""
        raise NotImplementedError


class BehaviorModel(ABC):
    """玩家行为模型接口（后续实现）。

    行为模型只能作为弱证据：输入某玩家候选暗手与截至当前时点的行为观测，
    返回对数似然。任何行为特征都必须来自参与者知情同意的数据，并独立验证是否提高预测准确率。
    """

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def log_likelihood(
        self,
        player: str,
        hand: Sequence[str],
        observations: Sequence[Any],
    ) -> float:
        """返回在给定行为观测下，该候选暗手的对数似然。"""
        raise NotImplementedError


class NoBehaviorModel(BehaviorModel):
    """空行为模型：所有候选暗手似然相同，仅用于基线对照。"""

    @property
    def name(self) -> str:
        return "none"

    def log_likelihood(self, player: str, hand: Sequence[str], observations: Sequence[Any]) -> float:
        return 0.0


@dataclass(frozen=True)
class DiscardRisk:
    """一次出牌选择的初步风险评估结果（接口占位，不输出伪精确危险概率）。"""

    tile: str
    level: str                         # "unknown" / "low" / "medium" / "high"（需校准模型后才可使用具体等级）
    danger_probability: Optional[float]
    evidence: list[str]
    assumptions: list[str]
    calibrated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tile": self.tile,
            "level": self.level,
            "danger_probability": self.danger_probability,
            "evidence": list(self.evidence),
            "assumptions": list(self.assumptions),
            "calibrated": self.calibrated,
        }


class RiskAnalyzer(ABC):
    """出牌风险分析接口（后续实现）。

    实现时必须区分“未见牌”“可能危险”“已经确认危险”，
    不能因为某张牌剩余数量少就直接判定安全。
    """

    @abstractmethod
    def assess(self, request: InferenceRequest, tile: str) -> DiscardRisk:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 基线实现：均匀蒙特卡洛
# ---------------------------------------------------------------------------


class UniformMonteCarloPredictor(HiddenHandPredictor):
    """在牌张数量约束下均匀随机分配未知牌的基线预测器。

    这是可运行、可测试的对照基线，不是完整概率推演引擎：
    它没有考虑玩家行为、舍牌顺序、鸣牌选择、牌型倾向或听牌范围。
    """

    def __init__(self, n_samples: int = 1000, seed: int = 7) -> None:
        if not isinstance(n_samples, int) or isinstance(n_samples, bool) or n_samples < 1:
            raise ValueError("n_samples 必须是正整数")
        self.n_samples = n_samples
        self.seed = int(seed)

    def predict(self, request: InferenceRequest) -> HandPrediction:
        cfg = _as_config(request.rules)
        spec = get_tile_spec(cfg)
        warnings: list[str] = []

        # 1. 已知牌张：公开牌 + 观察者自己的暗手
        known = list(request.public_tiles) + list(request.own_hand)
        counts = remaining_tile_counts(known, cfg, strict=True)

        # 2. 需要采样的暗手：对手 + （未提供自己手牌时的）观察者暗手
        sample_sizes: dict[str, int] = {}
        if not request.own_hand:
            if request.observer_hand_size and request.observer_hand_size > 0:
                sample_sizes[request.observer] = int(request.observer_hand_size)
                warnings.append(
                    "未提供观察者自己的暗手牌面：观察者暗手也按均匀随机处理，"
                    "这会给对手概率带来额外不确定性。"
                )
            else:
                warnings.append(
                    "未提供观察者自己的暗手牌面或张数：对手概率仅按公开信息计算，"
                    "未知牌池中包含了观察者自己的暗手，概率可能有偏。"
                )
        else:
            if (
                request.observer_hand_size is not None
                and len(request.own_hand) != request.observer_hand_size
            ):
                warnings.append(
                    f"观察者手牌输入 {len(request.own_hand)} 张，与状态机记录的暗手张数 "
                    f"{request.observer_hand_size} 不一致，请核对是否漏记/多记事件。"
                )

        opponents = tuple(request.opponents) if request.opponents else tuple(
            p for p in request.hand_counts if p != request.observer
        )
        for player in opponents:
            if player not in request.hand_counts:
                raise ValueError(f"缺少对手 {player} 的暗手张数")
            sample_sizes[player] = int(request.hand_counts[player])
        # 非对手但要求一起采样的玩家（例如直接构造请求时）
        for player, size in request.hand_counts.items():
            if player not in sample_sizes and player != request.observer:
                sample_sizes[player] = int(size)

        if not opponents:
            raise ValueError("没有需要推断的对手")

        pool_size = sum(counts.values())
        hand_need = sum(sample_sizes.values())
        if pool_size < hand_need:
            raise ValueError(
                f"未知牌池只剩 {pool_size} 张，不足以分配 {hand_need} 张暗手；"
                "请检查公开牌、自己手牌与暗手张数是否矛盾。"
            )
        effective_wall = pool_size - hand_need
        if request.wall_remaining is not None and request.wall_remaining != effective_wall:
            warnings.append(
                f"传入的牌墙剩余 {request.wall_remaining} 张，与按公开牌+手牌推算的 "
                f"{effective_wall} 张不一致；采样以实际未知牌池约束为准。"
            )

        # 3. 均匀采样
        samples = sample_unknown_hands(
            counts,
            sample_sizes,
            n_samples=self.n_samples,
            seed=self.seed,
            wall_size=effective_wall,
        )
        if not samples:
            raise ValueError("未知牌池不足以生成候选分配样本，请检查手牌张数与牌池约束。")

        # 4. 统计边际概率
        presence = {p: {t: 0 for t in spec.tiles} for p in opponents}
        totals = {p: {t: 0 for t in spec.tiles} for p in opponents}
        for sample in samples:
            for player in opponents:
                for tile in sample.get(player, []):
                    presence[player][tile] += 1
                    totals[player][tile] += 1
        n = len(samples)
        beliefs: dict[str, dict[str, TileBelief]] = {}
        for player in opponents:
            beliefs[player] = {}
            for tile in spec.tiles:
                p_present = presence[player][tile] / n
                expected = totals[player][tile] / n
                beliefs[player][tile] = TileBelief(
                    p_present=p_present,
                    expected_count=expected,
                    p_none=1.0 - p_present,
                )

        if request.information_set not in ("system", "public"):
            raise ValueError("information_set 只能是 'system' 或 'public'")
        assumptions = [
            "在公开牌张、各家暗手张数与牌墙数量的约束下，对所有未知牌进行均匀无放回随机分配。",
            "未使用玩家行为模型、舍牌顺序偏好、牌型倾向、心理或表情信息。",
            "输出的概率是组合约束下的基线边际概率，不代表真实对手策略；"
            "calibrated=false，尚未用真实牌局标签做概率校准。",
        ]
        if request.information_set == "system":
            assumptions.append("信息视角为 system：已录入的暗杠牌面被视为系统已知牌张并从牌池扣除。")
        else:
            assumptions.append(
                "信息视角为 public：只使用公开牌张，暗杠的具体牌面未从未知牌池扣除，"
                "因此牌墙一致性提示可能反映暗杠张数的信息缺失。"
            )
        return HandPrediction(
            method="uniform_monte_carlo_baseline",
            calibrated=False,
            assumptions=assumptions,
            opponents=beliefs,
            n_samples=n,
            wall_remaining=effective_wall,
            warnings=warnings,
        )


# ---------------------------------------------------------------------------
# 评估工具
# ---------------------------------------------------------------------------


def brier_score(probabilities: Sequence[float], outcomes: Sequence[int | bool]) -> float:
    """计算二分类 Brier Score（越小越好），用于后续概率校准评估。

    参数:
        probabilities: 预测为正类的概率，每个值必须在 [0, 1]。
        outcomes: 真实结果，0/1 或 False/True。
    """
    if len(probabilities) != len(outcomes):
        raise ValueError("probabilities 与 outcomes 长度必须一致")
    if not probabilities:
        raise ValueError("至少需要一个评估样本")
    total = 0.0
    for prob, outcome in zip(probabilities, outcomes):
        p = float(prob)
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"概率必须在 0~1 之间，收到：{prob!r}")
        y = 1.0 if bool(outcome) else 0.0
        total += (p - y) ** 2
    return total / len(probabilities)
