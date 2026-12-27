# -*- coding: utf-8 -*-
"""牌桌记忆的领域模型：单张物理牌的轨迹 `TileTrack` 与状态常量。

职责单一：只定义“一张牌的记忆长什么样”和“轨迹的四种状态”，不含任何跟踪/判定逻辑。
从 `table_memory.py` 抽出，`table_memory.py` re-export 以保证对外导入路径不变。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


ZONES = ("我", "下家", "对家", "上家")
TENTATIVE = "tentative"   # 只看到一帧，还不确定是不是真的牌
ACTIVE = "active"         # 连续看到，位置稳定
OCCLUDED = "occluded"     # 暂时被挡住，但牌还在桌上


@dataclass
class TileTrack:
    """桌上一张物理牌的记忆。"""

    track_id: int
    seq: int                       # 首次出现的顺序（牌河顺序）
    box: list[float]               # 最近一次在当前帧坐标里的框
    zone: str                      # 归属：我 / 下家 / 对家 / 上家；"" = 还没判定
    first_t: float                 # 第一次被看到的时间（秒）
    first_box: list[float]         # 第一次被看到时的框（用于回放后恢复用户纠正）
    last_t: float
    zone_source: str = "det"       # 归属来源：turn（按轮转）/ hand（手牌证据）/ claim / det（画面区域猜测）/ user
    det_zone: str = ""             # 画面区域给出的归属猜测，只是猜测
    votes: dict[str, float] = field(default_factory=dict)   # 牌名 → 累计证据（置信度加权票数）
    hits: int = 0                  # 被检测到的帧数
    misses: int = 0                # 连续漏检帧数
    state: str = TENTATIVE
    label: Optional[str] = None    # 锁定后的牌名；None = 未锁定
    label_source: str = ""         # auto / user / rule / hand / memory
    user_fixed: bool = False       # 用户确认过：牌名与归属不再被自动改
    fix_id: Optional[int] = None   # 对应学习库里纠正记录的 id（撤销用）
    hidden: bool = False           # 用户标记“不是牌”：不显示、不计数，但继续吸收同位置的检测
    hidden_by: str = ""            # user
    removed: bool = False          # 已离开桌面（被吃/碰/杠拿走、换局）
    conflict: bool = False         # 规则矛盾且无法自动解决，等用户处理
    settled: bool = False          # 落定：连续稳定若干帧后冻结位置，抖动不再改写
    settled_box: Optional[list[float]] = None   # 落定时冻结的框
    stable_streak: int = 0         # 连续稳定帧数
    move_streak: int = 0           # 落定后连续大位移帧数（超过阈值则解锁重识别）
    confirmed: bool = False        # 已确认是桌上真实的一张牌（进入牌河顺序）
    confirm_t: Optional[float] = None
    confirm_frame: int = 0
    retracted: bool = False        # 确认后几秒就消失，已判为误检撤回
    decided: bool = False          # 归属已判定
    zone_uncertain: bool = False   # 归属只是猜测，等用户确认
    owner_locked: bool = False     # live_tracking：自动判定为“确定”的归属在后续自动重排中保持稳定（用户纠正时才重排）
    ev_hand: bool = False          # 判定时的证据：本家手牌刚好少了一张
    ev_claim: bool = False         # 判定时的证据：上一张弃牌已不在桌上（被吃/碰/杠）
    origin_zone: str = ""          # 手来向证据：看谁的手从哪一侧伸进来放的（"" = 没拍到/不确定）
    origin_conf: float = 0.0       # 手来向置信度 0~1
    origin_side: str = ""          # top / left / right / bottom
    origin_samples: int = 0        # 手来向运动样本数（Step5B-R2：强 origin 需 samples>=origin_strong_samples）
    ev_origin: bool = False        # 判定时是否采用了手来向证据
    claimed: bool = False          # 这张弃牌已被吃/碰/杠拿走（不再算牌河里的牌）
    claimed_by: str = ""           # 谁拿走的（手来向/轮转推断）
    meld_id: Optional[int] = None  # 属于哪一组副露（吃/碰/杠）；None = 普通弃牌
    pending_box: Optional[list[float]] = None   # “同一张牌只是换了检测框”的待定位置
    pending_t: Optional[float] = None           # 待定位置第一次被看到的时间
    pending_votes: dict[str, float] = field(default_factory=dict)
    pending_streak: int = 0        # 连续几帧只在待定位置看到
    co_streak: int = 0             # 连续几帧主框和待定框同时被看到
    mark_key: Optional[str] = None  # 对应的用户出牌标记（event_id）：这张牌的归属以标记为准、记牌时不重复计
    predeal: bool = False        # 发牌时就已经在桌上的东西（筹码堆、骰子盘）：不是出牌，一直不算牌
    moved: bool = False          # 发生过身份转移/大位移（被后续的牌推走）
    moved_t: float = 0.0         # 最近一次移动的时间
    shift_t: float = 0.0         # 最近一次“单帧内位置大幅变化”的时间（碰撞判定用）
    collision: bool = False      # 碰撞重组：归属待确认（HUD 标问号、不进牌河、不推进轮转）
    # ---- 物理追踪层：运动状态 / 重出现关联（与牌局事件层分开）----
    moving: bool = False         # 正在移动：暂停牌名锁定/改判
    moving_streak: int = 0       # 移动后连续稳定帧数
    jump_streak: int = 0         # 未落定轨迹连续大位移帧数
    reid_active: bool = False    # 移动后进入“多帧复核”阶段（证据不足/冲突时保留原牌名）
    reid_votes: dict[str, float] = field(default_factory=dict)   # 移动后的牌名证据（不直接覆盖旧牌名）
    reid_hits: int = 0
    reid_stable: int = 0
    # 稳定错名刷新：已锁定且位置不动的轨迹，首帧锁错时后续每帧的正确牌名都被挡在票池外。
    # 连续多帧稳定给出同一个不同于 label 的牌名且证据足够 → 刷新牌名（见 _maybe_refresh_label）。
    refresh_tile: str = ""
    refresh_streak: int = 0
    refresh_weight: float = 0.0
    refresh_t: float = -1e9      # 最近一次累积刷新证据的时间（间隔超过 refresh_window 作废）
    # 质量加权/去相关（quality_weighting）：记录上一帧有效牌名证据，连续帧同牌名打折（相邻帧高度相关）
    last_ev_tile: str = ""
    last_ev_t: float = -1e9
    pending_association: bool = False   # 身份关联有歧义：等确认，不生成牌局事件
    assoc_candidates: list[int] = field(default_factory=list)
    pending_stable: int = 0      # live_tracking：身份待确认后连续稳定匹配的帧数（够了自动解除）
    collision_stable: int = 0    # live_tracking：碰撞标记后连续稳定匹配的帧数（够了自动解除）
    reappeared: bool = False     # 遮挡后重新出现
    vel: tuple[float, float] = (0.0, 0.0)   # 最近稳定速度（张/帧），重出现关联用
    # ---- 牌局事件层：事件一旦绑定不可被自动改写 ----
    event_id: Optional[int] = None
    event_tile: str = ""
    event_zone: str = ""
    event_frozen: bool = False
    # ---- 归属证据状态 ----
    owner_unknown: bool = False
    origin_ambiguous: bool = False   # 多只手同时在动：不能靠轮转硬判是谁打的
    zone_conf: float = 0.0           # 归属置信度（诊断展示用，不参与判定）
    # ---- 识别诊断：最近一帧观测到的检测/分类原始结果（旁路记录，不参与判定）----
    det_id: Optional[int] = None     # 最近匹配到的当前帧检测编号
    det_conf: float = 0.0            # 检测模型置信度
    det_tile: str = ""               # 检测模型给的牌名（分类复核前）
    cls_top3: list[dict] = field(default_factory=list)   # 分类模型 Top3 概率
    cls_conf: float = 0.0            # 分类模型置信度
    cls_box: Optional[list[float]] = None   # 最近一次真实分类复核时的牌框（位置漂移后需要重新复核）
    cls_t: float = 0.0               # 最近一次真实分类复核的时间
    label_conflict: Optional[dict] = None   # R8-P11（阶段A）：已确认牌名被强单帧证据顶撞时的冲突记录（只记不改）
    ghost_stale: bool = False               # ML R11 候选：陈旧错位行已从牌河暂时释放（开关关闭时恒为 False）
    ghost_hits: int = 0                     # ML R11 候选：ghost 后重新连续匹配到的帧数（满 2 帧复活）
    srr_cnt: int = 0                        # ML R11 候选：本轨迹作为陈旧行被处理（释放/重绑）的次数（防级联）
    assoc_score: Optional[float] = None   # 最近一次身份关联/匹配分数
    ambiguity_passed: bool = False   # Step5B：单张歧义已降级传递——本身 owner_unknown，但不打断下游轮转链
    pending_meld: bool = False       # Step5B-R2：副露带两张同牌的 pending 锚点成员（不确认、不进牌河）
    turn_counted: bool = False       # Step5B-R5：已按轮转计数占用过一个出牌槽位（防重推时重复计数）

    @property
    def live(self) -> bool:
        return not self.hidden and not self.removed
