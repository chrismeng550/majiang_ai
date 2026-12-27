# -*- coding: utf-8 -*-
"""牌桌记忆：把逐帧检测变成“桌上有哪些牌、谁打的、什么顺序”。

为什么需要
----------
自动识别每秒给出一帧的桌面牌检测结果（牌名、归属、置信度、框）。同一个模型对同一张静止
的牌，不同帧可能给出不同牌名，逐帧展示就会“闪烁”，用户的纠正也只能管几秒。牌打上桌后
没人要就不会动，所以正确的做法是**记住这张牌**，而不是每一帧重新认一遍。

做法
----
1. **跟踪**：每张上桌的牌是一条 ``TileTrack``。镜头会动，所以先用特征点估计上一帧到
   当前帧的全局运动（``estimate_motion``），把旧牌的位置推到当前帧，再按位置一对一匹配。
   同一张牌在相邻两帧里框可能跳半个牌位，而紧挨着落下的两张新牌中心也只差半个牌位，
   光看位置分不清——所以“老牌刚才还在、这一帧没看到，旁边却冒出一个孤立的新框”先当作
   “同牌换框”嫌疑，连续几帧只在嫌疑位置看到才认定是同一张牌；主框和嫌疑框连续几帧同时
   出现才拆成两张牌。
2. **证据累加与锁定**：未确认的牌把每帧的牌名按置信度加权投票，份额达到阈值就“锁定”；
   锁定的牌不再重新分类，后续帧只更新位置（识别线程也据此跳过这些牌的分类复核）。
3. **容错**：只出现一帧的检测不建记忆；被手挡住几帧的牌保留为“遮挡”，不会因为暂时看不到
   就消失；长时间消失才移除（被吃/碰/杠拿走）。
4. **归属按麻将轮转规则判定**：一张牌连续看到几帧、确认是桌上真实的牌之后，才判定是谁打的
   （手牌证据 → 轮转顺序 → 吃碰），见 ``TableMemory``。误检、重复框不会再把“轮到谁”推乱。
5. **规则纠错**：同一种牌（含本家手牌）不可能超过 4 张；超出的那张把置信度最低的改判为
   它的次选牌名，并记一条可解释的“自动纠正”。
6. **用户纠正按牌保存**：用户确认/忽略的是这条 track（而不是某一秒的某个框），这张牌后续
   一直有效；被忽略的东西继续吸收同位置的检测，不用反复忽略。回放后同一时刻再次出现时通过
   ``memory_lookup`` 自动恢复；改了某张牌的归属，后面的牌按新顺序自动重推。

本模块只做逻辑（运动估计用到 OpenCV），不依赖识别模型与数据库；持久化由调用方通过
``memory_lookup`` / ``on_user_fix`` 回调接入。
"""
from __future__ import annotations

import contextlib
import math
import os
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from .capabilities import env_flag_truthy, env_release_hits
from .diagnostics import event_status_of, owner_confidence
# 领域模型与状态查询 Mixin 已抽出；re-export 保证 `from mahjong.table_memory import TileTrack/ZONES/...` 不变
from .tm_models import (ACTIVE, OCCLUDED, TENTATIVE, ZONES, TileTrack)  # noqa: F401
from .tm_state import TableMemoryStateMixin  # noqa: F401
from .tm_turn import TableMemoryTurnMixin  # noqa: F401
from .tm_melds import TableMemoryMeldsMixin  # noqa: F401
from .tm_history import TableMemoryHistoryMixin
from .tm_user import TableMemoryUserMixin
from .tm_labels import TableMemoryLabelsMixin
from .tm_transfer import TableMemoryTransferMixin
from .tm_stale import TableMemoryStaleMixin  # noqa: F401





# 几何与帧间运动工具已抽到 tm_geometry.py；此处 re-export 保证对外导入路径不变
from .tm_geometry import (  # noqa: F401
    _ORB, _ORB_LOCK, _adjacent, _area, _center, _plausible, _size, _small_gray,
    as_box, box_covered, box_iou, estimate_motion, tile_distance, warp_box,
)



class TableMemory(TableMemoryStateMixin, TableMemoryTurnMixin, TableMemoryMeldsMixin, TableMemoryHistoryMixin, TableMemoryUserMixin, TableMemoryLabelsMixin, TableMemoryTransferMixin, TableMemoryStaleMixin):
    """线程安全的牌桌状态：跟踪、锁定、轮转归属、规则纠错、按牌保存用户纠正。

    归属怎么定
    ----------
    “轮到谁”不跟着原始检测走。一张牌要连续被看到 ``min_hits`` 帧、确认是桌上真实的一张牌之后，
    才按麻将轮转规则判定是谁打的：

    - 本家手牌刚好少了一张 → 是我打的（手牌证据最可靠）；
    - 不知道上一张是谁打的（刚开始 / 跳转后）→ 只给一个画面区域的猜测，标“待确认”；
    - 上一张弃牌已经不在桌上（被吃/碰/杠拿走）→ 出牌的是吃碰的人，系统不知道是谁，
      先按“上一位的下家”猜测并标“待确认”；
    - 其余情况严格按逆时针轮转：上一家的下家。

    同一个人不可能连出两张，所以自动判定的结果永远不会和上一张相同。用户确认了某张牌的归属
    （或记了一条“谁打了什么”的标记，见 ``sync_marks``）之后，后面所有自动判定的牌都按新的顺序
    重新推一遍（``_reattribute``），不用逐张纠正；拿不准的牌标“待确认”等用户点一下。

    开局
    ----
    没发牌就不可能有人出牌。识别到本家手牌（= 发牌，或用户记了一条出牌）之前上桌的检测一律
    不算牌；发牌那一刻已经在桌上待了一会儿的东西（筹码堆、骰子盘）固定为“开局就有”
    （``predeal``），整局都不计数、不进牌河顺序——开局几秒的筹码不会再被记成谁的出牌，
    也不会因为“在桌上待久了”就变成牌。
    """

    def __init__(
        self,
        copies: Optional[Mapping[str, int]] = None,
        *,
        turn_order: Sequence[str] = ZONES,
        start_player: Optional[str] = None,
        lock_share: float = 0.70,     # 锁定所需的票数份额
        lock_votes: float = 1.50,     # 锁定所需的累计证据（约两帧 0.75 的置信度）
        lock_fallback_hits: int = 4,  # 连续看到这么多帧仍锁不上时按最高票锁定，避免标签来回跳
        lock_min_hits: int = 2,       # 锁定牌名至少要看这么多帧（跨帧票数）：默认 2 保持旧行为；在线识别线程传 3，避免最早两帧的误判把牌名定死
        min_hits: int = 2,            # 连续看到几帧才算真的牌（也是确认进牌河、判定归属的帧数）
        occlude_after: int = 2,       # 连续漏检几帧算“被遮挡”
        remove_after: int = 20,       # 未锁定的牌连续漏检几帧后移除
        remove_locked_after: int = 45,  # 已锁定的牌更耐漏检（远处牌检测时有时无）
        gate: float = 0.45,           # 同一张牌的匹配门限（单位：一张牌）。相邻两张牌中心只差 0.4~0.5 张牌，
                                       # 门限再宽就会把新落的牌算到旁边那张头上
        fast_weight: float = 0.50,    # 快速模式（只有检测牌名）的证据权重
        hand_window: float = 5.0,     # 本家出牌后几秒内确认的新牌算作这次出牌
        reset_gap: float = 30.0,      # 向前跳超过多少秒视为换了一段画面，整桌重来
        settle_frames: int = 6,       # 连续稳定多少帧后“落定”（冻结位置）
        settle_tol: float = 0.25,     # 帧间位移小于多少张牌算稳定
        unlock_move: float = 0.70,    # 落定后位移超过多少张牌算被推动
        unlock_frames: int = 3,       # 连续几帧都大位移才解锁重识别（防单帧抖动）
        size_ratio: float = 3.0,      # 两个框面积相差超过这么多倍就不可能是同一张牌
        handover_dist: float = 0.90,  # 刚才还在、这一帧没看到的老牌，多大范围内的孤立新框算“同牌换框”嫌疑
        handover_frames: int = 2,     # 连续几帧只在嫌疑位置看到才认定是同一张牌换了框
        split_frames: int = 3,        # 主框与嫌疑框连续几帧同时出现才认定是两张牌
        claim_miss: int = 2,          # 上一张弃牌连续漏检几帧算“被吃/碰/杠拿走”
        claim_grace: int = 2,         # 新牌确认后再等几帧，看上一张弃牌是不是只是被手挡住
        retract_miss: int = 4,        # 刚确认的牌连续漏检几帧算“其实不是牌”
        retract_age: float = 6.0,     # 确认后多少秒内消失才撤回（真牌被吃碰也会很快消失，所以之后下一张标待确认）
        retract_hits: int = 4,        # 已经被看到这么多帧的牌不按误检撤回（几帧都在，多半是真牌被挡了一下）
        mark_window: float = 6.0,     # 用户标记与桌上那张牌首次出现时间相差多少秒以内算同一张
        predeal_sticky: float = 6.0,  # 发牌时已经在桌上至少这么久的东西（筹码堆、骰子盘）从此一直不算牌
        hand_seen_min: int = 6,       # 一帧里识别到这么多张本家手牌 = 已经发牌，之后桌上的新牌才可能是出牌
        hand_seen_frames: int = 3,    # 副露多的手牌只剩几张：连续这么多帧都认到手牌，同样算已经发牌
        hidden_ttl: float = 8.0,      # 被用户忽略的轨迹多久没再看到就过期（过期后不能再吸收新牌）
        hidden_absorb_gap: float = 2.5,  # 被忽略的轨迹连续这么久没看到后，不再吸收新检测
        origin_min_conf: float = 0.60,   # 手来向置信度低于此不采用
        origin_strong_conf: float = 0.72,  # 手来向置信度达到此值才视为确定（否则标待确认）
        use_origin: bool = True,      # 是否使用手来向证据判定归属
        meld_window: float = 3.0,     # 同一组副露牌出现的时间窗口（秒）
        transfer_window: float = 2.0,  # 已确认的牌消失后多少秒内出现的新框可视为“同一张牌被推走”
        transfer_dist: float = 4.0,   # 身份转移允许的最大位移（单位：一张牌）
        transfer_size_ratio: float = 2.0,  # 身份转移时新旧框面积允许相差的倍数
        jump_guard_dist: float = 1.6,  # 超过这么多张牌的“身份转移”必须牌名高置信一致，否则视为串牌（不继承）
        jump_guard_label_conf: float = 0.50,  # 长距离转移时，新检测牌名与旧牌名一致所需的最低置信度
        collision_radius: float = 1.5,  # 碰撞影响半径（单位：一张牌）：落点附近这么多范围内的牌受牵连
        moving_tol: float = 0.30,     # 帧间位移超过多少张牌算“正在移动”
        move_settle_frames: int = 2,  # 移动后连续稳定几帧才恢复锁定/复核牌名
        refresh_frames: int = 2,      # 稳定错名刷新：连续这么多帧给出同一个新牌名才刷新（防单帧抖动）
        refresh_min_conf: float = 0.65,  # 稳定错名刷新：单帧置信度下限（低于此不累积证据）
        refresh_votes: float = 1.00,  # 稳定错名刷新：累计证据达到该值才改判（fast 帧权重 0.25，需完整帧参与）
        refresh_window: float = 4.0,  # 稳定错名刷新：相邻两次证据的最大间隔（秒）；跳过分类的帧不清空已累积证据
        refresh_moved: bool = False,  # 稳定错名刷新：是否也刷新曾经“被推动过”（moved）的轨迹（默认关=旧行为）
        strong_refresh: bool = False,  # R8-P1b：分类强证据（cls_conf>=阈值且检测标签同向）单帧即可刷新锁定牌名
        strong_refresh_conf: float = 0.90,  # 单帧强刷新所需分类置信度
        strong_refresh_any_conf: float = 0.97,  # 不要求检测标签同向时的分类置信度门槛（>=1.0 表示必须检测同向）
        label_lock: bool = True,       # R8-P11（阶段A）：已确认牌名保护——确认且看够 label_lock_hits 帧后，单帧强证据只记 label_conflict 不改写；moved 的旧牌不再 refresh
        label_lock_hits: int = 3,      # 看够多少帧算“已确认的稳定牌名”
        gaze_guard: bool = True,       # R8-P15：眼镜场景守卫——视线离开牌桌时冻结账本（不建轨迹/不老化/不改牌名），回来后先纯几何重配准再关联
        away_min_frames: int = 2,      # 连续多少帧“看不到牌桌”才判定离开（避免单帧误判）
        away_table_rows_max: int = 2,  # 桌面检测行数 ≤ 该值算看不到牌桌（只按数量，不看牌名）
        away_hand_rows_max: int = 2,   # 且本家手牌也看不到，才算视线彻底离开
        away_min_recent_rows: int = 5, # 本会话桌面曾经达到过的行数峰值门槛：开局/牌很少时不做离开判定（避免误冻结）
        realign_max_frames: int = 6,   # 回来后允许处于“待重配准”的帧数；期间新框挂起不建正式账本条目
        realign_min_inliers: int = 4,  # 重配准最少内点数
        realign_keep_ratio: float = 0.5,  # 回来后若 ≥此比例旧轨迹仍能就近对上 → 视为视角未挪：不配准也不挂起新牌
        realign_shift_fallback: bool = True,  # 相似变换门控过严时回退到“一致性纯平移”估计（真实牌桌牌位会动，0.25 张残差门槛常误拒纯平移）
        realign_protect_s: float = 6.0,  # 回来后的标签保护窗口（秒）：冻结前账目的牌名不被标签刷新改写（防 track_id 在但牌名变）
        away_view_match_min: float = 0.3,  # 离开第二判据：旧轨迹位置在当前画面还能对上的比例低于它（且手牌消失）也算离开，兼容离开段有假框
        ledger_keep_on_gap: bool = False,  # 无中间 away 冻结帧的超大时间跳变(>reset_gap)默认视为换段/暂停后重来（全量 reset）；视线离开走 away 冻结保护
        row_box_mode: str = "settled",  # 输出行坐标："settled"=落定时冻结的框（旧行为）；"current"=最近一帧匹配到的检测框
        allow_stable_refresh: bool = False,  # 默认关（静态语义：锁定后不改）；仅在线动态识别链路开启
        quality_weighting: bool = False,     # 默认关；开启后按裁片质量加权、低质量帧不作牌名证据、连续帧去相关
        min_sharpness: float = 40.0,         # 拉普拉斯方差低于此值视为模糊（只追踪不投票）
        min_brightness: float = 35.0,        # 平均亮度低于此值视为欠曝
        max_brightness: float = 230.0,       # 平均亮度高于此值视为过曝
        decorrelate_window: float = 0.35,    # 相邻两帧间隔小于该值（秒）且牌名相同时，第二帧票权重打折
        decorrelate_discount: float = 0.50,  # 连续相关帧的票权重折扣（不把连续重复帧当独立证据）
        live_turn_recovery: bool = False,  # 动态/实时链路专用：不确定轮转链连续若干张干净弃牌后自洽恢复（默认关，零回归）
        live_tracking: bool = False,       # 动态/实时链路专用：抗重复框/自动解除假碰撞/长期副露扫描（默认关，零回归）
        turn_recover_streak: int = 3,      # 连续多少张干净轮转弃牌后恢复确定态
        turn_recover_max_gap: float = 12.0,  # 相邻两张恢复候选的确认时间间隔上限（秒）
        assoc_margin: float = 0.40,   # 身份关联：第一名与第二名分差小于此值算“多个可能匹配”→ 待确认
        assoc_min_vel: float = 0.10,  # 速度超过此值才用运动方向连续性（张/帧）
        rebind_dist: float = 1.0,   # 遮挡重出现重绑：旧轨迹在原位置附近重现允许的最大位移（张牌）
        rebind_window: float = 4.0,  # 遮挡重出现重绑：旧轨迹消失到重现的最大时间间隔（秒）
        revive_gone_dist: float = 0.75,  # R8-P4：已离开画面的已确认牌（_gone）在原位置重现时复活原轨迹的最大位移（张牌）
        revive_gone_window: float = 45.0,  # R8-P4：_gone 轨迹多久以内允许复活（秒）
        revive_gone_move_dist: float = 1.8,  # R8-P11B：被推走后重现——位移上限（张牌）；还要过“本帧局部运动同向”门
        revive_gone_conf: float = 0.70,  # R8-P11B：异牌名复活时检测置信度上限（>=该值一票否决，当新牌）
        ownership: bool = True,             # R8-P8 模块开关：归属（谁打的：轮转判定/重推）单独开关；False=只做动态识别+记牌，不判归属
        hist_dedup: Optional[bool] = None,  # 弃牌历史去重（碰撞/分裂导致同一物理牌出现两条轨迹记录时只留一条）；默认动态开、静态关（零回归）
        hist_dup_dist: float = 0.72,        # 同名记录视为同一张牌的最大中心距（按平均框宽归一，1.0≈相邻紧挨的两张牌）
        hist_dup_iou: float = 0.35,         # 或框 IoU ≥ 该值也视为同一张牌
        live_meld_turn: bool = False,      # Step5B：副露确认后“下一张由副露者打”的 override 不被普通判定/重排清掉（默认关）
        live_ambiguity_pass: bool = False, # Step5B：单张歧义降级传递，不永久打断轮转链（默认关）
        live_flag_release_hits: int = 0,   # Step5B：>0 时高置信稳定帧可单帧解除假 collision/pending（0=保持旧 2 帧）
        origin_weak_mode: bool = False,    # Step5B-R2：弱 origin 冲突保留轮转 zone 待确认，不洪水留空（默认关）
        origin_strong_samples: int = 3,    # Step5B-R2：强 origin 需 samples>=该值（缺 samples 按 0 视为弱证据）
        meld_recall_v2: Optional[bool] = None,      # Step5B-R2：副露多候选取最高分候选 + 分差 margin（live 默认开，None=live 门控）
        meld_pending_pairs: Optional[bool] = None,  # Step5B-R2：副露带两张同牌记 pending 锚点（live 默认开，None=live 门控）
        meld_candidate_margin: float = 0.5,  # Step5B-R2：副露候选最高分与次高分的最小分差
        live_recovery_require_anchor: bool = False,  # Step5B-R4：轮转链自洽恢复需先有强锚点（默认关=P1 冷启动纯轮转也能恢复；开=防错相位 confidently wrong）
        live_rotation_counting: Optional[bool] = None,  # Step5B-R5：轮转计数归属——每张新入河牌消耗一个轮次槽位（含碰撞/待确认牌），防相位跳变；live 默认开
        dealer_anchor: bool = False,  # Step5B-R5：发牌且桌面尚无牌河时以庄家为首个轮转锚点——只适用于“从待开局盯整局”；中途接入会锚错相位（p6_r5b 实测），默认关
        memory_lookup: Optional[Callable[..., Optional[Mapping[str, Any]]]] = None,
        meld_zone_lookup: Optional[Callable[[Sequence[float]], str]] = None,
        on_user_fix: Optional[Callable[[TileTrack, str, Any], Optional[int]]] = None,
    ) -> None:
        self._copies = dict(copies or {})
        order = tuple(str(p) for p in (turn_order or ZONES) if str(p) in ZONES) or tuple(ZONES)
        self.turn_order = order
        self.start_player = str(start_player) if str(start_player) in order else order[0]
        self.lock_share = float(lock_share)
        self.lock_votes = float(lock_votes)
        self.lock_fallback_hits = int(lock_fallback_hits)
        self.lock_min_hits = int(lock_min_hits)
        self.min_hits = int(min_hits)
        self.occlude_after = int(occlude_after)
        self.remove_after = int(remove_after)
        self.remove_locked_after = int(remove_locked_after)
        self.gate = float(gate)
        self.fast_weight = float(fast_weight)
        self.hand_window = float(hand_window)
        self.reset_gap = float(reset_gap)
        self.settle_frames = int(settle_frames)
        self.settle_tol = float(settle_tol)
        self.unlock_move = float(unlock_move)
        self.unlock_frames = int(unlock_frames)
        self.size_ratio = float(size_ratio)
        self.handover_dist = float(handover_dist)
        self.handover_frames = int(handover_frames)
        self.split_frames = int(split_frames)
        self.claim_miss = int(claim_miss)
        self.claim_grace = int(claim_grace)
        self.retract_miss = int(retract_miss)
        self.retract_age = float(retract_age)
        self.retract_hits = int(retract_hits)
        self.mark_window = float(mark_window)
        self.predeal_sticky = float(predeal_sticky)
        self.hand_seen_min = int(hand_seen_min)
        self.hand_seen_frames = int(hand_seen_frames)
        self.hidden_ttl = float(hidden_ttl)
        self.hidden_absorb_gap = float(hidden_absorb_gap)
        self.origin_min_conf = float(origin_min_conf)
        self.origin_strong_conf = float(origin_strong_conf)
        self.use_origin = bool(use_origin)
        self.meld_window = float(meld_window)
        self.transfer_window = float(transfer_window)
        self.transfer_dist = float(transfer_dist)
        self.transfer_size_ratio = float(transfer_size_ratio)
        self.jump_guard_dist = float(jump_guard_dist)
        self.jump_guard_label_conf = float(jump_guard_label_conf)
        self.jump_guard_skips = 0
        self.collision_radius = float(collision_radius)
        self.moving_tol = float(moving_tol)
        self.move_settle_frames = int(move_settle_frames)
        self.refresh_frames = int(refresh_frames)
        self.refresh_min_conf = float(refresh_min_conf)
        self.refresh_votes = float(refresh_votes)
        self.refresh_window = float(refresh_window)
        self.refresh_moved = bool(refresh_moved)
        self.strong_refresh = bool(strong_refresh)
        self.strong_refresh_conf = float(strong_refresh_conf)
        self.strong_refresh_any_conf = float(strong_refresh_any_conf)
        self.label_lock = bool(label_lock)
        self.label_lock_hits = int(label_lock_hits)
        self.gaze_guard = bool(gaze_guard)
        self.away_min_frames = max(1, int(away_min_frames))
        self.away_table_rows_max = int(away_table_rows_max)
        self.away_hand_rows_max = int(away_hand_rows_max)
        self.away_min_recent_rows = max(3, int(away_min_recent_rows))
        self.realign_max_frames = max(1, int(realign_max_frames))
        self.realign_min_inliers = max(2, int(realign_min_inliers))
        self.realign_keep_ratio = min(1.0, max(0.0, float(realign_keep_ratio)))
        self.realign_shift_fallback = bool(realign_shift_fallback)
        self.realign_protect_s = max(0.0, float(realign_protect_s))
        self.away_view_match_min = min(1.0, max(0.0, float(away_view_match_min)))
        self.ledger_keep_on_gap = bool(ledger_keep_on_gap)
        self.label_conflicts: list[dict] = []   # R8-P11：已确认牌名被强单帧证据顶撞的记录（只记不改，供排查）
        self.row_box_mode = str(row_box_mode or "settled")
        self._recheck_last: dict[int, float] = {}
        self.allow_stable_refresh = bool(allow_stable_refresh)
        self.quality_weighting = bool(quality_weighting)
        self.min_sharpness = float(min_sharpness)
        self.min_brightness = float(min_brightness)
        self.max_brightness = float(max_brightness)
        self.decorrelate_window = float(decorrelate_window)
        self.decorrelate_discount = float(decorrelate_discount)
        self.live_turn_recovery = bool(live_turn_recovery)
        self.live_tracking = bool(live_tracking)
        self.ownership = bool(ownership)
        self.turn_recover_streak = max(1, int(turn_recover_streak))
        self.turn_recover_max_gap = float(turn_recover_max_gap)
        self.turn_recover_conf = 0.75   # 恢复段归属置信度：明显低于强锚点（hand 0.9 / user 1.0 / turn 0.85 确定）
        self.assoc_margin = float(assoc_margin)
        self.assoc_min_vel = float(assoc_min_vel)
        self.rebind_dist = float(rebind_dist)
        self.rebind_window = float(rebind_window)
        self.revive_gone_dist = float(revive_gone_dist)
        self.revive_gone_window = float(revive_gone_window)
        self.revive_gone_move_dist = float(revive_gone_move_dist)
        self.revive_gone_conf = float(revive_gone_conf)
        self.revivals: list[dict] = []   # R8-P11B：复活事件记录（评测 false revival / 新牌召回 用）
        # Step5B/R2 开关：显式参数 OR (live 门控 + 环境变量) 开启，静态链路（live_tracking=False）全关
        _live_gate = bool(live_tracking or live_turn_recovery)

        def _env_on(name: str) -> bool:
            # 阶段 1：与 live_server 共用 capabilities 的同一套环境变量解析（语义与旧实现完全一致）
            return env_flag_truthy(name, default=False)

        self.live_meld_turn = bool(live_meld_turn) or bool(_live_gate and _env_on("MAHJONG_LIVE_MELD_TURN"))
        self.live_ambiguity_pass = bool(live_ambiguity_pass) or bool(_live_gate and _env_on("MAHJONG_LIVE_AMBIGUITY_PASS"))
        _rel_env = env_release_hits(default=None)
        self.live_flag_release_hits = max(0, int(live_flag_release_hits)
                                          or (int(_rel_env) if _rel_env is not None and _live_gate else 0))
        self.origin_weak_mode = bool(origin_weak_mode) or bool(_live_gate and _env_on("MAHJONG_ORIGIN_WEAK_MODE"))
        _hd_default = bool(live_tracking)
        _hd_raw = str(os.environ.get("MAHJONG_HIST_DEDUP", "")).strip().lower()
        self.hist_dedup = (
            _hd_raw not in ("0", "false", "off", "no", "")
        ) if _hd_raw else (bool(hist_dedup) if hist_dedup is not None else _hd_default)
        self.hist_dup_dist = float(hist_dup_dist)
        self.hist_dup_iou = float(hist_dup_iou)
        # 主线 r7：hist_dedup 不合并"两条都在画面且稳定"的同名轨迹（它们更可能是相邻两张真牌，
        # 而非碰撞/遮挡拆出的重复轨迹）；MAHJONG_HIST_DEDUP_LIVE_GUARD=0 回退旧行为。
        _hdlg = str(os.environ.get("MAHJONG_HIST_DEDUP_LIVE_GUARD", "1")).strip().lower()
        self.hist_dedup_live_guard = _hdlg not in ("0", "false", "off", "no", "")
        # ML R8 s2_prod：陈旧错名行「连续高置信分类冲突替换」（默认关，MAHJONG_ML_R8_STALE_REPLACE=1 开启）
        self.ml_r8_stale_replace = _env_on("MAHJONG_ML_R8_STALE_REPLACE")
        self._stale_replace_state = None
        # ML R10：冲突感知复核调度（在原有预算内优先复核冲突/疑似错名轨迹，默认关，MAHJONG_RECHECK_CONFLICT=1 开启）
        self.recheck_conflict = _env_on("MAHJONG_RECHECK_CONFLICT")
        # ML R11 候选：陈旧行释放/重绑（默认关。MAHJONG_STALE_ROW_RELEASE=0 关 / 1|release 释放 / rebind 重绑）
        _srr = str(os.environ.get("MAHJONG_STALE_ROW_RELEASE", "0")).strip().lower()
        self.stale_row_mode = "" if _srr in ("", "0", "false", "off", "no") else ("rebind" if _srr == "rebind" else "release")

        def _srr_num(name: str, default: float, lo: float, hi: float) -> float:
            try:
                v = float(str(os.environ.get(name, "")).strip() or default)
            except ValueError:
                v = float(default)
            return min(hi, max(lo, v))

        self.stale_row_min_misses = max(2, int(_srr_num("MAHJONG_STALE_ROW_MISSES", 3.0, 2.0, 10.0)))
        self.stale_row_dist = _srr_num("MAHJONG_STALE_ROW_DIST", 0.85, 0.4, 2.0)
        self.stale_row_new_hits = max(1, int(_srr_num("MAHJONG_STALE_ROW_NEW_HITS", 2.0, 1.0, 6.0)))
        self.stale_row_max_per_frame = max(1, int(_srr_num("MAHJONG_STALE_ROW_MAX_PER_FRAME", 2.0, 1.0, 5.0)))
        self.stale_row_max_changes = max(1, int(_srr_num("MAHJONG_STALE_ROW_MAX_CHANGES", 1.0, 1.0, 3.0)))
        self._stale_row_events: list[dict[str, Any]] = []
        self.origin_strong_samples = max(1, int(origin_strong_samples))
        self.meld_recall_v2 = _live_gate if meld_recall_v2 is None else bool(meld_recall_v2)
        self.meld_pending_pairs = _live_gate if meld_pending_pairs is None else bool(meld_pending_pairs)
        self.meld_candidate_margin = float(meld_candidate_margin)
        self.live_recovery_require_anchor = bool(live_recovery_require_anchor) or bool(
            _live_gate and _env_on("MAHJONG_LIVE_RECOVERY_REQUIRE_ANCHOR"))
        self.live_rotation_counting = (bool(live_tracking) if live_rotation_counting is None
                                       else bool(live_rotation_counting))
        self.dealer_anchor = bool(dealer_anchor) or bool(live_tracking and _env_on("MAHJONG_LIVE_DEALER_ANCHOR"))
        self._next_turn: Optional[str] = None   # Step5B-R5：下一张新牌应归属的玩家（轮转计数器）
        self._dealer_anchor: Optional[str] = None   # Step5B-R5：开局庄家锚点（重推后恢复计数器）
        self._meld_override: Optional[str] = None   # Step5B：副露确认后的接棒玩家（跨 _decide/_reattribute 保留）
        self._meld_override_t: Optional[float] = None
        self.pending_melds: list[dict[str, Any]] = []   # Step5B-R2：副露带两张同牌的 pending 锚点
        self._hand_seen = False       # 这个片段里是否已经识别到本家手牌（= 已经发牌）
        self._hand_frames = 0         # 连续几帧认到少量手牌（1 张以上、不到 hand_seen_min 张）
        self._deal_t: Optional[float] = None   # 发牌被认出来的时刻（识别到手牌，或用户记了一条出牌）
        self.memory_lookup = memory_lookup
        self.meld_zone_lookup = meld_zone_lookup
        self.on_user_fix = on_user_fix
        self._lock = threading.RLock()
        self._tracks: dict[int, TileTrack] = {}
        self._gone: list[TileTrack] = []   # 已确认后离开桌面的牌（被吃/碰/杠），留着重推归属用
        self._next_id = 1
        self._next_seq = 1
        self._last_t: Optional[float] = None
        self._frames = 0
        self._weight = 1.0
        self._need_reattribute = False
        # 轮转状态：上一张已判定弃牌的人、这条轮转链是否建立在可靠锚点上
        self._last_player: Optional[str] = None
        self._last_discard_id: Optional[int] = None
        self._turn_certain = False
        self._claim = False
        self._next_override: Optional[str] = None   # 吃/碰/杠后：下一张由吃碰的人打（不一定是上家的下家）
        self._hand_hint: Optional[tuple[str, float]] = None   # (本家刚打出的牌, 时间)
        self._chain_broken_t: Optional[float] = None          # 刚撤回过一张误检：下一张的归属标待确认
        # Step5B-R4：链上是否出现过“强锚点”（手牌/副露接棒/用户确认）。冷启动时轮转相位
        # 无法从“连续干净弃牌”自证（任何相位都干净），turn_recovered 必须等锚点出现后才允许
        # 把链升为确定——否则相位一错，后续整串 confidently wrong（p6_r4 实测 wrong_owner 0.36）。
        self._anchored = False
        # live 轮转链自洽恢复（live_turn_recovery=True 才使用）：
        self._recover_run: list[int] = []            # 连续“干净轮转弃牌”候选的 track_id
        self._recover_last_t: Optional[float] = None  # 上一个候选的确认时间
        self._recover_block_frame: Optional[int] = None  # 撤回误检后，第一张新确认的牌不参与恢复计数（用帧号固化）
        self._used_fix_ids: set[int] = set()
        self.fixes: list[dict[str, Any]] = []
        self.auto_ignores: list[dict[str, Any]] = []   # 被负样本自动忽略的检测（给 HUD 看）
        self.melds: list[dict[str, Any]] = []          # 自动识别的吃/碰/杠副露
        self._next_meld_id = 1
        self.transfers: list[dict[str, Any]] = []      # 身份转移记录（给 HUD/验证看）
        self.last_change = False   # 最近一次 update 是否出现“轨迹消失/新框/移动/碰撞”（识别线程据此加密采样）
        # R8-P15：眼镜场景守卫状态（normal / away / realign）
        self.view_state: str = "normal"
        self._away_run = 0
        self._away_since: Optional[float] = None
        self._realign_left = 0
        self._pre_away_boxes: dict[int, list[float]] = {}
        self._rows_peak = 0                       # 本会话桌面检测行数的峰值（离开判定的门槛，避免开局/牌少时误冻结）
        self._freeze_labels = {}                  # 离开前账本条目的牌名（回来后保护窗口内恢复，防标签刷新改写）
        self._protect_until = 0.0                 # 标签保护窗口截止时刻（视频时间）
        self.realign_info: dict[str, Any] = {}   # 最近一次重配准结果（ok/n_inliers/inlier_ratio/mean_resid_tiles）


    # ------------------------------------------------------------------ 内部工具





    def _reset(self) -> None:
        self._tracks.clear()
        self._gone.clear()
        if getattr(self, "_stale_replace_state", None) is not None:
            self._stale_replace_state.tracks.clear()
        self._next_seq = 1
        self._last_player = None
        self._last_discard_id = None
        self._turn_certain = False
        self._claim = False
        self._next_override = None
        self._hand_hint = None
        self._anchored = False
        self._next_turn = None
        self._dealer_anchor = None   # Step5B-R5：开局庄家锚点（_reattribute 重推后用它恢复计数器）
        self._recover_run = []
        self._recover_last_t = None
        self._recover_block_frame = None
        self._hand_seen = False
        self._hand_frames = 0
        self._deal_t = None
        self._used_fix_ids.clear()
        self.fixes.clear()
        self.melds.clear()
        self.pending_melds.clear()
        self._meld_override = None
        self._meld_override_t = None
        self._next_meld_id = 1
        self.transfers.clear()
        self.last_change = False
        self.view_state = "normal"
        self._away_run = 0
        self._away_since = None
        self._realign_left = 0
        self._pre_away_boxes = {}
        self._rows_peak = 0
        self._freeze_labels = {}
        self._protect_until = 0.0

    def _reset_keep_ledger(self, t: Optional[float] = None, dets: Optional[Sequence[Mapping[str, Any]]] = None) -> None:
        """R8-P15：时间大跳（长时间视线离开 / 暂停很久后继续同一局）时**保留账本**：
        活着的轨迹（账面上的条目本体）、已离开的历史条目 `_gone`、`melds`、`_next_seq`、`_deal_t`、
        `fixes` 全部保留，也不调用 `_reset()`（避免外部对 `_reset` 的统计/清库钩子把它当成整桌重来）。
        用户主动往回拖进度条（t < last_t - 0.5）仍走完整 `_reset()`，语义不变。"""
        keep_fixes = list(self.fixes)
        keep_used_fix = set(self._used_fix_ids)
        keep_transfers = list(self.transfers)
        # 内部控制状态复位，但**不碰** `_tracks` / `_gone` / `_next_seq` / `melds` / `_deal_t` / `_next_id`
        self._away_run = 0
        self._away_since = None
        self._realign_left = self.realign_max_frames
        self._hand_frames = 0
        self._recover_run = []
        self._recover_last_t = None
        self._recover_block_frame = None
        self._used_fix_ids = keep_used_fix
        self.fixes = keep_fixes
        self.transfers = keep_transfers
        self.last_change = False
        self._next_meld_id = max([int(m.get("id") or 0) for m in self.melds] + [0]) + 1
        self._pre_away_boxes = {
            tr.track_id: list(tr.box) for tr in self._tracks.values() if tr.live and tr.box
        }
        self.view_state = "normal"
        self._away_run = 0
        self._away_since = None
        self._freeze_ledger_labels()
        if t is not None:
            self._protect_until = float(t) + self.realign_protect_s
        if t is not None and dets is not None and self.realign_shift_fallback:
            # 时间大跳（长时间看别处，中间没喂帧）：回来第一帧同样做一次预对齐（不挂起新牌）
            self._try_realign(t, dets)








        # 证据不足/冲突：保留原牌名与 reid_votes 里的多个候选，不随意选择一个














    def _chain(self) -> list[TileTrack]:
        """进入牌河顺序的牌：已确认、不是“开局就有”的东西、不是副露/副露带待识别牌、不是身份待确认，按上桌顺序。"""
        out = []
        for tr in self._history():
            if getattr(tr, "ghost_stale", False):   # ML R11：已释放的陈旧错位行不再进牌河链（开关关时恒 False）
                continue
            if self._is_predeal(tr) or tr.meld_id is not None or tr.pending_association:
                continue
            if self.live_tracking and tr.zone_source == "meld_zone" and tr.meld_id is None:
                # 副露带里刚出现、暂列副露候补的明牌：先不算弃牌、不进轮转；若 6 秒内没凑成
                # 吃/碰/杠，_decide 会把它当普通牌处理（避免副露带里长期单个牌永远待确认）
                # Step5B：live_ambiguity_pass 时超过 6 秒仍未成组的候补必须回到链里，否则会永久卡住。
                _now = float(self._last_t if self._last_t is not None else 0.0)
                if not (self.live_ambiguity_pass and _now - float(tr.first_t) > 6.0):
                    continue
            out.append(tr)
        return out

    def _call_lookup(
        self, first_t: float, box: Sequence[float], track: Optional[TileTrack] = None, by: str = "box"
    ) -> Optional[Mapping[str, Any]]:
        """调用学习库查询（兼容只接受 (first_t, box) 两个参数的旧回调/测试替身）。"""
        fn = self.memory_lookup
        if fn is None:
            return None
        tile = track.label if track is not None else None
        try:
            size = list(_size(box))
        except Exception:
            size = None
        try:
            return fn(
                first_t, box, tile=tile, size=size, by=by,
                moved=bool(track.moved) if track is not None else False,
            )
        except TypeError:
            try:
                return fn(first_t, box)
            except Exception:
                return None
        except Exception:
            return None

    def _apply_saved(self, track: TileTrack, saved: Mapping[str, Any]) -> bool:
        """把学习库里的纠正记录套到轨迹上。返回是否采用。"""
        fix_id = saved.get("id")
        if saved.get("hide"):
            # “不是牌”的结论按位置长期有效：同一个东西每次被重新检测到都要继续忽略
            track.user_fixed = True
            track.fix_id = fix_id
            track.hidden = True
            track.hidden_by = "memory"   # 按学习库里以前的“忽略”记录恢复的（不是本次点的）
            return True
        if fix_id is not None:
            if int(fix_id) in self._used_fix_ids:
                return False  # 同一条改名/改归属记录只恢复给一张牌，避免套到旁边的新牌上
            self._used_fix_ids.add(int(fix_id))
        track.user_fixed = True
        track.fix_id = fix_id
        tile = str(saved.get("tile") or "")
        if tile:
            track.label = tile
            track.label_source = "memory"
            if track.event_frozen:
                track.event_tile = tile
        zone = str(saved.get("zone") or "")
        if zone in ZONES:
            track.zone = zone
            track.zone_source = "user"
            track.confirmed = True
            track.decided = True
            track.zone_uncertain = False
            track.collision = False
            track.pending_association = False
            track.owner_unknown = False
            if track.event_frozen:
                track.event_zone = zone
            if track.confirm_t is None:
                track.confirm_t = track.first_t
            self._need_reattribute = True
        return True

    def _restore(self, track: TileTrack) -> None:
        """新出现的牌如果以前被用户确认/忽略过（回放、重开视频），直接恢复。

        发生过移动/碰撞的轨迹：先按 bbox 查不到时改按“牌名 + 尺寸 + 首次时间”查（``by="tile"``）；
        还查不到就不套用旧纠正，标问号（归属待确认），宁可问用户也不把旧 bbox 的结论套错牌。
        """
        if self.memory_lookup is None:
            return
        saved = self._call_lookup(track.first_t, track.first_box, track=track, by="box")
        if saved is None and (track.moved or track.collision) and track.label:
            saved = self._call_lookup(track.first_t, track.first_box, track=track, by="tile")
        if saved is None:
            if (track.moved or track.collision) and not track.user_fixed and track.zone_source not in ("user", "mark"):
                track.zone_uncertain = True
            return
        self._apply_saved(track, saved)

    def _restore_by_tile(self, track: TileTrack) -> None:
        """身份转移后：按“牌名 + 尺寸 + 首次时间”把用户以前对这张牌的纠正恢复回来。"""
        if self.memory_lookup is None or track.user_fixed:
            return
        saved = self._call_lookup(track.first_t, track.first_box, track=track, by="tile")
        if saved is not None:
            self._apply_saved(track, saved)

    def _new_track(self, t: float, d: Mapping[str, Any]) -> TileTrack:
        track = TileTrack(
            track_id=self._next_id, seq=self._next_seq, box=list(d["box"]), zone="",
            first_t=t, first_box=list(d["box"]), last_t=t, det_zone=str(d.get("zone") or ""),
            origin_zone=str(d.get("origin_zone") or ""),
            origin_conf=float(d.get("origin_conf") or 0.0),
            origin_side=str(d.get("origin_side") or ""),
            origin_samples=int(d.get("origin_samples") or 0),
            origin_ambiguous=bool(d.get("origin_ambiguous")),
        )
        if track.origin_zone not in ZONES:
            track.origin_zone = ""
            track.origin_conf = 0.0
        track.det_id = d.get("det_id")
        track.det_conf = float(d.get("det_conf") or d.get("conf") or 0.0)
        track.det_tile = str(d.get("det_tile") or d.get("tile") or "")
        track.cls_top3 = [dict(x) for x in (d.get("cls_top3") or []) if isinstance(x, Mapping)][:3]
        track.cls_conf = 0.0 if d.get("cls_skipped") else float(d.get("cls_conf") or d.get("conf") or 0.0)
        if not d.get("cls_skipped"):
            track.cls_box = list(d["box"])
            track.cls_t = float(t)
        if d.get("collision"):
            # 落点周围正在发生碰撞：新牌归属先标问号，等用户点或证据足够
            track.collision = True
            track.zone_uncertain = True
            track.owner_unknown = True
        if self.gaze_guard and self.view_state == "realign":
            # R8-P15：视野刚回来、还没确认可信对齐 → 新框先挂起，不能把旧牌重记成新牌
            # （等重配准成功或挂起窗口结束后再正常建条目）。
            d = dict(d)
            d["pending_association"] = True
            d["collision"] = True
            d["assoc_candidates"] = list(d.get("assoc_candidates") or [])
        if d.get("pending_association"):
            # 身份关联有歧义（多个旧目标都可能匹配 / 无法确认）：先建临时轨迹，
            # 归属标问号、不进牌河、不推进轮转，也不自动生成牌局事件。
            track.pending_association = True
            track.collision = True
            track.zone_uncertain = True
            track.owner_unknown = True
            track.assoc_candidates = [int(x) for x in (d.get("assoc_candidates") or [])]
        if self.live_turn_recovery and (
            track.pending_association or track.collision or track.origin_ambiguous
        ):
            # 真实的关联歧义 / 碰撞 / 手来向歧义：必须保持待确认，并打断轮转链自洽恢复的连续计数
            self._break_turn_recovery()
        self._next_id += 1
        self._next_seq += 1
        track.hits = 1
        if d.get("tile"):
            weight = d.get("conf", 0.0) * self._weight
            if self.quality_weighting:
                weight = self._evidence_weight(track, d, t, weight)
            if weight > 0.0:
                track.votes[d["tile"]] = weight
        self._restore(track)
        self._tracks[track.track_id] = track
        self.last_change = True
        return track

    def _lock_ready(self, track: TileTrack) -> None:
        if track.label is not None or track.state == TENTATIVE or track.hidden:
            return
        if track.moving or track.pending_association:
            return   # 移动中不锁定牌名；身份待确认的牌先不锁定
        label, share, total = self._top(track)
        need_hits = max(self.min_hits, self.lock_min_hits)
        need_votes = self.lock_votes
        if (
            self.live_tracking and self._weight >= 0.99 and track.cls_conf >= 0.80
        ) or (not self.live_tracking):
            # 动态链路：完整帧（带四方向分类复核，_weight=1.0）且分类置信度高时首帧即锁定牌名，
            # 下一帧起就能进 known_boxes 跳过重复分类；低置信/锁错由后续分类复核与稳定错名刷新兜底。
            if self.live_tracking:
                need_hits = max(1, min(need_hits, self.lock_min_hits))
                need_votes = min(need_votes, 0.55)
        if not label or track.hits < need_hits or total < need_votes:
            return
        # 证据一致且看够 lock_min_hits 帧才锁定（跨帧票数，避免最早两帧的误判把牌名定死）；
        # 模型反复改口的牌看到 lock_fallback_hits 帧后按最高票锁定，
        # 之后不再重新识别/不再跳标签（矛盾交给 4 张规则或用户纠正处理）。
        if share >= self.lock_share or track.hits >= self.lock_fallback_hits:
            track.label = label
            track.label_source = "auto"


    def _is_duplicate_detection(
        self, det: Mapping[str, Any], refs: Sequence[tuple[Sequence[float], str]],
    ) -> bool:
        """live_tracking：当前检测是不是某个已有框（或本帧已匹配框）的重复框/合并大框/碎片框。

        动态视频里同一张牌常被整帧检测与 ROI 放大检测各框一次（大小不同、IoU 不一定高），
        旧逻辑会把它当成“新牌”再建一条轨迹 → 下一帧两条轨迹相互歧义 → pending_association /
        collision。这里在“建新轨迹”之前把这类重复检测吸收掉，只保留已匹配的那条轨迹。
        """
        box = det["box"]
        label = str(det.get("tile") or "")
        b_area = max(1.0, _area(box))
        for ref_box, ref_label in refs:
            if not ref_box or len(ref_box) < 4:
                continue
            ref_box = list(ref_box[:4])
            r_area = max(1.0, _area(ref_box))
            dist = tile_distance(box, ref_box)
            if label and ref_label and label == ref_label and dist <= 0.30:
                return True
            if dist <= 0.18:
                return True
            # 注意：不能用“框中心落在另一个框里”判重复——牌堆密集时两张真实牌（如发财/东风）
            # 的框经常互相套住，按包含关系吞掉会把整张牌从记忆里丢掉（动态回放漏牌主因之一）。
        return False

    def _resolve_live_flags(self, t: float) -> None:
        """live_tracking：自动解除“假歧义/假碰撞”标记，避免轨迹永久卡在待确认。

        - pending_association：身份关联有歧义的新轨迹，如果连续 2 帧都稳定匹配到同一个位置、
          不再移动 → 判定为独立新牌（歧义来自重复框/抖动，已消散），清标记并重推归属；
        - collision：碰撞涉及轨迹在不再有邻居移动/待确认、且自己稳定 2 帧后解除碰撞，重推归属。
          真正持续在动的碰撞区会因 near_busy 保持待确认，不会洗白。
        """
        if not self.live_tracking:
            return
        changed = False
        live_tracks = [o for o in self._tracks.values() if o.live and not o.hidden]
        for tr in live_tracks:
            if tr.user_fixed or tr.mark_key is not None or tr.event_frozen:
                continue
            if tr.pending_association:
                if tr.hits >= 2 and tr.misses == 0 and not tr.moving:
                    tr.pending_stable += 1
                    # Step5B：高置信已确认轨迹可单帧解除（live_flag_release_hits>0）
                    _need = 1 if (self.live_flag_release_hits > 0 and tr.confirmed
                                  and tr.hits >= self.live_flag_release_hits) else 2
                    if tr.pending_stable >= _need:
                        tr.pending_association = False
                        tr.collision = False
                        tr.assoc_candidates = []
                        tr.pending_stable = 0
                        tr.decided = False
                        tr.owner_locked = False
                        tr.zone_uncertain = False
                        tr.owner_unknown = False
                        tr.conflict = False
                        changed = True
                else:
                    tr.pending_stable = 0
                continue
            if tr.collision:
                near_busy = any(
                    o.track_id != tr.track_id and o.live and not o.hidden
                    and (o.moving or o.pending_association)
                    and tile_distance(o.box, tr.box) <= self.collision_radius
                    for o in live_tracks
                )
                if tr.hits >= 2 and tr.misses == 0 and not tr.moving and not near_busy:
                    tr.collision_stable += 1
                    # Step5B：高置信已确认轨迹可单帧解除（live_flag_release_hits>0）
                    _need = 1 if (self.live_flag_release_hits > 0 and tr.confirmed
                                  and tr.hits >= self.live_flag_release_hits) else 2
                    if tr.collision_stable >= _need:
                        tr.collision = False
                        tr.collision_stable = 0
                        tr.decided = False
                        tr.owner_locked = False
                        tr.zone_uncertain = False
                        tr.owner_unknown = False
                        tr.conflict = False
                        changed = True
                else:
                    tr.collision_stable = 0
            else:
                tr.collision_stable = 0
        if changed:
            self._need_reattribute = True
            self._break_turn_recovery()

    def _prune_duplicates(self) -> None:
        """两条轨迹高度重叠说明是同一张牌的重复检测：保留先出现的，合并证据与结论。

        空间预筛（严格等价、不改变任何合并判定）：先缓存每条轨迹的几何量，再用
        无相交（IoU=0）与 ``tile_distance>0.30`` 的必要条件跳过绝大多数远距对，
        避免 O(L^2) 全量调用 ``box_iou`` / ``tile_distance``。
        """
        tracks = sorted(self._live(), key=lambda tr: tr.seq)
        geo: dict[int, tuple[float, float, float, float]] = {}
        for tr in tracks:
            b = tr.box
            geo[tr.track_id] = ((float(b[0]) + float(b[2])) * 0.5,
                                (float(b[1]) + float(b[3])) * 0.5,
                                max(1.0, float(b[2]) - float(b[0])),
                                max(1.0, float(b[3]) - float(b[1])))
        for i, a in enumerate(tracks):
            acx, acy, aw, ah = geo[a.track_id]
            for b in tracks[i + 1:]:
                if b.removed or a.removed:
                    continue
                bcx, bcy, bw, bh = geo[b.track_id]
                mw = aw if aw >= bw else bw
                mh = ah if ah >= bh else bh
                # 相交的必要门：不相交则 IoU=0；与 tile_distance 的 0.30 门一起预筛
                if abs(acx - bcx) >= 0.5 * (aw + bw) or abs(acy - bcy) >= 0.5 * (ah + bh):
                    continue
                dup = box_iou(a.box, b.box) >= 0.60
                if not dup and self.live_tracking:
                    if abs(acx - bcx) > 0.30 * mw or abs(acy - bcy) > 0.30 * mh:
                        continue
                    # 动态视频的合并框/碎框可能 IoU 不高但中心几乎重合：同牌名中心 ≤0.30 张牌，
                    # 或不同牌名中心 ≤0.18 张牌，按同一张牌的重复检测合并（相邻牌中心约 0.6~1.0 张牌）。
                    la = str(a.label or self._top(a)[0] or "")
                    lb = str(b.label or self._top(b)[0] or "")
                    dx = abs(acx - bcx) / mw
                    dy = abs(acy - bcy) / mh
                    d = dx if dx >= dy else dy
                    dup = (bool(la and lb and la == lb) and d <= 0.30) or d <= 0.18
                if not dup:
                    continue
                if self._is_predeal(a) != self._is_predeal(b):
                    continue   # 一个是“开局就有”的东西、一个是牌：不是同一张的重复检测，不合并
                if a.user_fixed or b.user_fixed or a.mark_key is not None or b.mark_key is not None:
                    # 保身份优先：用户确认过 / 绑定了标记的轨迹绝不与别的轨迹合并（牌名/归属不被改写）
                    continue
                if a.event_frozen or b.event_frozen:
                    # 已写入牌局事件的轨迹身份固定，不能与别的轨迹合并
                    continue
                if a.label is None and not a.user_fixed:
                    for tile, v in b.votes.items():
                        a.votes[tile] = a.votes.get(tile, 0.0) + v
                if b.user_fixed and not a.user_fixed:
                    # 用户确认过的是哪一条都一样，把结论搬到保留下来的这条上
                    a.label, a.label_source = b.label, b.label_source
                    a.zone, a.zone_source = b.zone, b.zone_source
                    a.fix_id, a.user_fixed = b.fix_id, True
                if b.confirmed and not a.confirmed:
                    a.confirmed, a.confirm_t, a.confirm_frame = True, b.confirm_t, b.confirm_frame
                if b.decided and not a.decided:
                    (a.zone, a.zone_source, a.zone_uncertain, a.decided,
                     a.ev_hand, a.ev_claim) = (b.zone, b.zone_source, b.zone_uncertain, True, b.ev_hand, b.ev_claim)
                elif b.decided and a.decided:
                    self._need_reattribute = True
                if b.settled and not a.settled:
                    a.settled, a.settled_box = True, b.settled_box
                b.removed = True



    # ------------------------------------------------------------------ 归属判定





    def _decide(self, tr: TileTrack, prev: Optional[TileTrack], t: float, *, replay: bool) -> None:
        """判定一张已确认的牌是谁打的。

        证据优先级（从强到弱）：
        1. 本家手牌刚好少了一张 → 我打的（最可靠）；
        2. 手来向（看谁的手从哪一侧伸进来放的）→ 对应玩家；与轮转一致或开局第一张时可信，
           与“已确定的轮转”不一致时说明可能有人吃碰漏了、或手来向误判 → 标待确认，不硬判；
        3. 严格按逆时针轮转（同一个人不连出两张）；
        4. 什么证据都没有（开局第一张且没拍到谁的手）→ 只给画面区域猜测并标待确认。
        拿不准的牌 ``zone_uncertain=True``，在 HUD 里列进“待确认（?）”。
        """
        was_decided = tr.decided
        turn_was_certain = self._turn_certain
        # Step5B：副露接棒锚点（上家碰白板后下一张由上家打）。超过 12s 未消费则过期。
        if self.live_meld_turn and self._meld_override in ZONES and self._meld_override_t is not None:
            if t - float(self._meld_override_t) > 12.0:
                self._meld_override = None
                self._meld_override_t = None
        has_meld_anchor = bool(self.live_meld_turn and self._meld_override in ZONES)
        if (
            replay and self.live_tracking and tr.owner_locked and not tr.user_fixed
            and tr.zone in ZONES and not tr.zone_uncertain
        ):
            # 动态链路：自动判定为“确定”的牌归属已锁定，后续自动重排只把它当锚点沿用，
            # 不重新猜（否则每来一张新牌/每次碰撞解除都会把历史牌河整体错位重排）。
            tr.decided, tr.conflict, tr.owner_unknown = True, False, False
            self._last_player = tr.zone
            self._last_discard_id = tr.track_id
            self._turn_certain = True
            self._claim, self._next_override = False, None
            self._chain_broken_t = None
            self._rot_advance(tr)   # Step5B-R5：锁定牌也占一个轮次槽位（重推时按链序计数）
            return
        hand = tr.ev_hand if (replay and was_decided) else self._hint_active(t)
        # “上一张弃牌被吃碰拿走”：漏检达到阈值时先当作这种可能，但归属仍受轮转约束（见下）。
        # live_tracking：视频里牌被手挡一下/被推走很常见，按“上一张消失=被吃碰”会把几乎每张新牌
        # 都带进 claim 待确认、轮转链永远恢复不了；动态链路只在真正识别出吃碰（meld/claimed）时用
        # _next_override，不再用“上一张暂时看不到”作为不确定依据。
        if replay and was_decided:
            claim = tr.ev_claim
        elif self.live_tracking:
            claim = False
        else:
            claim = prev is not None and self._missing(prev) and not prev.claimed
        origin_zone = tr.origin_zone if tr.origin_zone in ZONES else ""
        origin_ok = bool(
            self.use_origin and origin_zone and float(tr.origin_conf) >= self.origin_min_conf
            and not tr.origin_ambiguous
        )
        origin_strong = origin_ok and float(tr.origin_conf) >= self.origin_strong_conf
        used_origin = False
        weak_conflict = False
        weak_agree = False
        if tr.event_frozen:
            # 牌局事件层：已经写入牌局事件的牌，牌名/归属/时间不被自动改写；只作为轮转锚点或不确定断点
            if self.live_turn_recovery:
                self._break_turn_recovery()
            tr.decided = True
            tr.conflict = False
            if tr.zone in ZONES and not tr.zone_uncertain:
                tr.owner_unknown = False
                tr.zone_conf = 1.0
                self._last_player = tr.zone
                self._last_discard_id = tr.track_id
                self._turn_certain = True
            else:
                tr.owner_unknown = True
                tr.zone_conf = 0.0
                self._last_player = tr.zone if tr.zone in ZONES else None
                self._last_discard_id = tr.track_id
                self._turn_certain = False
            self._claim = False
            self._next_override = None
            return
        if self.live_tracking and not hand and self.meld_zone_lookup is not None:
            mz = self._meld_zone_of(tr.settled_box if (tr.settled and tr.settled_box) else tr.box)
            _now = float(self._last_t if self._last_t is not None else t)
            if mz in ZONES and (_now - float(tr.first_t)) <= 6.0:
                # 落在副露带里的明牌：先标为该家副露候补，**不推进轮转、不当弃牌、不打断恢复**；
                # 三张凑成吃/碰/杠后由 _detect_melds 归入 melds；否则留在待确认（不进牌河）。
                tr.zone, tr.zone_source, tr.zone_uncertain = mz, "meld_zone", True
                tr.owner_unknown, tr.decided, tr.conflict = True, True, False
                tr.zone_conf = 0.5
                tr.ev_hand, tr.ev_claim, tr.ev_origin = False, False, False
                return
        if tr.pending_association:
            if hand:
                # Step5B-R3：本家手牌减少是最强锚点，不能被“身份待确认”提前 return 挡掉
                # （否则密集碰撞区里“我打的牌”永远判不出我，链也起不来——R3 追踪实证）。
                if tr.collision:
                    self._need_reattribute = True
                tr.pending_association = False
                tr.collision = False
                tr.assoc_candidates = []
                tr.pending_stable = 0
                tr.collision_stable = 0
            else:
                # 身份关联有歧义：归属不猜、不推进轮转，等用户点待确认
                if self.live_turn_recovery:
                    self._break_turn_recovery()
                tr.zone, tr.zone_source, tr.zone_uncertain = "", "pending_association", True
                tr.owner_unknown, tr.decided, tr.conflict = True, True, False
                tr.zone_conf = 0.1
                tr.ev_hand, tr.ev_claim, tr.ev_origin = False, claim, False
                if self.live_ambiguity_pass and self._last_strong_anchor():
                    # Step5B：歧义降级传递——保留强锚点上游的轮转链，本身仍待确认
                    tr.ambiguity_passed = True
                    self._last_discard_id = tr.track_id
                    self._claim = False
                else:
                    # 身份待确认：不把上一张“是谁打的”抹掉，否则下一张会重新按第一张牌处理，
                    # 同一个玩家可以再次被判成出牌人（跳过中间那家）。只把轮转标记为不确定。
                    self._last_discard_id = tr.track_id
                    self._turn_certain, self._claim, self._next_override = False, False, None
                self._rot_advance(tr)   # Step5B-R5：待确认牌也消耗轮转槽位（物理上它是一张入河牌）
                return
        if tr.origin_ambiguous and not hand and not tr.collision:
            # 多只手同时在动：手来向不可靠，也不能仅凭轮转硬判 → owner_unknown
            if self.live_turn_recovery:
                self._break_turn_recovery()
            tr.zone, tr.zone_source, tr.zone_uncertain = "", "origin_ambiguous", True
            tr.owner_unknown, tr.decided, tr.conflict = True, True, False
            tr.zone_conf = 0.0
            tr.ev_hand, tr.ev_claim, tr.ev_origin = False, claim, True
            # 多手同时动作：保留上一家作为轮转锚点，只把“确定”改成“不确定”，
            # 避免下一张从“第一张牌”重新开始，让同一个人连出两张。
            self._last_discard_id = tr.track_id
            self._turn_certain, self._claim, self._next_override = False, False, None
            self._rot_advance(tr)   # Step5B-R5：同样消耗轮转槽位
            return
        if tr.collision:
            # 碰撞重组：落点周围的牌归属拿不准。只有本家手牌减少（我打的，最可靠）才自动解除，
            # 否则一律标问号：不进任何人的牌河，不把后面的牌带成“确定”的轮转。
            if hand:
                if tr.collision:
                    # 碰撞解除：上游重新确定后，下游此前被牵连成待确认的牌要跟着重排回来，
                    # 否则会出现“牌河里确定过的牌弹回 pending 且再也回不来”。
                    self._need_reattribute = True
                tr.collision = False
                if self.live_turn_recovery:
                    self._break_turn_recovery()   # 强锚点（手牌）面前清零恢复计数
            else:
                if self.live_turn_recovery:
                    self._break_turn_recovery()
                if self.live_ambiguity_pass and self._last_strong_anchor():
                    # Step5B：单张歧义降级传递——牌本身 owner_unknown，但强锚点上游的轮转链不被打断
                    tr.zone = origin_zone if origin_ok else tr.det_zone
                    tr.zone_source = "origin" if origin_ok else "collision"
                    tr.zone_uncertain = True
                    tr.owner_unknown = True
                    tr.zone_conf = round(min(0.5, float(tr.origin_conf or 0.0)), 3) if origin_ok else 0.2
                    tr.decided = True
                    tr.conflict = False
                    tr.ambiguity_passed = True
                    tr.ev_hand, tr.ev_claim, tr.ev_origin = False, claim, origin_ok
                    self._last_discard_id = tr.track_id
                    self._claim = False
                    self._rot_advance(tr)   # Step5B-R5：碰撞牌也消耗轮转槽位（防相位跳变）
                    return   # 保留 _last_player/_turn_certain（强锚点）
                tr.zone = origin_zone if origin_ok else tr.det_zone
                tr.zone_source = "origin" if origin_ok else "collision"
                tr.zone_uncertain = True
                tr.owner_unknown = True
                tr.zone_conf = round(min(0.5, float(tr.origin_conf or 0.0)), 3) if origin_ok else 0.2
                tr.decided = True
                tr.conflict = False
                tr.ev_hand, tr.ev_claim, tr.ev_origin = False, claim, origin_ok
                self._last_player = tr.zone or None
                self._last_discard_id = tr.track_id
                self._turn_certain = False
                self._claim = False
                self._next_override = None
                self._rot_advance(tr)   # Step5B-R5：碰撞牌也消耗轮转槽位
                return
        chain_uncertain = bool(
            prev is not None and prev.zone_source != "meld_zone"
            and (prev.collision or prev.zone_uncertain)
            and not (self.live_ambiguity_pass and prev.ambiguity_passed)
        )
        if self._last_player is None and not has_meld_anchor and not (
                self.live_rotation_counting and self._next_turn in ZONES):
            # 还不知道上一位是谁：手牌证据最可靠；其次是手来向；都没有才按画面区域猜
            if hand:
                zone, source, uncertain = "我", "hand", False
            elif origin_ok:
                zone, source, uncertain = origin_zone, "origin", not origin_strong
                used_origin = True
            else:
                zone, source, uncertain = tr.det_zone, "det", True
        elif claim:
            # 上一张弃牌被吃/碰/杠拿走了：出牌的是吃碰的人。手来向只有和“上一家的下家”
            # 一致（或明确就是拿走那张牌的人）时才可信；否则仍按轮转猜并标待确认，
            # 不能让手来向把某个玩家连续判两次，跳过中间那家。
            expected_claim = ((self._next_turn
                               if (self.live_rotation_counting and self._next_turn in ZONES) else "")
                              or self._next_of(self._last_player) or "")
            if hand:
                zone, source, uncertain = "我", "hand", False
            elif origin_ok:
                if origin_zone == expected_claim or (prev is not None and prev.claimed_by == origin_zone):
                    zone, source, uncertain = origin_zone, "origin", not origin_strong
                else:
                    zone, source, uncertain = expected_claim, "claim", True
                used_origin = True
            else:
                zone, source, uncertain = expected_claim, "claim", True
        else:
            # Step5B：副露确认后的接棒玩家独立保存，优先级高于纯逆时针猜测。
            # Step5B-R5：开启轮转计数后，_next_turn 计数器是轮转相位的权威来源
            # （每张入河牌都会 _rot_advance 消耗一格，碰撞/待确认牌不再造成相位跳变）。
            expected = (self._next_override
                        or (self._meld_override if has_meld_anchor else "")
                        or (self._next_turn if (self.live_rotation_counting
                                                and self._next_turn in ZONES) else "")
                        or self._next_of(self._last_player) or "")
            if hand:
                if expected != "我":
                    if self._turn_certain:
                        # 轮转本身可靠，手牌却说此刻我在出牌：没人能连出两张，多半是手牌识别抖动的假信号
                        hand = False
                        zone, source, uncertain = expected, "turn", False
                    elif self.live_turn_recovery:
                        # live 恢复模式：不确定轮转链只是猜测，本家手牌减少是直接证据（强锚点最高优先），
                        # 直接判“我打的”并触发 _reattribute() 重排下游。
                        zone, source, uncertain = "我", "hand", False
                    else:
                        # 轮转链本身不确定（上一张在碰撞区/归属未知）：手牌证据虽强，但与逆时针轮转
                        # 冲突时不能直接判“我打的”——留空标待确认，不让不可能的出牌顺序进入牌河。
                        zone, source, uncertain = "", "hand_conflict", True
                else:
                    zone, source, uncertain = "我", "hand", False
            elif origin_ok:
                if origin_zone == expected:
                    if origin_strong:
                        # 强手来向与轮转一致：直接确定
                        zone, source, uncertain = origin_zone, "origin", not (self._turn_certain or origin_strong)
                    else:
                        # Step5B-R3：弱 origin 与轮转**一致**时不改成 origin 来源——
                        # 轮转本来就是猜测，弱证据只是佐证；改成 origin 来源会被
                        # turn_recovered 的“干净轮转弃牌”排除（used_origin），密集牌堆里
                        # 链永远凑不满恢复计数、整桌停在待确认（R3 追踪 8/24 卡在这）。
                        zone, source, uncertain = expected, "turn", not self._turn_certain
                        weak_agree = True
                else:
                    # 手来向与逆时针轮转冲突（典型：下家打完直接认成上家，跳过对家）：
                    # 不再把这个玩家显示出来，否则 HUD 上就会出现“跳过对家”的假顺序。
                    # 留空 = owner_unknown，不进牌河、不推进轮转，等用户点“待确认”。
                    # Step5B-R2：弱 origin（conf<0.72 或 samples<3）冲突不再留空洪水——保留轮转
                    # zone 但标待确认（zone_conf=0.4）；强 origin 冲突仍留空。
                    strong_origin = origin_strong and int(tr.origin_samples) >= self.origin_strong_samples
                    if self.origin_weak_mode and not strong_origin:
                        zone, source, uncertain, weak_conflict = expected, "turn", True, True
                    else:
                        zone, source, uncertain = "", "origin_conflict", True
                used_origin = True
            else:
                zone, source, uncertain = expected, "turn", not (self._turn_certain or has_meld_anchor)
        broken_chain = False
        if not replay and self._chain_broken_t is not None and source != "origin":
            uncertain = True   # 刚撤回过一张“其实不是牌”的东西，这一张该是谁打的拿不准
            broken_chain = True
        if chain_uncertain and source != "origin" and not hand:
            uncertain = True   # 上一张在碰撞区/待确认，这一张也不跟着硬判，等用户确认后重排
        tainted = False
        if (
            self.live_turn_recovery and self._recover_block_frame is not None
            and tr.confirm_frame > self._recover_block_frame
        ):
            # 撤回误检后的第一张新确认的牌：不参与恢复计数（对应 _chain_broken_t 的语义，跨 replay 也成立）
            tainted = True
            self._recover_block_frame = None
        # live 恢复模式：不确定链上的手牌锚点覆盖（prior _last_player 只是猜的，不算“同人连打”）
        hand_anchor_override = bool(
            self.live_turn_recovery and hand and source == "hand" and not turn_was_certain
            and zone in ZONES and not claim
        )
        conflict = bool(zone) and zone == self._last_player and not claim and not hand_anchor_override
        if conflict:
            # 同一个人连出两张，不符合规则：标出来等用户处理，这条不推进轮转
            tr.conflict = True
            uncertain = True
        else:
            tr.conflict = False
        tr.zone, tr.zone_source, tr.zone_uncertain = zone, source, uncertain
        tr.owner_unknown = bool(uncertain) and not tr.user_fixed
        # 归属置信度（诊断展示用）：确定 / 待确认两档，按证据来源给分
        if tr.user_fixed:
            tr.zone_conf = 1.0
        elif not zone:
            tr.zone_conf = 0.0
        elif uncertain:
            tr.zone_conf = {
                "hand": 0.5,
                "origin": round(min(0.5, float(tr.origin_conf or 0.0)), 3),
                "turn": 0.55,
                "claim": 0.35,
                "det": 0.25,
            }.get(source, 0.2)
        else:
            tr.zone_conf = {
                "hand": 0.9,
                "origin": round(float(tr.origin_conf or 0.0), 3),
                "turn": 0.85,
                "claim": 0.45,
                "det": 0.3,
            }.get(source, 0.5)
        if weak_conflict:
            tr.zone_conf = 0.4   # Step5B-R2：弱 origin 冲突保留轮转 zone 但置信度显著低于确定轮转 0.85
        tr.decided = True
        tr.ev_hand, tr.ev_claim, tr.ev_origin = hand, claim, used_origin
        if hand and not replay and self._hand_hint is not None:
            # 手牌认出的牌名比远处的小牌可靠，但只用来补还没认出来的牌，不覆盖已锁定的牌名
            if tr.label is None and not tr.user_fixed and self._hand_hint[0]:
                tr.label, tr.label_source = self._hand_hint[0], "hand"
            self._hand_hint = None
        if conflict:
            if self.live_turn_recovery:
                self._break_turn_recovery()   # 同人连打：保持待确认，打断恢复计数
            self._rot_advance(tr)   # Step5B-R5：冲突牌也已入河，照样消耗槽位（相位不因此停住）
            return
        # ---- live 轮转链自洽恢复（opt-in）：连续 N 张干净轮转弃牌后把这段标为 turn_recovered ----
        recovered_here = False
        if self.live_turn_recovery:
            clean_turn = bool(
                source == "turn" and zone in ZONES and uncertain and not conflict
                and (self._anchored or not self.live_recovery_require_anchor)   # Step5B-R4：需锚点恢复
                and not claim and not hand and (not used_origin or weak_agree) and not broken_chain and not tainted
                and not weak_conflict   # Step5B-R3：弱 origin 冲突降级牌有相反证据，不算“干净”轮转
                and not tr.collision and not tr.pending_association and not tr.origin_ambiguous
                and tr.meld_id is None and not tr.user_fixed and tr.mark_key is None
                and not tr.event_frozen
            )
            recovered_here = self._maybe_recover_turn(tr, t, clean=clean_turn)
            if recovered_here:
                uncertain = False
                tr.zone_source = "turn_recovered"
                tr.zone_uncertain = False
                tr.owner_unknown = False
                tr.zone_conf = self.turn_recover_conf
        # 强锚点（手牌减少）在不确定链上确立了确定态：触发 _reattribute() 重排下游
        if (
            not replay and self.live_turn_recovery and hand and not uncertain and source == "hand"
            and not turn_was_certain
        ):
            self._need_reattribute = True
        # 归属与轮转冲突时留空（owner_unknown）：不把冲突玩家写进牌河，
        # 但保留上一家作为轮转锚点，让“该谁出牌”仍指向正确的下一位（只是不确定）。
        if zone or source not in ("origin_conflict", "hand_conflict"):
            self._last_player = zone or None
        self._last_discard_id = tr.track_id
        self._turn_certain = bool(zone) and not uncertain
        if self.live_tracking and zone in ZONES and not uncertain and not tr.user_fixed:
            tr.owner_locked = True
        # Step5B-R4：手牌证据确定的“我打的”、用户确认/标记、事件冻结都是强锚点，
        # 链上出现过一次即允许后续 turn_recovered 自洽恢复（_anchored 单调，reset 才清）。
        if not uncertain and (
            source in ("hand", "claim") or tr.user_fixed or tr.mark_key is not None
            or tr.event_frozen
        ):
            self._anchored = True
        self._claim = False
        self._next_override = None
        self._chain_broken_t = None
        # Step5B：副露接棒被“下一张弃牌确实由副露者打出”消费后清除（否则 12s 超时自动过期）
        if self.live_meld_turn and self._meld_override in ZONES and zone in ZONES:
            if zone == self._meld_override and not uncertain and tr.meld_id is None:
                self._meld_override = None
                self._meld_override_t = None
        self._rot_advance(tr)   # Step5B-R5：主路径同样消耗轮转槽位











    # ------------------------------------------------------------------ 对外
    def update(
        self,
        t: float,
        rows: Sequence[Mapping[str, Any]],
        *,
        motion: Any = None,
        fast: bool = False,
        hand_tiles: Sequence[str] = (),
        hand_discard: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """并入一帧的桌面牌检测结果，返回当前画面里可见的牌（按上桌顺序）。

        ``rows`` 是 ``GlassesVision.analyze_frame`` 的 ``table`` 行（带 ``non_tile`` 标记的行——像用户
        忽略过的误检——不建轨迹，除非那个位置上已经有确认过的真牌）；``motion`` 是上一帧到本帧的
        运动矩阵（``estimate_motion`` 的结果，None 表示按镜头没动处理）；``hand_discard`` 是本家手牌
        在这一帧确认“少了一张”时的牌名。
        """
        t = float(t)
        cands: list[dict[str, Any]] = []
        for r in rows or ():
            box = as_box(r.get("box"))
            if box is None:
                continue
            zone = str(r.get("zone") or "")
            origin = r.get("origin") if isinstance(r.get("origin"), Mapping) else {}
            origin_zone = str(r.get("origin_zone") or origin.get("player") or "")
            origin_conf = r.get("origin_conf", origin.get("confidence", 0.0))
            try:
                origin_conf = max(0.0, min(1.0, float(origin_conf or 0.0)))
            except (TypeError, ValueError):
                origin_conf = 0.0
            cands.append({
                "box": box,
                "tile": str(r.get("tile") or ""),
                "zone": zone if zone in ZONES else "",
                "conf": max(0.0, min(1.0, float(r.get("conf") or 0.0))),
                "origin_zone": origin_zone if origin_zone in ZONES else "",
                "origin_conf": origin_conf,
                "origin_side": str(r.get("origin_side") or origin.get("side") or ""),
                "origin_samples": int(r.get("origin_samples") or origin.get("samples") or 0),
                "origin_ambiguous": bool(r.get("origin_ambiguous") or origin.get("ambiguous")),
                "non_tile": bool(r.get("non_tile")),
                "non_tile_score": r.get("non_tile_score"),
                "non_tile_from": r.get("non_tile_from"),
                # 诊断用：当前帧检测编号 / 检测原始置信度 / 分类 Top3（缺省不影响判定）
                "det_id": r.get("det_id"),
                "det_conf": float(
                    r.get("det_conf") if r.get("det_conf") is not None else (r.get("conf") or 0.0)
                ),
                "det_tile": str(r.get("det_tile") or ""),
                "cls_skipped": bool(r.get("cls_skipped")),
                "cls_top3": [dict(x) for x in (r.get("class_top3") or []) if isinstance(x, Mapping)][:3],
                "cls_conf": 0.0 if r.get("cls_skipped") else float(
                    r.get("cls_conf") if r.get("cls_conf") is not None
                    else (r.get("class_conf") if r.get("class_conf") is not None else (r.get("conf") or 0.0))
                ),
                "cls_tile": str(r.get("cls_tile") or ""),
                # 画面质量（清晰度/亮度/对比度/综合分）：quality_weighting 开启时决定该帧是否作牌名证据
                "sharpness": r.get("sharpness"),
                "brightness": r.get("brightness"),
                "contrast": r.get("contrast"),
                "quality": r.get("quality"),
                "quad": r.get("quad"),
                "assoc_candidates": [int(x) for x in (r.get("assoc_candidates") or []) if str(x).isdigit()],
            })

        with self._lock:
            self.last_change = False
            dets: list[dict[str, Any]] = []
            ignored: list[dict[str, Any]] = []
            for det in cands:
                if det["non_tile"] and not self._is_confirmed_tile(det["box"]):
                    # 负样本只拦新出现的东西；已经确认是牌的轨迹不受影响（宁可多留一张，也不悄悄丢掉真牌）
                    ignored.append({
                        "t": round(t, 3), "box": [round(v, 1) for v in det["box"]],
                        "tile": det["tile"], "score": det["non_tile_score"],
                        "from_t": det["non_tile_from"],
                    })
                    continue
                dets.append(det)
            dets.sort(key=lambda d: -d["conf"])
            # R8-P15：眼镜场景守卫——视线离开牌桌（桌面牌与本家手牌都看不到）时**冻结账本**：
            # 不建轨迹、不累加 misses（不把旧牌老化成 OCCLUDED/_gone）、不改牌名、不推副露，历史条目原样保留。
            # 回来后先做纯几何重配准（realign_matrix，只用框中心，不看牌名）：配准成功 → 把冻结轨迹位置
            # 投到当前坐标系后继续正常关联（旧牌绑回原 track_id/seq/first_t，不会重记成新牌）；
            # 配准未成功期间新框先挂起（pending_association，不进未归属/不出事件），避免“旧位幽灵 + 新位重复”。
            # 判定只用数量/几何证据，不看牌名，也不按时间戳写死。
            if self.gaze_guard and self._deal_t is not None:
                self._rows_peak = max(self._rows_peak, len(dets))
                hand_n = len(hand_tiles or ())
                away_now = False
                if self._rows_peak >= self.away_min_recent_rows and hand_n <= self.away_hand_rows_max:
                    if len(dets) <= self.away_table_rows_max:
                        away_now = True
                    else:
                        # 视野挪到房间别处时，检测器也会吐一堆假框（S5）：数量判据会失效。
                        # 改看“冻结/在跟轨迹的原位置在当前画面还能对上多少”，对不上且本家手牌也不见 → 离开。
                        olds = [tr.box for tr in self._tracks.values()
                                if tr.live and tr.box and tr.state != TENTATIVE]
                        if olds:
                            hit = sum(
                                1 for ob in olds
                                if any(tile_distance(nb, ob) <= 0.5 for nb in (d["box"] for d in dets if d.get("box")))
                            )
                            if hit / float(len(olds)) < self.away_view_match_min:
                                away_now = True
                if away_now:
                    # 从第一帧候选起就冻结（不建轨迹/不老化/不改名/不推副露）：S5 那种第一帧就是假框的场景，
                    # 若等满 away_min_frames 再冻结，假框已经建进账本了。away_min_frames 仅决定 view_state 标记。
                    self._away_run += 1
                    if self._away_since is None:
                        self._away_since = float(t)
                    if self._away_run >= self.away_min_frames:
                        self.view_state = "away"
                    self._freeze_ledger_labels()
                    self._last_t = float(t)   # 看别处不算“回拖/大跳”，时间照常推进，避免误触发整桌 reset
                    return self._rows_locked()
                if self._away_run and self.view_state != "away":
                    self._away_run = 0
                    self._away_since = None
                    self.view_state = "normal"
                self._away_run = 0
                if self.view_state == "away":
                    self._pre_away_boxes = {
                        tr.track_id: list(tr.box) for tr in self._tracks.values() if tr.live and tr.box
                    }
                    self._protect_until = float(t) + self.realign_protect_s
                    self._try_realign(t, dets)   # 内部无论成败都把 view_state 置回 normal
            # 回拖或大跳：画面换了一段，之前的跟踪位置已无意义，整桌重来
            if self._last_t is not None and (
                t < self._last_t - 0.5 or t - self._last_t > self.reset_gap
            ):
                if self.gaze_guard and self.ledger_keep_on_gap and t > self._last_t:
                    # 长时间看别处 / 暂停很久后继续同一局：只清“当前可见轨迹”，弃牌账本（含 seq/first_t）保留
                    self._reset_keep_ledger(t, dets)
                else:
                    self._reset()
            self._last_t = t
            self._frames += 1
            self._weight = self.fast_weight if fast else 1.0
            if hand_discard:
                self._hand_hint = (str(hand_discard), t)
            if self._deal_t is None:
                n_hand = len(hand_tiles or ())
                if n_hand >= self.hand_seen_min:
                    self._mark_deal(t)   # 识别到本家手牌 = 已经发牌，之后桌上的新牌才可能是出牌
                elif n_hand > 0:
                    # 副露多的手牌只剩四五张：连续几帧都认到手牌，同样说明已经发牌
                    self._hand_frames += 1
                    if self._hand_frames >= self.hand_seen_frames:
                        self._mark_deal(t)
                else:
                    self._hand_frames = 0
            if ignored:
                self.auto_ignores = (self.auto_ignores + ignored)[-12:]

            tracks = list(self._tracks.values())
            orig_boxes: dict[int, list[float]] = {}
            if motion is not None:
                for tr in tracks:
                    orig_boxes[tr.track_id] = list(tr.box)
                    moved = warp_box(tr.box, motion)
                    if moved is not None:
                        tr.box = moved
                    if tr.pending_box is not None:
                        pending = warp_box(tr.pending_box, motion)
                        if pending is not None:
                            tr.pending_box = pending

            # 1) 主框关联：先做几何门控，再检查双向歧义；不能让贪心排序把近似同分的牌
            #    强行接到某条旧轨迹上。歧义检测保留为待确认的新轨迹，不参与转移/换框吸收。
            prim: dict[int, int] = {}   # 检测序号 → 轨迹 id
            pair_scores: dict[tuple[int, int], tuple[float, bool]] = {}
            for i, d in enumerate(dets):
                for tr in tracks:
                    score = self._match_score(d["box"], tr.box, tr)
                    via_orig = False
                    if score is None:
                        orig = orig_boxes.get(tr.track_id)
                        if orig is not None:
                            score = self._match_score(d["box"], orig, tr)
                            via_orig = score is not None
                    if score is not None:
                        key = (i, tr.track_id)
                        old = pair_scores.get(key)
                        if old is None or score > old[0]:
                            pair_scores[key] = (float(score), via_orig)

            ambiguous_dets: set[int] = set()
            ambiguous_tracks: dict[int, set[int]] = {}
            # 一个检测同样像多条旧轨迹，拒绝继承任一旧身份。
            by_det: dict[int, list[tuple[float, int]]] = {}
            by_track: dict[int, list[tuple[float, int]]] = {}
            for (i, tid), (score, _via_orig) in pair_scores.items():
                by_det.setdefault(i, []).append((score, tid))
                by_track.setdefault(tid, []).append((score, i))
            for i, choices in by_det.items():
                choices.sort(reverse=True)
                if len(choices) >= 2 and choices[0][0] - choices[1][0] <= self.assoc_margin:
                    ambiguous_dets.add(i)
                    for score, tid in choices:
                        if choices[0][0] - score <= self.assoc_margin:
                            ambiguous_tracks.setdefault(i, set()).add(tid)
            # 一条旧轨迹也不能在两个近似同分的新检测之间被贪心抢占。
            for tid, choices in by_track.items():
                choices.sort(reverse=True)
                if len(choices) >= 2 and choices[0][0] - choices[1][0] <= self.assoc_margin:
                    near = [i for score, i in choices if choices[0][0] - score <= self.assoc_margin]
                    # 同牌名且高度重叠的重复框是检测器重复输出，不是身份冲突；留给原来的
                    # pending-box / duplicate-prune 逻辑合并，避免把一个实体拆成待确认新轨迹。
                    duplicate_cluster = len(near) >= 2 and all(
                        dets[a].get("tile") and dets[a].get("tile") == dets[b].get("tile")
                        and box_iou(dets[a]["box"], dets[b]["box"]) >= 0.75
                        for pos, a in enumerate(near) for b in near[pos + 1:]
                    )
                    if duplicate_cluster:
                        continue
                    for score, i in choices:
                        if choices[0][0] - score <= self.assoc_margin:
                            ambiguous_dets.add(i)
                            ambiguous_tracks.setdefault(i, set()).add(tid)
            for i in ambiguous_dets:
                dets[i]["pending_association"] = True
                dets[i]["collision"] = True
                dets[i]["assoc_candidates"] = sorted(ambiguous_tracks.get(i, set()))

            pairs = sorted(
                (-score, i, tid, via_orig)
                for (i, tid), (score, via_orig) in pair_scores.items()
                if i not in ambiguous_dets
            )
            used: set[int] = set()
            for neg, i, tid, via_orig in pairs:
                if i in prim or tid in used:
                    continue
                prim[i] = tid
                used.add(tid)
                if via_orig:
                    self._tracks[tid].box = list(orig_boxes[tid])
                with contextlib.suppress(Exception):
                    self._tracks[tid].assoc_score = round(-float(neg), 3)
            # 2) 上一步留下的“同牌换框嫌疑位置”也参与关联（只认这一步没配上的检测）
            pend: dict[int, int] = {}
            for tr in tracks:
                if tr.pending_box is None:
                    continue
                best: Optional[tuple[float, int]] = None
                for i, d in enumerate(dets):
                    if i in prim:
                        continue
                    score = self._match_score(d["box"], tr.pending_box, tr)
                    if score is not None and (best is None or score > best[0]):
                        best = (score, i)
                if best is not None:
                    pend[best[1]] = tr.track_id

            # 3) 剩下的检测：新牌 / 老牌的换框嫌疑 / 被忽略的东西 / 身份转移
            free = [i for i in range(len(dets)) if i not in prim and i not in pend]
            if self.live_tracking and free:
                # 动态模式：先吸收同一张牌的重复框/合并大框/碎片框，避免每帧多造一堆轨迹
                refs: list[tuple[Sequence[float], str]] = [
                    (tr.box, str(tr.label or self._top(tr)[0] or ""))
                    for tr in tracks if tr.live and not tr.hidden
                ]
                for _idx in sorted(set(prim) | set(pend)):
                    _dd = dets[_idx]
                    refs.append((_dd["box"], str(_dd.get("tile") or "")))
                free = [i for i in free if not self._is_duplicate_detection(dets[i], refs)]
            # live_tracking 下 fast 帧也允许建新轨迹（只是票权重低）：否则播放追赶/快速帧里
            # 新打出的牌完全不建轨迹 = 直接漏记（本轮用户反馈“漏检太多”的主因之一）。
            if free and (not fast or self.live_tracking):
                # 歧义关联不能在后续转移/换框逻辑里被“补成”某条旧牌身份。
                transfer_free = [i for i in free if i not in ambiguous_dets]
                # 2.5) 身份转移：已确认的牌刚消失，1~2 秒内附近出现尺寸相近的孤立新框 → 同一张牌被推走
                consumed, moved_map = self._pair_transfers(t, dets, transfer_free, tracks, prim, pend)
                free = [i for i in free if i not in consumed]
                prim.update(moved_map)   # 转移后的轨迹在本帧“匹配上了”，第 4 步照常更新位置/漏检计数
                moved_ids = set(moved_map.values())
                # 2.6) 遮挡重出现重绑：连续漏检 >=2 帧的旧轨迹在原位置附近（<1 张牌）重现
                # → 按位置+尺寸+牌名+方向绑回原 track_id，而不是新建轨迹造成身份切换/牌名互换。
                if self.live_tracking and free:
                    rebound = self._rebind_occluded(t, dets, free, tracks, prim, pend, ambiguous_dets)
                    free = [i for i in free if i not in rebound]
                # 2.7) 已确认后离开画面的牌（_gone）又在原位置被看到：复活原轨迹而不是新建轨迹。
                # 否则同一张牌会以新 track_id/新 seq 再进一次“未归属”历史（用户反馈的“一张牌重复
                # 识别”与“打牌顺序错乱”主因之一：旧条目在旧位置，新条目排到队尾）。
                if self.live_tracking and free and self._gone:
                    revived = self._revive_gone(t, dets, free, tracks, prim, pend, ambiguous_dets)
                    free = [i for i in free if i not in revived]
                taken: set[int] = set()
                # 刚才还在、这一帧没看到的老牌旁边冒出的孤立新框，多半是同一张牌换了个框。
                # 但被用户忽略的轨迹只在“刚还在、就在原地”时才继续吸收（避免很久以前忽略的筹码
                # 跟着镜头漂移，把旁边新打出的真牌当成同一个东西吃掉）。
                lost = [
                    tr for tr in tracks
                    if tr.track_id not in prim.values() and tr.track_id not in pend.values()
                    and tr.track_id not in moved_ids
                    and not tr.predeal
                    and (
                        (tr.hidden and tr.misses <= 1 and (t - tr.last_t) <= self.hidden_absorb_gap)
                        or (not tr.hidden and tr.state != TENTATIVE and tr.misses <= 1 and tr.pending_box is None)
                    )
                ]
                cand: list[tuple[float, int, int, bool]] = []
                for i in free:
                    if i in ambiguous_dets:
                        continue   # 多候选的牌先待确认，不吸收成相邻旧轨迹
                    new_box = dets[i]["box"]
                    for tr in lost:
                        ref_box = tr.settled_box if (tr.settled and tr.settled_box) else tr.box
                        if tr.hidden:
                            # 忽略过的东西：必须是同一个位置（紧贴门限内），不能把旁边的新牌吸走
                            if self._match_score(new_box, ref_box) is None:
                                continue
                        else:
                            if not _adjacent(new_box, tr.box, self.handover_dist, self.size_ratio):
                                continue
                            if tr.settled and tr.settled_box is not None:
                                # 已落定的牌：只有框基本重合（抖动）或被整体推走（位移 > unlock_move）
                                # 才认作同一张；紧挨着出现的新牌不能顶替它的身份
                                iou = box_iou(new_box, tr.settled_box)
                                dist = tile_distance(new_box, tr.settled_box)
                                if iou < 0.5 and dist <= self.unlock_move:
                                    continue
                        cand.append((tile_distance(new_box, ref_box), i, tr.track_id, tr.hidden))
                cand.sort()
                for _dist, i, tid, is_hidden in cand:
                    if i not in free or tid in taken:
                        continue
                    free.remove(i)
                    taken.add(tid)
                    if is_hidden:
                        prim[i] = tid   # 用户忽略过的东西：继续吸收同位置的检测
                    else:
                        pend[i] = tid
                        tr = self._tracks[tid]
                        tr.pending_box = list(dets[i]["box"])
                        tr.pending_t = t
                        tr.pending_votes = {}
                        tr.pending_streak = 0
                # 歧义检测各自保留临时未知轨迹，不和相邻新框合并为“同牌换框”。
                for i in free:
                    if i in ambiguous_dets:
                        self._new_track(t, dets[i])
                rest = [dets[i] for i in free if i not in ambiguous_dets]
                if (not self.live_tracking) and len(rest) == 2 and _adjacent(rest[0]["box"], rest[1]["box"], self.handover_dist, self.size_ratio):
                    # 同一帧冒出两个挨着的框：先按一张牌记（置信度高的那个），另一个当作换框嫌疑位置
                    # （动态链路已在上面对重复框做吸收；两框不相近到“同一张牌重复框”的程度时，
                    #  它们是两张相邻的新牌——比如副露一排，不能合并成一条轨迹只记一张）
                    tr = self._new_track(t, rest[0])
                    tr.pending_box, tr.pending_t = list(rest[1]["box"]), t
                    tr.pending_votes, tr.pending_streak, tr.co_streak = {}, 0, 0
                else:
                    for d in rest:
                        self._new_track(t, d)
                # 落点周围正在碰撞重组：这一帧新出现的牌也标问号（不进牌河、不推进轮转）
                live_now = self._live()
                for tr in live_now:
                    if tr.first_t != t or tr.collision or tr.user_fixed or tr.mark_key is not None or tr.event_frozen:
                        continue
                    if any(
                        o.collision and o.track_id != tr.track_id
                        and tile_distance(o.box, tr.box) <= self.collision_radius
                        for o in live_now
                    ):
                        tr.collision = True
                        tr.zone_uncertain = True
                        if self.live_turn_recovery:
                            self._break_turn_recovery()
                        self.last_change = True

            # 4) 逐轨迹更新（只更新本帧之前就在的轨迹；新建的已经记好第一眼）
            for tr in tracks:
                d = p = None
                for i, tid in prim.items():
                    if tid == tr.track_id:
                        d = dets[i]
                for i, tid in pend.items():
                    if tid == tr.track_id:
                        p = dets[i]
                if tr.hidden:
                    src = d if d is not None else p
                    if src is not None:
                        tr.box = list(src["box"])
                        tr.last_t = t
                        tr.misses = 0
                    else:
                        tr.misses += 1
                        # 忽略过的东西长时间不再出现就过期，不再跟着镜头漂移、也不能再吸收新牌
                        if tr.misses >= self.remove_after or (t - tr.last_t) > self.hidden_ttl:
                            tr.removed = True
                    continue
                if d is None and p is None:
                    if tr.track_id in orig_boxes:
                        tr.box = list(orig_boxes[tr.track_id])   # 没对上任何检测：运动估计在这一块多半是错的，退回原位
                    tr.misses += 1
                    tr.pending_box, tr.pending_streak, tr.co_streak = None, 0, 0
                    if (
                        self._is_predeal(tr) and tr.state != TENTATIVE
                        and (tr.predeal or tr.hits >= self.lock_fallback_hits)
                    ):
                        # “开局就有”的东西（筹码堆）被手挡住、被挪走也不删：留着它继续吸收同一位置的
                        # 检测，免得它再被看到时成了一张“新牌”、被算到某人头上。还没发牌时只保留确实
                        # 在桌上待过的（看过好几帧的），一闪而过的误检照常删掉
                        if tr.misses >= self.occlude_after:
                            tr.state = OCCLUDED
                        continue
                    limit = self.remove_locked_after if tr.label is not None else self.remove_after
                    if tr.state == TENTATIVE or tr.misses >= limit:
                        # 已确认的牌离开桌面（被吃/碰/杠拿走）：留着它重推归属用
                        if tr.confirmed:
                            self._gone.append(tr)
                            self.last_change = True
                        tr.removed = True
                        if tr.state != TENTATIVE:
                            self.last_change = True
                    elif tr.misses >= self.occlude_after:
                        tr.state = OCCLUDED
                    continue
                tr.last_t = t
                tr.hits += 1
                tr.misses = 0
                if getattr(tr, "ghost_stale", False):
                    # ML R11：被释放的旧行若重新连续匹配到检测（2 帧），复活回牌河
                    tr.ghost_hits += 1
                    if tr.ghost_hits >= 2:
                        tr.ghost_stale = False
                        tr.ghost_hits = 0
                if tr.state == OCCLUDED:
                    tr.reappeared = True
                tr.state = ACTIVE
                if d is not None and p is not None:
                    # 主框和嫌疑框同时被看到：可能是两张牌，连续几帧都这样才拆开
                    tr.co_streak += 1
                    tr.pending_streak = 0
                    tr.pending_box = list(p["box"])
                    if p["tile"]:
                        tr.pending_votes[p["tile"]] = tr.pending_votes.get(p["tile"], 0.0) + p["conf"] * self._weight
                    if tr.co_streak >= self.split_frames:
                        self._split(tr, p, t)
                        p = None
                if d is not None:
                    if p is None:
                        tr.co_streak = 0
                        tr.pending_box, tr.pending_streak, tr.pending_votes = None, 0, {}
                    self._observe(tr, d, t)
                else:
                    # 这一帧只在嫌疑位置看到它：连续几帧都这样，就认定是同一张牌换了框
                    tr.co_streak = 0
                    tr.pending_streak += 1
                    tr.pending_box = list(p["box"])
                    if p["tile"]:
                        tr.pending_votes[p["tile"]] = tr.pending_votes.get(p["tile"], 0.0) + p["conf"] * self._weight
                    if tr.pending_streak >= self.handover_frames:
                        self._handover(tr, t, set(prim.values()) | set(pend.values()))
                        self._observe(tr, p, t)

            # 本帧匹配上但位置大幅变化的牌：也可能撞动了旁边的牌（_observe 已记下 shift_t）
            for tr in self._live():
                if tr.shift_t == t and not tr.collision:
                    self._mark_collision(t, tr, tr.box, set(prim.values()) | set(pend.values()))
            for tr in self._live():
                self._lock_ready(tr)
            self._apply_copies_rule(t, hand_tiles)
            self._prune_duplicates()
            for tr in sorted(self._live(), key=lambda x: x.seq):
                # 连续看到几帧、确认是桌上真实的牌，才进入牌河顺序去判定是谁打的
                if not tr.confirmed and tr.state != TENTATIVE and tr.hits >= self.min_hits:
                    tr.confirmed = True
                    tr.confirm_t = t
                    tr.confirm_frame = self._frames
            self._retract_vanished(t)
            self._detect_melds(t)
            self._resolve_live_flags(t)
            self._advance_turn()
            if self._need_reattribute:
                self._need_reattribute = False
                self._reattribute(user=False)
            if getattr(self, "stale_row_mode", ""):
                self._stale_row_scan(t)   # ML R11 候选扫描（开关关闭时绝不执行）

            for tr in list(self._tracks.values()):
                if tr.removed:
                    del self._tracks[tr.track_id]
                    continue
                if len(tr.votes) > 4:
                    keep = sorted(tr.votes.items(), key=lambda kv: -kv[1])[:4]
                    tr.votes = dict(keep)
            return self._rows_locked()


    def _observe(self, tr: TileTrack, d: Mapping[str, Any], t: float) -> None:
        prev_box = list(tr.box)
        tr.box = list(d["box"])
        # 诊断旁路：记录最近一帧匹配到的检测/分类原始结果（不参与任何判定）
        if d.get("det_id") is not None:
            tr.det_id = d.get("det_id")
        if d.get("det_conf") is not None:
            tr.det_conf = float(d.get("det_conf") or 0.0)
        if d.get("det_tile"):
            tr.det_tile = str(d.get("det_tile"))
        skip_label_evidence = bool(d.get("cls_skipped") and tr.label is not None and tr.label_source != "user")
        if not skip_label_evidence:
            if d.get("cls_top3"):
                tr.cls_top3 = [dict(x) for x in (d.get("cls_top3") or []) if isinstance(x, Mapping)][:3]
            if d.get("cls_conf") is not None:
                tr.cls_conf = float(d.get("cls_conf") or 0.0)
            cls_tile = str(d.get("cls_tile") or "")
            disagree = bool(
                cls_tile and tr.label is not None and cls_tile != tr.label
                and tr.cls_conf >= 0.70 and not tr.user_fixed and not tr.event_frozen
            )
            if not disagree:
                # 分类复核与当前牌名一致（或还没锁定）：记录复核位置/时间，之后可继续跳过分类
                tr.cls_box = list(d["box"])
                tr.cls_t = float(t)
            # 若分类复核不同意当前锁定牌名：不更新 cls_box，下一帧继续复核，凑齐稳定刷新所需证据
        delta = tile_distance(prev_box, d["box"])
        # 记录最近稳定速度（张/帧），供“消失-出现”身份关联做方向连续性
        pcx, pcy = (prev_box[0] + prev_box[2]) / 2.0, (prev_box[1] + prev_box[3]) / 2.0
        ncx, ncy = (d["box"][0] + d["box"][2]) / 2.0, (d["box"][1] + d["box"][3]) / 2.0
        width = max(1.0, float(prev_box[2] - prev_box[0]))
        if delta <= self.settle_tol * 2.0:
            vx, vy = (ncx - pcx) / width, (ncy - pcy) / width
            if abs(vx) + abs(vy) > 0.02:
                tr.vel = (vx, vy)
        # 运动状态：未落定的轨迹连续大位移 → moving；已落定的由 _update_settle 按位移计数判断
        if not tr.settled:
            if delta > self.moving_tol:
                tr.shift_t = float(t)
                tr.reid_active = True
                tr.jump_streak += 1
                if tr.jump_streak >= self.move_settle_frames and not tr.moving:
                    tr.moving = True
                    tr.moving_streak = 0
                    tr.settled = False
                    tr.settled_box = None
                    tr.stable_streak = 0
            else:
                tr.jump_streak = 0
        else:
            if tile_distance(d["box"], tr.settled_box or prev_box) > self.unlock_move:
                tr.reid_active = True
        if tr.moving:
            if delta <= self.settle_tol:
                tr.moving_streak += 1
                if tr.reid_active and tr.reid_hits >= 2:
                    # 已经在新位置连续看到两帧且证据足够：可以按多帧一致结果改判（冲突则保留旧牌名）
                    self._maybe_reid(tr, t)
                if tr.moving_streak >= self.move_settle_frames:
                    tr.moving = False
                    tr.moving_streak = 0
                    self._maybe_reid(tr, t)
            else:
                tr.moving_streak = 0
        elif tr.reid_active and not tr.settled:
            if delta <= self.settle_tol:
                tr.reid_stable += 1
                if tr.reid_stable >= self.move_settle_frames:
                    self._maybe_reid(tr, t)
            else:
                tr.reid_stable = 0
        # 手来向证据只在轨迹早期（还没判定归属前）补记；判定后不再改
        if not tr.decided and not tr.origin_zone and d.get("origin_zone"):
            tr.origin_zone = str(d["origin_zone"])
            tr.origin_conf = float(d.get("origin_conf") or 0.0)
            tr.origin_side = str(d.get("origin_side") or "")
            tr.origin_samples = int(d.get("origin_samples") or 0)
        if d.get("origin_ambiguous") and not tr.decided:
            tr.origin_ambiguous = True
            tr.origin_conf = max(float(tr.origin_conf or 0.0), float(d.get("origin_conf") or 0.0))
        # 牌名证据：未锁定 → votes；已锁定但正在移动/复核 → reid_votes（不立即覆盖旧牌名）
        # 已知框跳过分类的行（d.cls_skipped）在牌名已锁定时不再贡献票/改判证据（见上）。
        skip_label_evidence = bool(d.get("cls_skipped") and tr.label is not None and tr.label_source != "user")
        if d["tile"] and not skip_label_evidence:
            weight = d["conf"] * self._weight
            if self.quality_weighting:
                weight = self._evidence_weight(tr, d, t, weight)
            if weight > 0.0:
                if tr.label is None:
                    tr.votes[d["tile"]] = tr.votes.get(d["tile"], 0.0) + weight
                elif (
                    not tr.user_fixed and not tr.event_frozen
                    and (tr.moving or tr.reid_active or tr.moved or delta > self.moving_tol)
                ):
                    tr.reid_votes[d["tile"]] = tr.reid_votes.get(d["tile"], 0.0) + weight
                    tr.reid_hits += 1
        if tr.reid_active and not tr.moving and tr.reid_hits >= 2 and delta <= self.settle_tol:
            self._maybe_reid(tr, t)
        self._update_settle(tr, prev_box, d["box"], t)
        if skip_label_evidence:
            # cls_skipped 帧不贡献证据；已锁定牌的重新分类是间歇性的（见 pick_recheck_ids），
            # 因此不立即清空已累积的刷新证据，只在超过 refresh_window 秒没有新证据时作废。
            if tr.refresh_tile and (float(t) - float(tr.refresh_t)) > self.refresh_window:
                tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = "", 0, 0.0
        else:
            self._maybe_refresh_label(tr, d, t, delta)
        # ML R8 接入点：只读生产送入 _observe 的 d（cls_skipped 帧无新分类证据），关闭时不做任何事
        if getattr(self, "ml_r8_stale_replace", False):
            self._ml_r8_stale_replace_check(tr, d, t)






















# ---------------------------------------------------------------------------
# 本家手牌稳定器
# ---------------------------------------------------------------------------

class HandStabilizer:
    """让本家手牌不闪烁，并从手牌增减得出“我打了什么”。

    - 变长（摸牌）立即采用：多看到一张牌只可能是遮挡解除；
    - 变短或换牌需要连续两帧一致才采用：单帧的少牌/换牌多半是手指遮挡或一帧误识别；
    - “打出一张 + 摸进一张”夹在一帧里时（14→13→14），按链式变化一次确认，算作打出了一张；
    - 只有在手牌已经稳定过之后出现的 **净少 1 张** 或 **1 换 1** 才算一次出牌（``discard``）：
      拿牌、理牌、手牌识别抖动时手牌每帧都在变，那些变化不是出牌。
    """

    def __init__(self, empty_after: int = 8, stable_min: int = 2, min_hand: int = 10) -> None:
        self.empty_after = int(empty_after)
        self.stable_min = int(stable_min)     # 变化之前手牌至少要连续稳定几帧
        self.min_hand = int(min_hand)         # 手牌至少要有这么多张才相信“少了一张”是出牌
        self._lock = threading.RLock()
        self.current: list[str] = []
        self._pending: Optional[list[str]] = None
        self._empty = 0
        self._stable = 0

    def reset(self, tiles: Optional[Sequence[str]] = None) -> None:
        """清空或以一组牌为起点（用户手动纠正手牌后从这里继续跟）。"""
        with self._lock:
            self.current = [str(x) for x in (tiles or [])]
            self._pending = None
            self._empty = 0
            self._stable = 0

    def _result(
        self, held: bool, removed: Sequence[str] = (), added: Sequence[str] = (), discard: Optional[str] = None,
    ) -> dict[str, Any]:
        return {
            "tiles": list(self.current), "held": bool(held),
            "removed": list(removed), "added": list(added),
            "discard": discard,
            "changed": bool(removed or added),
        }

    def _accept(self, tiles: Sequence[str], stable_before: int) -> dict[str, Any]:
        old = Counter(self.current)
        new = Counter(tiles)
        removed = sorted((old - new).elements())
        added = sorted((new - old).elements())
        size_before = len(self.current)
        self.current = [str(x) for x in tiles]
        self._pending = None
        self._stable = 0
        discard = None
        net = len(tiles) - size_before
        one_swap = net == 0 and len(removed) == 1 and len(added) == 1      # 打出一张 + 摸进一张
        one_less = net == -1 and len(removed) == 1 and not added           # 打出一张，还没摸
        if (one_swap or one_less) and stable_before >= self.stable_min and size_before >= self.min_hand:
            discard = removed[0]
        return self._result(False, removed, added, discard)

    def update(self, t: float, tiles: Sequence[str], *, observe: bool = True) -> dict[str, Any]:
        """喂入一帧识别出的手牌，返回稳定后的手牌与相对上一稳定状态的变化。

        ``discard``：这一帧确认“我打出了一张牌”时是那张牌的牌名；其它变化为 None。
        ``observe=False``：手牌已锁定、这一帧跳过手牌识别（skip_hand），回填的是锁定手牌而不是
        新观测——只维持“稳定”计数，绝不能清掉已观测到的待确认变化（否则下一次复核永远凑不齐
        “连续两帧一致”，``discard`` 永远不触发）。
        """
        tiles = [str(x) for x in (tiles or [])]
        with self._lock:
            if not observe:
                if self.current:
                    self._stable += 1
                return self._result(bool(self.current))
            if not tiles:
                self._empty += 1
                self._stable = 0
                if self.current and self._empty >= self.empty_after:
                    removed = list(self.current)
                    self.current = []
                    self._pending = None
                    return self._result(False, removed, [])
                return self._result(bool(self.current))
            self._empty = 0
            stable_before = self._stable
            if not self.current:
                return self._accept(tiles, stable_before=0)
            if tiles == self.current:
                self._pending = None
                self._stable += 1
                return self._result(False)
            if len(tiles) > len(self.current):
                return self._accept(tiles, stable_before)
            if self._pending == tiles:
                return self._accept(tiles, stable_before)
            pending = self._pending
            if pending is not None and len(tiles) == len(pending) + 1 and not (Counter(pending) - Counter(tiles)):
                return self._accept(tiles, stable_before)
            self._pending = tiles
            return self._result(True)


# ---------------------------------------------------------------------------
# 本家手牌锁定（认准一次就锁定，之后按事件更新）
# ---------------------------------------------------------------------------

class HandLock:
    """本家手牌“认一次就锁定”，不再逐帧重新识别。

    用户要求：自己的牌不用实时识别，无大范围遮挡、清晰的时候识别一次即可；之后按事件更新：
    出一张减一张、摸一张加一张（不知道摸到什么先记 ``?``）、吃/碰/杠把相应牌移到副露。

    锁定条件（避免把遮挡/抖动时的残缺手牌锁死）：
    - 一帧里至少认到 ``min_tiles`` 张（默认 10 张；副露后手牌变少时可调用 ``reset`` 直接锁定）；
    - 平均置信度 ≥ ``min_conf``（默认 0.55），且单张置信度不能太低（≥0.20）；
    - 连续 ``lock_frames`` 帧（默认 2 帧）识别结果完全一致（忽略顺序）。
    """

    def __init__(
        self, lock_frames: int = 2, min_tiles: int = 10, min_conf: float = 0.55,
        recheck_frames: int = 3, recheck_conf: float = 0.60, recheck_min_conf: float = 0.18,
    ) -> None:
        self.lock_frames = int(lock_frames)
        self.min_tiles = int(min_tiles)
        self.min_conf = float(min_conf)
        # 锁定后不是永远不看手牌：如果连续几帧都清晰稳定地看到“另一组”手牌（张数不同，
        # 或至少两张牌不同），允许重新锁定——否则一旦在残缺帧（如只认出 10 张）上锁死，
        # 后面再清晰也不会恢复。
        self.recheck_frames = max(1, int(recheck_frames))
        self.recheck_conf = float(recheck_conf)
        self.recheck_min_conf = float(recheck_min_conf)
        self._lock = threading.RLock()
        self.locked = False
        self.tiles: list[str] = []
        self.locked_t: Optional[float] = None
        self.lock_conf = 0.0
        self.melds: list[dict[str, Any]] = []
        self.warnings: list[str] = []
        self._pending: Optional[list[str]] = None
        self._streak = 0
        self._ignored_frames = 0
        self._recheck_key: Optional[tuple[str, ...]] = None
        self._recheck_streak = 0

    def reset(
        self, tiles: Optional[Sequence[str]] = None, *, locked: Optional[bool] = None,
        locked_t: Optional[float] = None,
    ) -> None:
        """清空；或直接以一组牌为起点（用户手动纠正 / 回放保存的手牌）。"""
        with self._lock:
            clean = [str(x) for x in (tiles or []) if str(x or "").strip()]
            if clean:
                self.tiles = clean
                self.locked = True if locked is None else bool(locked)
                self.lock_conf = 1.0
                self.locked_t = None if locked_t is None else float(locked_t)
            else:
                self.tiles = []
                self.locked = False
                self.lock_conf = 0.0
                self.locked_t = None
                self.melds = []
            self.warnings = []
            self._pending = None
            self._streak = 0
            self._ignored_frames = 0
            self._recheck_key = None
            self._recheck_streak = 0

    def _locked_result(self, just_locked: bool = False, relocked: bool = False) -> dict[str, Any]:
        return {
            "locked": True, "just_locked": bool(just_locked), "relocked": bool(relocked),
            "tiles": list(self.tiles), "conf": self.lock_conf, "locked_t": self.locked_t,
            "warnings": list(self.warnings),
        }

    @staticmethod
    def _contradicts(locked: Sequence[str], observed: Sequence[str]) -> bool:
        """新手牌是否足以推翻锁定手牌：张数不同，或至少一张牌不同。

        Step 5B-R4：原来是“至少两张不同”（怕单帧认错），但“锁定牌里 1 张错、观测里换成
        1 张对”的 1换1 差异集合差恰好=1，永远触发不了重锁——实拍 7筒 被跨牌框错认成
        发财后，连续 4 帧正确观测也救不回锁定。单帧误翻的保护交给 recheck_frames
        （连续 3 帧同一组新牌才重锁），不在这里加门槛。"""
        if len(locked) != len(observed):
            return True
        diff = Counter(locked) - Counter(observed)
        return sum(diff.values()) >= 1

    def update(
        self, t: float, rows: Optional[Sequence[Mapping[str, Any]]], *, allow_relock: bool = True,
    ) -> dict[str, Any]:
        """喂入一帧手牌识别行；未锁定时尝试锁定，锁定后忽略逐帧噪声（连续稳定矛盾时重锁）。

        ``rows=None``：本帧没有新手牌观测（例如实时链路跳过手牌识别的 ``skip_hand`` 帧）——
        直接保持当前锁定/待确认状态返回，不改动 ``_streak``/``_recheck_streak``。
        （注：锁定态下传空列表 ``[]`` 原本就不清重锁计数；``None`` 的额外作用是未锁定态也不清
        ``_pending/_streak``，同时让调用方"无观测"的意图更明确。）
        """
        with self._lock:
            if rows is None:
                return self._locked_result() if self.locked else {
                    "locked": False, "just_locked": False, "tiles": list(self.tiles), "conf": 0.0,
                    "locked_t": self.locked_t, "warnings": list(self.warnings),
                }
            clean_rows = [
                r for r in (rows or ())
                if isinstance(r, Mapping) and str(r.get("tile") or "").strip()
                and str(r.get("tile")) != "?"
            ]
            tiles = [str(r["tile"]) for r in clean_rows]
            confs = [float(r.get("conf") or 0.0) for r in clean_rows]
            avg = sum(confs) / len(confs) if confs else 0.0
            if self.locked:
                self._ignored_frames += 1
                if allow_relock and clean_rows:
                    # 重锁的张数门槛随锁定张数自适应：副露后手牌只有 7~10 张时，若仍要求 >=10 张
                    # 就永远不可能重锁。取 min(min_tiles, 锁定张数的60%)，下限 6 张。
                    min_n = max(6, min(self.min_tiles, int(round(len(self.tiles) * 0.6))))
                    clear = (
                        len(tiles) >= min_n
                        and avg >= max(self.min_conf, self.recheck_conf)
                        and min(confs) >= self.recheck_min_conf
                    )
                    if clear and self._contradicts(self.tiles, tiles):
                        key = tuple(sorted(tiles))
                        if self._recheck_key == key:
                            self._recheck_streak += 1
                        else:
                            self._recheck_key, self._recheck_streak = key, 1
                        if self._recheck_streak >= self.recheck_frames:
                            self.tiles = tiles
                            self.locked_t = float(t)
                            self.lock_conf = round(avg, 3)
                            self._recheck_key = None
                            self._recheck_streak = 0
                            self._pending, self._streak = None, 0
                            return self._locked_result(just_locked=True, relocked=True)
                    else:
                        self._recheck_key = None
                        self._recheck_streak = 0
                return self._locked_result()
            if not clean_rows:
                self._pending, self._streak = None, 0
                return {"locked": False, "just_locked": False, "tiles": [], "conf": 0.0,
                        "locked_t": None, "warnings": list(self.warnings)}
            clear = (
                len(tiles) >= self.min_tiles and avg >= self.min_conf and min(confs) >= 0.20
            )
            if not clear:
                self._pending, self._streak = None, 0
                return {"locked": False, "just_locked": False, "tiles": [], "conf": round(avg, 3),
                        "locked_t": None, "warnings": list(self.warnings)}
            key = sorted(tiles)
            if self._pending == key:
                self._streak += 1
            else:
                self._pending, self._streak = key, 1
            if self._streak >= self.lock_frames:
                self.locked = True
                self.tiles = tiles
                self.locked_t = float(t)
                self.lock_conf = round(avg, 3)
                self._pending, self._streak = None, 0
                self._ignored_frames = 0
                self._recheck_key, self._recheck_streak = None, 0
                return self._locked_result(just_locked=True)
            return {"locked": False, "just_locked": False, "tiles": [], "conf": round(avg, 3),
                    "locked_t": None, "warnings": list(self.warnings)}

    def apply_discard(self, t: float, tile: Optional[str]) -> bool:
        """本家打出一张：从锁定手牌里减掉一张（找不到时记一条提醒，不乱删）。"""
        with self._lock:
            if not self.locked or not tile:
                return False
            if tile in self.tiles:
                self.tiles.remove(tile)
                return True
            self.warnings.append(f"t={float(t):.1f}s 记我打出 {tile}，但锁定手牌里没有这张（可能手牌识别有误）")
            self.warnings = self.warnings[-10:]
            return False

    def apply_draw(self, t: float, tile: str = "?") -> bool:
        """本家摸牌：手牌加一张；不知道摸到什么时先记 ``?``。"""
        with self._lock:
            if not self.locked:
                return False
            self.tiles.append(str(tile or "?"))
            return True

    def apply_meld(
        self, t: float, action: str, tiles: Sequence[str], from_player: str = "",
    ) -> dict[str, Any]:
        """本家吃/碰/杠：把相应数量的牌从锁定手牌移到副露。返回 ``{"removed": [...], "missing": [...]}``。"""
        with self._lock:
            result: dict[str, Any] = {"removed": [], "missing": []}
            if not self.locked:
                return result
            need = {
                "chi": 2, "peng": 2, "ming_gang": 3, "an_gang": 4, "bu_gang": 1, "gang": 4,
            }.get(str(action), 2)
            counts = Counter(str(x) for x in (tiles or []) if str(x or "").strip())
            removed: list[str] = []
            missing: list[str] = []
            for tile, count in counts.items():
                take = min(count, need - len(removed))
                for _ in range(take):
                    if tile in self.tiles:
                        self.tiles.remove(tile)
                        removed.append(tile)
                    else:
                        missing.append(tile)
                if len(removed) >= need:
                    break
            self.melds.append({
                "t": round(float(t), 3), "action": str(action), "tiles": [str(x) for x in (tiles or [])],
                "from_player": str(from_player or ""),
            })
            result["removed"], result["missing"] = removed, missing
            if missing:
                self.warnings.append(
                    f"t={float(t):.1f}s 记本家{action}，但锁定手牌里缺少：{' '.join(missing)}"
                )
                self.warnings = self.warnings[-10:]
            return result

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "locked": self.locked, "tiles": list(self.tiles), "locked_t": self.locked_t,
                "conf": self.lock_conf, "melds": [dict(m) for m in self.melds],
                "warnings": list(self.warnings[-4:]),
            }
