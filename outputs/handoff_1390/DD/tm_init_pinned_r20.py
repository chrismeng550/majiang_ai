# -*- coding: utf-8 -*-
"""TableMemory 初始化 / 复位 / 学习库恢复 Mixin。

从 table_memory.py 逐字抽出：参数装配、状态复位、学习库查询回调与用户纠正恢复。
所有 self.* 经 MRO 解析（账本、跟踪主链在其它 Mixin 或主类）。
"""
from __future__ import annotations

import os
import threading
from typing import Any, Callable, Mapping, Optional, Sequence

from .capabilities import env_flag_truthy, env_release_hits
from .tm_geometry import _size
from .tm_models import ZONES, TileTrack


class TableMemoryInitMixin:
    """参数装配、状态复位与学习库纠正恢复。"""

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
        dead_tile_rebind: bool = False,  # 已锁名死牌几何回绑通道：不看检测牌名（默认关，MAHJONG_DEAD_TILE_REBIND=1 开启）
        dead_tile_rebind_dist: float = 1.0,  # 几何回绑通道的最大位移（张牌）：只按距离+尺寸+时间窗接回，不看牌名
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
        # 死牌身份修复 P0：已锁名死牌不看牌名回绑（默认关，env MAHJONG_DEAD_TILE_REBIND=1 开启）
        self.dead_tile_rebind = bool(dead_tile_rebind) or env_flag_truthy("MAHJONG_DEAD_TILE_REBIND", default=False)
        self.dead_tile_rebind_dist = float(dead_tile_rebind_dist)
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
        # 2026-12-31 归属证据解耦（DD R20）：hand_discard 归属证据常开；仅牌名回填受
        # MAHJONG_HAND_LABEL_HINT（默认关）门控；旧开关 MAHJONG_HAND_DISCARD_LABEL_HINT=1 兼容同义。
        self._hand_label_hint_enabled = (
            env_flag_truthy("MAHJONG_HAND_LABEL_HINT", default=False)
            or env_flag_truthy("MAHJONG_HAND_DISCARD_LABEL_HINT", default=False)
        )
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
