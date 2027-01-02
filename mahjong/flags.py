# -*- coding: utf-8 -*-
"""MAHJONG_* 环境变量开关的读取原语与清单（从 live_server.py 抽出的基础设施层）。

为什么需要
----------
项目用 88 个 ``MAHJONG_*`` 环境变量做 A/B 实验、一键回退与功能灰度，读写散落在
多个模块、且每处解析语义略有差异（``not in ("0","false",...)``、``!= "0"``、
``float(... or default)`` 等）。本模块把通用读取原语与默认值清单集中到一处，
作为单一事实来源，便于排查“某个开关当前是什么值、默认是什么”。

设计原则
--------
1. **零行为变化**：``env_flag`` 与旧 ``live_server._env_flag`` 逐字等价；
   ``live_server.py`` 通过 re-export 保留 ``_env_flag`` / ``_history_preload_enabled``
   等全部既有名字，测试与外部调用不受影响。
2. **不擅自统一内联判断**：46 处内联 ``os.environ.get(...)`` 语义各异，本阶段
   只提供原语与清单，不批量替换调用点；后续可按块逐步迁移。
3. **铁律相关开关原样保留**：``MAHJONG_ALLOW_HISTORY_PRELOAD`` 及分开关的总闸逻辑
   仍在 ``live_server._history_preload_enabled``，本清单只记录其默认值，不改判断。
4. **双注册位关系（新1 第七轮注明，2027-01-01）**：本模块存在两个开关注册位——
   ①下方 ``FLAG_DEFAULTS`` 清单（单一事实源，describe_flags 按此输出）；
   ②``live_server._history_preload_enabled`` 的子开关**元组**（history_preload 总闸
   的分开关名册，如 ``MAHJONG_TILE_LEARNER_FILTER``/``MAHJONG_LIVE_DEALER_ANCHOR``
   等，两处键名重合属有意设计：元组成员语义=受总闸门控的分开关）。
   ``scripts/check_flags_registry.py`` 只以 ① 为登记判据；② 内的键若不在 ①，
   会被判为未登记——2027-01-01 第六轮已把 6 个历史分开关补登记进 ①（见
   ``re_flags_r6_eval_del_6reg.patch``），今后 ② 新增成员必须同步登记 ①。

用法
----
    from mahjong import flags
    if flags.env_flag("MAHJONG_DEAD_LEDGER_VIEW", "1"): ...
    flags.describe_flags()  # 排查当前所有开关的默认值与实时值
"""
from __future__ import annotations

import os
from typing import Any

# ---------------------------------------------------------------------------
# 读取原语（与 live_server.py 历史实现逐字等价）
# ---------------------------------------------------------------------------

_FALSE_TOKENS = ("0", "false", "off", "no", "")


def env_flag(name: str, default: str = "1") -> bool:
    """布尔开关：`not in ("0","false","off","no","")`。与旧 _env_flag 完全一致。"""
    return str(os.environ.get(name, default)).strip().lower() not in _FALSE_TOKENS


def env_flag_ne0(name: str, default: str = "1") -> bool:
    """简化布尔开关：仅排除字符串 `"0"`（对应散落各处的 `!= "0"` 形态）。"""
    return os.environ.get(name, default) != "0"


def env_str(name: str, default: str = "") -> str:
    """字符串开关，去空白；空值回退到 default。"""
    return str(os.environ.get(name, default) or default).strip()


def env_float(name: str, default: float) -> float:
    """浮点开关，非法值回退到 default（保守，不抛异常）。"""
    raw = str(os.environ.get(name, "") or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def env_int(name: str, default: int) -> int:
    """整数开关，非法值回退到 default（保守，不抛异常）。"""
    raw = str(os.environ.get(name, "") or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# 开关默认值清单（单一事实来源；来源：全项目 os.environ.get / _env_flag 提取）
# 注："" 表示读取时不提供默认值或默认取空串；具体解析以各调用点为准。
# ---------------------------------------------------------------------------

FLAG_DEFAULTS: dict[str, str] = {
    "MAHJONG_ALLOW_HISTORY_PRELOAD": "0",  # 铁律总闸，默认全关，勿改
    "MAHJONG_ANNOTATION_OVERRIDE": "0",
    "MAHJONG_AUTO_FAST_LAG": "",
    "MAHJONG_AUX_READER": "1",
    "MAHJONG_CENTER_DUP_DIST": "0",
    "MAHJONG_CHASE_LAG": "",
    "MAHJONG_CLS_BACKEND": "auto",
    "MAHJONG_CLS_MODEL": "",
    "MAHJONG_CLUSTER_DUP": "1",
    "MAHJONG_DEAD_LEDGER_VIEW": "1",
    "MAHJONG_DEAD_FREEZE_VIEW": "0",  # RT 第十五轮：死牌冻结显示表（默认关；落账事件驱动零跳动，接口 dead_freeze_interface_v1.md）
    "MAHJONG_DEAD_FREEZE_V2": "0",  # RT 第十六轮：死牌冻结双轨 v2（默认关；位置轻随动+漏检回填+HUD 消费键，接口 dead_freeze_interface_v2.md）
    "MAHJONG_DEAD_FREEZE_DELAY": "2.0",  # RT 第十五轮：死牌冻结观察窗秒（freeze_delay，默认 2.0 与 DeadSlotConfig.lock_delay_s 语义一致）
    "MAHJONG_DEAD_SLOT_LEDGER": "0",  # 2026-12-27 实测默认关：独立锁名+只增回填导致误检永久复活，P/Top1 崩落
    "MAHJONG_EXCLUDE_MELDZONE_LEDGER": "1",
    "MAHJONG_FAST_BUCKET_FIX": "0",
    "MAHJONG_FAST_NEW_CLS": "0",
    "MAHJONG_FAST_ROI_GAP": "0.8",
    "MAHJONG_FAST_TABLE_MODE": "wide_once",
    "MAHJONG_FAST_WIND_FULL": "0",
    "MAHJONG_FIXTURE_GATE": "0",
    "MAHJONG_FP_FILTER_VIEW": "1",
    "MAHJONG_HANDOVER_DIST": "0.9",
    "MAHJONG_HAND_BACK_GATE": "1",
    "MAHJONG_HAND_BACK_GREEN": "0.2",
    "MAHJONG_HAND_FAST_RECHECK": "0",
    "MAHJONG_HAND_ORDER_STABLE": "1",
    "MAHJONG_HAND_PACE_V2": "1",
    "MAHJONG_HAND_RECHECK_GAP": "",
    "MAHJONG_HAND_V2": "",
    "MAHJONG_HIST_DEDUP": "",
    "MAHJONG_HIST_DEDUP_LIVE_GUARD": "1",
    "MAHJONG_KEYFRAME_GATE": "1",
    "MAHJONG_LEARNING_DIR": "",
    "MAHJONG_LIVE_AMBIGUITY_PASS": "",
    "MAHJONG_LIVE_CORRECTIONS": "0",
    "MAHJONG_LIVE_FLAG_RELEASE_HITS": "",
    "MAHJONG_LIVE_MELD_TURN": "",
    "MAHJONG_LIVE_RECOVERY_REQUIRE_ANCHOR": "",
    "MAHJONG_LIVE_ROTATION_COUNTING": "",
    "MAHJONG_LIVE_TRACKING": "1",
    "MAHJONG_LIVE_TURN_RECOVERY": "1",
    "MAHJONG_LOCK_RECHECK": "0",       # 2026-12-27 默认关间歇复核：打过的牌锁名后不再每次重新识别改牌名
    "MAHJONG_HAND_DISCARD_LABEL_HINT": "0",  # 2026-12-27 默认禁用手牌减少猜牌名直接写到桌面轨迹（防未翻亮先锁名）
    "MAHJONG_LOG_LEVEL": "WARNING",
    "MAHJONG_MELD_ROI": "1",
    "MAHJONG_MELD_GUARD": "1",            # 2026-12-28 副露守卫：按 碰/吃/杠 牌型+副露排几何把副露牌从牌河剔除（0 回退）
    "MAHJONG_HAND_EDGE_SLIVER_GUARD": "1",  # 2026-12-28 手牌顶边细横条误检过滤（0 回退）
    "MAHJONG_HAND_LABEL_HINT": "0",  # 2026-12-31 归属证据解耦：hand_discard 归属证据常开，仅牌名回填（table_memory label 写入）受此开关（默认关防未翻亮先锁名）
    "MAHJONG_HAND_HINT_LOWER_BOUND": "0",   # DS 1400 修复轮 F1：_hint_active 补下界（hint 时刻之后的轨迹才可消费，负时间差返回 False）
    "MAHJONG_HAND_HINT_PREDEAL_NO_CONSUME": "0",  # DS 1400 修复轮 F2：predeal（开局旧物）轨迹永不消费 hand hint（不变量，防发牌帧 hint 被旧轨迹偷走）
    "MAHJONG_HAND_HINT_KEEP_FIRST": "0",    # DS 1400 修复轮 F4：连续 discard 不无条件 overwrite——未消费 hint 走惰性 FIFO 队列（keep-first）
    "MAHJONG_HAND_HINT_LABEL_MATCH_CLEAR": "0",  # DS 1400 修复轮 F5/F6：hand 证据被轮转信任压制的分支只在牌名与轨迹一致时受控清 hint
    "MAHJONG_HAND_V2_MANUAL_RESET": "0",    # DS 1400 修复轮 F3：POST /hand 手动改手牌后同步 reset v2 HandEvidenceTracker（防假 discard 误删真手牌）
    "MAHJONG_HAND_V2_UNDO_SYNC": "0",    # DS 修复轮 R3：undo/event_delete 本家 discard/draw 后同步 reset v2 tracker（防 confirming 拖延链与假 discard 污染 hand 锚；hand_lock 不回滚）
    "MAHJONG_HAND_HINT_TILE_CHECK": "0",    # DS 修复轮 R3：hint 牌名校验（1换1 形态判假 + 产出前 2s 手牌观测出现率<0.5 判假；假 hint 不喂锚；r3_hint_check_quant.py 判别力 3假全杀/1真保留）
    "MAHJONG_ORIGIN_CALIB": "",
    "MAHJONG_ORIGIN_V2": "",
    "MAHJONG_ORIGIN_WEAK_MODE": "",
    "MAHJONG_ORT_EP": "auto",
    "MAHJONG_OWNER_ENABLED": "0",
    "MAHJONG_PERC_FAST1_GATE": "0",
    "MAHJONG_PERC_ROT4_GATE": "0",
    "MAHJONG_PLAY_DENSE": "",
    "MAHJONG_QUALITY_WEIGHTING": "1",
    "MAHJONG_REFRESH_MOVED": "1",
    "MAHJONG_REFINE_SKIP_CONF": "0.85",
    "MAHJONG_REFINE_SKIP_WIND_EXEMPT": "1",
    "MAHJONG_REPLAY_HISTORY_MARKS": "0",
    "MAHJONG_RIVER_SRC_NO_EMPTY_FALLBACK": "1",
    "MAHJONG_REFINE_SKIP_HIGHCONF": "0",  # RT 十六轮 C1：桌面复核层高置信行免 cls（默认关；阈值 MAHJONG_REFINE_SKIP_CONF）
    "MAHJONG_RIVER_STABILIZER": "1",   # 2026-12-27 新增：牌河顺序/新增提示稳定器（只动 table_history 视图出口）
    "MAHJONG_BOWL_VIEW_GATE": "1",    # 2026-12-27 新增：骰盅裸露出时 NCC 内碗视图过滤（被真牌压住自动失效）
    "MAHJONG_ROI_REDETECT": "0",
    "MAHJONG_ROI_REDETECT_CONF": "0.25",
    "MAHJONG_ROI_REDETECT_MIN_DETS": "6",
    "MAHJONG_ROI_REDETECT_PARTS": "2",
    "MAHJONG_ROI_REDETECT_SCALE": "1.5",
    "MAHJONG_ROW_BOX": "current",
    "MAHJONG_SAVED_MODE": "0",
    "MAHJONG_SPLIT_MERGED": "0",
    "MAHJONG_STALE_ROW_MAX_CHANGES": "",
    "MAHJONG_STALE_ROW_RELEASE": "0",
    "MAHJONG_STRONG_REFRESH": "1",
    "MAHJONG_TENTATIVE_MIN": "0.30",
    "MAHJONG_TIME_GRID": "0",
    "MAHJONG_TILE_GATE": "0",
    "MAHJONG_TILE_GATE_THR": "",
    "MAHJONG_STRICT_LOCK_V2": "0",  # 2026-12-28 候选：先认熟再冻名；默认 0 保持严格锁名 v1
    # 2026-12-28 协调者 CPU 1x 预设候选（全部默认关，开启方式见 river_live_preset.cpu_river_preset_env）：
    "MAHJONG_RIVER_DISPLAY_HOLD": "0",   # 非冻名短时桥接 + 同位同名显示身份复用（治重复识别/重报）
    "MAHJONG_CPU_SPEEDUP": "0",          # 无 CUDA 时 D-FINE OpenVINO 显式 device=CPU（小幅收益 ~16ms/次）
    "MAHJONG_CLEAN_COPIES_FIXES": "0",   # 清理 _apply_copies_rule 的 fixes 假自动纠正 notes 泄漏
    "MAHJONG_SURGICAL_REFRESH": "0",     # 位置未漂移轨迹的多帧高置信 cls_tile 原地精修（禁单帧强刷）
    "MAHJONG_RELEASE_DRIFTED_LOCK": "0",  # 锁定轨迹运动补偿位移超阈连续N帧退役旧绑定（不改 label，位移解绑）
    "MAHJONG_RELEASE_DRIFT_PX": "45",
    "MAHJONG_RELEASE_DRIFT_STREAK": "2",
    "MAHJONG_DEAD_TILE_REBIND": "0",  # 死牌身份修复 P0：已锁名死牌无牌名判据几何回绑（_rebind_occluded/_revive_gone）
    "MAHJONG_RELEASE_TO_GONE": "0",   # 死牌身份修复 P0：位移解绑转 _gone 保留身份（可复活，removed=True 不设 retracted）
    "MAHJONG_RT_DETECT_SCHED": "0",   # RT 第八轮：检测调度去重（meld 帧中央+副露带 ROI 合并为一次宽覆盖）
    "MAHJONG_MISS_DECAY": "0",        # RT 第九轮：OCCLUDED 漏检计数封顶（治视图单帧漏检抖动，不动 label/seq）
    "MAHJONG_OCCLUDED_KEEP": "0",     # RT 第十二轮：双冻结 occluded 行视图保留（locked+settled+有名，治 blink 主犯）
    "MAHJONG_BLIND_FRAME_GUARD": "0", # RT 第十三轮：盲区帧状态卫生（检测骤降/位移尖峰帧跳过 misses 累加与转 OCCLUDED）
    "MAHJONG_KNOWN_SUPPLY_WIDE": "0", # RT 1510 轮：K1 保守档 known 供给扩容（动态链路 locked_boxes misses 上限 2→3；容差/moving/OCCLUDED 零碰）
    "MAHJONG_KNOWN_MATCH_PROBE": "0", # RT 1500 轮：known 匹配探针（未命中行 vs known 的 IoU/中心距画像，定位 K1 改容差头还是供给头）
    "MAHJONG_CLAIM_TOMBSTONE": "0",   # GEMMA 1600 轮：牌河视图 claimed 行墓碑标记（纯显示字段，判定零碰）
    "MAHJONG_MELD_LEDGER": "0",       # DD 1610 轮：守恒账本 meld_ledger_rows()（纯读方法可调用，生产默认不挂热路径调用点）
    "MAHJONG_MELD_GANG_SOURCE_MARK": "0",  # DD 1610 轮：无弃牌证据的 4 张明牌杠标 gang_source="unknown"（只加字段，action 消费链零碰）
    "MAHJONG_GANG_SOURCE_LEDGER": "0",  # DD 1730 轮：meld_ledger_rows 对杠类 4 张组按 gang_source 五值枚举分账（新2 方案；仅 claimed_discard 记吸收行，其余 gang_skipped 审计行 0 笔；默认关=4a0dea1 逐字节等价）
    "MAHJONG_MELD_LEDGER_OBS": "0",   # DD 1740 轮：meld_ledger_rows_observational() 观测口径只读视图门控（对账专用，默认关=调用即 RuntimeError 防误用为守恒账；开=观测行全落含 tentative；生产零调用点）
    "MAHJONG_EVENT_LAYER_SHADOW": "0",     # Qwen 1710 轮：事件层 A+D 影子只读钩子（四表 append-only；默认关生产逐字节等价）
    "MAHJONG_OWNER_DISPLAY": "0",          # Qwen 1810 R15：owner 归属显示数据层（影子转显示，两级 settled/provisional；默认关逐字节等价）
    "MAHJONG_SHADOW_CONFIRM_GATE": "0",  # DS R7 轮：影子 confirmed_rows 视图对齐 DD confirmed 状态机 2帧一致门（discard 行需 confirmed_names>=2；默认关=视图逐字节等价；清晰度门由输入面 confirmed 标志承载不重复加）
    "MAHJONG_SHADOW_ALIAS_IOU": "0",  # Qwen R9 轮（大脑 C4 空间口径裁决）：影子 alias 归族加 box IoU>=0.55 空间一致性门（同名同首刻还必须空间可验证一致才归族；任一侧 box 缺失=不可验证拒归族并显式计数 alias_gate_rejects；默认关=五表与 summary 逐字节等价、门零评估）
    "MAHJONG_SHADOW_LATE_ABSORB": "0",  # Qwen R16 轮（K1 吸收时序修复）：unknown 先落定后晚到同名桌行仍可吸收手差分证据（late_absorb link + fixed 集特批 ("我","hand_internal_late",0.5) 软固定点阻断 gap 轮转；窗口 4.0s；默认关=零 link 零 fixed 零计数差异逐字节等价）
    "MAHJONG_EVENT_SHADOW_STRIDE": "1",  # Qwen R9 轮（钩子降频 AB 预备）：影子钩子降频采样步长（每 N 帧落证据+喂影子一次；默认 1=逐帧=第八轮逐字节等价；N>1 跳帧零证据零喂入，finalize flush 与离线重放仍同构；仅 AB 采集趟使用，非常开策略）
    "MAHJONG_E2E_BEAT_PROBE": "0",    # RT 1710 轮：端到端节拍六段埋点（S0前端节拍/S2读帧/S3处理/S4序列化/S5追拍；默认关逐字节等价）。门控说明：worker 侧由本环境变量控制（仅离线采集脚本子进程置 1）；前端侧与此变量无关，由 URL 参数 ?beatprobe=1 门控（glasses_js.py，生产 URL 不带参数时零额外逻辑）。
    "MAHJONG_GT_REVIEW_TOOL": "0",   # 新3 1720轮：GT校对工具登记（tools/gt_review/ 纯离线CLI）；生产代码零消费点，仅工具内"打开视频"动作门控；默认关=生产链路逐字节等价
    "MAHJONG_HS_STABLE_MIN": "",     # DS R9轮：HandStabilizer stable_min 数值覆盖（默认 ""=2 逐字节等价；"1"/"0" 豁免稳定门提升 hint 供给，假阳性由 HAND_HINT_TILE_CHECK+F8 兜底；构造参数注入不改方法体，TABLE_arch 守卫不涉）
    "MAHJONG_GANG_CANDIDATE_SHADOW": "0",  # 新2 C线探索：杠候选证据链影子（纯离线/无生产调用点；默认关=生产链路逐字节等价）
    "MAHJONG_F8_HINT_DECAY_SHADOW": "0",   # 新2 C线探索：F8 hint 超时降权影子（无生产调用点；默认关=生产链路逐字节等价）
    "MAHJONG_DISPLAY_TOMBSTONE": "0", # RT 第十轮：纯显示墓碑（table_history 末端灰显占位，零 TableMemory 交互）
    "MAHJONG_ML_R12_RELEASE": "0",    # 主线 r10：陈旧错名行释放+新行接手（绝不改 label，保 seq/first_t 原子交接）
    "MAHJONG_ML_R12_REID_EVIDENCE": "1",  # R12 是否允许 reid 票池作反证族（0=彻底关掉 reid 族，DD R13 审计方向）
    "MAHJONG_ML_R12_MAX_PER_FRAME": "2",  # R12 每帧最多释放/接手数（安全阀）
    "MAHJONG_ML_R12_HANDOVER_SEQ": "1",   # R12 后继是否继承旧行 seq/first_t（0=只释放不保位）
    "MAHJONG_HAND_V2_GAP_S": "0.6",      # 手牌 v2_pending 提前复核间隔秒数覆盖（默认 0.6 与旧常量一致）
    "MAHJONG_LIVE_DEALER_ANCHOR": "0",  # 补登记(新1 第六轮依大脑指令; 历史存量补登记,行为零变化; 消费点见注释)
    "MAHJONG_ML_R8_STALE_REPLACE": "0",  # 补登记(新1 第六轮依大脑指令; 历史存量补登记,行为零变化; 消费点见注释)
    "MAHJONG_RECHECK_CONFLICT": "0",  # 补登记(新1 第六轮依大脑指令; 历史存量补登记,行为零变化; 消费点见注释)
    "MAHJONG_REID_JUMP_CLEAR": "0",  # 补登记(新1 第六轮依大脑指令; 历史存量补登记,行为零变化; 消费点见注释)
    "MAHJONG_REID_POOL_HYGIENE": "0",  # 补登记(新1 第六轮依大脑指令; 历史存量补登记,行为零变化; 消费点见注释)
    "MAHJONG_ROI_GAP": "1.0",            # 中央 ROI 间隔秒数覆盖（默认 1.0 与原局部常量一致）
    "MAHJONG_TILE_LEARNER_FILTER": "0",  # 补登记(新1 第六轮依大脑指令; 历史存量补登记,行为零变化; 消费点见注释)
    "MAHJONG_TRACK_FIX_MEMORY": "0",
    "MAHJONG_UNOWNED_INCLUDE_MARKED": "1",
    "MAHJONG_UNOWNED_SEQ_ORDER": "1",
    "MAHJONG_USER_LEVEL": "",
    "MAHJONG_USER_TIER": "",
    "MAHJONG_WHITE_FIX": "1",
    "MAHJONG_WHITE_FIX_DET": "0.25",
    "MAHJONG_WHITE_FIX_FACE": "0.40",
    "MAHJONG_WHITE_GUARD": "1",
    "MAHJONG_MELD_SIDEBAND": "0",     # DD 第十五轮（副露线·并行上屏）：旁路副露事件层 meld_sideband.events()（纯读旁路，不 import/不写 TableMemory；默认关=模块全 API 调用即 RuntimeError 防误用；开=只读 mem 快照视图产碰/明杠/暗杠候选/加杠事件；生产零调用点，上屏由离线预案/真机手动启用）
    "MAHJONG_CENTRAL_REZOOM": "0",   # DS 第十五轮：中央河牌二次识别线总开关（裁剪放大+多帧投票 mahjong/rezoom_vote.py；默认关=生产零消费点逐字节等价）
    "MAHJONG_REZOOM_DEBUG_VIEW": "0",  # DS 第十五轮：二次识别验收画面字段（/diag 输出 rezoom_* 仅附加字段不改判定；默认关）
}

# 铁律相关开关：总闸 + 分开关，排查识别异常时优先看这些是否被误设
HISTORY_PRELOAD_FLAGS = (
    "MAHJONG_ALLOW_HISTORY_PRELOAD",
    "MAHJONG_SAVED_MODE",
    "MAHJONG_TRACK_FIX_MEMORY",
    "MAHJONG_TILE_LEARNER_FILTER",
    "MAHJONG_ANNOTATION_OVERRIDE",
    "MAHJONG_REPLAY_HISTORY_MARKS",
    "MAHJONG_LIVE_CORRECTIONS",
)


def describe_flags() -> dict[str, dict[str, Any]]:
    """返回所有已知开关的默认值与当前生效值，供排查使用（只读，不改环境）。"""
    result: dict[str, dict[str, Any]] = {}
    for name, default in sorted(FLAG_DEFAULTS.items()):
        result[name] = {
            "default": default,
            "current": os.environ.get(name),
            "set": name in os.environ,
            "history_guard": name in HISTORY_PRELOAD_FLAGS,
        }
    return result
