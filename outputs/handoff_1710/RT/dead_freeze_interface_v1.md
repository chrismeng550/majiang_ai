# 死牌冻结显示表接口文档 v1（RT 1710-R15，冻结稿）

> 派工单："死牌落账后冻结：已确认死牌不重识别、显示不跳动；新牌入河才更新。接口：输入落账事件，输出冻结显示表；开关默认关。"
> 本文档为接口冻结稿：实现、单测、量化脚本均按此契约落盘；改动须出新版本（v2+）注明变更。

## 1. 开关

| 开关 | 默认 | 语义 |
|---|---|---|
| `MAHJONG_DEAD_FREEZE_VIEW` | `"0"`（关） | 关：不 import、不实例化，`table_history` 输出与现状**逐字节一致**；开：`_apply_river_tail_view` 末端接管输出（见 §5 接入点） |

参数（env 覆盖，默认写死契约值）：`MAHJONG_DEAD_FREEZE_DELAY`（冻结观察窗秒，默认 **2.0**——新牌打出后至少观察这么久确认无人碰/杠/胡才落账冻结，与 dead_slots.DeadSlotConfig.lock_delay_s 语义一致）。

## 2. 核心接口（`mahjong/dead_freeze_view.py`）

```python
class DeadFreezeView:
    """死牌冻结显示表：输入落账事件，输出冻结显示表。

    四不变（与 DeadLedger 四不变同源，显示层强化）：
    1. 不重识别：已落账行的 tile/box/seq 永不随后续观测改写；
    2. 不删除：漏检/遮挡/手牌带扫过不自动移除（显示零跳动）；
    3. 不换序：冻结表按 added 落账顺序（slot_id 单调递增）恒序输出；
    4. 事件驱动：仅落账事件改变显示表；无事件帧输出上一表深拷贝（逐字节相同）。
    """

    def __init__(self, *, freeze_delay_s: float = 2.0, enabled: bool = True): ...

    def on_ledger_events(self, events: Sequence[Mapping[str, Any]]) -> None:
        """落账事件准入（显式事件流，供账本/并行线直喂）。

        事件格式（Mapping）：
          {"kind": "added",   "seq": int, "tile": str, "box": [x1,y1,x2,y2],
           "first_t": float, "t": float}
          {"kind": "removed", "seq": int, "reason": "claimed"|"meld"|"hard_dead", "t": float}
        - added：追加冻结行（slot_id 单调递增，永不复用）；
        - removed：按 seq 移除（唯一移除通道）；
        - 非法事件（缺 kind/seq、added 缺 tile/box）：跳过并计 rejected_n（不抛异常）。
        """

    def derive_events(self, rows: Sequence[Mapping], t: float) -> list[dict]:
        """从观测行派生落账事件（生产无显式事件流时的判定器）。

        - added：行首次满足 [确认历史标记（confirmed/event_frozen/event_id/ev_turn/user_fixed 任一）
          且 first_t 起已过 freeze_delay_s 且当前帧仍被观测] → 产生 added（快照 tile/box/seq/first_t）；
          同 seq 只产生一次（已落账的不重发）；
        - removed：观测行带 claimed/meld 标记或对应轨迹 hard_dead（hidden/retracted/claimed/meld_id）
          → 产生 removed（reason 记来源）；
        - 漏检/遮挡/牌名波动：不产生任何事件（四不变 2/1）。
        """

    def freeze_table(self) -> list[dict]:
        """输出冻结显示表（深拷贝；无事件帧与上一帧逐字节相同）。
        行格式与 table_history 同形：tile/box/seq/first_t/track_id + "dead_frozen": True。"""

    def update(self, rows: Sequence[Mapping], t: float) -> list[dict]:
        """一步式便捷入口：derive_events(rows, t) → on_ledger_events → freeze_table()。
        live_server `_apply_river_tail_view` 末端按开关调用。"""

    # 统计面（量化/验收读）
    # added_n / removed_n / rejected_n / tables_out_n（输出帧计数）
```

## 3. 语义边界（与既有稳定器的关系）

| 维度 | RiverHistoryStabilizer（默认开，现行） | DeadFreezeView（本接口，默认关） |
|---|---|---|
| 驱动源 | 观测行逐帧匹配刷新（box/row_tpl 每帧变） | **落账事件**（无事件帧零变化） |
| 牌名 | 槽位冻结（不随观测改写） | 冻结（同） |
| 框位置 | 随观测/motion 轻随动 | **完全冻结**（入账时位置；镜头大位移错位为已知代价，真机验收观察项） |
| 消失行 | exit_grace 1.8s 桥接→墓碑→复活 | **不移除**（仅 removed 事件移除） |
| 顺序 | slot_id 恒序 | slot_id 恒序（同） |
| 开启时共存 | DEATH_FREEZE_VIEW=1 时在其**下游**接管输出（RHS 照常跑，冻结表以 RHS 输出为观测源） | — |

不替换、不关闭任何现行开关；本接口为**末端视图接管**，关即回现状。

## 4. 跳动量化口径（离线对照判据，先于实跑声明）

- **跳动定义**：`outputs/pkg_live/dead_ledger_eval_lib.py::eval_frames` 的 churn 分项——
  `removed_events`（相邻帧位置匹配后行消失）、`renamed_at_pos_events`（同位置牌名变）、`order_inversions`（顺序逆序对）；跳动总数 = 三项之和。
- **对照**：off = 基线链输出（`baseline_frames("cache_dyn_40_100_s3.pkl")`，含生产过滤链）原样；
  on = 同 frames 再过 `DeadFreezeView.update`（1.0x 逐帧重放，无 --run 不实跑 argparse 防呆）。
- **判读线（预声明）**：on 相对 off——removed_events 降幅 ≥50% 且 renamed_at_pos_events=0（冻结不重识别的必要条件）且 order_inversions=0（恒序）→ 冻结生效方向确认；P/R/Top1 仅参考（真机门禁以跳动对照为准，与 display_tombstone 纪律一致）。
- **段**：`cache_dyn_40_100_s3.pkl`（dense 判据段 40–100s，60s）；`cache_dyn_280_320` 留出段**封存不碰**；60–160 整段缓存不存在（如实注明，不伪造）。
- **GT 口径声明**：eval_frames 的 GT 快照来自 `outputs/pkg_annot/labels_v4.jsonl`（pkg_annot 人工标注，与麻将 GT 校对链路 gt_checked_60-160_gt_v1.json sha16=7e876951792313d2 **不同源**）；跳动对照以 churn 计数为主指标，快照 P/R 的分母小（denom 小样本）——数字落档注明"离线预案"。

## 5. live_server 接入点（冻结）

`_apply_river_tail_view`（live_server.py:398）末端、`MAHJONG_DISPLAY_TOMBSTONE` 块之后：

```python
# RT 第十五轮：死牌冻结显示表（默认关）。落账事件驱动：仅落账事件改变显示表，
# 无事件帧输出上一表深拷贝（零跳动）；开关 0 时 If 门短路不 import，输出逐字节一致。
if _ov_flag_tail(record, "MAHJONG_DEAD_FREEZE_VIEW", "0"):
    from .dead_freeze_view import DeadFreezeView
    _dfv = getattr(record, "_dead_freeze_view", None)
    if _dfv is None:
        from .river_live_preset import ov_float as _rlf_dfv
        _dfv = DeadFreezeView(freeze_delay_s=_rlf_dfv(record, "MAHJONG_DEAD_FREEZE_DELAY", 2.0))
        record._dead_freeze_view = _dfv
        record._river_epoch = int(getattr(record, "_river_epoch", 0) or 0) + 1
    out = _dfv.update(out, float(t))
```

支持 record.flag_overrides（`_ov_flag_tail` 语义，与 DISPLAY_TOMBSTONE 同款）。

## 6. 真机打开方式（窗口清单 v3.4 §块六引用）

1. 环境变量 `MAHJONG_DEAD_FREEZE_VIEW=1` 启动 live/ glasses 会话（或在会话 flag_overrides 置该键）；
2. HUD 正常打开（`glasses_page`，`?beatprobe=1` 不受影响）；
3. 验收画面：出牌 ≥2s 且已确认历史后，该牌框**静止**（位置/牌名/顺序不再变，镜头微动也不跳）；后续帧遮挡/漏检**不消失不闪烁**；新牌入河时尾部**追加**（不重排旧行）；被吃/碰/杠认领的牌**移除**；
4. 回退：去开关重启（或 flag_overrides 置 0）即恢复现状。

## 7. 单测验收清单（tests/test_dead_freeze_view.py）

1. 首帧建表 + 连续帧输出深等（零跳动）；
2. freeze_delay_s 前不落账、后 added 落账一次（同 seq 不重发）；
3. 落账后观测牌名漂移/框漂移不改冻结行（不重识别）；
4. claimed/meld → removed 落账移除；
5. 漏检/遮挡帧显示表逐字节不变；
6. `enabled=False`（开关 0 路径）透传输入；
7. 输出深拷贝隔离（改输出不改内部态）；
8. 非法事件 rejected 不抛异常；
9. live_server 接入冒烟：开关 0 时 `_apply_river_tail_view` 输出与现状逐字节一致（含 API 面 describe_flags 键集 diff 仅新增本开关）。

## 变更记录

- v1（2027-01-02，RT R15）：冻结稿。
