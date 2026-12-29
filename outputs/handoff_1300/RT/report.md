# RT 第九轮报告（2026-12-29）：churn 事件归因 tracer + 抖动最小候选

执行模型 RT。基线 HEAD `03610fb`。**未做任何 git 写操作；未读留出段 `cache_dyn_280_320.pkl`；未碰检测调度 / R14 / dead_tile_rebind；`MAHJONG_MISS_DECAY` 保持默认关。**

## 结论（先说）

- **归因坐实**：42 个 removed 事件中 12 个 track_id 重复消失 2–4 次（抖动指纹）；其中 31/42 无退役记录——轨迹本身未退役，是 `_drop_stale_occluded_history(max_misses=8)` 把单帧漏检 `misses>8` 的历史行临时剔除又恢复的**视图抖动**，而非关联失败。真退役（displaced 8 + gone_miss_limit 10）只占 18/42。
- **候选（OCCLUDED 漏检计数封顶 cap=8）离线过门禁、真机不过门禁 → 不建议接入**：离线 PROD 稠密 paired dP +0.25 / dR +1.52 / dTop1 +1.33，稀疏逐位不变；真机 churn 门禁配对均值 d_removed **+1.5 ± 0.5**（变差）、d_removed_per_100 +7.25——封顶让漏检轨迹滞留视图，反而增加 removed 事件。开关保持默认关。
- **单测 9 passed**（`test_rt_miss_decay.py` 4 例 + 守卫 5 例）；**全量 pytest：1613 passed, 3 skipped, 0 failed**。

## 1. 阶段① tracer（真机 base 臂一趟 60–100s，持 RT.lock）

`outputs/handoff_1300/RT/churn_tracer.py`：复用 `COORD_cpu_1x_ab --child` 骨架（LiveServer + 轮询 `auto_result.table_history`），只读旁路包装 `TableMemory.update` 前后快照 `_tracks`/`_gone`，退役原因钩子：R12 释放（`_ml_r12_stats`）/ displaced 解绑（`_displaced_release_stats`）/ gone_miss_limit（进 `_gone`）/ other；churn 三件套按 `dead_ledger_eval_lib.eval_frames` 的 45px 一对一匹配逐帧复刻并定位 track_id。

本趟 summary：P=0.6810 / R=0.5810 / Top1=0.7661 / snaps=39 / n_raw_frames=79 / churn `[removed 42, renamed 5, order_inversions 7]`（transitions 78，removed_per_100=53.8）。事件清单与退役日志：`churn_events.json`（events 49 条、retire_log 71 条）。

## 2. 阶段② 分类统计（归因表）

### retire_log（轨迹从 `_tracks` 消失，n=71）

| 原因 | n | 占比 | confirmed | 说明 |
|---|---|---|---|---|
| other | 53 | 74.6% | 2 | 51 条无牌名（未锁名轨迹单帧漏检删除，remove_after=20） |
| gone_miss_limit | 10 | 14.1% | 10 | 已确认轨迹漏检超 `remove_locked_after` 转 `_gone`（含 3 条 misses=44 的真死） |
| displaced_release | 8 | 11.3% | 8 | 位移解绑（北风 4、西风 1、发财 1、南风 1、9筒 1） |
| r12_release | 0 | 0% | — | 本趟 R12 未触发退役 |

### removed 事件（视图层，n=42，unique tid 24）

| 类别 | n | 占比 | 判定 |
|---|---|---|---|
| 无 retire_log 记录（视图抖动） | 31 | 73.8% | 轨迹未退役，`_drop_stale_occluded_history` 单帧漏检误剔又恢复 |
| displaced_release | 6 | 14.3% | 真退役（位移解绑） |
| gone_miss_limit | 4 | 9.5% | 真退役（漏检超限转 _gone） |
| other | 1 | 2.4% | — |

**抖动指纹**：12 个 tid 重复消失——tid 6（北风）×4、tid 4（白板）×3、tid 19（北风）×3、tid 18（白板）×3、tid 37（8条）×3、tid 7/26/15/33/16/34/60 各 ×2。重复消失的 31 个事件中 24 个无退役记录（纯视图抖动），即**占比最高的一类抖动 = 漏检计数无界累加导致的 stale 剔除**。

renamed_at_pos 5 次（4 次白板↔北风、1 次西风→白板，集中在 t=71–77.3s 牌堆挤压段）；order_inversion 2 帧（t=71.0 ×4、t=77.266 ×3）。

## 3. 阶段③ 最小候选 + 离线门禁

候选 `mahjong/rt_miss_decay_cand.py`：`MAHJONG_MISS_DECAY=1` 时实例级包装 `TableMemory.update`，`state==OCCLUDED` 的轨迹 `misses` 封顶 cap=8（与 `_drop_stale_occluded_history(max_misses=8)` 对齐）；只动 misses 计数，不动 label/seq/first_t/box 与转 `_gone` 逻辑。`live_server.py` 默认关钩子 + `flags.py` 登记 + 守卫白名单。单测 4 例全过。

离线门禁（严格锁 + 白门 + PROD 全链，base 预设 vs +MISS_DECAY）：

| 缓存 | 臂 | RAW P/R/T1 | RAW churn | PROD P/R/T1 | PROD churn | capped |
|---|---|---|---|---|---|---|
| 稠密 | base | 0.6287 / 0.6575 / 0.7818 | [70, 25, 98] | 0.7133 / 0.6239 / 0.8031 | [70, 17, 47] | 0 |
| 稠密 | cand | 0.4191 / 0.6024 / 0.6937 | [54, 21, 72] | **0.7158 / 0.6391 / 0.8164** | [70, 21, 30] | 1007 |
| 稀疏 | base | 0.4590 / 0.4618 / 0.6189 | [29, 8, 22] | 0.5602 / 0.4557 / 0.6422 | [31, 7, 15] | 0 |
| 稀疏 | cand | 0.3750 / 0.4587 / 0.6000 | [22, 6, 16] | 0.5602 / 0.4557 / 0.6422 | [31, 7, 15] | 137 |

PROD paired（raw_gt/dedup_gt m45 一致）：稠密 dP +0.25 / dR +1.52 / dTop1 +1.33；稀疏 0.0。**离线门禁过**（PROD 不降；RAW 视图 P 掉是 stale 剔除被关后的 FP 滞留，PROD 全链的 fp_filter 已吸收——门禁以 PROD 为准）。

## 4. 阶段④ 真机 2 臂 4 趟（churn 计数做门禁）

`ab_decay_1x.py`：warmup rel_r12 + 4 趟交替，60–100s，持 RT.lock，聚合先读已落盘 JSON。

| 趟 | 臂 | P | R | Top1 | lag | n_raw | churn [rem, ren, inv] |
|---|---|---|---|---|---|---|---|
| 0（warmup） | rel_r12 | 0.7563 | 0.6453 | 0.8115 | 0.881 | 74 | [38, 9, 29] |
| 1 | rel_r12_decay | 0.5671 | 0.4253 | 0.6238 | 1.096 | 65 | [40, 12, 9] |
| 2 | rel_r12 | 0.7092 | 0.5443 | 0.7876 | 1.015 | 72 | [39, 7, 16] |
| 3 | rel_r12_decay | 0.7860 | 0.6850 | 0.8649 | 0.776 | 77 | [41, 10, 25] |
| 4 | rel_r12 | 0.6564 | 0.5841 | 0.7375 | 0.710 | 84 | [39, 9, 14] |

同臂均值 ± sd（干净轮，decay 2 趟 / base 2 趟）：

| 臂 | P | R | Top1 | lag_mean | n_raw | removed | renamed | order_inv |
|---|---|---|---|---|---|---|---|---|
| rel_r12 | 0.6828 ± 0.0264 | 0.5642 ± 0.0199 | 0.7626 ± 0.0250 | 0.8625 ± 0.1525 | 78.0 ± 6.0 | 39.0 ± 0.0 | 8.0 ± 1.0 | 15.0 ± 1.0 |
| rel_r12_decay | 0.6765 ± 0.1094 | 0.5552 ± 0.1299 | 0.7444 ± 0.1205 | 0.9360 ± 0.1600 | 71.0 ± 6.0 | 40.5 ± 0.5 | 11.0 ± 1.0 | 17.0 ± 8.0 |

**churn 门禁（4 对配对）：d_removed +1.5 ± 0.5（变差）、d_renamed +3.0 ± 1.4、d_order_inv +2.0 ± 8.1、d_removed_per_100 +7.25 ± 5.84。** 判定：**不过门禁，不建议接入**。机制：封顶后漏检轨迹滞留视图 8 帧以上不再剔除，stale 剔除的"抖动"变成"滞留"，removed 事件不降反升；离线 PROD 的 fp_filter 吸收了滞留 FP，真机视图层（RiverHistoryStabilizer + 墓碑）没有同样的吸收。`MAHJONG_MISS_DECAY` 保持默认关。

## 5. 全量测试

`./.venv/Scripts/python.exe -X utf8 -m pytest tests/ -q -p no:cacheprovider --basetemp=/tmp/rt1300_full`：**1613 passed, 3 skipped, 0 failed**（229.95s）。

## 6. 交付与合规

- 未提交、未推送（主线统一提交）；未读留出段；未碰检测调度（wide_once 下 meld ROI 不跑）、R14、dead_tile_rebind。
- 证据：`outputs/handoff_1300/RT/churn_events.json`、`rt_1300_offline_ab.json`、`ab_decay_1x/pass_*.json`、`ab_decay_1x_summary.json`、`churn_tracer.py`、`eval_offline_rt_1300.py`、`ab_decay_1x.py`。
- 建议：churn 抖动根因在视图层 stale 剔除的硬阈值（misses>8 单帧剔除），封顶治标不治本；后续若继续，应在 `RiverHistoryStabilizer` 的 exit_grace（1.8s）与 stale 剔除之间做协调（先桥接后剔除），而非动 `TableMemory.misses` 语义。
