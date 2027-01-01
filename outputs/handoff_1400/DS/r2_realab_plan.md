# DS 修复轮 R2#5：六开关真机 A/B 方案（60–160s 段，组合表+判读线+脚本）

- 状态：**方案+脚本就绪，未跑**（真机窗口与 Qwen/RT 统一排；GT 校对完成为判读前提）。
- 段：60–160s（判据段，留出段 280–320s 禁用）。视频 `麻将素材1.mp4`，poll_gap=0.30（对齐前端已入库提频）。
- 归属链前置条件：`MAHJONG_USER_TIER=intermediate` + `MAHJONG_OWNER_ENABLED=1`（GEMMA 考古：ownership 关时整条锚链不跑）。
- 纪律：独占 `outputs/pkg_live/_cpu_slot/DS_AB.lock`；tempfile 学习库，不写 corrections.db；禁读 280_320 缓存；每臂独立子进程。

## 一、开关组合表（7 臂）

| 臂名 | LOWER_BOUND(F1) | PREDEAL_NO_CONSUME(F2) | KEEP_FIRST(F4) | LABEL_MATCH_CLEAR(F5/F6) | V2_MANUAL_RESET(F3) | 说明 |
|---|---|---|---|---|---|---|
| A0 全关（base） | 0 | 0 | 0 | 0 | 0 | 现网默认=对照臂 |
| A1 单开 F1 | 1 | 0 | 0 | 0 | 0 | 最小增量定位 |
| A2 单开 F4 | 0 | 0 | 1 | 0 | 0 | hint FIFO 独立贡献 |
| A3 单开 F5/F6 | 0 | 0 | 0 | 1 | 0 | 受控清 hint 独立贡献 |
| A4 全开（全修复） | 1 | 1 | 1 | 1 | 1 | 目标态 |
| A5 全开−F4 | 1 | 1 | 0 | 1 | 1 | 若 F4 队列引入新错锚的退路 |
| A6 手动链单开 F3 | 0 | 0 | 0 | 0 | 1 | 只验 HUD/改牌 reset 链（不产生 hint 增量，看错锚率不升） |

- F2（predeal 不消费）理论上是纯防错（只减不增），并入 A4/A5 组合验证不单列；真机 60s 后 predeal 轨迹极少，单独开臂区分度不足。
- 顺序：A0 → A4 → A0 → A4 先跑 ABBA 主对（跨臂核心对照），再补 A1/A2/A3/A5/A6 单臂各 1 趟（定位用，允许 1 趟方差）。总计 9 趟 × 100s 视频段 ≈ 15 分钟 CPU 墙钟（1x 处理比实时慢，实际约 9 × 100–160s）。

## 二、判读线（对齐派工单四判据）

| 判据 | 口径 | 判读线 | 数据来源 |
|---|---|---|---|
| 本家召回 | GT 校对存活事件中 owner=我 的槽被锚定/正确归属的比例 | A4 − A0 ≥ +10pp 为有效；≥+20pp 为强有效 | GT 对照（§四依赖） |
| 锚覆盖 | owner_source=="hand" 的 settle 槽占比 | A4 ≥ 15%（Qwen C1 判读线同源）；A0 现状 6.4% 为基线 | settle_info 快照 |
| 错锚率 | settle owner 与 GT owner 不符（分母=GT 对齐槽，含 arb=disputed 保守口径分子不计） | ≤5%（硬线，任一臂超线即该臂不可合并） | GT 对照 |
| F4 豁免错锚增量 | A4 vs A5（或 A2 vs A0）错锚率差 | >0 且 >2pp → F4 豁免机制引入新错锚，需裁决；≤2pp → 豁免无害 | GT 对照 |

- 每臂同时记录：`hand_anchor_slots_total`、reason 分布、spoiler（label_source=="hand" 剧露）计数与暴露时延、槽率。
- 跨趟口径铁律：对齐一律（牌名, first_t±2s），严禁 seq（1500 轮教训）。

## 三、依赖（写明，派工单要求）

1. **GT 校对完成是判读前提**：本家召回/错锚率都需 GT 对齐槽；按 GEMMA `GT校对协议_v2.md`，首段 60–160s 双人校对 + 仲裁完成后生成 `gt_checked_60-160_gt_v1.json`。GT 未完成前真机趟照跑、数据照采（缓存原始快照），只跑"锚覆盖/hint 供给/剧露"三个不依赖 GT 的指标。
2. **真机窗口**：与 Qwen（事件层影子）、RT（节拍埋点）统一排；本脚本独占 `_cpu_slot/DS_AB.lock`，与其它臂互斥不冲突。
3. 脚本只依赖已入库的 DS 修复轮开关（flags.py 已登记），无其他在途依赖。

## 四、脚本

- `outputs/handoff_1400/DS/r2_realab_5flags.py`：父进程按组合表逐臂派子进程；子进程复用 `handoff_1500/MAIN/label_hint_1x_abba.py` 的 LiveServer 视频段影子框架（snapshot history_rows + extra label_source/origin 侧写）。
- 产出：`outputs/handoff_1400/DS/r2_realab_results.json`（每臂 per_pass 指标 + 跨臂对齐对比）；判读汇总打印。

## 五、跑法（真机窗口到位后）

```
./.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r2_realab_5flags.py --passes-abba 2 --start 60 --end 160
```
