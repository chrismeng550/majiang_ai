# batch4 回收后的 owner 指标

## 1. batch4 标注回收（已回收）

- 输入：`~/Downloads/batch4_player_filled.csv`（88 行，其中 36 行填了 `player` / `tile_fix`，42 行留空）。
- 合并脚本：`outputs/pkg_step5/merge_batch4_player.py`（按 `t_ms ±1.5s` + 牌名/60px 匹配 GT 行）。
- 结果文件：`outputs/pkg_step5/batch4_player_merge.json`：
  - `upgraded_to_known: 8`（unknown → 四家）
  - `added: 3`（GT 中原本没有的出牌事件，新增行 `source=batch4_player_r7`）
  - `conflicts: 3`（与既有“用户纠正”记录冲突，本次 CSV 为准覆盖，**待用户确认**，见第 4 节）
  - `tile_fixed: 14`（牌名纠正，写入 `tile_note: batch4纠正:旧→新`）
  - `notes_saved: 5`（用户描述文字写入 `note`）
  - `known_discards_now: 46`，`total_gt: 116`（合并前 113）
- 合并后 `owner_events_gt.jsonl` 拆分（116 条）：
  - `discard` + 已知归属 **46**（我 22、下家 9、对家 9、上家 6）——主口径可评估集合
  - `discard` + `unknown` **62**
  - 副露（`meld_peng` 3 / `meld_chi` 3 / `meld_unknown` 2）**8**——不是牌河出牌，不进 discard 归属指标

## 2. 离线重评 owner 指标

- 脚本：`outputs/pkg_step5/reeval_owner_r7.py`，输入为既有 dump `outputs/pkg_live/bench_p6_r5.json`（**未重新跑在线基准**，仅用回收后的 GT 离线重算）。
- 结果文件：`outputs/pkg_step5/owner_metrics_r7.json`。

| 段 | evaluable | matched | correct | wrong | unknown | owner_top1 | wrong_owner_rate | owner_unknown_rate | empty_rate | certain_rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 40-100s | 45 | 37 | 0 | 1 | 36 | 0.0 | 0.027 | 0.973 | 0.1081 | 0.027 |
| 100-320s（空段） | 0 | 0 | 0 | 0 | 0 | — | — | — | — | — |

- 按归属方（40-100s）：我 n=18（correct 0 / wrong 1 / unknown 17）、下家 n=8（全 unknown）、对家 n=7（全 unknown）、上家 n=4（全 unknown）。
- 段内 `chain_break_count`：seg0=1、seg1=2；`agg.chain_break_count=3`。
- 解读：batch4 回收把可评估 GT 从 46 条 known 中实际落到 40-100s 的 45 条，匹配率 37/45=0.822；但模型输出归属几乎全为 unknown（36/37），仅 1 条 wrong，`owner_top1=0.0`——当前归属头在 40-100s 段**基本不敢给确定归属**，指标瓶颈在“给出确定归属”，而非“给错”。

## 3. 事件提取器与 GT 对齐（口径修订）

- 脚本：`outputs/pkg_step5/align_owner_gt.py`（已修订），输出 `outputs/pkg_step5/owner_events_v1/gt_alignment.{json,md}`。
- 修订：主口径只取 `action=="discard"` 且 `player∈{我,下家,对家,上家}` 的 GT（46 条）；副露 8 条、unknown 62 条单列，不参与主口径。
- 主口径结果（100 个提取事件 vs 46 条已知归属出牌）：
  - 严格（±1.5s + tile + 45px）：**3/46 = 0.0652**（事件侧 3/100=0.03）
  - 宽松（±1.5s + tile）：3/46 = 0.0652
  - 时间+位置（忽略 tile）：4/46 = 0.087
  - 时间维度：24/46（0.5217）在 ±1.5s 内有事件，35/46 在 ±3s 内，最近事件 dt 中位 1.492s
- 参考口径（全部 discard 108 条，含 unknown）：严格 6/108=0.0556、宽松 9/108=0.0833、时间+位置 9/108=0.0833（与旧版一致）。
- 副露 8 条：±1.5s 内均无同牌名提取事件（提取器已排除副露带，符合预期）。

## 4. 待用户确认的 3 条冲突

以下 3 条在既有 GT（先前“用户纠正”记录）与本次 `batch4_player_filled.csv` 中归属不一致，当前按“本次 CSV 为准”覆盖：

| t(s) | 牌 | 旧记录 | 本次 CSV |
|---:|---|---|---|
| 56.47 | 西风 | 我 | 下家 |
| 63.24 | 北风 | 对家 | 上家 |
| 87.25 | 3筒 | 下家 | 对家 |

其中 56.47 的 CSV 备注写“第一张图片是我打的西风，第二张是下家的出手动作，第三张西风是下家打出来了”，与 player 列“下家”一致（“我打的西风”可能指手牌里的西风？需确认）。若需回滚某条，请指出 t(s) 即可。

## 5. 未做的事

- 未重新跑在线基准（按硬性规矩）；`ab_step5b.py` 未重跑，以上指标全部来自 `bench_p6_r5.json` 的离线重评。
- `outputs/pkg_step5/owner_events_v1/owner_events.csv` 的 `player` / `tile_correct` 仍为空，未做人工标注。
