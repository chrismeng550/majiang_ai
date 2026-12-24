# 模型 C5 报告：未归属旧牌三口径离线模拟 + C4 pool_over 根因 + 阶段 C 纯函数

所有数字来自实际运行（`model_c5_unowned_variants.py` / `eval_generalization.py` / `eval_pool_shift_c.py`）。
**只新增文件、未改生产、未 commit**；代码版本 `e91db9b`（main 含 `9edc4a0` 记牌历史去重 / `labels_v4` 部分标注）。

## 0. 基线复现（当前 main）
`analyze_ceiling.py 40:100` → `294/351 = 0.8376`（recall 0.8746 / Top1 0.9577）；
`eval_phase_b.py` A+B → **40–100 稠密 0.7664 / 稀疏 0.6638 / 280–320 0.8557**，与任务书一致（版本已对齐）。

## 1. V1/V2/V3 三口径离线模拟（`model_c5_unowned_variants.json`）

以 `TableMemory` 子类在离线 emulate 中覆写 `_mark_deal` / `_maybe_refresh_label`，与 `eval_phase_b` 同参（`ownership=False`）：

| 缓存 | 变体 | all | recall | top1 | correct | fp_rows |
|---|---|---:|---:|---:|---:|---:|
| 40–100 稠密 | BASE | 0.7664 | 0.8746 | 0.8762 | 269 | 396 |
| | V1 开局旧牌算 predeal | **0.7721** | 0.8547 | **0.9033** | 271 | 395 |
| | V2 = V1 + 历史牌名冻结 | 0.5185 | 0.8234 | 0.6298 | 182 | 380 |
| | V3 只历史牌名冻结 | 0.5584 | 0.8632 | 0.6469 | 196 | 387 |
| 40–100 稀疏 | BASE | 0.6638 | 0.7778 | 0.8535 | 233 | 422 |
| | V1 | 0.6581 | 0.7835 | 0.8400 | 231 | 426 |
| | V2 | 0.5470 | 0.8034 | 0.6809 | 192 | 431 |
| | V3 | 0.5499 | 0.7949 | 0.6918 | 193 | 429 |
| 280–320 留出 | BASE | 0.8557 | 0.9175 | 0.9326 | 83 | 58 |
| | V1 | 0.8557 | 0.9175 | 0.9326 | 83 | 58 |
| | V2 / V3 | 0.6289 | 0.9072 | 0.6932 | 61 | 58 |

**t=74.2 history 条数与牌名**（用户截图 `5筒 西风 西风 北风 西风` 5 张）：
- BASE（12 条）：`北风 北风 2筒 西风 发财 北风 1条 发财 白板 8万 西风 3条` —— **无 5筒、西风仅 2 张**，与用户截图已不同；
- V1（13 条）：`白板 2筒 西风 发财 北风 3筒 发财 1条 白板 北风 8万 西风 3条`（去掉 2 条开局北风，但轨迹链重排多出别的）；
- V2（14 条）：`白板 5筒 西风 发财 西风 西风 北风 北风 发财 1条 北风 8万 西风 3条`（**5筒 与 3 个西风反而重现**）；
- V3（14 条）：`北风 1筒 5筒 西风 发财 西风 西风 北风 1条 北风 发财 8万 西风 白板`。

**`9edc4a0` 上线后开局旧牌混入与 relabel 改判还剩多少**：当前 `deal_t=42.1`（不再是任务书旧版的 58.3），
`first_t=40.0` 的开局旧牌仅 **2 条**（tid1/tid2 北风，`t-first_t=2.1s < predeal_sticky=6s` 故未固定为 predeal），
较旧版「7 条 first_t=58.3」大幅下降；用户截图里的 5筒/3×西风 在当前 main 已不复现。
**结论：V2/V3 灾难性掉点（−24pp，Top1 0.876→0.630），因冻结 confirmed 牌名把阶段 A 的「稳定多帧刷新改判」通道全关，绝不可采纳；
V1 稠密 +2、稀疏 −2、留出 0，且 t=74.2 不降反增（轨迹链重排），净影响≈0。三口径都不建议接入，开局旧牌仅剩 2 条属可接受残留。**

## 2. C4 遗留 `pool_over` / 白板 5 根因（明确结论）
- **主素材 40–100s `pool_over={'白板':6}` 仍复现**：白板 seen = hand 0 + `history` 4 + `melds` 6 = 10 > 4。
  两个 peng 白板中 `58.6s 下家` 的 `track_ids=[36,38]` 仅 **2 条**却按 `tiles=['白板']*3` 硬计 3 张（假副露 +3），
  叠加 `history` 4 条残留（tid55/56/125/172，未 claimed/meld_id）→ +3。**根因：`_meld_tiles` 无条件按 `tiles` 长度/动作计 3 张、不看 `track_ids` 数，使假副露虚增 3 张，再加 history 残留 4 张。**
- **素材2 14000s「白板 5」已被 `9edc4a0` 压掉**：当前 `over4_tiles={}`（白板 history 从 C4 的 5 降到 **4**，正好 ≤R8-P7 上限 4，4 条全 `first_t=14000.0 / user_fixed=False / mark_key=None`），
  唯一 FAIL 是 `pool_over={'北风':1}`（北风 hand 2 + history 3 = 5 > 4，其中 tid2/tid36 为 `first_t=14000.0` 开局旧牌、tid66 为 14006.6）。
  **根因：`pool_balance` 统计 `hand + history + melds`，开局旧牌未标 predeal 时与手牌同牌叠加超 4 张；`history_rows` 的 R8-P7 cap 只管 history 内部 ≤4，管不到 hand+history 合计。**
- 补充：`outputs/live_rt_fix/replay_hist.py` 依赖的 `data/uploads/麻将素材1.mp4` 不存在，无法直接跑；已用 `model_c5_unowned_variants.py` 的 BASE（与 `_auto_worker` 同参）替代复现 74.2s history。

## 3. 阶段 C 纯函数 `mahjong/pool_shift_c.py`（不改生产）
`estimate_pool_shift(prev_boxes, curr_boxes, ...)`：全局平移 = 初始一一配对位移中位数（`global_tol_tiles` 内点抗少数牌干扰），
残余位移单链接聚类 → ≥`min_group` 且幅度在 `[min_shift_tiles, max_shift_tiles]` 张牌的簇为局部牌群，
`pred_pos` 只含历史 tid、撞车进 `pending_tids`、`unmatched_dets` 原样返回真新牌（绝不抑制）；只基于框几何，不写死时间/坐标→牌名。

40–100s 稠密缓存 198 个相邻帧对评估（`model_c5_pool_shift_eval.json`）：

| 指标 | 值 |
|---|---:|
| 局部牌群事件 `local_group_events` / `pred_total` | **0 / 0** |
| 全局平移帧 `global_only_frames` | 198 / 198 |
| 简单全局平移命中率 `global_hit_rate` | **0.9179**（1610/1754） |
| `unmatched_dets` 总数 / 其中 GT 新出牌 | 111 / **26**（新牌全部保留，不抑制） |
| pending 撞车数 | 0 |

即：**真实 40–100s 序列里没有「≥3 条已确认轨迹同向局部位移 ≥0.4 张」的牌群事件**，帧间几乎全是摄像头微动（全局平移已解释 91.8%），
与主线 R8-P12 阶段 C 评估「身份类错误仅 2/351、收益极小」一致。
**接入建议**：不作为独立补检/抑制通道；若主线要用，仅在已有 ≥2 条已确认轨迹同向位移强证据时，把 `pred_pos` 作为 `_transfer` 的位置先验打分项，
`unmatched_dets` 照常走新牌事件创建。

## 4. 新增文件与测试
`mahjong/pool_shift_c.py`、`tests/test_pool_shift_c.py`（10 例，覆盖摄像头平移/局部簇/新牌不抑制/同牌面/撞车/确定性等）、
`outputs/pkg_live/model_c5_unowned_variants.py`（+ `.json`）、`outputs/pkg_live/eval_pool_shift_c.py`（+ `model_c5_pool_shift_eval.json`）、
`report_model_c5.md`。pytest **10 passed in 0.16s**；临时目录 `model_c5_tmp/` 已清；未改既有文件、未 commit、未 git add。

## 5. 未解决 / 下一步
1. 三口径均不建议接入：V2/V3 冻结牌名掉点 24pp；V1 净影响≈0 且 t=74.2 不降反增。开局旧牌混入 2 条为可接受残留。
2. `pool_over` 根因在生产侧：`_meld_tiles` 应按 `track_ids` 数计副露张数（假副露虚增 3），`pool_balance` 开局旧牌口径待产品定；均属主线改动范围。
3. 阶段 C 局部牌群位移在现有素材几乎不发生，纯函数已就绪但不建议上线；`pool_shift_c.py` 与另一会话的 C 生产实现不冲突。
