# Step 5 调度评审（Round 1 验收 + Round 2 决策）

> 调度侧实测，安静环境。两模型报告：report_step5a_origin.md / report_step5b_turnchain.md。

## 1. 验收结论

| 检查 | 结果 |
|---|---|
| 全量 pytest（集成接线后） | **594 通过 / 2 已知存量失败**，无新增 ✓ |
| 确定性回放护栏 | track_switches=16、dup_events=1 ✓ |
| 文件边界 | A 只改 live_server.py；B 只改 table_memory.py+评测 ✓ |
| 集成接线 | B 三参数（live_meld_turn / live_ambiguity_pass / live_flag_release_hits=3）已由调度接入 `_ensure_table_memory`，默认开、环境一键回退 ✓ |

## 2. 统一复跑（bench_p5_int.json，安静、串行）

| 指标 | p3_fix 基线 | p5_int（A+B 全开） |
|---|---|---|
| 280–320s 牌名 Top1 | 0.412 | **0.620（+20.8pp）** |
| 280–320s stale_lock 数 | 13 | **8** |
| 40–100s 牌名 Top1 | 0.723 | 0.655（-6.8pp） |
| 40–100s 归属确定率 | 0.645 | 0.555（下降） |
| 40–100s owner_unknown | 0.366 | 0.457（上升） |
| 事件级 owner_top1（40–100s，25 匹配） | 0.087 | 0.08（wrong 0.391→**0.04**，unknown 0.522→0.88） |
| fps / lag_p90 | 1.0/1.8、1.05/1.7 | 1.083/1.63、1.05/1.81（无恶化） |

注：`p5_int_nov2` 对照跑受背景负载污染（frame_ms 888ms、stale 38），**不作结论**。

## 3. 核心诊断

1. **归属仍是主矛盾**：owner_top1≈0.08。系统从"乱猜"（wrong 0.39）变成"不判"（unknown 0.88）——安全但没解决用户"谁打的"诉求。
2. **噪声 origin × 严格冲突策略 = unknown 洪水**：A 的 v2 把 origin 覆盖从 0% 提到 ~60%，但与高密参考一致率仅 28–49%、偏向下家（右侧）；既有策略"origin 与轮转冲突→留空"被大量触发（40–100s origin_conflict 94 + origin_ambiguous 291），吃掉 zone_certain。
3. **副露锚点缺失**：GT 7 条副露仅 1 条被 `_detect_melds` 确认（`len(candidates)==1` 限制 + 漏检），最强轮转锚点建不起来；280–320s meld_zone 待确认行 480。
4. **GT 太小**：事件级归属仅 25 条匹配、未绑 track_id，统计噪声大。
5. **流程缺陷**：Round 1 两模型并行跑在线基准互相污染（frame_ms 436–917ms 波动），多份在线数字不可归因。

## 4. Round 2 决策

- 分工不变（A：live_server+vision_auto 证据质量；B：table_memory+评测 融合策略），**在线基准一律由调度串行复跑，worker 只做确定性/离线验证**。
- A 主攻：origin 人工真值 + 精度校准（目标 precision≥80%@coverage≥30%）+ 副露带 ROI。
- B 主攻：弱证据降级融合（不擦除轮转猜测）+ 副露识别召回 + GT 扩到 100+ 绑框。
- 调度验收后统一接线、串行跑 p6 矩阵（weak-mode × origin-v2 开关），以 owner_top1 / wrong_owner / zone_certain 三指标联评。