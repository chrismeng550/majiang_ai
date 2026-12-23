# Step 5B-R3：轮转链死锁修复 / 归属指标 / GT 扩建（调度代执行）

> 背景：原定的 B 模型受限，本轮由调度直接实施。基线 = `299834c`（重置后重建合并）。
> A 模型的 R3（手牌证据 v2）已并行落入 live_server.py（+529 行，20 例测试过），但其评估
> 与报告未完成（会话中断），本文一并记录其现状。

## 1. 根因追踪（trace_owner_unknown.py，确定性回放）

对已知归属的 GT 出牌事件逐条追踪卡在 _decide 的哪一分支：

| 卡点 | 修复前 | 修复后 |
|---|---:|---:|
| 弱 origin 一致→source 被改成 origin、**turn_recovered 永远凑不满**（死锁） | 8 | **0** |
| pending_association 提前 return，**手牌强锚点被无视** | — | 已修（发财案例实证 69.7s 锚成 我/hand/确定） |
| 冷启动无锚（empty:det） | 7 | 10（口径迁移，见局限） |

两个死锁是"26 条匹配全部 unknown"的直接原因。

## 2. 修复（table_memory.py，均 live 门控/死锁修复）

1. **弱 origin 一致不再改写来源**：conf<0.72 且与轮转一致 → 保持 `source="turn"`
   （zone/uncertain 与旧语义完全相同），并允许计入"干净轮转"恢复计数；
   弱 origin **冲突**降级牌（weak_conflict）不算干净、不助恢复。
2. **pending 分支加 hand 逃生口**：本家手牌减少是最强证据，先清 pending/collision
   再按 hand 判定（对齐 collision 分支既有行为）。
3. 评测（track_metrics_lib.compute_owner_metrics）新增 `certain_rate` 与
   `per_player`（每家 owner_top1/n/correct/wrong/unknown）；bench 顶层透传。
4. 回放接线的两处口径修复（ab_step5b.py / trace_owner_unknown.py）：
   使用缓存里的**逐帧真实手牌 + 张数差 hand_discard**（原来传常量手牌，
   "我"锚点在确定性评测里永远不触发）。

## 3. GT 扩建（诚实结论：算法源已榨干）

- VLM 抽帧核对"谁的手放牌"在 4 条已知事件上验证：**2 unknown + 2 判错** → 不可用，放弃。
- 河流是混杂中央堆，位置→玩家映射不成立（"我"和"下家"的牌相邻）。
- 非循环可用源 = "我手牌完整帧差分 + 河流新现"：新增 3 条 我 事件（unknown→我 升级），
  已知出牌 31→34。**要到 100+ 需要新一轮人工标注**（建议 batch4 给牌河标注加 player 字段）。

## 4. 验证

- 全量 pytest：**636 passed / 2 已知存量失败**（含 A 的 test_step5a_hand.py 20 例）。
- 确定性回放：track_switches=16、dup_events=1 ✓。
- 确定性 A/B（ab_step5b_r2.json，新 GT）：base/fix owner_top1 0.0345、wrong_owner 0、
  chain_break 2→1；per_player 显示"我"19 条仅 1 条确定（回放无 A 的手牌 v2 链路）。
- 在线 1x（bench_p6_r3.json，单次，波动大）：
  - 40-100s：chain_break 4→**0**、wrong_owner 0；但 zone_certain 0.505→0.363、
    fps 1.033→0.867（A 的 hand v2 开销与单次波动混杂，**未归因**）。
  - 280-320s：owner_unknown 0.357→**0.263**、zone_certain 0.742、fps 1.05→0.75。

## 5. 遗留与下一步

1. A 的 R3 未完成：hand_discard_gt 的 precision/recall 评估、hand v2 的耗时审计（fps 掉
   ~15% 需要定位：手牌 v2 每帧开销 or 环境噪声）。
2. 40-100s zone_certain 回退需要归因（origin_ambiguous 洪水 or hand v2 状态机）。
3. GT 到 100+ 依赖用户 batch4 标注（带 player）。
4. 本轮所有改动未 push 前仍有丢失风险——已提交并推送（见 git log）。