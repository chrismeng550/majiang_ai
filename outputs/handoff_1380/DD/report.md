# DD R19（第十五轮）报告：hand 锚 A/B 离线模拟（预验证归属证据解耦）

日期：2026-12-29　角色：DD　仓库：`D:\ai\majiang_ai`　纯离线，禁碰生产/真机/git 写。

## 结论（一句话，给数字）
**主线「把 hand_discard 从牌名提示解耦出来当归属相位证据」方向正确、值得接线**：A/B（同驱动只差注入）显示 hand 锚把跨相位一致率 **稠密 0.571→0.689、稀疏 0.500→0.756**，且**锚越多越高**（注入 3/6/15 → 0.514/0.589/0.689）。但**仅接线到不了 0.8**——当前 HandStabilizer 全检出仅 15 锚、hand 锚槽率 **4.9%**，外推需 **≈22 锚（1.5×）**才过 0.8 → **接线 + 提高本家出牌检出召回率**两件事都要做。origin 侧另发现 **right 完全为 0 + origin_ambiguous 恒 0** 的采集 bug（候选根因：遮挡不对称，遥测 occluded_mig 46% 支持）。**未碰生产、未跑真机、无 git 写。**

## 新建文件（只新增）
| 文件 | 用途 |
|---|---|
| `outputs/handoff_1380/DD/hand_anchor_ab.py` | A/B + 密度扫描驱动（复用生产 HandStabilizer + R16 纯函数） |
| `outputs/handoff_1380/DD/hand_anchor_ab.json` | 结果 |
| `outputs/handoff_1380/DD/owner_shadow_design.md` | 设计稿 v5（接线确认 + 期望值 + 验收口径） |
| `outputs/handoff_1380/DD/report.md` | 本报告 |

## 阶段①　缓存回放注入 hand_discard（模拟解耦）
- 稠密 `cache_dyn_40_100_s3`（201帧，195帧 hand 非空、157帧≥10张）、稀疏 `cache_dyn_40_100` 回放 `TableMemory(ownership=True)`。
- 用**生产同款 `HandStabilizer`**（`tm_hand_lock.py`，stable_min=2/min_hand=10）从相邻帧 hand 集合变化算 discard，喂 `mem.update(hand_discard=...)` → 激活 `_hand_hint` → hand 强锚（`tm_turn.py:203-215` 重锚 `_next_turn`）。
- A/B 两臂 `hand_tiles` 完全一致，仅差 hand_discard → 干净隔离锚效应。

## 阶段②　ev_hand 触发率 / 源分布 / 跨相位一致率 vs 密度
| 缓存 | A基线 | B全锚 | Δ | hand锚槽率 | detected |
|---|---:|---:|---:|---:|---:|
| 稠密 | 0.5714 | **0.6889** | +0.118 | 4.9% | 15 |
| 稀疏 | 0.5000 | **0.7561** | +0.256 | 8.3% | 6 |
- A 臂精确复现 R16 基线 **0.5714** → 驱动忠实、可比。
- settle 源分布(B)：稠密 turn32/recov2/**hand2**，稀疏 turn12/recov3/**hand2**（hand 锚确实进入归属链）。
- **密度扫描**（稠密，注入 15/6/3/0 个）→ 一致率 **0.689/0.589/0.514/0.571**；线性外推 **过 0.8 需≈22 锚（≈7.5/相位）**。当前全检出仅 15 → **接线到 ~0.69，需再提召回**。

## 阶段③　origin 采集 bug 量化
- 两趟 `right` **0 行**（完全缺席）；left 占 74–88%，conf 各侧均≈0.64（left 非低置信兜底，是被灌满）；`origin_ambiguous` **恒 0**（0.64 却从不标歧义）。
- 机制 `table_regions.py:508-511`：`dx=cx-tile_cx`，"right" 需手牌 blob 质心在牌右侧(dx>0)。
- **候选根因**：① 遮挡不对称（遥测 `telemetry.jsonl` occluded_mig **65/141=46%**、shift_px 几乎每帧非零 → 下家右侧手在出牌时被本家手臂遮挡，右质心取不到）；② 质心/符号偏置锁左邻家；③ 中心附近返 ""（`live_origin.py:71`）压低可定侧样本。→ 交主线另案修，修好也替代不了 hand/meld 绝对锚。

## 阶段④　设计稿 v5
- hand 锚接线确认（路径真实、仅被 `live_server.py:1051` 短路）+ 解耦方案（推荐：始终传 hand_discard，另立 `MAHJONG_HAND_LABEL_HINT` 只门控 label）。
- 期望值 + 验收口径（真机重测：hand锚槽率≥15%、跨趟≥0.8、locked 可复现、牌名无剧透回归）。

## 阶段⑤　落盘
- 报告 + 设计稿 v5（本目录）。纯离线、未新增生产/测试文件，无需重跑全量 pytest（R17 全量 1651 passed 仍有效）。

## 给主线的下一步
1. **接线解耦**（方案①）：hand_discard 归属常开、牌名受 `MAHJONG_HAND_LABEL_HINT` 门控；加「discard 只锚一次即清」回归用例。
2. **提本家出牌检出召回**：放宽/修 HandStabilizer 在遮挡下的 one_less 检出（当前 4.9% 槽率是 0.8 的主要瓶颈）。
3. **另案修 origin right 采集**（遮挡/质心取点）。
4. 接线后按 v5 §4 真机重测验收。

## 红线自查
- 未碰生产代码（仅 import 驱动）、未跑真机/1x/ONNX/视频/LiveServer、无 git 写。
- 未读 `cache_dyn_280_320.pkl`（脚本内 `assert "280_320" not in cache_name`）。
- 不造假 GT；结论全给数字、正负如实（方向对但有召回瓶颈、origin 有 bug）。
