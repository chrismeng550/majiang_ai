# DD R20（第十六轮）报告：hand 锚解耦接线 + 离线 ABBA 验收

日期：2026-12-31　角色：DD　仓库：`D:\ai\majiang_ai`（开工前 git pull，HEAD=16851d0 ≥ 要求）
交付目录：`outputs/handoff_1390/DD/`。禁 git 写（本轮零 commit，改动留在工作区待主线审阅入库）。

## 结论（一句话，给数字打头）
**接线成功、方向为正，但 ABBA 验收判 FAIL（B 臂低于 r22 预期线）**：跨相位一致率 稠密 A 0.5714→B **0.6000**（预期线 ≥0.689，Δ+0.0286）、稀疏 A 0.5000→B **0.6957**（预期线 ≥0.756，Δ+0.1957）；hand 锚槽率 **4.9%/8.3%**（与 r22 模拟完全一致，稠密差 0.0002 判未达线）。A 臂逐位复现 r22 基线（0.5714/0.5000，pair 级全同）证明驱动忠实；B 臂低于模拟是 r22→r23 生产代码演进（live 链 turn_recovered/claim 等路径变化）与 hand 锚召回瓶颈（HandStabilizer 全检出仅 15/6 个 discard）叠加——**解耦本身有效（两缓存均正收益），要过 0.8 还需提本家出牌检出召回**（v5 设计 §2 外推 ≈22 锚）。全量 pytest **1678 passed, 3 skipped**（基线 1674 + 新增 7 用例 + 语义更新 2 用例，重钉守卫后全绿）。

## 与旧产物（handoff_1380/DD1390）的关系
- 主线 r23 记录的 `outputs/handoff_1380/DD1390/` 目录**实际不存在**（巡检路径名与实际不符）；真实旧产物在 `outputs/handoff_1380/DD/`（hand_anchor_ab.py/.json、owner_shadow_design.md v5、report.md，最后写盘 12-30 18:25，无 report.md 缺失——它当时已交付并被主线 r22 审阅通过）。开工前确认无残留进程在写、原样未动。
- 交接提到的"未审改动 hand_anchor_hint.py、test_hand_anchor_wiring.py"**未在盘上**（当时未落盘）；本轮在其设计（v5 方案①）上重做并落盘 `tests/test_hand_anchor_wiring.py`，report 即交代。
- r22 模拟数字（稠密 0.571→0.689/稀疏 0.500→0.756）来自 `outputs/handoff_1380/DD/hand_anchor_ab.json`，本轮独立重算未誊写。

## 改动清单（工作区，待主线审阅；未 commit）
| 文件 | 改动 |
|---|---|
| `mahjong/live_server.py` | `_auto_worker` 第 6 步：`hand_discard=hs.get("discard")` 归属证据**常开**（原 `MAHJONG_HAND_DISCARD_LABEL_HINT` 整体门控删除）；注释更新 |
| `mahjong/table_memory.py` | `_decide` 牌名回填（原 ：552-556 label 写入）改受 `self._hand_label_hint_enabled` 门控；hint 无论开关都消费清空（**discard 只锚一次**）；归属锚路径（_hand_hint→_hint_active→ev_hand）不受开关影响 |
| `mahjong/tm_init.py` | `__init__` 装配 `_hand_label_hint_enabled = env(MAHJONG_HAND_LABEL_HINT,0) or env(MAHJONG_HAND_DISCARD_LABEL_HINT,0)`（旧开关兼容同义） |
| `mahjong/flags.py` | 登记 `MAHJONG_HAND_LABEL_HINT: "0"`（新开关默认关；未改任何既有开关默认值） |
| `mahjong/diagnostics.py` | `target_from_row` 增导出 `origin_side/origin_ambiguous/origin_samples/origin_votes`（约 5 行纯观测，任务④已批准顺手做） |
| `tests/test_hand_anchor_wiring.py` | **新增** 7 用例：开关登记默认关、只锚一次即清、无剧透逐字节等价、默认锚生效+轮转重锚(_next_turn=下家)、LABEL_HINT=1 恢复回填、旧开关兼容、默认零行为变化 |
| `tests/test_strict_causal_river.py` | `test_hand_hint_would_stamp...` 语义更新：断言改为"live_server 常开传 discard + 两个 FLAG_DEFAULTS=0"（防剧透实现位置从调用方移到 TableMemory 内部，断言强度不降） |
| `tests/test_server_arch_guards.py` | `_DEFAULT_OFF_HOOKS` 窄白名单 +2 键；`hand_discard=` 关键字表达式受控豁免（占位符归一，仅此一处，其余 kwarg 仍逐字钉死） |
| `tests/test_table_arch_guards.py` | 按"钉新基准不放宽断言"纪律重钉：`_decide`/`__init__` 改比 r20 快照（`outputs/handoff_1390/DD/{table_memory,tm_init}_pinned_r20.py`），其余 STAY/MOVED 仍比 01beb4a |

## ABBA 对照表（vs r22 模拟预期线）
| 缓存 | 臂 | 本轮实测 | r22 模拟/预期线 | 判定 |
|---|---|---:|---:|---|
| 稠密 40_100_s3 | A(hand_discard=None) | **0.5714** (70 槽) | 0.5714 | ✅ 逐位复现 |
| 稠密 40_100_s3 | B(喂 discard) | **0.6000** (90 槽) | ≥0.689 | ❌ FAIL（Δ+0.0286 仍为正） |
| 稠密 hand 锚槽率 | B | **4.88%**（15 discard） | ≥4.9% | ❌ 差 0.0002（与 r22 的 4.88% 一致） |
| 稀疏 40_100 | A | **0.5000** (48 槽) | 0.5000 | ✅ 逐位复现 |
| 稀疏 40_100 | B | **0.6957** (46 槽) | ≥0.756 | ❌ FAIL（Δ+0.1957 正收益显著） |
| 稀疏 hand 锚槽率 | B | **8.33%**（6 discard） | ≥8.3% | ✅ |
- pair 级：A 臂三对与 r22 全同；B 臂 40|60 与 50|60 对低于 r22（dense 0.4286/0.4815 vs 0.5714/0.6296）——非接线错误（A 臂同驱动逐位一致），归因 r22→r23 生产代码演进；如实报 FAIL，不解释性放水。
- 复算产物：`outputs/handoff_1390/DD/hand_anchor_abba_1390.py`（脚本内 `assert "280_320" not in cache_name`）+ `hand_anchor_abba_1390.json`。未读 cache_dyn_280_320.pkl。

## pytest 门禁
- 全量：`pytest tests/ -q --basetemp=<临时目录>`（mktemp，未写 data/）→ **1678 passed, 3 skipped, 0 failed**（174s+144s 两次跑）。
- 首跑 2 failed（`test_table_arch_guards` 两例）：`_decide`/`__init__` 属逐字钉死方法，本轮有意修改触发守卫——按主线第六轮"钉新基准、绝不放宽断言"纪律生成 r20 快照并重钉，复跑全绿。
- 新增 7 用例全过；strict_causal 8/8；server_arch_guards 5/5；diagnostics 19/19。

## 红线自查
- ✅ 禁 git 写：零 commit，全部改动在工作区。
- ✅ 未改既有开关默认值；新开关 `MAHJONG_HAND_LABEL_HINT` 默认 "0"，默认关零行为变化（有专门用例 `test_default_no_discard_zero_behavior_change` + `test_no_spoiler_label_when_hint_off` 逐字节等价断言）。
- ✅ 未动过滤链顺序；fast 路径零触碰（改动仅在 update 调用 kwarg 与 TableMemory 内部门控）。
- ✅ 不写 corrections.db（未跑 LiveServer，测试全用内存 TableMemory）；basetemp 用系统临时目录。
- ✅ 禁读 cache_dyn_280_320.pkl（脚本 assert + 实际未读）；未跑真机。
- ✅ r22 预期线未达标**如实报 FAIL**，未降低口径。

## 下一步
1. B 臂两缓存均正收益但低于模拟线——主线可审阅入库（默认关零行为变化成立），hand 锚触发收益已实证。
2. **提本家出牌检出召回**是过 0.8 的主杠杆：HandStabilizer 在遮挡下的 one_less 检出（15/6 个 discard 是当前上界，v5 §5 已预警真机 hand 质量更低）。
3. B 臂 pair 级回退（40|60/50|60）建议主线 diff r22→r23 的 turn_recovered/claim 路径确认非回归。
4. 接线后真机重测按 v5 §4 验收口径执行（hand 锚槽率≥15%、跨趟≥0.8、locked 可复现、无剧透）。
