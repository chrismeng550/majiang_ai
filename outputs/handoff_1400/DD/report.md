# DD R21（第十七轮/1400）报告：牌名回填权衡量化 + HandStabilizer 锚召回候选

日期：2026-12-31　角色：DD　仓库：`D:\ai\majiang_ai`，开工 HEAD=d6ddc22（r24续2）≥ 要求的 b3eefaa ✅
交付目录：`outputs/handoff_1400/DD/`。**分析轮：零改 mahjong/ 与 tests/，零 commit**（git status 仅 GEMMA 在途接线 glasses_js 380→300/900→500 与其新测试，非本角色改动，未触碰）。

## 结论（一句话，给数字打头）
**回填净收益为正、建议主线默认开（或仅 INTERMEDIATE 档开）**：C 臂（回填开）逐位复现主线 LABEL_HINT=1 重跑——稠密 **0.6889**、稀疏 **0.7561**；对 B 臂（回填关=现网默认）**Δ+8.9pp（稠密）/ +6.0pp（稀疏）**；剧透代价实测：稠密 **1 笔回填 0 错锁**、稀疏 **5 笔回填 5 错锁（100% 被后帧分类链纠正，无一带错进终局）**、翻名总次数 C 比 B 仅 +2/+1（110 vs 108 / 87 vs 86）——**翻名链（refresh/reid/strong_refresh/副本规则）全部路径都能纠正回填错名，回填的错锁不沉淀**。召回侧：漏检主因 = pending 挂起被新观测打断（68 次）与 multi_change（132 次），min_hand 非瓶颈（below_min_hand=0）；stable_min=1 仅 +1 事件且开抖动窗（不建议）；**主推候选 2：pending 超时确权 + 桌面新槽多数票交叉验证（证据层，双证据防错锚）**。全量 pytest **1682 passed, 3 skipped, 0 failed**（含 GEMMA 在途新增 4 用例）。

## 任务① 三臂实验（label_backfill_abc_1400.py / .json，同驱动只差 discard 注入与回填开关）

### 跨相位一致率（PHASES=40/50/60，ownership=True，1390 同口径）
| 缓存 | A 不喂 discard | B 喂 discard 回填关 | C 喂 discard 回填开 | Δ(C−B) | Δ(C−A) |
|---|---:|---:|---:|---:|---:|
| 稠密 40_100_s3 | 0.5714 | 0.6000 | **0.6889** | **+0.0889** | +0.1175 |
| 稀疏 40_100 | 0.5000 | 0.6957 | **0.7561** | **+0.0604** | +0.2561 |

- 忠实性校验：A 臂、B 臂均逐位复现 1390（A_repro_1390 / B_repro_1390 = true×4）；C 臂逐位复现主线 LABEL_HINT=1 重跑（0.6889/0.7561）→ 三臂口径与主线完全对齐，数字可独立重算。
- pair 级：回填的增益全部落在 40|60 与 50|60 对（稠密 0.4286→0.5714、0.4815→0.6296；稀疏 0.4615→0.5833×2），40|50 对不变——回填修复的是**远相位**身份漂移（长间隔后锚丢失，回填名让分类票收敛更快）。

### 剧透代价（C 臂 vs B 臂）
| 指标 | 稠密 | 稀疏 |
|---|---|---|
| 回填轨迹数 | 1 | 5 |
| 错锁（回填名 ≠ 终锁名） | **0** | 5（但见下——全部被纠正，无沉淀） |
| 翻名总次数（fixes） | 110（B:108，+2） | 87（B:86，+1） |
| 暴露时刻（回填帧号/帧总数） | 53/201（晚） | 30,31,41,42,53 / 67,55,44 |
| 回填时 det_conf 分桶 | <0.5: 1 笔 0 错 | 0.7-0.9: 2 笔；<0.5: 3 笔 |

- **错锁 5/5 的语义澄清**：错锁判定 = 回填名 ≠ 终锁名。稀疏 5 笔全部是「回填时牌未翻亮给临时名，后帧分类证据到达后由 refresh/reid/strong_refresh/副本规则改到终名」——这正是防剧透设计的工作方式（回填名不阻止后续纠正，table_memory.py:557 `tr.label is None` 才写 + tm_labels.py:286-292/385-393/411-418 改判链不受 hand 来源限制）。**终局无一槽停留在回填错名上**；真正的代价 = 分类票收敛前 HUD 短暂显示临时名 + 改判路径多走 1-2 次 fixes。
- 未翻亮先锁名的暴露窗口：回填都发生在槽位出现后的第 30-53 帧（≈3-5s 内），det_conf 0.177-0.777——即回填只发生在「牌已在桌但分类还没锁名」的窗口，不存在"发牌前提前锁名"（_decide 仅对已 decided 槽触发，table_memory.py:552）。

### 净收益结论与建议
- 身份稳定收益：+8.9pp（稠密）/ +6.0pp（稀疏）；剧透代价：0 沉淀错锁、翻名 +2/+1 次、临时名窗口 3-5s。
- **建议主线：默认开（`MAHJONG_HAND_LABEL_HINT` 置 1）**；若顾虑真机 hand 识别质量低于缓存（v5 §5），退一步**仅 INTERMEDIATE+ 档开**（BASIC 档 ownership=False 本就无 hand 锚，回填无收益面）。不建议维持默认 0：6-9pp 身份稳定是 0.8 验收线的直接缺口，而代价端有翻名链兜底。
- 附带证据：回填开不改变归属锚行为（hint 消费即清，两臂 discard_total 与锚槽率完全一致）。

## 任务② HandStabilizer 召回解剖（recall_design.md + hand_recall_anatomy_1400.json + hand_recall_variants_1400.json）

- 漏检形态（三相位扫描，生产参数）：pending 被打断类 68 次（稠密 42/稀疏 26）、multi_change 132 次、not_stable 10 次、jitter 中间态 11 次、**below_min_hand=0**。
- 参数变体（仅实例参数模拟，未改生产）：V1 stable_min=1 → 稠密 15→18（实际 +1 事件：t=82s 9筒）、稀疏 6→6；V2 min_hand=8 → **两缓存零变化**；V3 同 V1。
- 候选 1（stable_min=1，不建议）：+1 事件换"手牌不稳窗口单帧证据直接变锚"，稀疏零增益佐证其非稳定信号。
- **候选 2（主推，证据层）**：HandStabilizer 暴露 pending_removed 只读视图 + live_server 在「pending 存续 ≥2 帧 && 桌面新槽分类多数票 == pending 名」时升级为 discard 证据。直击 68 次 pending 类漏检（去相位重复 ≈ 稠密 +14 / 稀疏 +9 事件量级），双证据 + hand_window=5s 时效防错锚。本轮未改生产，闭环实验留接线轮。

## 任务③ pytest 门禁
`pytest tests/ -q --basetemp=C:/Users/Administrator/AppData/Local/Temp/dd1400_pytest2` → **1682 passed, 3 skipped, 0 failed**（267.7s）。
- 基线 1678（=1390 入库后主线实测）；工作区含 GEMMA 在途接线（glasses_js.py 轮询 380→300/900→500 + tests/test_glasses_poll_rate.py 新增 4 用例）→ 1678+4=1682，全部通过。本轮 DD 零改 mahjong/ 与 tests/。
- 首跑（KwdLqv 前一次）因 GEMMA 中途写盘被污染的可能性已排除：本次为 GEMMA 改动齐整后的完整重跑。

## 红线自查
- ✅ 禁 git 写：零 commit；✅ 本轮禁改 mahjong/ 与 tests/：git status 确认（GEMMA 在途改动非本角色所为，未触碰）。
- ✅ 禁读 cache_dyn_280_320.pkl：全部脚本 `assert "280_320" not in cache_name`；✅ 不跑真机；✅ 不写 corrections.db（零 LiveServer，全部内存 TableMemory）。
- ✅ 不造假 GT：回填错锁 5/5 如实报告并给出"翻名链全纠正"的机理证据（fixes 明细落盘 JSON），FAIL/正负不粉饰。
- ✅ 实验开关经环境变量在 make_memory 前设置（tm_init.py:281-284 实例化时读取），实例级隔离互不残留（脚本内 assert switch_not_applied 兜底）。

## 下一步
1. 主线裁决 `MAHJONG_HAND_LABEL_HINT` 默认值（本轮证据：默认开净收益为正，错锁无沉淀；INTERMEDIATE 档开为保守替代）。
2. 若采纳候选 2：接线轮给 HandStabilizer 加 pending_removed 只读 getter + live_server 双证据升级路（红线轮再做 ABBA + 真机验收）。
3. 过 0.8 主杠杆仍是锚召回：候选 2 预期稠密 +14/稀疏 +9 事件量级，接近 r22 模拟的 22 锚外推。
4. 产物清单：report.md（本文件）、label_backfill_abc_1400.py/.json、hand_recall_anatomy_1400.py/.json、hand_recall_variants_1400.py/.json、recall_design.md。
