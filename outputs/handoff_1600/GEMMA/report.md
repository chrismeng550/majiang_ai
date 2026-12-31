# GEMMA 1600 轮报告——归属守恒最小接线回灌

**结论：三件接线全部落地——开关 0 全链逐字节一致（守恒三档与 1510 逐位复现：稠密 45=41+4+0 / 稀疏 34=33+1+0，tentative_dropped 计数器 2/3 与主线勘误口径一致）；开关 1 墓碑 2 笔（稠密 seq84+稀疏 seq40，均为 claimed 非 meld 弃牌）且打牌槽数/判定输出不变；对账工具 sim 对局 matched 79/79 gap=0、合成差异明细可核实；全量 1705 passed / 3 skipped / 0 failed。**

- 开工 HEAD：`7fcec5b`（主线 r28 已入库 1510 审计+勘误）→ 落盘时 `6ee7d26` 之后的派单已全部就位
- 交接目录：`outputs/handoff_1600/GEMMA/`（report.md + wiring_metrics.json + conservation_audit.py[扩展] + conservation_metrics.py[复用]）

## §0 改动面设计（先写后动手，只许三处）

| 接线 | 文件 | 内容 | 判定影响 |
|---|---|---|---|
| ① R1 漏网计数 | `mahjong/tm_state.py`（summary() 内 +8 行） | 新增 `tentative_dropped` 键：`_tracks+_gone` 中 confirmed=False 且非 predeal 的轨迹数——纯诊断导出 | 零（只加 dict 键） |
| ② R2 牌河墓碑 | `mahjong/live_server.py`（_run 内 table_history 链末端 +26 行）+ `mahjong/flags.py`（+1 开关） | `MAHJONG_CLAIM_TOMBSTONE`（默认 0）开时：claimed 非 meld 且不在当前牌河视图的轨迹补占位行，`claim_tombstone="被X拿走"`，行形状与账本行同源（tile/box/seq/first_t 取自轨迹本体） | 零（只 append 显示行，不碰任何过滤/判定函数） |
| ③ 结算↔实时对账 | `outputs/handoff_1600/GEMMA/conservation_audit.py`（扩展 +60 行，不挂热路径） | `reconcile_realtime_vs_manual()`：实时槽位账 vs GameDocument 手记 discard 事件，tile+时刻(±2.0s)一对一贪心匹配，输出差值+两侧未对上明细 | 零（纯离线工具） |

## 阶段② 离线门禁数字（wiring_metrics.json）

- **开关 0 逐位一致**：稠密 45=41 已识别+4 显式未识别+0 静默；稀疏 34=33+1+0；影子两趟 43/44 全识别；diag_20261221 16 轨全 unknown——与 1510 落盘数字逐位一致 ✅
- **tentative_dropped（接线①）**：稠密 2 / 稀疏 3——与主线勘误口径（1510 复算）逐位一致 ✅
- **开关 1 墓碑**：稠密 1 笔（seq84，tile=None→"?"，被上家拿走）+ 稀疏 1 笔（seq40 白板，被上家拿走）= **2 笔**；打牌槽数不变（45/34）✅
- **⚠️ 与任务书验收线 B 的差异如实报**：任务书写"墓碑 4 笔（稠密 3+稀疏 claimed 1）"，其中"稠密 3"是 1510 的 absorbed_by_meld=3 口径（claimed 弃牌 1 + 副露组内轨迹 2）。任务书同段红线"meld_id 组不标——它们本来就不算打牌"与 4 笔预期**自相矛盾**：按"不标 meld"规则实现后稠密只有 claimed 弃牌 1 笔进墓碑（副露组 2 轨迹 seq91/92 被正确排除）。**实现的口径是对的（R3：副露成员不是打牌），4 笔预期按矛盾口径取了 absorbed 全集。数字不粉饰：实际 2 笔，差异原因在此。**

## 阶段③ 接线与测试

- 新测试 `tests/test_conservation_wiring_1600.py`（7 用例全过）：tentative_dropped 计数口径 2 例（含 predeal/confirmed 排除）、开关默认 0 断言、开关 0 字节级透传（json 逐字节）、墓碑形状+meld 排除+槽数不变、对账 sim 全对账、对账差异明细。
- 守卫适配（钉新基准不放宽）：`test_server_arch_guards.py` `_DEFAULT_OFF_HOOKS` 加 `MAHJONG_CLAIM_TOMBSTONE`；剥离逻辑从顶层 If 扩展为递归 prune（语义不变：剔除默认关钩子后其余语句仍与拆前逐字一致——墓碑注入点在 `_run` 内部过滤链需要 `_hist_out` 上下文，顶层剥离够不到）；`test_rt_arch_live_helpers.py` 过滤链窗口 2600→4200（墓碑块使 `res["table_history"]` 后移，顺序断言本身零改动且全绿——链顺序未被破坏）。
- flags.py 净增 1 开关（工作区中 `MAHJONG_KNOWN_SUPPLY_WIDE` 行是 RT 1600 轮在途改动，非本轮）。

## 阶段④ 红线守卫自查

- ✅ `MAHJONG_CLAIM_TOMBSTONE` 默认 0（flags.py 登记）
- ✅ 判定语义零改动：`_exclude_meldzone_ledger_rows`（live_correct.py 零 diff）、`_chain`、`history_rows` 函数体未动；墓碑只 append 显示行
- ✅ live 热路径除视图注入点外零触碰；fast 路径零触碰（墓碑块在 table_history 组装区，与 fast 分支无交集）
- ✅ 禁碰 origin 先验/重锚/hand 锚/LABEL_HINT/K1/K3：零触碰（tm_history 的 K1 改动为 RT 在途，非本轮）
- ✅ 禁读 cache_dyn_280_320.pkl（metrics 脚本 assert）；不跑真机；不写 corrections.db；零 git 写

## 阶段⑤ 门禁

- 全量 `pytest tests -q` = **1705 passed, 3 skipped, 0 failed**（1691 基线 + 本轮 7 新用例 + 主线在期间入库的 +7）。首跑出现 1 failed（test_project compile）为并行会话写半成品备份文件的竞态，单跑通过+复跑全量全绿确认与本轮改动无关。

report 落盘进入 ≥10 分钟稳定窗，等看门狗自动审阅。
