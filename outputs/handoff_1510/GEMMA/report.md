# GEMMA 1510 轮报告——归属守恒账本审计（静默丢失定量 + 差距清单，只读）

**结论：静默丢失 0 笔 / 守恒差 0.0%（离线重放口径：稠密 45 槽=41 已识别+4 显式未识别、稀疏 34 槽=33+1；R5 重复 0）——确认轨迹内账是平的；但三个真实缺口如实报：① Tentative 一闪轨迹不进分母无标记（分母口径缺口）；② 副露 from_player 缺失 2/3 组（稀疏缓存）且 1 例打出者归属可疑；③ 生产默认 BASIC 档归属模块整段关闭，"未识别"在默认档是静默的（真机 diag 渠道 16/16 owner=unknown 实证）——账平的前提是 ownership 会话 + 确认轨迹分母，全量守恒要到接线轮补 Tentative 分母与默认档显式未识别后才有意义。**

- 开工 HEAD：`bd94b40`（任务书所在提交）→ 落盘时主线已进 `6ee7d26`（RT 1500 K1 接线派单），零冲突。
- 交接目录：`outputs/handoff_1510/GEMMA/`（5 文件：report.md、ledger_archaeology.md、conservation_metrics.py、conservation_metrics.json、conservation_audit.py）
- 门禁：全量 `pytest tests -q` = **1691 passed, 3 skipped, 0 failed**。基线数字说明：任务书写 1682，但主线 r26 已入库 RT 1500 K3 探针（fce713b +9 用例），本轮零改动、1691=最新基线原样全绿（工作区在途的 RT K1 接线改动未动 tests，与本轮零交集）。

## 五阶段要点

1. **考古（ledger_archaeology.md）**：打牌记账状态机齐全——owner_unknown **已是显式标记**（tm_state.py:106-108，summary :250 有计数）、decided 四路径、owner_confidence 统一口径（diagnostics.py:95-122）；副露账**已有 from_player/from_tile 保账**（tm_melds.py:505-511）但只认 ming_gang（:411-413，暗杠/加杠实时不识别）；DeadLedger 是真账本（只增不减、CLAIMED_MELD 保行）但与 TableMemory **无 id 关联两本账无法对**；实时自动判定**不写** GameDocument（只有用户手记 live_routes_post_events.py:113）——实时账与结算账结构性对不上。
2. **定量（conservation_metrics.py/json）**：离线重放（DD 1390 同款回放框架，ownership=True）→ 表格见 ledger_archaeology §7。守恒率 100%、归属识别率 97.1%/97.8%（分母=确认轨迹槽位）。**口径边界如实报**：好段数据 + 确认轨迹分母 + ownership 强开——三个有利条件都在，生产默认档达不到。
3. **差距清单（R1–R5）**：R1 部分满足（缺口=Tentative 分母+默认档静默+实时→结算账不通）；R2 账本层满足/视图层缺（HUD 看不到"被碰走"墓碑）；R3 满足（副露组不进牌河链，无 3 张算 3 张的代码路径）；R4 部分满足（an_gang/bu_gang 不识别、from_player 缺失）；R5 满足（重复 0）。每条带最小接线建议+开关默认 0+回归口径（§5 表）。
4. **用户三场景直答**：a) 我打 1 条被碰走——账在（claimed_by+from_player），牌河视图丢了；b) 碰不算 3 张——不算，唯一错算风险是牌河 3 张散牌被误判成碰（meld_visual 路径，tm_melds.py:447-455 有保护但依赖 meld_zone_lookup 非空）；c) 暗杠不算打牌——对，但暗杠现在**完全无账**（既非打牌也非副露，R4 违例的静默形态）。
5. **审计骨架（conservation_audit.py）**：三形态输入（slots/影子 pass/diag jsonl）自动识别，输出守恒率/识别率/副露归属三指标+不平账明细；已在 diag jsonl 与影子 pass 上冒烟通过（16 槽 owner 全 unknown 如实输出、43 槽全识别如实输出）。

## 红线自查

- ✅ 禁 git 写 ✅ 禁改 mahjong/ 与 tests/（零改动）✅ 禁读 cache_dyn_280_320.pkl（脚本 assert + P1 lib 双保险）✅ 不跑真机 ✅ 不写 corrections.db ✅ 数字不粉饰（from_player 缺失、真机渠道打架、口径边界全列出）✅ 已知 flaky 未误报（本轮 0 failed）

report 落盘进入 ≥10 分钟稳定窗，等看门狗自动审阅。
