# f7462bb 追认正式第三基线——无报告交付范围清单（新1 第六轮，追认准备）

- **追认对象**：commit `f7462bb`（分支 `baseline/new1-frozen-1740`，包 SHA256 前缀 `d88136d5d324`，干净 HEAD 计数=工作区计数=1783 passed 全绿）
- **性质**：第三基线冻结时点（17:21）含四项"tests 同步全绿闸门"放行的交付，其中部分当时报告未出/未入库。本清单按"代码态→报告态"逐项对账，供大脑追认签署。

## 逐项对账

| # | 交付 | commit | 报告状态 | 追认范围 |
|---|---|---|---|---|
| 1 | DD 1740 账本增强 | `cad1073` | ✅ DD_1652（1740 主报告）+ DD_1712（1740-R2 返工：flags 更正+OBS 字节证据+新2 冻结版兼容+1783 归属更正） | tm_melds（claimed_tiles/gang 纳入/observational 视图）+ 守卫适配 + MAHJONG_MELD_LEDGER_OBS 登记 |
| 2 | DS R3 收尾 | `a8df729` | ✅ DS_1545（R3 主报告） | 缺口 C/D/E + _hint_feed 接线 + TILE_CHECK（第 13 键）+ strict 重钉 |
| 3 | **Qwen 1810 v2 影子** | `61aea27` | 🔴 **无 Qwen 报告**；**DS R4（DS_1640）已宣告"接管 Qwen owner 求解影子 v2"——HANDOVER_TO_DS 移交闭环成立** | event_shadow.py/event_shadow_hook.py v2 + 28 用例（全绿）+ 默认关字节等价 BYTE_IDENTICAL_FLAG_OFF_EQUIVALENT + smoke V2 OK + 冻结快照 SHA（3ca7908/aacf6298/3123bf3e，包 9e939b54c81e） |
| 4 | 新2 R3 | `3602829` | ✅ 新2_1555（A 级候选生成器影子接线+gang_source 联调+F8 真机采集准备） | gang_candidate 更新 + F8 捕获计划 + 集成样例 |
| 5 | RT 数据链 | `67e7c07`/`0bfa982` | ✅ RT_1539（R2 后续）/1642（R4 dense FAIL 如实）/1711（R5 探针修复） | beat/dense 探针数据 + s5 artifact 修复 |
| 6 | 新3 1635/1700 | `cad1073`（index 残留混入，已核对） | ✅ 两报告齐 | 用户首跑记录（gt_checked_60-160_gt_v1 命名合规）+ selfcheck 升级 |
| 7 | GEMMA 补段 | （第五轮产物 commit） | ✅ GEMMA_1535/1625/1715/1830 | 360–460 补段采集执行 + 时钟坑文档 + gt_v3 扩段 |
| 8 | DS R4/R5 | （第五轮产物 commit） | ✅ DS_1640（R4：接管影子 v2+五判据首翻+A7 臂）/DS_1715（R5：dense 追拍历史化修复+145-160 判据补段+confirmed_rows 方案甲） | PLAY_DENSE_GAPS 历史化（第六轮复跑 aux_reads=14 非零实证） |
| 9 | flags 两行汇总 | `e943e2f` | ✅ 第五/六轮报告 | TILE_CHECK（DS）+ MELD_LEDGER_OBS（DD） |

## 追认结论建议

1. **唯一缺口 = #3 Qwen v2 无报告**：移交闭环（DS R4 接管）已在报告层面成立，**建议大脑按"DS R4 接管即追认"签署**，Qwen 补报告降级为归档义务（快照 SHA 已冻结可回溯）。
2. 其余 8 项报告齐备，无追认障碍。
3. 追认后 f7462bb 即为正式第三基线，各线报数口径=1783（缓存两枚在位）+增量。

## 第六轮增量补充事实（影响追认上下文）

- flags 复算终态：**registered=133 / consumed=154 / exempt(参数 22,legacy 0,placeholder 0,reserved 1) / violations=0 / zombies=0**（脚本 v2 exit 0，`re_flags_v2_final.json`）；EVAL×2 占位键已删、6 历史开关已补登记（`re_flags_r6_eval_del_6reg.patch`）。
- flaky 根治：`_norm` ensure_ascii=False 修复落地（双向 basetemp 验证：中文由必挂转 passed；全量 1784 passed 中文 basetemp 确认）。
- dense 修复实证：`PLAY_DENSE_GAPS=(-0.6,-0.3)` 历史化落地（DS R5），判定层复跑 `dense_triggered=6 / aux_reads_total=14 非零`（R4 的 FAIL 已被生产修复翻转）；beat 探针 s5 落行非零复测被 GEMMA ext_460 采集的合法 MAIN.lock 阻塞，待锁释放补测。

*清单：新1 第六轮 · 2027-01-01 18:40 · 基线 f7462bb*
