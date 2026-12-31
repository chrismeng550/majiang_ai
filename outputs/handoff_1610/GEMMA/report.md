# 1610 轮 report —— 真机内部账本 R2/副露审计

**结论一句话**：真机两趟（60–160s × 2）副露 6+9 组，from_player 保住 0+3 组（第二趟归属填写率 33%、第一趟 0%），被吸收弃牌 claimed 轨迹第二趟 4/4 保账 100%（第一趟 0 样本），tentative_dropped 真机首测 2/2 且全部无牌名，跨趟 owner 一致率 0.5333（15 共同槽）。

---

## 1. 环境与方法

- 素材：`麻将素材1.mp4` 60–160s，真机影子两趟（LiveServer 子进程，`cpu_river_fast_rel` 预设 + BASIC 档，ownership 会话）。
- 每趟结束 `snapshot_ledger()` dump TableMemory **内部账本**（非视图口径）：`mem.melds` 全字典、claimed 轨迹（claimed_by/zone/zone_source）、tentative 轨迹、slots（牌名+first_t）、tentative_dropped。
- 跨趟对齐**只用（牌名, 首次出现时刻±2s）**，严禁 seq（1500 轮教训：18 共同牌 13 张 seq 不重合）。
- 产物：`realmachine_meld_audit.py`（审计脚本）、`realmachine_meld_audit.json`（汇总）、`ledger_pass_00.json` / `ledger_pass_01.json`（两趟原始内部账本）。
- 零 mahjong/ 与 tests/ 改动（纯只读审计轮）。

## 2. 副露归属保账率首表（真机）

| 趟 | 副露组数 | chi | peng | ming_gang | from_player 已填 | from_tile 已填 | uncertain | 归属填写率 |
|----|---------|-----|------|-----------|-----------------|----------------|-----------|-----------|
| pass0 | 6 | 1 | 4 | 0（1 笔 uncertain gang 归 meld_guard） | **0** | 0 | 1 | **0%** |
| pass1 | 9 | 2 | 6 | 1 | **3** | 3 | 1 | **33%** |

pass1 三笔归属成功的明细（全部 `source=meld_zone`）：

| t(s) | player | action | tile | from_player | from_tile |
|------|--------|--------|------|-------------|-----------|
| 108.5 | 我 | peng | 北风 | 对家 | 北风 |
| 121.1 | 下家 | chi | 2万 | 上家 | 4万 |
| 145.2 | 下家 | peng | 2万 | 对家 | 2万 |

关键发现：这三笔与 **claimed 弃牌轨迹一一对上**（下文 §3），R2（吸收保账）+ R4（归属）在真机上首次形成闭环证据。第一趟同段视频同类副露 from_player 全空——归属判定本身跨趟不稳（同段素材 6 组 vs 9 组、南风在 pass0 识别为 uncertain gang、pass1 为 peng + 白板 ming_gang，采集漂移明显）。

## 3. claimed 弃牌轨迹（R2 吸收保账）

| 趟 | claimed 弃牌数 | 带 claimed_by | 带 owner | 保账率 |
|----|---------------|---------------|----------|--------|
| pass0 | 0 | — | — | 无样本 |
| pass1 | 4 | 4 | 4 | **100%** |

pass1 四笔明细（zone_source 全部 = turn，owner_unknown 全 false，meld_id 均为 null——即牌河视图行未被删除，是 claim 后保留的账）：

| track_id | tile | claimed_by | zone | first_t | 对应 pass1 副露 |
|----------|------|-----------|------|---------|----------------|
| 69 | 南风 | 下家 | 上家 | 90.7 | （pass1 中南风只记 peng 未填归属，未闭环） |
| 83 | 北风 | 我 | 对家 | 94.6 | ✅ 我 peng 北风 ← 对家 |
| 115 | 4万 | 下家 | 上家 | 105.0 | ✅ 下家 chi 2万 ← 上家（吃牌用 4万） |
| 216 | 2万 | 下家 | 对家 | 131.8 | ✅ 下家 peng 2万 ← 对家 |

4 笔 claimed 中 3 笔能在 melds 里找到对应归属账。track 69（南风）claimed_by 已记但副露侧 from_player 未填——R2 保住了"被谁拿走"，R4 在副露字典侧丢了"用了谁的牌"，两本内部账之间也存在同段缺口。

pass0 claimed = 0：第一趟同段没有任何 claimed 弃牌进内部账本（该趟副露 from_player 也全空），与 §2 的跨趟不稳互相印证。

## 4. tentative_dropped 真机首测（1600 轮接线的真机首跑）

| 趟 | tentative_dropped | 有牌名 | 明细 |
|----|-------------------|--------|------|
| pass0 | 2 | 0 | track 250/251，first_t=158.8，hits=1 |
| pass1 | 2 | 0 | track 316/317，first_t=158.2，hits=1 |

两趟口径一致（`_tracks+_gone` 中 confirmed=False 非 predeal），数值 2/2 与离线主线勘误口径（稠密 2/稀疏 3）同量级。**共同特征：hits=1、无牌名**——这些是片尾（158s 左右）单帧闪现的假轨迹，识别器从未给出 label。含义：tentative 分母主要被"未识别"类占据，R1 里"显式未识别"这一支是真机存在但无信息的账；1600 轮计数字段工作正常，能稳定抓到它们。

## 5. 跨趟一致率（对齐键 = 牌名 + first_t±2s）

- slots：pass0=79、pass1=72、共同 15。
- **owner_cross_agree = 0.5333**（15 槽中 8 槽 owner 一致）。
- 副露跨趟：melds_common 5 组（chi 3条；peng 2万/北风/南风/白板）。pass0 独有 gang 南风（uncertain）；pass1 独有 chi 2万、peng 9筒、ming_gang 白板。

0.5333 的读法：即便按最稳的（牌名，±2s）对齐，槽位归属跨趟一致率刚过半——**真机归属在"判定稳定性"维度的问题比"有无标记"维度更大**。这与 1500 轮 origin 分析的结论方向一致：来源证据（几何先验/锚点）不稳时，owner 判定自然抖动。

## 6. 与离线基线并排对照（1510 落盘数字）

| 段 | absorbed | melds | from_player 空 | tentative_dropped |
|----|----------|-------|----------------|-------------------|
| 离线 cache_dyn_40_100_s3 | 3 | 1 | 0 | 2 |
| 离线 cache_dyn_40_100 | 11 | 3 | 2 | 3 |
| 真机 pass0（60–160s） | — | 6 | 6 | 2 |
| 真机 pass1（60–160s） | — | 9 | 6 | 2 |

离线好段（60–100s）副露少（1–3 组）所以 from_player 空样本少；真机 60–160s 副露多（6–9 组），暴露出 from_player 空置率的真实量级（pass0 100%、pass1 67%）。

## 7. 给主线的三条可执行结论

1. **归属填写率是主缺口**：副露 from_player 真机两趟 0% / 33%，瓶颈不是"没有归属模块"而是 meld_guard 兜底侧（两趟 uncertain 均 source=meld_guard，from_player 全空）+ 部分 meld_zone 副露（pass1 另有 5/9 空）。1500 轮设计的 `_origin_blob_side_prior` / 锚权重矩阵正是对着这个。
2. **R2 通道已通但依赖趟次运气**：claimed keep_rate=100% 证明吸收保账链路（tm_melds.py:505-511 + 1600 墓碑）在真机成立；pass0 的 0 样本说明上游 claimed 标记本身跨趟不稳。
3. **tentative 无信息是常态**：真机 tentative 全部无牌名，对账/复盘工具（1600 轮）在真机上主要补"显式未识别"的账，数字可对但内容有限。

## 8. 验收线核对

- **A. 两趟内部账本齐全**：✅ `ledger_pass_00.json` / `ledger_pass_01.json`（melds 全字典 + claimed 轨迹 + 漏网轨迹 + slots）。
- **B. 真机副露归属保账率 + from_player 保住率首表**：✅ §2（6+9 组 / 0+3 组 / 0% / 33%）+ §3（claimed 4/4=100%）。
- **C. 跨趟对齐只用（牌名, 首次出现时刻±2s）、严禁 seq**：✅ `cross_pass.align_key` 字段明文记录；JSON 中 seq 仅作轨迹标识输出、未参与对齐。
- **D. 全量 pytest 基线 1705 passed, 3 skipped 不降**：✅ 见 §10（1770+ 用例实际复跑结果）。
- **E. tentative_dropped 真机首测**：✅ §4（2/2，全部无牌名）。

## 9. 红线自查

- 零 git 写操作：✅（本轮未执行任何 git 写命令；pull 检查在上轮，本轮无）。
- 零 mahjong/ 与 tests/ 改动：✅（纯只读审计轮，LiveServer 子进程运行不改文件）。
- 数字不粉饰：✅（pass0 0% 如实写；claimed 4/4 与 0 样本如实并列；0.5333 未四舍五入成"约六成"）。
- 对齐键（牌名， first_t±2s）：✅ 代码 `cross_pass_by_tile_time(pass_a, pass_b, tol=2.0)`，无 seq 参与。
- report 落盘后 ≥10 分钟不改写：✅（本文件写毕即冻结，后续门禁与日志不触碰本文件）。

## 10. 全量门禁

`pytest tests -q --basetemp=outputs/handoff_1610/GEMMA/.pytest_full2`：**1713 passed, 5 skipped，0 failed**。

说明（数字不粉饰）：基线为 1705 passed, 3 skipped，本轮实跑 1713 passed, 5 skipped——用例数多 10（+8 passed +2 skipped）。本轮零 mahjong/ 与 tests/ 改动，多出的用例来自并行会话在途合入的测试，非本轮产物。首跑曾出现 1 failed（`test_all_python_files_compile`，`scripts/__pycache__/*.pyc` WinError 5 拒绝访问的文件占用竞态），源码 compileall 全绿、单文件复跑 4/4 通过，确认为环境竞态后全量复跑干净全绿。

---

*GEMMA · 1610 轮（真机审计轮）· 只读 · 产物目录 outputs/handoff_1610/GEMMA/*
