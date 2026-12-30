# DD R17（第十三轮）报告：真机归属影子终审（带 origin/hand 强锚）

日期：2026-12-29　角色：DD　仓库：`D:\ai\majiang_ai`

## 结论（一句话，给数字）
**真机归属链不通过、不能进 HUD**：真机 2 趟同段（60–100s）跨趟归属一致率仅 **0.353**（目标 ≥0.9），attrib 口径落定后改写率 **53%–63%**（目标≈0），owner_source 几乎全是纯轮转（turn/turn_recovered），最强锚 **hand（本家手牌减少）一次没触发**，且 **owner_locked 在两趟间不可复现（pass0 37%、pass1 0%）**。origin 数据真机上确有（origin_conf>0 占行 45–57%，比缓存强），但没被用来锁归属。→ 归属仍会"重新识别"。**未接任何生产代码。**

## 新建文件（只新增、无 git 写、未碰 TableMemory/live_server）
| 文件 | 用途 |
|---|---|
| `outputs/handoff_1360/DD/owner_shadow_1x.py` | 真机 runner（COORD --child 骨架：DD.lock 独占、subprocess+timeout、健康门；env 开 `MAHJONG_USER_TIER=intermediate`+`MAHJONG_OWNER_ENABLED=1`；从 `_tracks` 补 owner_locked） |
| `outputs/handoff_1360/DD/pass_00_owner.json` / `pass_01_owner.json` | 2 趟真机逐帧 owner 快照（seq/tile/owner/owner_source/owner_conf/owner_locked/origin_side/origin_conf/origin_ambiguous） |
| `outputs/handoff_1360/DD/owner_shadow_1x_analyze.py` + `owner_shadow_1x_analyze.json` | 按 seq 槽位分析（locked/attrib 双口径） |
| `outputs/handoff_1360/DD/owner_shadow_design.md` | 设计稿 v3（真机数字版，含 HUD 展示条件） |
| `outputs/handoff_1360/DD/report.md` | 本报告 |

## 阶段①　真机跑 2 趟
- 持 `DD.lock` 独占（跑前确认 `_cpu_slot` 空、无 RT/executor 1x；只有无关 CodeGeeX pythonw）；`subprocess.run` 每趟 timeout 420s；健康门 `n_frames<10 或 auto_error` 非零退出。
- 开归属：子进程 env `MAHJONG_USER_TIER=intermediate`（授予 PLAYER_OWNERSHIP）+ `MAHJONG_OWNER_ENABLED=1`；其余走生产 rel 预设 `flag_overrides`。
- 结果：pass0 76 帧/43 槽、pass1 81 帧/44 帧；device=CPU（Azure/CPUExecutionProvider，本机无 CUDA）。

## 阶段②　按 seq 槽位测
| 指标 | pass0 | pass1 |
|---|---:|---:|
| 落定率(locked) | 0.372 | **0.000** |
| 落定后改写率(locked) | 0.000 | — |
| 落定率(attrib) | 1.000 | 0.932 |
| **落定后改写率(attrib)** | **0.535** | **0.634** |
| owner_source(行) | turn716/turn_recov155/origin8/collision6/det36/meld_zone5 | turn791/origin27/collision18/det30 |
| **hand 锚** | **0** | **0** |
| origin_conf>0 占行 | 45% | 57% |
| settle_source(attrib) | turn38/origin3/turn_recov2 | turn34/origin7 |

## 阶段③　判定（跨趟 ≥0.9 且改写≈0 才进 HUD）
- **跨趟一致率(locked)：无法测**——pass1 owner_locked=0，两趟锁定集无交集 → 锁定态不可复现。
- **跨趟一致率(attrib)：0.353**（17 槽）→ **远低于 0.9，判负**。
- **落定后改写率**：attrib 53–63% → 非 0，判负。
- → **不进 HUD**。

## 阶段④　失败解剖（详见 owner_shadow_design.md v3）
- **无绝对锚**：owner_source 全 turn/turn_recovered，**hand 锚 0 触发** → 轮转相位随"这趟多/漏检一张"整体漂移 → 同 seq 两趟差一个玩家（实测 seq7 西风 我↔下家、seq8 2条 下家↔对家、seq26 西风 对家↔下家）。
- **origin 在场没被用来锁**：origin 只作弱来源（8/27 行），未进 owner_locked 判定，origin_side→玩家映射未接。
- **CPU 1x 非确定性**：turn_recovered 155 vs 0、locked 328 vs 0 → 链对帧时序极敏感。
- 修法优先级：①查 hand 锚为何 0 触发（手牌减少→我打的→钉相位，这是可复现前提）；②查 meld 是否喂进轮转（dist 无 meld_takeover）；③接 origin_side 作校验/初值；④之后才谈 HUD。HUD 展示条件 `owner_locked and owner_conf≥0.80 and not owner_unknown`（当前满足者极少 → 大面积灰显，是安全默认但说明锚点没修好）。

## 阶段⑤　测试与回归
- 复用 R16 纯函数（settle_info/aggregate/cross_phase/anatomy）+ 本轮 locked/attrib 双口径分析。
- 全量 `pytest tests/`：见下（含 R13/R14/R15/R16 单测，本轮无新增生产代码，回归应仍绿）。

## 红线自查
- 未读 `cache_dyn_280_320.pkl`（runner 无留出路径；只跑 60–100s）。
- 真机 1x 由主线本轮明确授权，持 `DD.lock` 独占、跑完释放（`_cpu_slot` 跑前确认空、跑后清理）；未碰 `_cpu_slot` 他人锁。
- 未改任何已跟踪文件；无 git 写；`TableMemory/live_server` 仅通过公开 API（create_glasses_session + auto worker + history_rows + 只读 `_tracks`/`_lock`）驱动，一行未改。
- 结论全给数字；负面如实（判负、不进 HUD）。
