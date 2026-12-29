# DD 交接报告 R14：reid 票池时间卫生（改票池构成，不改释放门/不改 label）

日期：2026-12-29　角色：辅助模型 DD　仓库：`D:\ai\majiang_ai`

## 结论（一句话）
**有条件建议上真机三臂验证「纯时间窗」票池卫生（`reid_window_s≈5`、`clear_on_rebind_jump=False`）**：离线生产口径（严格锁 + white_fix + R12 reid on）下，它让**稠密 PROD +8.35/+10.61/+9.66（fixed/broken 39/6）、稀疏 PROD +0.68/+0.96/+1.27（fb 3/0）全正**，严格锁保证零改名——与 R13（释放端收紧砸稠密）相反。**但必须先真机确认，不能仅凭离线接入**（见"风险"）。**换绑清票规则实测砸稠密（PROD −1.8pp），默认关。**

## 新建文件（只新增、无 git 写、未碰执行模型 M 文件）
| 文件 | 用途 |
|---|---|
| `mahjong/ml_r14_reid_pool_hygiene_cand.py` | 纯函数 + 实例包装：`windowed_reid_votes`/`update_reid_log`/`seed_log`/`jump_tiles`/`install_ml_r14_reid_pool_hygiene`（默认关，enabled=False 严格空操作） |
| `tests/test_ml_r14_reid_pool_hygiene.py` | 13 个纯合成单测（全过） |
| `outputs/handoff_1230/DD/audit_reid_pool.py` + `reid_pool_audit.json` | 票池构成审计 |
| `outputs/handoff_1230/DD/eval_offline_ml_r14.py` + `ml_r14_offline.json` | RAW/PROD 双视图 A/B |
| `outputs/handoff_1230/DD/probe_window_only.py` | 隔离"纯时间窗 vs 换绑清票"探针 |
| `outputs/handoff_1230/DD/report.md` | 本报告 |

## 一、取证（严格锁 + white_fix + R12 reid on，逐帧观察票账本）
- **稠密 18 次 reid 释放、稀疏 3 次，误放（GT==旧牌名）全部为 0**。→ **ML 报告里的 89.5s 误放发生在无严格锁的离线口径；在主线真机要跑的严格锁口径下不复现**（严格锁 `_frozen_reid` 冻结改名路径）。
- 通道归因受限：18 次里 15 次的"异名 top 票龄"在我的影子账本里为 unknown（严格锁下 `_frozen_reid` 会在触发时清空 reid_votes，我的前后差分逻辑对"清后又涨"的票首现时刻追不全）。可测到的 3 次里 2 次伴随换绑大跳（transfer/rebind 通道）。
- 结论：**reid 票池无时间衰减**是结构性隐患（陈旧/换绑继承的错名会占 top1），但在生产严格锁口径下它当前造成的**可见误放为 0**；窗口卫生的收益主要来自**降低 reid 驱动的错放/闪烁/双身份**，而非排某一颗已复现的雷。

## 二、候选设计
- 每帧 update 后，对每条非保护轨迹维护 reid 票的"时间账本"（对比生产 reid_votes 前后快照记录每笔增量时刻），把 `reid_votes` 重写为**只累计近 `reid_window_s` 秒的票**（只收缩、不新增，取 `min(生产值, 窗口和)`）。
- 可选 `clear_on_rebind_jump`：box 相对上一帧跳 > `jump_tiles` 牌宽时清空继承票池——**实测有害，默认关**。
- 严格锁下 `_maybe_reid` 已被 `_frozen_reid` 替换（`river_ledger.py:56-63`），reid 票池**不改 label** → 本候选只影响喂给 R12 的 `reid_candidates`，天然零改名。
- `enabled=False`（`MAHJONG_REID_POOL_HYGIENE=0`）严格空操作，与现状逐位一致（单测 `test_disabled_is_noop`/`test_off_matches_production`）。绝不写死牌名/帧号/tid/坐标。

## 三、验证（臂：off / r12 / r12+r14(T)；严格锁+white_fix；safe_lock=ml_r14_eval；errors=0；两次跑读数一致）

### 稠密 `cache_dyn_40_100_s3.pkl`
| 臂 | RAW P/R/T1 | PROD P/R/T1 | PROD churn | 双身份 | vs r12 PROD(dP/dR/dT1) | fb PROD |
|---|---|---|---|---:|---|---|
| off | .3053/.3333/.3921 | .3553/.3303/.4075 | 71/12/40 | 379 | — | — |
| r12 | .5857/.6269/.7374 | .6633/.6024/.749 | 67/19/50 | 331 | — | — |
| **r14_T5(jump off)** | .6504/.6942/.8165 | **.7468/.7034/.8456** | 65/20/42 | 329 | **+8.35/+10.61/+9.66** | **39/6** |
| r14_T8(jump off) | .5812/.6239/.7312 | .6612/.6147/.7472 | 69/23/40 | 341 | −0.21/+1.29/−0.18 | 10/6 |
| r14_T5(jump **on**) | — | — | — | — | **−1.8/−1.93/−1.15** | — |

### 稀疏 `cache_dyn_40_100.pkl`
| 臂 | RAW P/R/T1 | PROD P/R/T1 | PROD churn | vs r12 PROD | fb PROD |
|---|---|---|---|---|---|
| r12 | .4671/.4771/.6265 | .5683/.4709/.6498 | 29/7/19 | — | — |
| **r14_T3/T5/T8(jump off)** | .4702/.4832/.6345 | **.5751/.4801/.6624** | 30/8/18 | **+0.68/+0.96/+1.27** | **3/0** |

**关键对比**：T3==T5（窗口 3 与 5 结果一致）→ 效果由"剪掉陈旧票"主导；换绑清票 ON 时稠密 −1.8（误杀正当 reid），OFF 时稠密 +8.35 → **必须关换绑清票**。

## 四、回答主线的问题
- **"稀疏 PROD 能否转正"**：能。窗口卫生让稀疏 PROD 的 P/R/T1 三项相对 r12 全正（+0.68/+0.96/+1.27，fb 3/0 零新错）。
- **稠密**：不但不降，反而大涨（+8.35/+10.61/+9.66）——与 R13 释放端收紧（砸稠密 −7.4）方向相反，因为这次是"改票池构成"而非"加释放门"。

## 五、接入前必须排的风险（诚实）
1. **离线/真机背离**：真机 ab_r12 证明 reid 族整体是正贡献（关整族 dP −6.17）。本候选稠密 prune 了 69–71 条轨迹的陈旧 reid 票，**部分等价于削弱 reid 族**——离线（fast=False、每帧全量 cls）能 +8，真机（有 fast 帧、跳分类）未必同向。**必须真机跑 `rel_r12` vs `rel_r12+票池卫生` 三臂确认，不能仅凭离线接入。**
2. **89.5s 那颗雷在严格锁下不复现**（审计 0 误放）→ 主线应先确认真机 rel_r12 是否真有该型误放；若无，票池卫生的收益主要来自降 reid-churn，仍值得验但优先级重估。
3. 建议真机扫 `reid_window_s∈{3,5}`（离线 T8 收益衰减，别用大窗），`clear_on_rebind_jump=0` 固定关。

## 六、红线自查
- 未读 `cache_dyn_280_320.pkl`（三脚本均有 `280_320` 断言）。
- 未跑 1x/ONNX/视频/LiveServer；未占 `_cpu_slot`；仅 `safe_lock("ml_r14_*", 3600)` 软互斥、跑完自动释放。
- 评测输入 = 生产 `_observe` 真实可见行（严格锁 + `_white_fixture_reject` + cls 按 `_box_in_known` 剥离），未偷看未剥离原始行。
- 无 git 写；未改任何已跟踪文件（工作区执行模型 M 文件全程只读未碰）。
- 单测 13 passed；候选默认 `MAHJONG_REID_POOL_HYGIENE=0` 关，生产不接入。

## 七、复跑
```
.venv/Scripts/python.exe -X utf8 -m pytest -q tests/test_ml_r14_reid_pool_hygiene.py --basetemp=<临时> -p no:cacheprovider
.venv/Scripts/python.exe -X utf8 outputs/handoff_1230/DD/audit_reid_pool.py
.venv/Scripts/python.exe -X utf8 outputs/handoff_1230/DD/eval_offline_ml_r14.py
.venv/Scripts/python.exe -X utf8 outputs/handoff_1230/DD/probe_window_only.py
```
