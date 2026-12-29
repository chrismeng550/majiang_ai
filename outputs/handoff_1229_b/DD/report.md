# DD 交接报告 R13：reid 证据卫生收紧（R12 接入前排雷）

日期：2026-12-29　角色：辅助模型 DD　仓库：`D:\ai\majiang_ai`

## 结论（一句话）
**不建议接入 reid 证据卫生层（任何 H/T 组合）。** 它能拦下稀疏 89.5s 那一次误放（稀疏 PROD 的 P 回平、T1 转正），但**同一条规则在稠密误杀 7 次本来正当的 reid 释放，稠密 PROD 召回 −7.4pp（比 R12 和基线都差）**；而且**稀疏 PROD 的 R 下滑主要来自 R12 的 `conflict_flag` 释放（非 reid），卫生层只收紧 reid 碰不到，所以 R 无法转正**。核心问题：reid 池被邻牌旧错名污染，在**当前帧的因果可见量里没有任何特征**能把"被污染的稀疏长行"和"正当的稠密长行 reid 修复"分开。

## 新建文件（只新增、无任何 git 写、未碰 4 个执行模型 M 文件）
| 文件 | 用途 |
|---|---|
| `mahjong/ml_r13_evidence_hygiene_cand.py` | 卫生候选：`observe_frame`/`reid_hygiene_ok`/`filter_decisions`/`install_ml_r13_hygiene`（默认关，复用 R12 plan+apply，不改 R12 文件） |
| `tests/test_ml_r13_evidence_hygiene.py` | 15 个纯合成单测（全过） |
| `outputs/handoff_1229_b/DD/diag_evidence.py` + `ml_r13_evidence_audit.json` | 三族反证取证 |
| `outputs/handoff_1229_b/DD/eval_offline_ml_r13.py` + `ml_r13_offline.json` | RAW/PROD 双视图 A/B + 配对 |
| `outputs/handoff_1229_b/DD/report.md` | 本报告 |

## 一、取证（Phase 1，跑 R12 收紧默认，逐条释放决策在应用前分类）

| 缓存 | 释放总数 | reid_disagree | votes | refresh | conflict | det_streak | reid 是否全单族 |
|---|---:|---:|---:|---:|---:|---:|---|
| 稠密 | 14 | 9 | 2 | 0 | 5 | 4 | 是（9/9 reid-only，0 佐证） |
| 稀疏 | 7 | 1 | 1 | 0 | 5 | 1 | 是（1/1 reid-only） |

**reid 释放的 GT 正确性**（correct=该行本来正确=误放；wrong=正当；no_gt=该时刻该槽无 GT）：
- 稠密 reid 9 次：`no_gt 8 / wrong 1 / correct 0` → **稠密 reid 零误放**（都是正当或中性）。
- 稀疏 reid 1 次：`correct 1` → **就是那次误放**，其 hits 落在 **30–39 桶**（89.5s 型：hits=36 长行）。
- reid 反证时间跨度：稠密 8 次 0–3s + 1 次 12s+；稀疏 1 次 0–3s。→ 误放那次跨度短（0–3s），**新鲜度按 span 抓不到**，只有长行/连续性抓到。

**关键**：reid 释放 100% 是单族无佐证；但"长行 reid-only"这个特征在稠密（正当）和稀疏（误放）上**完全同形**（都 hits≥36、都 0–3s 跨度），无法区分。

## 二、验证（Phase 3，off / r12 / r13 卫生；seg 40–100；safe_lock=ml_r13_offline；两次自检 `r13_hy_off==r12` 均 True）

### 稠密 `cache_dyn_40_100_s3.pkl`
| 臂 | RAW P/R/T1 | PROD P/R/T1 | PROD churn | 双身份 | 释放 | veto | 配对 PROD vs off (dedup dP/dR/dT1) |
|---|---|---|---|---:|---:|---:|---|
| off | .7403/.8196/.9404 | .8631/.8287/.9644 | 71/34/37 | 454 | 0 | 0 | — |
| r12 | .7597/.841/.9516 | **.8851**/.8012/.9704 | 70/25/34 | 423 | 14 | 0 | +2.2/−2.9/+0.25 |
| r13(任意 H/T) | .7688/.8135/.95 | .8552/.7584/.9612 | 80/23/28 | 355 | 9 | 7 | **−0.79/−7.4/−0.67** |

### 稀疏 `cache_dyn_1229 稀疏 cache_dyn_40_100.pkl`
| 臂 | RAW P/R/T1 | PROD P/R/T1 | PROD churn | 双身份 | 释放 | veto | 配对 PROD vs off (dedup) |
|---|---|---|---|---:|---:|---:|---|
| off | .6246/.6514/.8694 | .7726/.6544/.8954 | 39/22/11 | 117 | 0 | 0 | — |
| r12 | .6391/.6606/.871 | .7632/.6208/.8943 | 39/16/17 | 123 | 7 | 0 | −0.58/−3.22/−0.07 |
| r13(任意 H/T) | .6221/.6544/.8629 | .7689/.6208/.9062 | 40/17/21 | 130 | 6 | 1 | **−0.01/−3.22/+1.12** |

**卫生层对 R12 的边际（配对 vs r12，PROD）**：
- 稠密：dP −2.99 / dR −4.5 / dT1 −0.92（**全面变差**，误杀正当 reid 释放）。
- 稀疏：dP +0.57 / dR 0.0 / dT1 +1.19（**P/T1 回正，R 不动**）。

**卫生信号（哪条规则开火）**：稠密 `long_row 4 / continuous 2 / stale 1`；H=999（关长行）时 `continuous 6 / stale 1` 仍 veto 7；稀疏 `long_row 1`（H=999 时改由 continuous 抓到）。→ 三条规则抓的是同一批，**没有一条能选择性只拦稀疏误放、放过稠密正当**。

## 三、回答主线的问题："叠卫生层后 PROD 稀疏段能否转正？"
- **P**：基本回平（vs off dedup −0.01、raw −0.37）——不再像 R12 那样明显掉。
- **T1**：**转正**（vs off +1.12）。
- **R**：**没转正**（vs off −3.22），因为稀疏 R 下滑主要来自 R12 的 `conflict_flag×5` 释放（非 reid），卫生层只收紧 reid，碰不到。
- **代价**：稠密 PROD 全面恶化（R −7.4，比 R12 更差）。
→ 净结论：**不能靠卫生层把 R12 的稀疏 PROD 救活**，且会砸了稠密。

## 四、给主线的替代方向（不重复已证伪）
1. **根因在 reid 池的源头，不在释放门**：邻牌 9.9s 前的错名混进 `track.reid_votes` 且无时间戳。真正的修法是给 reid 票池加**时间衰减/近期窗口**（在 `tm_stale.py`/`tm_labels.py::_maybe_reid` 写票处，`reid_votes` 记录每票时刻、只累计近 T_s 的票），而不是在账本释放端猜。这是生产 reid 票池本身的改造，需主线定夺。
2. 若想立刻用 R12 又避开 89.5s 型：审计显示 reid 释放**全是单族无佐证**，可考虑 **R12 只挂 `votes_disagree`+`conflict∧self_agree`、彻底关掉 reid 单族解锁**（比卫生层更简单、无 H/T 调参）。但需先量化稠密会损失多少正当 reid 修复（本轮审计：稠密 9 次 reid 里 1 次明确正当、8 次 no_gt）。
3. 卫生层本身**不建议接入**；`install_ml_r13_hygiene(r12_enabled=True, hygiene_enabled=False)` 与 R12 逐位一致，可作为 R12 的等价封装留档，但不带来收益。

## 五、红线自查
- 未读 `cache_dyn_280_320.pkl`（两脚本对缓存名有 `280_320` 断言）。
- 未跑 1x/ONNX/视频/LiveServer；未创建/占用 `_cpu_slot` 锁（CPU 槽归执行模型 RT）；仅用 `safe_lock("ml_r13_*", 3600)` 软互斥、跑完自动释放。
- 评测输入 = 生产 `_observe` 真实可见的 `history_rows()` + 进入 update 的检测行（cls 已按 `_box_in_known` 剥离），未偷看未剥离原始行（R8 翻车点）。
- 无任何 git 写操作；未修改任何已跟踪文件；工作区 4 个 `M`（`live_server/tm_transfer/tm_init/locked_label_audit`）属执行模型在途改动，全程只读未碰。
- 单测 15 passed；所有数字实跑，负面结果如实记录。
- 注：本轮执行模型正在跑全量 pytest（2 个 python.exe），离线 pkl 是确定性计算不受影响；两次自检逐位一致亦证明进程内代码状态稳定。

## 六、复跑
```
.venv/Scripts/python.exe -X utf8 -m pytest -q tests/test_ml_r13_evidence_hygiene.py --basetemp=<临时> -p no:cacheprovider
.venv/Scripts/python.exe -X utf8 outputs/handoff_1229_b/DD/diag_evidence.py
.venv/Scripts/python.exe -X utf8 outputs/handoff_1229_b/DD/eval_offline_ml_r13.py
```
