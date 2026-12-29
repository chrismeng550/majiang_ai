# ML R12：陈旧错名行释放 + 新检测替换（2026-12-29）

## 0. 结论先行

**建议接入（以收紧门默认关开关的形式，交主线接线 + 协调者 CPU 1x 复验）；不建议直接默认开。**

- 收紧门候选在**稠密 v5 族基线上四指标全正且三 churn 全降**：配对 dP **+7.07 / dR +8.36 / dTop1 +5.49 / dPosR +3.53pp**，
  `removed_events` 65→57、`renamed_at_pos` 45→32、`order_inversions` 92→83（ML 系列首次），
  fixed/broken = **28/2**，7 次释放零 GT 错放，掉出-重入 17→16 不升反降。
- 稀疏段准确率三项亦正（dP +1.48 / dR +1.93 / dTop1 +1.44，fixed/broken 11/5），但 **89.5s 一次误放长行
  引起链式劣化**（churn removed 25→32、inv 19→29、重入 11→17），如实记为不利事实。
- 宽松形态（允许纯 det_streak 解锁）**明确判负留档**：稠密 R −12.5pp、124 次释放 70 次 GT 错放——
  复现了 R11「方向不辨」的老坑，门禁不可去掉。

## 1. 任务与边界

针对 R8 取证「GT 位置有正确检测但旧行错位」桶（稠密 10 / 稀疏 37 例）：设计账本层
**释放（退役）+ 替换（接手）**纯函数，消「同一张牌双身份/错名行挂着不放」，与已证伪路线的区分：

| 已证伪 | R12 的区分 |
|---|---|
| R7 共位独占（绑定阶段抑制） | 完全不碰关联/绑定；只做账本层释放+替换 |
| R8 连续高置信改名替换 | **绝不改任何既有轨迹 label**；替换=旧身份退役+新身份接手（本帧检测/新行） |
| R11 ghost_stale 硬隐藏（可复活） | 退役= `removed+retracted` 进 `_gone`，`_history` 两通道均排除 retracted → **不可复活、无消失重现** |
| 全局牌名打分 / 视图挪框并框隐藏 | 均不采用；判定只用通用物理/统计量 |

吸取 R8 收口教训：候选输入只有**生产该帧可见**的 `history_rows()`、进入 `update` 的检测行、
轨迹自身状态（votes/refresh_*/reid_*/conflict/hits）——无 cls_skipped 偷证据、无 GT、无未来帧。

## 2. 机制（`mahjong/ml_r12_stale_release_cand.py`）

### 2.1 判定证据分层（全部通用统计量）
- **强内部反证**（解锁替换，本帧接续检测置信 ≥0.85 即可）：
  - `votes_disagree`：票池 top1≠label 且占比 ≥0.75（诊断显示零错放的证据类）；
  - `reid_disagree`：移动复核候选 top1≠label 且占比 ≥0.75 且 reid_hits≥2；
  - `refresh_disagree`：`refresh_streak≥2` 且 `refresh_tile≠label`（生产稳定错名刷新累加器，
    正是 R8 主桶「冲突记录挡住强刷新」被挡住的那份证据）。
- **组合反证**：`conflict_flag` ∧ 行龄 `hits≥6` ∧ 本帧同槽异名检测 conf≥0.90 ∧ **旧行位置本帧没有
  支持自身牌名的检测（self_agree 门，诊断迭代的关键产物）**。
- **弱反证**：纯 `det_streak`（同槽异名检测连续 ≥2 帧）——**在收紧门（默认）下不再单独解锁**；
  留档数据：允许它单独解锁时稠密 124 次释放 70 次错放（61/70 来自该证据类），因为「相邻真牌
  贴框/摆放过渡」与「错位替换」在纯几何上不可分（这正是 R11 的死因），唯一可靠判别是
  旧行**自身**的内部反证。
- 槽位几何：中心距按较小框宽归一 ≤0.55 + 尺寸比 ∈[0.6,1.6]，**完全不使用重叠/IoU**
  （相邻真牌天然 IoU 0.3~0.6，单测有守卫用例）；牌名/坐标/时刻零硬编码。

### 2.2 保护名单（绝对不释放、不被吞并）
`user_fixed / event_frozen / mark_key / claimed / meld_id / predeal / hidden / retracted /
pending_association / 未确认 / ev_hand / label_source=="hand"`——轨迹对象与行字典双谓词。

### 2.3 原子交接语义（seq/first_t 红线）
- 释放与新行接手都在**同一帧 t** 内完成（决策前提=接手证据本帧存在）：
  - `mode="row"`：槽位上已有异名新行 → 新行**继承旧行 `seq/first_t`**（牌河位次与放置时刻不变，
    队内顺序零扰动），旧行退役；
  - `mode="det"`：槽位只有本帧检测 → 用生产构造器 `_new_track` 建后继轨迹，继承
    `seq/first_t/zone`，置 `confirmed`，本帧即进账本。
- 因此槽位覆盖无空帧；单测断言「释放后旧 tid 永不再进账本」（`retracted` 在 `_history` 的
  live/_gone 两通道都被排除，`_revive_gone` 无从接回）。
- `handover_seq=False` 变体留档（只释放不保位）：稠密 inv 82 vs 83 无显著差异，默认保留 True
  （物理上更早弃出的位置由正确的牌占据，语义更对）。

### 2.4 入口与默认配置
- `ml_r12_plan(rows, dets, t, *, cfg=None, state=None, tracks=None) -> list[decision]`（纯函数）
- `apply_decisions(memory, decisions, t, *, cfg, stats) -> int`（生产参考应用）
- `install_ml_r12_release(memory, *, enabled=False, config=None) -> dict`（实例级 update 包装，
  与 `install_displaced_track_release` 同层；**enabled=False 严格空操作**）
- `DEFAULT_CONFIG` 关键值：`strong_internal_only=True, same_slot_norm=0.55, min_det_conf=0.70,
  strong_min_det_conf=0.85, min_det_streak=2, votes_disagree_share=0.75, reid_disagree_share=0.75,
  conflict_min_hits=6, conflict_det_conf=0.90, self_agree_min_conf=0.60, max_per_frame=2,
  handover_seq=True`

## 3. 离线 A/B 全量数据（脚手架 `eval_offline_ml_r12.py`；稠密 `cache_dyn_40_100_s3.pkl` / 稀疏
`cache_dyn_40_100.pkl`；seg=(40,100)；safe_lock=ML_r12_offline；重跑两次读数一致=确定性）

### 稠密 0.3s（201 帧）

| 臂 | P | R | Top1 | churn(removed/renamed/inv) | 双身份对 | 掉出-重入 | 永久消失 | 释放 | fixed/broken | 配对 dP/dR/dTop1/dPosR |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 0.7449 | 0.7859 | 0.9312 | 65/45/92 | 403 | 17 | 59 | 0 | — | — |
| **on（默认收紧）** | **0.8156** | **0.8654** | **0.9861** | **57/32/83** | 372 | **16** | 59 | 7 | **28/2** | +7.07/+8.36/+5.49/+3.53 |
| on_loose（留档判负） | 0.7786 | 0.6667 | 0.9520 | 141/64/100 | 124 | 111 | 73 | 124 | 26/65 | +3.37/−12.54/+2.08/−15.12 |
| on_nohand | 0.8098 | 0.8593 | 0.9791 | 57/32/82 | 372 | 16 | 59 | 7 | 26/2 | +6.49/+7.71/+4.79/+3.53 |

### 稀疏 0.9s（67 帧）

| 臂 | P | R | Top1 | churn | 双身份对 | 掉出-重入 | 永久消失 | 释放 | fixed/broken | 配对 Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 0.6435 | 0.6239 | 0.8536 | 25/13/19 | 108 | 11 | 25 | 0 | — | — |
| on | 0.6583 | 0.6422 | 0.8678 | **32/17/29** | 117 | **17** | 27 | 4 | 11/5 | +1.48/+1.93/+1.44/+0.96 |
| on_loose | 0.6864 | 0.6024 | 0.8874 | 51/30/48 | 63 | 35 | 32 | 35 | 37/44 | +4.57/−1.93/+3.46/−5.15 |
| on_nohand | 同 on | | | 32/17/28 | | | | 4 | 11/5 | 同 on |

共同快照配对 39/39（raw_gt 与 dedup_gt 两口径数值几乎一致，说明收益不是靠新增位置刷出来的）。

### 释放事件画像（收紧门，稠密 7 次）
`reid_disagree`×2、`conflict∧self_agree` 组合×5（其中 `det_streak` 只作辅助计数不再单独解锁）；
典型修复：67.4s tid36 北风→发财、70.9–75.5s 一片「9万位置挂北风」簇（tid32/1/54）被替换。
GT 侧核对：释放时刻零错放（宽松门同位置错放 8/26）。

## 4. 失败案例（如实）

- 稠密 broken×2：`[74.326, 3]` 与 `[87.247, 7]`（正确行被退役后接手者不在该 GT 实例上，快照口径丢行）。
- 稀疏主事故：**89.5s tid=11「8条」（hits=36 长行，reid 复核票被邻牌 9.9s 前的错名史污染）被释放**，
  实际该位置 8条 正确 → 4 个快照连环 broken（89.2/90.0/90.5/92.0）+ 牌重生引发重入 +6、inv +10、
  removed +7。`reid_disagree` 在长行上并非零风险；若主线要压这颗雷，可试验
  `conflict_min_hits` 同款思路给 reid 路径加行龄上限或要求 reid 证据持续 ≥3 帧（本轮未调，
  避免在两个缓存上继续过拟合）。
- 稀疏双身份 108→117：接手轨迹在释放后数帧与邻行成对（随后收敛）。

## 5. 测试与回归

- `tests/test_ml_r12_stale_release.py`：**14 个纯合成用例全过**（0.36s）：
  enabled=False 空操作 / 无证据不释放 / 单帧相左检测不解锁 / streak 中断清零 /
  前缀确定性（无未来信息）/ votes 反证触发 / conflict∧长∧高置信触发 row 模式 /
  **相邻真牌高 IoU 不同槽**（守卫用例：IoU≈0.42 但中心距 0.85 → 拒绝；同槽碎框 0.25 → 接受）/
  保护名单 10 项逐条 / 端到端释放+零重现 / **端到端零改名+顺序不劣化** /
  max_per_frame+无级联 / 确定性 / handover 关闭仍出决策。
- 回归：`tests/test_table_memory.py + tests/test_track_stability.py + 本文件` = **106 passed**。
  全量 pytest 留给主线接线时跑（工作区当前有执行模型在途改动，共享代码我零修改）。
- 生产默认路径**行为零变化**：模块无人 import 于生产链；`install_*` 仅存在于候选与评测脚本。

## 6. 红线自查

- 未读 `cache_dyn_280_320.pkl`（评测脚本对缓存名有 `HOLDOUT` 断言）；未跑 1x/ONNX/视频/LiveServer。
- 未创建/占用 `_cpu_slot` 任何锁；仅用 ML 系列既有 `safe_lock`（软互斥，跑完自动释放）。
- 零 git 写操作；新建文件仅限任务边界三处（`mahjong/ml_r12_stale_release_cand.py`、
  `tests/test_ml_r12_stale_release.py`、`outputs/handoff_1229/ML/`）；工作区 4 个 `M` 全部属于
  执行模型在途改动（`live_server/locked_label_audit/tm_init/tm_transfer`），未触碰。

## 7. 给主线的接入建议

1. 开关命名建议 `MAHJONG_ML_R12_RELEASE=0`（默认关），接线位置同 `install_displaced_track_release`
   一层（`update` 之后的实例级包装；CPU 预设 `cpu_river_fast_rel` 里按需开启做真机验证）。
2. 协调者 CPU 1x 复验看三件事：账本「改名/重现」体感是否消失、order_inversions 不升、
   `released_events` 审计（每条含 t/old_tid/mode/evidence/was/new_tile/box/hits，可直接对屏核对）。
3. 复验通过前，稠密全绿 + 稀疏 89.5s 型误放是已知最坏情况（一次事故 = 4 快照 + 短时闪烁）；
   若不可接受，先只挂 `votes/refresh` 两路证据（`reid` 关闭）再验。

## 8. 新增文件清单

- `mahjong/ml_r12_stale_release_cand.py`（候选纯函数模块，默认关）
- `tests/test_ml_r12_stale_release.py`（14 合成单测）
- `outputs/handoff_1229/ML/eval_offline_ml_r12.py`（离线 A/B 脚手架）
- `outputs/handoff_1229/ML/diag_releases.py` + `ml_r12_release_diag.json`（释放×GT 正确性诊断）
- `outputs/handoff_1229/ML/ml_r12_offline_ab.json`（全量结果）
- `outputs/handoff_1229/ML/report.md`（本报告）
