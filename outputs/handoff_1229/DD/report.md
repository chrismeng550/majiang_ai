# DD 交接报告：pending_association 超时回填候选（根因③）

日期：2026-12-28　角色：辅助模型 DD　仓库：`D:\ai\majiang_ai`

## 结论（一句话）
**不建议接入。** 纯 pkl 离线双缓存实测：超时回填**没有降低该漏口**（稠密 leak 13→13、稀疏 48→48/51），且**稠密净负**（修好 3 条、弄坏 15–17 条，R −4.58pp、churn removed 71→81）。机制上讲得通——卡死的 pending 轨迹多是无牌名碎框，只清标志后仍需连续稳定帧才能锁名，而这些正是永不稳定的抖动/遮挡牌，所以"清标志"救不回来。**这反过来印证主线方案：根因③不是杠杆，真正的杠杆是根因①②（关联层防双身份）。**

## 新建文件（只新增，未改任何已跟踪文件、无任何 git 写操作）
| 文件 | 用途 |
|---|---|
| `mahjong/dd_pending_readmit_cand.py` | 纯函数候选：`pending_readmit_plan` / `apply_readmit` / `RECOMMENDED_CONFIG` |
| `tests/test_dd_pending_readmit.py` | 15 个纯合成单测（全过） |
| `outputs/handoff_1229/DD/eval_pending_readmit.py` | 离线评估（稠密+稀疏，扫 S∈{0,2,3,4,5}，配对+直接漏口指标） |
| `outputs/handoff_1229/DD/pending_readmit_offline.json` | 全部参数与逐档数字 |
| `outputs/handoff_1229/DD/report.md` | 本报告 |

## 候选设计
- 判定：`pending_association` 且非保护名单（user_fixed/mark_key/event_frozen/claimed/meld_id），`now - pending_since ≥ readmit_s`，`hits ≥ min_hits`，且**该位置未被任何其它活轨迹覆盖**（`_is_covering`：live、未隐藏、未移除、非 pending、非副露/认领，中心距 ≤ `cover_tiles` 张牌）→ 解除标志回填。
- 一对一门：同帧多条超时按强度（hits→confirmed→票份额→seq 小）排序，与已选候选重叠者跳过，避免一次放出整片碎框。
- `apply_readmit` **只清 `pending_association`（及 `assoc_candidates`/`pending_stable`），绝不改 `label/seq/first_t/box/hits`**（单测 `test_apply_readmit_preserves_identity` 锁死）。
- 生产无 `pending_since_t` 字段，故 `pending_since` 由调用方维护（评估脚本 update 前跑 plan、update 后据实际 pending 集维护），候选纯函数不写回轨迹。
- 开关 `MAHJONG_PENDING_READMIT_S`（0=禁用），默认关，生产不接入。

## 评估口径
- 链路 = 生产默认视图基线（`E.make_memory(row_box_mode=current, refresh_moved=True, strong_refresh=True, .90/.97)` → `update(fast=False)` → `history_rows` → `_drop_stale_occluded_history(8)` → `filter_dead_history_rows(hide_occluded=True)` → `_filter_hand_band_history` → `apply_fp_filter`）。
- 当前仓库基线（今天 57d3b3d 后）：稠密 P=0.8631 R=0.8287，稀疏 P=0.7726 R=0.6544（与主线 R4 的 0.8645/0.8196 量级一致，差异来自今天的 meld_guard 等改动；候选与基线同口径、同 run 内配对，Δ 有效）。
- 直接漏口 `pending_leak`：逐 GT 快照，未被账本正确匹配、且 45px 内有 pending 轨迹的 GT 条数。`dual_identity`：同一 GT 被 ≥2 条账本行覆盖。配对 Δ 用 `COORD_paired_eval.compare_arms`（dedup/raw m45）。fixed/broken 用共同快照逐 GT 对齐。
- 禁读 `cache_dyn_280_320.pkl`（脚本 `CACHES` 只含稠密/稀疏）；未跑 1x；未占 `_cpu_slot` 锁（跑前确认槽位空、无 python 进程）。

## 结果

### 稠密 `cache_dyn_40_100_s3.pkl`（seg 40–100）
| 档 | P | R | Top1 | churn(removed/renamed/inv) | leak | dual | readmit | fixed/broken/net | 配对 raw dR |
|---|---:|---:|---:|---|---:|---:|---:|---|---:|
| S=0 基线 | 0.8631 | 0.8287 | 0.9644 | 71/34/37 | 13 | 6 | 0 | — | — |
| S=2 | 0.8707 | **0.7829** | 0.9624 | **81**/32/27 | **13** | 5 | 4 | 3/17/**−14** | −4.58pp |
| S=3 | 0.8707 | 0.7829 | 0.9624 | 81/32/27 | 13 | 5 | 4 | 3/17/−14 | −4.58pp |
| S=4 | 0.8707 | 0.7829 | 0.9624 | 81/32/27 | 13 | 5 | 4 | 3/17/−14 | −4.58pp |
| S=5 | 0.8707 | 0.7829 | 0.9624 | 81/32/27 | 13 | 5 | 3 | 3/17/−14 | −4.58pp |
| 放松门 S2 mh1 c45 | 0.8707 | 0.7829 | — | — | **13** | 5 | 4 | 3/17/−14 | — |
| 放松门 S2 mh1 c60 obs | 0.8716 | 0.7890 | — | — | 13 | 5 | 1 | 3/15/−12 | — |

### 稀疏 `cache_dyn_40_100.pkl`（seg 40–100）
| 档 | P | R | Top1 | churn | leak | dual | readmit | fixed/broken/net | 配对 dedup dP/dR/dTop1 |
|---|---:|---:|---:|---|---:|---:|---:|---|---|
| S=0 基线 | 0.7726 | 0.6544 | 0.8954 | 39/22/11 | 48 | 9 | 0 | — | — |
| S=2 | 0.8044 | 0.6667 | 0.9198 | 38/19/7 | **51** | 9 | 2 | 4/1/+3 | +3.17/+1.28/+2.45 |
| S=3 | 0.7726 | 0.6544 | 0.8954 | 39/22/11 | 48 | 9 | 0 | 0/0/0 | 0/0/0 |
| S=4 | 0.7726 | 0.6544 | 0.8954 | 39/22/11 | 48 | 9 | 0 | 0/0/0 | 0/0/0 |
| S=5 | 0.7726 | 0.6544 | 0.8954 | 39/22/11 | 48 | 9 | 0 | 0/0/0 | 0/0/0 |
| 放松门 S2 mh1 c45 | 0.8044 | 0.6667 | — | — | **51** | 9 | 2 | 4/1/+3 | — |

## 为什么失败（机制）
1. **回填触发极少**：绝大多数 pending 轨迹要么被别的活轨迹覆盖（一对一/覆盖门正确拦下，说明它们本就是已入账牌的第二身份，不是独立漏口），要么 hits<2 的碎框，要么在 S≥3 时压根没到超时。稀疏只有 S=2 触发 2 次，S≥3 全 0。
2. **漏口没降**：稠密 leak 恒 13、稀疏 48→51（不降反微升）。真正卡住的死牌，其 pending 轨迹多是无牌名碎框；清标志后仍需连续稳定帧才能 `_lock_ready` 锁名，而这些牌恰恰永不稳定 → 清标志救不回。
3. **稠密净负**：放出的 4 条里多数把本来靠"另一条正确轨迹"匹配上的 GT 抢走/搅乱（broken 17 > fixed 3），R −4.58pp、removed churn +10。

## 对主线的建议
- **不要接根因③**（本候选）。它不满足验收门（漏口未从 34/48 降到 <10，且引入新错）。
- 根因③的漏口本质是根因①②的下游症状：真正该修的是**关联层防双身份**——`tm_transfer.py::_rebind_occluded`/`_revive_gone` 对已锁名死牌轨迹开"不看牌名的几何回绑通道"（根因①），以及 `locked_label_audit.py` 位移解绑时转入 `_gone` 而非丢弃（根因②）。修好①②后，pending 碎框本就少产生，③自然不需要。
- 若主线仍想给③一次机会，需要的是"回填时同时把该轨迹并入更强的同位轨迹"（合并身份），而非单纯清标志——但那就变成去重合并改造（DD_R5 已证伪）或共位独占（R7 已证伪），不建议再走。

## 已证伪/未重做
本轮未重做：消失迟滞保活、视图层硬隐藏、去重合并资格改造、证据门默认开、共位独占（R7）。本候选是"超时清标志回填"，与上述不同，但同样不达标。

## 合规
- 无任何 git 写操作；未修改任何已跟踪文件（工作区未提交改动属执行模型，全程只读未碰）。
- **透明说明**：本轮执行模型正在实时修改工作区（`tm_transfer.py`、`locked_label_audit.py` 等已跟踪文件中途有改动）。我的评估进程在 import 时一次性加载模块，主跑与放松门探针两次基线数字完全一致（稠密 0.8631/0.8287、稀疏 0.7726/0.6544），说明两次进程读到的代码状态稳定一致；但绝对基线数字以我跑时的代码状态为准，主线若重跑复核，基线可能随执行模型的改动有小幅漂移——**结论（回填不降漏口、稠密净负）在 S∈{2,3,4,5} 与放松门两组下均稳健，不依赖具体基线绝对值**。
- 只新建上述 5 个文件（`mahjong/dd_pending_readmit_cand.py`、`tests/test_dd_pending_readmit.py`、`outputs/handoff_1229/DD/` 内 3 个）。
- 未读 `cache_dyn_280_320.pkl`；未跑 1x；未创建/占用 `_cpu_slot` 锁（跑前确认槽位空、无 python 进程）。
- 单测 15 passed；所有数字实跑，负面结果如实记录。

## 复跑命令
```
.venv/Scripts/python.exe -X utf8 -m pytest -q tests/test_dd_pending_readmit.py --basetemp=<临时目录> -p no:cacheprovider
.venv/Scripts/python.exe -X utf8 outputs/handoff_1229/DD/eval_pending_readmit.py
```
