# 跨帧牌名投票评测（Top1）

- 数据：`outputs/eval_bench/labels.jsonl`（294 条 / 59 帧）+ `outputs\eval_bench\dump\labeled_recovery_off-500_-250_0_250_500.jsonl`（59 帧 × 5 偏移）
- 评分：`outputs/eval_bench/score.py` 口径（同帧 45px 最近邻；分母 294 条已知真值；锚点=offset 0 能配对的 277 条，matched=277 / missed=17）
- 复算：`.venv/Scripts/python.exe -X utf8 scripts/eval_temporal_vote.py --dump outputs\eval_bench\dump\labeled_recovery_off-500_-250_0_250_500.jsonl --out-dir outputs\temporal_vote_recovery`（只读 dump，只写 out-dir）
- 昨天基线：`preds_baseline_labeled.jsonl` 167/294 = **56.8%**

## 各口径 Top1

| 口径 | 正确/294 | Top1 | 相对 V0(71.8%) | 相对昨天 56.8% | 说明 |
|---|---:|---:|---:|---:|---|
| V0 单帧(生产口径,offset=0) | 211/294 | 71.8% | +0.0 pp | +15.0 pp | 当前生产单帧输出（等价 preds_baseline 口径） |
| 接入后：桌面记忆票数(lock_min_hits=3)+手牌TileVoter | 222/294 | 75.5% | +3.7 pp | +18.7 pp | 生产模拟（在线设置） |
| 对照：同上但 lock_min_hits=2 | 219/294 | 74.5% | +2.7 pp | +17.7 pp | 旧锁定门槛（2 帧锁定） |
| 对照：TileVoter 全量 5 帧 ±0.5s | 221/294 | 75.2% | +3.4 pp | +18.4 pp | 桌面+手牌都用 TileVoter 结算多数票 |
| 对照：TileVoter 全量 3 帧 {0,+250,+500} | 224/294 | 76.2% | +4.4 pp | +19.4 pp | 在线密集采样窗口（新牌出现后 +0.3/+0.6s） |

来源：`summary.csv`、`preds_v0.jsonl`、`preds_final.jsonl`、`changes.csv`。

**结论**：接入跨帧牌名投票后，生产口径 Top1 = **222/294 = 75.5%**，相对当前单帧（211/294=71.8%）**+11 条**，相对昨天 56.8% 基线 **+55 条 / +18.7 pp**；变对 18 条、变错 7 条（明细 `changes.csv`）。

## 分层（接入后 vs 单帧）

| 分层 | V0 单帧 | 接入后 | 变化 |
|---|---:|---:|---:|
| orient=倒 | 5/8 (62.5%) | 4/8 (50.0%) | -12.5 pp |
| orient=斜 | 15/25 (60.0%) | 15/25 (60.0%) | +0.0 pp |
| orient=横 | 27/37 (73.0%) | 28/37 (75.7%) | +2.7 pp |
| orient=正 | 164/224 (73.2%) | 175/224 (78.1%) | +4.9 pp |
| occluded=无 | 209/285 (73.3%) | 220/285 (77.2%) | +3.9 pp |
| occluded=部分 | 2/9 (22.2%) | 2/9 (22.2%) | +0.0 pp |

## 混淆对 Top5（接入后）

- 西风 → 北风: 8
- 西风 → 南风: 4
- 南风 → 3万: 4
- 3条 → 8条: 3
- 南风 → 西风: 3

## 实现说明（生产接入点）

- `mahjong/tile_vote.py::TileVoter`：跨帧牌名多数投票器（按位置 slot 累计，窗口 `window_s=1.1` 秒、`match_px=45px`、平票取 conf 总和更高者、票数不足 2 票直通；同帧相邻两行不合并 slot）。
- `mahjong/live_server.py::_run`：每帧在 `hand_stab` / `hand_lock` 之前对 `res["hand"]` 调 `TileVoter.vote(t, rows)`，并同步 `res["hand_tiles"]`；跳转/回放切回实时（`jumped` / `resume_reset`）时 `tile_voter.reset()`。
- `mahjong/table_memory.py`：新增 `lock_min_hits` 参数（默认 2 保持旧行为；`live_server._ensure_table_memory` 传 3）——桌面牌牌名锁定至少看 3 帧的跨帧票数，不再被最早两帧的误判定死；未锁定时显示最高票。
- 为什么桌面牌不用 TileVoter：桌面牌本来就有牌桌记忆的 `votes`（conf 加权跨帧票数），只要把锁定门槛从 2 帧提到 3 帧，锁定结果就是跨帧多数票；TileVoter 用在手牌（手牌逐帧独立识别、没有票数累计）。

## 局限

- 5 个偏移（±0.5s，间隔 0.25s）是离线评测窗口，在线实际帧间隔取决于播放速度（约 1 帧/秒 + 新牌出现后 +0.3/+0.6s 密集补帧）；3 帧窗口 {0,+250,+500} 的 TileVoter 对照为 224/294=76.2%，说明密集补帧下同样有效。
- 桌面牌票数模拟按标注的 45px 配对取各偏移观测；生产里牌桌记忆按轨迹匹配（位置漂移 ≤ gate 0.45 张牌），两者可能有少量差异。
- 未改变识别模型本身；西风→南风 等类偏置仍在（见 `outputs/pkg_orient_occ/report.md`）。
