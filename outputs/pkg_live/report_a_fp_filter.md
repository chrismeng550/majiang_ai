# 模型 A：隐藏 occluded 后「未归属」残余位置 FP 治理报告

日期：2026-12-25 ｜ 模块：`mahjong/fp_filter_cand.py`（纯函数 `apply_fp_filter`）
评测：`outputs/pkg_live/a_fp_filter_eval.py` ｜ 原始数据：`outputs/pkg_live/a_fp_filter_results.json`

## 1. 结论与推荐参数

推荐参数即 `apply_fp_filter` 的默认值，直接调用 `apply_fp_filter(rows, now_t=t, tracks=all_tr)` 即可：

```python
{
    "hide_unstable": True,
    "low_conf_pair": (0.8, 0.7),       # det_conf < 0.8 且 class_conf < 0.7
    "low_conf_scope": "unsettled",     # 仅作用于未静止（not settled）行
    "hide_conflict_mismatch": True,    # conflict=True 且 det_tile 非空且 != tile
    "dedup_px": 30.0,                  # 中心距 <= 30px 视为同位置重复（中位牌宽约 112px）
    "dedup_priority": "stable_old",    # 优先保留：用户行 > 当前无漏检非occluded > 静止stable > seq小
}
```

- 纯函数：`dict(r)` 浅拷贝返回新列表，不改输入 dict/列表，保留行相对顺序；用户行（`user=True` 或 `source/label_source=='user'`）永不隐藏。
- 无任何写死时间戳、帧号、像素坐标→牌名规则；只用通用物理/统计特征（置信度、静止状态、规则冲突与检测-锁定一致性、框中心距、seq、可选的 `misses`/`last_t`/`first_t`）。
- `hide_unstable=False` 一键完全回退到未过滤输出。
- 单元测试：`tests/test_fp_filter_cand.py`（9 项全部通过，仅运行本文件，未跑全量 pytest）。

## 2. 基线核对与三缓存对照（实跑结果）

先核对当前生产默认视图（`_drop_stale_occluded_history(max_misses=8)` → `_filter_hand_band_history(h, [], 1920, 1080)` → `filter_dead_history_rows(..., hide_occluded=True)`），三缓存与任务给定基线**完全一致**：

| 缓存 | 指标 | 基线（当前默认视图） | 叠加 `apply_fp_filter` | 变化 |
|---|---|---|---|---|
| 40–100 稠密 (`cache_dyn_40_100_s3.pkl`) | P / R | 0.7688 / 0.8135 | **0.8645 / 0.8196** | **P +9.57pp，R +0.61pp** |
| | Top1（位置对时牌名正确率） | 0.9466 | **0.9640** | +1.74pp |
| | 预测位置条目 / 正确数 | 346 / 266 | 310 / 268 | -36 位置，+2 正确 |
| | churn：removed / renamed / order_inv | 78 / 42 / 81 | **70 / 33 / 34** | **-8 / -9 / -47（三项全降）** |
| 40–100 稀疏 (`cache_dyn_40_100.pkl`) | P / R | 0.6795 / 0.6483 | **0.7717 / 0.6514** | **P +9.23pp，R +0.31pp** |
| | Top1 | 0.8760 | **0.8950** | +1.90pp |
| | 预测位置条目 / 正确数 | 312 / 212 | 276 / 213 | -36 位置，+1 正确 |
| | churn：removed / renamed / order_inv | 39 / 26 / 12 | **39 / 22 / 12** | **0 / -4 / 0（无恶化）** |
| 280–320 留出 (`cache_dyn_280_320.pkl`) | P / R | 0.8202 / 0.8488 | **0.9231 / 0.8372** | **P +10.29pp，R -1.16pp（73→72，仅少 1 张）** |
| | Top1 | 0.9865 | **1.0000** | +1.35pp（错名 FP 清零） |
| | 预测位置条目 / 正确数 | 89 / 73 | 78 / 72 | -11 位置，-1 正确 |
| | churn：removed / renamed / order_inv | 32 / 13 / 19 | **33 / 11 / 2** | **+1 / -2 / -17（removed 仅 +1，乱序大降）** |

约束核对：
- 三缓存 P 全部大幅提升（+9.57 / +9.23 / +10.29pp）。
- 稠密/稀疏 R 不降反升（+0.61 / +0.31pp，优于 ≤0.5pp 降幅约束）。
- 留出 R 降幅 1.16pp ≤ 1.2pp（73→72 张），且留出 P 提升 +10.29pp、Top1 升至 1.0，未反向恶化精度。
- 闪烁：调参集 removed_events / renamed / order_inversions 三项均不增（稠密大幅改善）；留出 order_inversions 19→2，removed_events 仅 32→33（+1 次）。

调参与留出纪律：正式网格共 **54 组**（在 30–80 范围内，见 JSON `grid`），只在稠密+稀疏上运行选参；留出仅用于基线核对（`baseline` 模式）与参数完全选定后的 1 次 `final` 验证（合计 2 次回放），**未拿留出调参**。`apply_fp_filter` 在 `dedup_px=30 / stable_old / pair=(0.8,0.7) / scope=unsettled / hide_conflict_mismatch=True` 这组参数上同时是 54 组网格里「churn 三项全不恶化且 R 达标」的最优均值 P 解之一（mean dP +9.40pp；另一组 `not_stable` 作用域 mean dP +9.66pp 但稠密 removed_events 为 0 而非 -8，未再对留出做二次挑选）。

## 3. 隐藏 occluded 后残余 FP 归因（调参缓存稠密+稀疏合计）

未叠加本过滤前，稠密+稀疏基线共标出 TP=478、FP=180，其中：
- **按类型**：`FP_extra_pos`（45px 内无剩余 GT 可匹配的多余位置）135 个（**75%**）为绝对主体，`FP_wrong_name`（位置对但牌名错）45 个（25%）。
- **按 `track_state`**：`collision` 是最大来源（176 TP 对应 84 FP，其中 `collision` 覆盖 occluded 显示态并夹带漏检）；`reappeared`（32 FP）、`stable`（29 FP）、`confirmed`（未静止，22 FP）、`unknown`（13 FP，P 仅 0.409）次之。
- **按漏检与未观测时长**：非 occluded 但 `misses>=1` 的行质量骤降（`misses=1` P 0.544，`misses=2` P 0.29，`misses=3` P 0.083）；`now_t - last_t > 0.8s` 的非 occluded 行 P 仅约 0.27。但全局直接按 misses/last_t 硬隐藏会大量误杀真牌（实测 `max_misses_visible=1` 使稠密 R 掉 ~7pp），**不可全局硬切**。
- **按牌名来源 `source`**：`refresh`（P 0.53）、空 `source`（P 0.31）、`reid`（P 0.52）污染偏高；`strong_refresh` 很干净（P 0.86，应保留）。
- **关键破局点——置信与冲突交叉特征**：在稠密+稀疏上，「`det_conf<0.8 且 class_conf<0.7` 且未静止」以及「`conflict=True` 且 `det_tile != tile`」两类条件的 FP 中错名/多余位置占比极高、真牌占比极低；配合「保留优先级为当前无漏检+静止+seq 小」的 30px 近距去重后，在只减 FP、不丢真牌的前提下把召回也推高（部分被错名近邻抢占的 GT 位置被释放回来）。

## 4. 过滤后残余 FP 分布

| 缓存 | 残余 FP 总数（错名 / 多余位置） | 多余位置占比 | 残余 FP 主要 `track_state` 分布 | 残余 FP 主要 `source` |
|---|---|---|---|---|
| 稠密 | 42（10 / 32），基线为 80（15/65） | 76.2% | `reappeared` 22（17 多位置+5 错名）、`collision` 14、`stable` 5、`confirmed` 1 | `auto` 15、`refresh` 13、`strong_refresh` 8 |
| 稀疏 | 63（25 / 38），基线为 100（30/70） | 60.3% | `collision` 35（19 多位置+16 错名）、`stable` 17、`reappeared` 6、`confirmed` 5 | `auto` 26、`strong_refresh` 15、`refresh` 14 |
| 留出 | 6（0 / 6），基线为 16（1/15） | 100% | `collision` 4、`stable` 2（错名 FP 已清零） | `auto` 4、`strong_refresh` 1、`reid` 1 |

下一步残余主要是 `collision` 下当前帧无漏检（`misses=0`）的错名/位置残留：这类行检测与分类置信并不低，继续压会伤 R，不适合再叠硬阈值。

## 5. 给主模型的接入建议（`live_server.py`）

只读查看了当前工作区 `live_server.py`（另一并行会话刚加入 `dedup_near_history_rows`）。当前 `_auto_worker` 相关片段在 `mahjong/live_server.py` 约 **2994–3012 行**：

- 2996：`_drop_stale_occluded_history(..., max_misses=8)`
- 3000：`filter_dead_history_rows(_hist_raw, hide_occluded=True)`（受 `MAHJONG_DEAD_LEDGER_VIEW` 控制）
- 3003：`_filter_hand_band_history(...)` 得到 `_hist_out`
- 3005–3011：新加的 `dedup_near_history_rows(_hist_out, dedup_px=_dpx)`（`MAHJONG_DEDUP_POSITION_PX` 默认 25px）

**推荐接法**：接在 `_hist_out = _filter_hand_band_history(...)` 之后、`res["table_history"] = _hist_out` 之前（约 **3004–3012 行**）。由于本模块的 30px `stable_old` 去重已覆盖并优于那一步 25px 去重（本方案单独 30px 去重即 P 0.7929/0.7016），建议用 `apply_fp_filter` **替代** 3005–3011 的 `dedup_near_history_rows` 块，或在保留它时设 `MAHJONG_DEDUP_POSITION_PX=0` 避免双重去重改变本报告实测数值（本报告实测基线不含那步 25px 去重）：

```python
from .fp_filter_cand import apply_fp_filter
...
if _env_flag("MAHJONG_FP_FILTER_VIEW", "1"):
    _hist_out = apply_fp_filter(_hist_out, now_t=float(t), tracks=_all_tr)
```

- `now_t=float(t)`、`tracks=_all_tr`（即上面已算好的 `_tracks + _gone`）仅用于给 `dedup_priority` 与可选门提供 `misses`/`last_t`；若行内已附 `misses` 则优先读行内值。
- **回退环境变量**：主开关建议 `MAHJONG_FP_FILTER_VIEW`（默认 `"1"`，设 `"0"` 完全不调用，100% 回到原链路；模块内 `hide_unstable=False` 同样完全回退）。回退只影响 HUD/牌池扣除出口视图，不改 `TableMemory` 内部追踪与锁名，风险低。
- **牌池扣除提示**：`table_history` 若同时供记牌器/牌池扣除使用，FP 减少会让已见牌扣除更准（稠密预测位置减 36、正确 +2；留出减 11、仅少 1 张正确）；若主模型想分开「HUD 展示」与「牌池扣除」，可先只接 HUD `table_history` 验证线上观感。

## 6. 复现命令

```bash
# 需 outputs/pkg_live/.cpu_free 存在（CPU 协调要求）
.venv/Scripts/python.exe -X utf8 -m pytest tests/test_fp_filter_cand.py -q -p no:cacheprovider
.venv/Scripts/python.exe -X utf8 outputs/pkg_live/a_fp_filter_eval.py baseline
.venv/Scripts/python.exe -X utf8 outputs/pkg_live/a_fp_filter_eval.py attribute
.venv/Scripts/python.exe -X utf8 outputs/pkg_live/a_fp_filter_eval.py grid
.venv/Scripts/python.exe -X utf8 outputs/pkg_live/a_fp_filter_eval.py final
```
