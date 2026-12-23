# 模型 C：未归属历史去重 + 打牌顺序 + 时序对齐诊断报告

范围：只新增文件，不改任何现有生产文件（`table_memory.py` / `live_server.py` / `glasses.py` /
`vision_auto.py` / `bench_dynamic.py` 等均未修改）。所有数字来自实际运行输出。

距离口径（与 `docs/MODEL_C_任务_历史去重与打牌顺序_20261223.md` 示例一致）：
**两框中心欧氏距离 / 两框中较大宽度**（单位「张牌」）；同牌近距离对阈值 `<0.9`。

## 0. 基线复现（直接读 `bench_r8p4_60_120.json`，数字与任务描述一致）

| 指标 | 值 |
|---|---:|
| `gt_total / gt_matched / gt_correct` | 1687 / 1405 / **1182** |
| `gt_recall / gt_top1` | 0.833 / 0.841 |
| `track_switches / wrong_merges / duplicate_events` | 19 / 101 / 2 |
| `confirm_latency_p50` / `occlusion_recovery` | 0.796s / 5/11 (0.4545) |
| `error_stages` | `dt_or_alignment` 152 (53.1%)、`detection_miss` 57 (19.9%)、`owner_or_state` 51 (17.8%)、`stale_lock_or_track` 18 (6.3%)、`crop_or_cls` 8 (2.8%) |
| 末帧 `history` 条数 / 同牌近距离对 | **28 / 3** |

## 1. 未归属历史去重

### 1.1 逐帧重放（`analyze_history_order.py`，64 帧）

- 末帧 `history` 28 条，同牌近距离对 **3 对**（与用户实拍反馈 0.63/0.69/0.72 完全一致）：

| 牌 | 较早条目 (seq/tid/first_t/box中心) | 较晚条目 | 距离(张) |
|---|---|---|---:|
| 北风 | seq25/tid25/74.64s/(874,425) | seq66/tid66/95.64s/(950,406) | **0.628** |
| 北风 | seq25/tid25/74.64s/(874,425) | seq108/tid108/109.33s/(875,338) | **0.691** |
| 发财 | seq15/tid15/67.30s/(997,310) | seq20/tid20/70.95s/(967,384) | **0.720** |

- 重复来源（启发式，GT 无法唯一确定物理牌身份）：`a_new_track_same_physical` **3**、
  `b_relabel` 0、`c_legal_distinct` 0。即 3 对均为「同牌近距离且 first_t 相差 >2s」的新建轨迹重复。
- 生命周期另发现 **relabel**：tid1（西风/1条/发财）、tid2（西风/3万）、tid3（白板/北风/9万/8万/2万/红中）、
  tid15（发财/8条）等，同一 `track_id` 的牌名随时间改写，会污染按牌名统计的去重。
- GT 60–120s 桌面行 361 行（63 帧），按同牌名+45px 聚成 **59 个物理牌簇**，作为误并判定的客观参照。

### 1.2 纯函数模块 `mahjong/history_dedupe.py`

- `revive_gone_match(det, gone_tracks, *, max_dist=0.75, max_age=45.0, min_label_conf=0.50, assoc_margin=0.4, now_t=None)`：
  只认 `confirmed` 且未 `hidden/claimed/retracted/pending_association`、非 `meld_id`、非 `predeal`、
  `0 <= age <= max_age` 的 `_gone` 轨迹；位置 ≤max_dist 且面积比 ≤2.0；牌名一致或检测无牌名且 dist≤0.40，
  或检测牌名置信度 <min_label_conf；多个候选分差 <assoc_margin 则返回 None（歧义不复活）。
- `dedupe_history_rows(rows, *, max_dist=0.35)` / `dedupe_history_rows_detail`：同牌名 + 位置 ≤阈值，
  保留 `seq` 更小 / `first_t` 更早的一条；不因「同牌超过 4 张」硬删。

### 1.3 建议接入点（未改 `table_memory.py`）

1. `table_memory.py::observe` 在 `_rebind_occluded` 之后、建新轨迹之前调用 `revive_gone_match`；
   把命中的 `_gone` 轨迹移回 `_tracks` 并保留原 `seq/first_t`，避免重复条目与队尾错序。
2. `history_rows()` 末尾可选接 `dedupe_history_rows`，兜底合并同牌极近重复。
3. **注意**：主会话已在 `table_memory.py` 加入 `_revive_gone`（R8-P4，`revive_gone_dist=0.75` /
   `revive_gone_window=45`），语义与本纯函数一致；接入时二选一或让纯函数替代其候选筛选逻辑，避免重复生效。

### 1.4 离线回放：当前 vs 接入后（末帧 28 条）

| 方案 | history 条数 | 同牌近距离对(<0.9) | 合并条数 | 疑似误并 |
|---|---:|---:|---:|---:|
| 当前 | 28 | 3 | — | — |
| 仅接 `dedupe_history_rows(max_dist=0.35)` | 28 | 3 | **0** | 0 |
| 接 `revive_gone_match(max_dist=0.75, max_age=45)` | **25** | **0** | **3**（tid 20/66/108） | 0 |

结论：实际重复对距离 0.628–0.720 张，**兜底去重阈值 0.35 过严、一条也合并不掉**；
真正有效的是 `_gone` 复活（3/3 命中，28→25、近距离对 3→0）。误并条数 0（GT 簇校验）。

## 2. 打牌顺序诊断

### 2.1 顺序指标（GT 物理牌簇首次出现时间 vs `history.first_t` 一对一匹配，同牌、位置≤1.2 张）

| 口径 | 匹配对 | concordant / discordant | Kendall tau | 相邻牌序正确率 |
|---|---:|---:|---:|---:|
| 严格 `|dt|<=3s`（当前） | 9 | 36 / 0 | **1.0000** | **8/8 = 1.0000** |
| 严格 `|dt|<=3s`（接入 revive 后） | 8 | 28 / 0 | **1.0000** | **7/7 = 1.0000** |
| 宽松 `|dt|<=8s`（当前） | 13 | 69 / 8 | 0.7922 | 9/11 = 0.8182 |
| 宽松 `|dt|<=8s`（接入 revive 后） | 12 | 58 / 7 | 0.7846 | 8/10 = 0.8000 |

**诚实结论**：严格匹配下顺序全对（tau=1.0）；宽松口径的 8 条逆序全部来自 `|dt|>3s` 的不可靠匹配
（迟到建轨 / 旧牌错配到新 GT），因此接入 revive 在宽松口径下 tau 略降（0.7922→0.7846）是匹配数从
13 减到 12 造成的，**不能据此认为 revive 伤顺序**；其确定收益是重复条目 3→0。

### 2.2 错序 Top 8（宽松 8s 口径下的全部逆序对，按 `first_t` 差排序）

| # | 顺序差(s) | 原因分类 | GT 较早事件 / history | GT 较晚事件 / history |
|---:|---:|---|---|---|
| 1 | 12.80 | 漏检迟到/重复建轨排到队尾 | GT 67.41 北风 → seq21/ft72.80 (dt 5.39) | GT 67.77 发财 → seq1/ft60.00 (dt 7.77) |
| 2 | 10.97 | 漏检迟到/重复建轨排到队尾 | GT 94.00 3筒 → seq81/ft98.41 (dt 4.41) | GT 95.00 红中 → seq44/ft87.44 (dt 7.56) |
| 3 | 10.95 | 漏检迟到/重复建轨排到队尾 | GT 67.31 发财 → seq20/ft70.95 (dt 3.64) | GT 67.77 发财 → seq1/ft60.00 (dt 7.77) |
| 4 | 8.20 | 漏检迟到/重复建轨排到队尾 | GT 92.00 1条 → seq68/ft95.64 (dt 3.64) | GT 95.00 红中 → seq44/ft87.44 (dt 7.56) |
| 5 | 7.30 | 后牌先落定(first_t更早) | GT 67.04 发财 → seq15/ft67.30 (dt 0.26) | GT 67.77 发财 → seq1/ft60.00 (dt 7.77) |
| 6 | 5.45 | 漏检迟到/重复建轨排到队尾 | GT 94.00 南风 → seq56/ft92.89 (dt 1.11) | GT 95.00 红中 → seq44/ft87.44 (dt 7.56) |
| 7 | 4.53 | 后牌先落定(first_t更早) | GT 91.61 2条 → seq50/ft91.97 (dt 0.36) | GT 95.00 红中 → seq44/ft87.44 (dt 7.56) |
| 8 | 2.75 | 漏检迟到/重复建轨排到队尾 | GT 92.00 1条 → seq68/ft95.64 (dt 3.64) | GT 94.00 南风 → seq56/ft92.89 (dt 1.11) |

> 说明：seq1/ft60.00（发财）与 seq44/ft87.44（红中）分别被错配到 67.77s / 95.00s 的 GT，
> dt 7.77s / 7.56s，属旧牌或 relabel 轨迹被误当成新出牌；真实错序主因仍是**迟到建轨 `first_t` 偏晚**。

### 2.3 可自动判定规则建议

| 规则 | 影响条数估计 | 风险 | 离线验证方法 |
|---|---:|---|---|
| 以 `confirmed_t`（首次落定时间）替代 `first_t` 排序，设迟到补偿上限 ≤1.5s | 3 对重复 + 迟到建轨条目 | `confirmed_t` 缺失时需回退 `first_t`；可能把真实先落定的牌后移 | `analyze_history_order.py` 两套 tau 对比 + glasses.build_rivers 顺序抽帧核对 |
| `_gone` 复活（见 1.2/1.4）保留原 `seq/first_t` | 3 条（28→25） | 歧义时不复活；4 张上限内合法同牌不能误并 | 末帧近距离对 3→0、误并 0 |
| `first_t` 与落点区域一致性检查（同牌近距离且 `first_t` 差 >2s 标重复待确认） | 3 对 | 密集推牌时可能把合法第二张误标 | 同牌近距对 + GT 59 物理簇交叉核对 |
| 牌名 relabel 记入 `label_history`，排序/去重时按同簇处理 | tid1/2/3/15 等 | 需区分合法重识与真实换牌 | 生命周期 `tile_changes` 与 GT 牌名逐帧核对 |

## 3. 留出复验（`eval_holdout.py` 一键运行，结果 `holdout_model_c.json`）

两段均调用 `bench_dynamic.py`（`--speed 1.0`，同口径），结果：

| 段 | 帧数 | `gt_correct/gt_total` | recall | top1 | switches / merges / dups | history 末帧 | 近距对 |
|---|---:|---:|---:|---:|---|---:|---:|
| 280–320s | 13 | 135/162 | 1.000 | 0.833 | 0 / 0 / 0 | 22 | 0 |
| 300–312s | 3 | 765/1064 | 0.719 | 1.000 | 1 / 1 / 0 | 11 | 1（9条 0.816 张） |

手牌对齐（300–311.9s）：可对齐 GT 手牌帧 3 帧、GT 23 张 / 预测 24 张，多重集命中 18，
牌名准确率 **0.7826**，张数平均绝对误差 **1.0 张**。
> 注意：两段结果帧很少（13 / 3 帧，300–312s result_fps 0.083），数字仅作留出方向性复验，不作统计结论。

## 4. 测试与新增文件

- `tests/test_history_dedupe.py`：**10 passed**（同牌同位复活、异牌高/低置信、claimed/meld/predeal/
  hidden/retracted 排除、超时/超距、歧义、dedupe 保留早条目、4 张合法同牌不误删、空输入安全）。
- 新增文件：`mahjong/history_dedupe.py`、`tests/test_history_dedupe.py`、
  `outputs/pkg_live/analyze_history_order.py`、`outputs/pkg_live/eval_holdout.py`、
  `outputs/pkg_live/report_model_c.md`、`outputs/pkg_live/holdout_model_c.json`。
  临时目录 `outputs/pkg_live/model_c_tmp/` 已清理。

## 5. 未解决问题 / 下一步

1. `dedupe_history_rows(max_dist=0.35)` 对真实重复（0.63–0.72 张）无效，若单独接入需把阈值提到 ≥0.75，
   但会增大合法同牌误并风险，推荐走 `revive_gone_match` 路线。
2. relabel（tid1/2/3/15 等）未在本轮修复，会继续污染牌河计数与顺序；需在主链路限制已确认轨迹的牌名改写。
3. 错序真值稀疏：GT 与 history 在严格 3s 内仅 9 对可匹配，宽松 8s 的逆序多为旧牌错配，
   建议主会话补齐「出牌事件 GT」后再做精确顺序验收。
4. 本次留出段帧数过少（3–13 帧），主会话接入后仍需 60–120s 与 40–100s 完整回放验证。
