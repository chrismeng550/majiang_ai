# D2 离线验证报告：死牌「消失迟滞」视图防闪烁器（2026-12-25）

## 0. 结论（先说结果）

**不建议接入生产（默认 `enabled=False`）。** 理由有三条，全部是实测数字：

1. **收益只在一个缓存出现，另两个缓存零效果**：选定档 `exit_grace_s=0.3 + hold_min_hits=2` 在 40-100 稠密把闪烁往返从 34 降到 25（-26%），但在 40-100 稀疏与 280-320 留出的保活触发次数都是 **0**（`held=0`），三缓存指标一字不变——因为它依赖「0.3s 内同一行再次出现」，而实测**消失到重现的间隔中位数**稠密 0.6s、稀疏 1.8s、留出 1.8s，短宽限根本接不到。
2. **代价不是零**：稠密段 P 0.8645→0.8603（-0.42pp，勉强在 0.5pp 容忍内）、R 0.8196→0.8287（+0.91pp），但 **churn 总量反而变差 137→145**（`removed 70→60` ✓、`renamed 33→37` ✗、`order_inversions 34→48` ✗）——保活行插回原位会把后续在场行的相对顺序挤乱，视图顺序更抖。
3. **被保活的行一半是错的**：稠密段保活行共 20 条参与 GT 核对，其中牌名正确只有 10 条（**50%**），明确错牌名 3 条、该位置在真值里根本没有牌 7 条。grace 越大命中率越低（0.3s→50%、0.6s→40%、1.2s→34%、2.0s→27%）。也就是说，闪没的根因是**上游把那行判为不可信**（低置信/未静止/牌名矛盾/已易主），视图层硬保活等于把错误信息留在牌河里，与已被否决的 sticky 锁名是同一条失败路径的轻度版本。

核心原则遵守情况：全程 **没有任何锁死牌名** 的代码路径（`tile` 恒跟随同身份当前输入行）、**没有阻断真新牌**（`enter_min_frames=1` 新条目立即进）、`enabled=False` 时逐位等价直通。这三条都有单测锁定。

---

## 1. 基线核对（复刻生产链路，误差要求 <0.002）

链路按 `live_server.py:2995-3011` 原样复刻：`history_rows()` → `_drop_stale_occluded_history(max_misses=8)` → `filter_dead_history_rows(hide_occluded=True)` → `_filter_hand_band_history` → `apply_fp_filter(now_t, tracks)`，再用 `dead_ledger_eval_lib.L.eval_frames`（labels_v4 全量快照 + 45px 一对一）打分。

| 缓存 | 期望 P/R/Top1 | 实测 P/R/Top1 | ΔP | ΔR | 期望 churn | 实测 churn | 闪烁往返(≤2s) | 消失事件 |
|---|---|---|---|---|---|---|---|---|
| 40-100 稠密 | 0.8645/0.8196/0.964 | 0.8645/0.8196/0.964 | +0.0000 | +0.0000 | 70/33/34 | 70/33/34 | 34 | 70 |
| 40-100 稀疏 | 0.7717/0.6514/0.895 | 0.7717/0.6514/0.895 | +0.0000 | +0.0000 | 39/22/12 | 39/22/12 | 13 | 34 |
| 280-320 留出 | 0.9231/0.8372/1.0 | 0.9231/0.8372/1.0 | +0.0000 | +0.0000 | 33/11/2 | 33/11/2 | 15 | 39 |

三个缓存 **Δ 全部为 0.0000**，口径与主会话给定基线完全一致，后续对比可信。

---

## 2. 网格结果（只用稠密+稀疏调参，共 36 个变体）

判据：`ΔP ≥ -0.5pp` 且 `ΔR ≥ -0.5pp`（两个调参缓存都要满足）记为可行；目标是 churn 与闪烁往返下降。

| 变体 | 稠密 ΔP | 稠密 ΔR | 稠密 removed/renamed/ord | 稠密闪烁 | 稠密保活命中率 | 稀疏 ΔP | 稀疏 ΔR | 稀疏闪烁 | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| grace=0.0,enter=1 | 0.0 | 0.0 | 70/33/34 | 34 | 0.0 | 0.0 | 0.0 | 13 | ✓可行 |
| grace=0.0,enter=2 | 0.0195 | -0.0276 | 66/26/20 | 29 | 0.0 | 0.0234 | -0.0581 | 6 | ✗掉点 |
| grace=0.15,enter=1 | 0.0 | 0.0 | 70/33/34 | 34 | 0.0 | 0.0 | 0.0 | 13 | ✓可行 |
| grace=0.15,enter=2 | 0.0195 | -0.0276 | 66/26/20 | 29 | 0.0 | 0.0234 | -0.0581 | 6 | ✗掉点 |
| grace=0.3,enter=1 | -0.0069 | 0.0091 | 58/37/48 | 24 | 0.4783 | 0.0 | 0.0 | 13 | ✗掉点 |
| grace=0.3,enter=2 | 0.0159 | -0.0092 | 54/30/28 | 20 | 0.5217 | 0.0234 | -0.0581 | 6 | ✗掉点 |
| grace=0.45,enter=1 | -0.0069 | 0.0091 | 58/37/48 | 24 | 0.4783 | 0.0 | 0.0 | 13 | ✗掉点 |
| grace=0.45,enter=2 | 0.0159 | -0.0092 | 54/30/28 | 20 | 0.5217 | 0.0234 | -0.0581 | 6 | ✗掉点 |
| grace=0.6,enter=1 | -0.025 | 0.0122 | 53/38/52 | 18 | 0.3846 | 0.0 | 0.0 | 13 | ✗掉点 |
| grace=0.6,enter=2 | -0.006 | -0.0031 | 49/32/28 | 14 | 0.4103 | 0.0234 | -0.0581 | 6 | ✗掉点 |
| grace=0.75,enter=1 | -0.025 | 0.0122 | 53/38/52 | 18 | 0.3846 | 0.0 | 0.0 | 13 | ✗掉点 |
| grace=0.75,enter=2 | -0.006 | -0.0031 | 49/32/28 | 14 | 0.4103 | 0.0234 | -0.0581 | 6 | ✗掉点 |
| grace=0.9,enter=1 | -0.0352 | 0.0122 | 51/38/55 | 18 | 0.3333 | 0.0 | 0.0 | 12 | ✗掉点 |
| grace=0.9,enter=2 | -0.0196 | -0.0031 | 47/32/36 | 14 | 0.36 | 0.0234 | -0.0581 | 6 | ✗掉点 |
| grace=1.2,enter=1 | -0.0427 | 0.0122 | 50/38/54 | 18 | 0.3115 | -0.0429 | 0.0061 | 7 | ✗掉点 |
| grace=1.2,enter=2 | -0.0249 | -0.0031 | 46/32/36 | 14 | 0.339 | -0.0384 | -0.0459 | 5 | ✗掉点 |
| grace=1.6,enter=1 | -0.0447 | 0.0153 | 49/38/56 | 17 | 0.2857 | -0.0429 | 0.0061 | 7 | ✗掉点 |
| grace=1.6,enter=2 | -0.0296 | 0.0 | 45/32/37 | 12 | 0.3134 | -0.0384 | -0.0459 | 5 | ✗掉点 |
| grace=2.0,enter=1 | -0.049 | 0.0183 | 48/38/57 | 16 | 0.2692 | -0.0635 | 0.0092 | 6 | ✗掉点 |
| grace=2.0,enter=2 | -0.0368 | 0.003 | 45/32/40 | 12 | 0.2933 | -0.062 | -0.0459 | 3 | ✗掉点 |
| grace=0.3,enter=1,hits>=2 | -0.0042 | 0.0091 | 60/37/48 | 25 | 0.5 | 0.0 | 0.0 | 13 | ✓可行 |
| grace=0.3,enter=1,hits>=3 | -0.0014 | 0.0091 | 64/36/47 | 28 | 0.4286 | 0.0 | 0.0 | 13 | ✓可行 |
| grace=0.45,enter=1,hits>=2 | -0.0042 | 0.0091 | 60/37/48 | 25 | 0.5 | 0.0 | 0.0 | 13 | ✓可行 |
| grace=0.45,enter=1,hits>=3 | -0.0014 | 0.0091 | 64/36/47 | 28 | 0.4286 | 0.0 | 0.0 | 13 | ✓可行 |
| grace=0.6,enter=1,hits>=2 | -0.0224 | 0.0122 | 55/38/52 | 19 | 0.4 | 0.0 | 0.0 | 13 | ✗掉点 |
| grace=0.6,enter=1,hits>=3 | -0.0198 | 0.0122 | 61/37/50 | 24 | 0.3214 | 0.0 | 0.0 | 13 | ✗掉点 |
| grace=0.9,enter=1,hits>=2 | -0.0327 | 0.0122 | 53/38/54 | 19 | 0.3556 | 0.0 | 0.0 | 13 | ✗掉点 |
| grace=0.9,enter=1,hits>=3 | -0.0301 | 0.0122 | 59/37/53 | 24 | 0.2973 | 0.0 | 0.0 | 13 | ✗掉点 |
| grace=1.2,enter=1,hits>=2 | -0.0378 | 0.0122 | 52/38/54 | 19 | 0.3396 | -0.0438 | 0.003 | 8 | ✗掉点 |
| grace=1.2,enter=1,hits>=3 | -0.0327 | 0.0122 | 58/37/54 | 24 | 0.2955 | -0.0438 | 0.003 | 8 | ✗掉点 |
| grace=0.6,enter=1,states=active | 0.0 | 0.0 | 70/33/34 | 34 | 0.0 | 0.0 | 0.0 | 13 | ✓可行 |
| grace=0.6,enter=1,states=active,hits>=2 | 0.0 | 0.0 | 70/33/34 | 34 | 0.0 | 0.0 | 0.0 | 13 | ✓可行 |
| grace=1.2,enter=1,states=active | 0.0 | 0.0 | 70/33/34 | 34 | 0.0 | 0.0 | 0.0 | 13 | ✓可行 |
| grace=1.2,enter=1,states=active,hits>=2 | 0.0 | 0.0 | 70/33/34 | 34 | 0.0 | 0.0 | 0.0 | 13 | ✓可行 |
| grace=2.0,enter=1,states=active | 0.0 | 0.0 | 70/33/34 | 34 | 0.0 | 0.0 | 0.0 | 13 | ✓可行 |
| grace=2.0,enter=1,states=active,hits>=2 | 0.0 | 0.0 | 70/33/34 | 34 | 0.0 | 0.0 | 0.0 | 13 | ✓可行 |

读表要点：

- `grace=0.0 / 0.15, enter=1` 与基线**逐位一致**（ΔP=ΔR=0、闪烁 34 不变）——这验证了「宽限小于帧间隔时不产生任何副作用」，也说明修复后的实现在零参数下是安全的。
- 一旦宽限真正开始保活（grace≥0.3），**闪烁下降与 P 下降同时发生**：0.3s→闪烁 24 / P −0.69pp；0.6s→18 / −2.50pp；1.2s→18 / −4.27pp；2.0s→16 / −4.90pp。斜率约「每消 5 次闪烁付 1pp 精确率」。
- `enter_min_frames=2` 看着最漂亮（稠密闪烁 34→29、P 还 +1.95pp），但它是靠**延迟真新牌上屏**换来的（稠密 R −2.76pp、稀疏 R −5.81pp），违反「绝不阻断真新牌进入」，只作为副作用记录，见第 4 节。
- 收紧变体 `hold_min_hits=2/3` 能把 P 损失压回容忍线内（0.3s+hits≥2：ΔP −0.42pp、R +0.91pp、闪烁 34→25），这是**唯一可行且有收益**的组合，即本次选定档；但稀疏/留出两档它的保活次数为 0，完全无效果。

---

## 3. 选定档三缓存明细

参数：`grace=0.3,enter=1,hits>=2` → `{"exit_grace_s": 0.3, "enter_min_frames": 1, "hold_min_hits": 2}`

| 缓存 | P 前→后 | R 前→后 | Top1 前→后 | removed | renamed | order_inv | 闪烁往返 | 保活触发次数 | 保活行GT命中 |
|---|---|---|---|---|---|---|---|---|---|
| 40-100 稠密 | 0.8645→0.8603 | 0.8196→0.8287 | 0.964→0.9644 | 70→60 | 33→37 | 34→48 | 34→25 | 59 | 0.5 |
| 40-100 稀疏 | 0.7717→0.7717 | 0.6514→0.6514 | 0.895→0.895 | 39→39 | 22→22 | 12→12 | 13→13 | 0 | 0.0 |
| 280-320 留出(单次) | 0.9231→0.9231 | 0.8372→0.8372 | 1.0→1.0 | 33→33 | 11→11 | 2→2 | 15→15 | 0 | 0.0 |

稠密段内部计数（201 帧）：`present=1193, held=59, removed_after_grace=40, entered=72, handover_retired=21, enter_delayed=0`，输出中保活行合计 38 行。可见机制确实在跑，但样本量小（38 行 / 1193 行 ≈ 3%），所以收益与副作用都有限。

---

## 4. `enter_min_frames=2` 的副作用（单列，按要求）

| 缓存 | P | R | Top1 | 闪烁往返 | 说明 |
|---|---|---|---|---|---|
| grace=0.0 稠密 | 0.884(+0.0195) | 0.792(-0.0276) | 0.9774 | 29 | ΔR=-0.0276 |
| grace=0.0 稀疏 | 0.7951(+0.0234) | 0.5933(-0.0581) | 0.8981 | 6 | ΔR=-0.0581 |
| grace=0.6 稠密 | 0.8585(-0.006) | 0.8165(-0.0031) | 0.9639 | 14 | ΔR=-0.0031 |
| grace=0.6 稀疏 | 0.7951(+0.0234) | 0.5933(-0.0581) | 0.8981 | 6 | ΔR=-0.0581 |
| grace=2.0 稠密 | 0.8277(-0.0368) | 0.8226(+0.003) | 0.9607 | 12 | ΔR=0.003 |
| grace=2.0 稀疏 | 0.7097(-0.062) | 0.6055(-0.0459) | 0.8761 | 3 | ΔR=-0.0459 |

结论：`enter_min_frames=2` 能让 P 升 1.95/2.34pp、闪烁降到 29/6，但**R 同时掉 2.76/5.81pp**，等于「真新牌晚上屏 1 帧」换「少闪」，直接违反任务红线，**不可作为默认**；若产品明确认为「新牌晚 0.3s 出现」可接受，可单独讨论。

---

## 5. 机理诊断（为什么这条路走不通，以及若要继续该往哪打）

1. **闪没的真实原因是「上游判该行不可信」，不是「视图抖动」**。消失事件的间隔中位数：稠密 0.6s、稀疏 1.8s、留出 1.8s。要用视图层盖住，宽限就得开到 ≥1.8s，而 1.8s 宽限实测 P −4.9pp、保活命中率只剩 27%——保住的多数是错牌。这与已被否决的 sticky 锁名/只增不删（P 崩到 0.27/0.22）是同一条失败路径的轻度版。
2. **保活还会搅乱顺序**：选定档 order_inversions 从 34 升到 48（+41%）。原因是保活行插回「上次位置」时，会把后面的在场行整体后移，在 45px 一对一匹配下形成新的逆序对。所以「防闪烁」和「防顺序抖」在这个方案里互相冲突。
3. **重要字段事实（供主模型改进白名单）**：我原以为可以按轨迹状态白名单只保活「正常可见」的行，实测 `history_rows()` 出口行**根本没有 `track_state`/`status` 字段**（取值全为 `None`），实测状态白名单变体在三个缓存上保活次数都是 0、指标与基线完全一致。可用的行字段是：`tile, conf, share, uncertain, box, zone, zone_source, zone_uncertain, owner_unknown, owner_source, origin_ambiguous, confirmed, marked, predeal, origin_zone, origin_conf, origin_side, ev_hand, ev_origin, ev_turn`；轨迹态（stable/reappeared/collision/confirmed/unknown）需要主模型从 `table_tracks` 侧或给 `history_rows()` 增补字段后才能用于准入判断。
4. **更值得做的替代方向**（按性价比）：
   - a) 降低消失本身：这些行消失多因 `apply_fp_filter` 的「低置信且未静止」与 `filter_dead_history_rows` 的 occluded 隐藏。可改为「**已入帐且曾静止过**的行不再因单帧低置信被隐藏」（等价于把保活条件从时间维换成证据维），既不动牌名也不会把错牌留 1.8s。这条可以在现有 `fp_filter_cand.apply_fp_filter` 参数上直接试（它有 `min_hits/min_share/max_misses_visible` 等门）。
   - b) 视图顺序固定：用 `track_id` 的稳定排序键（主模型 R2 已做 `MAHJONG_UNOWNED_SEQ_ORDER`）先解决顺序抖，再看剩余闪烁还剩多少。
   - c) 若仍要时间维迟滞，应把宽限做成**按消失原因分流**：被 hand 带/遮挡临时挡掉的 → 可宽限；被牌名矛盾/规则冲突判不可信的 → 不宽限。这需要 `history_rows()` 携带原因标记（当前没有）。

---

## 6. 验证记录（原文）

````
$ .venv/Scripts/python.exe -X utf8 -m pytest tests/test_dead_exit_hysteresis.py -q --no-header
18 passed in 0.13s
````

离线评测命令与首轮输出（基线核对部分原文）：

````
$ .venv/Scripts/python.exe -X utf8 outputs/pkg_live/e_exit_hyst_eval.py
  dense    P=0.8645 (Δ+0.0000) R=0.8196 (Δ+0.0000) Top1=0.964 churn=70/33/34 闪烁往返=34 消失事件=70 OK
  sparse   P=0.7717 (Δ+0.0000) R=0.6514 (Δ+0.0000) Top1=0.895 churn=39/22/12 闪烁往返=13 消失事件=34 OK
  holdout  P=0.9231 (Δ+0.0000) R=0.8372 (Δ+0.0000) Top1=1.0 churn=33/11/2 闪烁往返=15 消失事件=39 OK
  选定 grace=0.3,enter=1,hits>=2 → 留出段（仅 1 次）P=0.9231(Δ+0.0000) R=0.8372(Δ+0.0000) churn 33/11/2→33/11/2 闪烁 15→15 保活触发=0
  wrote e_exit_hyst_results.json
````

说明：全程**未加载 ONNX、未跑 1x 实时、未跑 bench_dynamic、未跑全量 pytest**；只读已有 pickle 缓存做纯 Python 回放。未执行任何 `git add/commit/checkout/stash/reset/clean`，未修改、恢复或删除任何既有文件。

## 7. 交付物

- `mahjong/dead_exit_hysteresis.py`（`DeadExitHysteresis`，接口含 `enabled=False` 一键回退；额外可选收紧参数 `handover_px / hold_min_hits / hold_states` 均有默认值，不改变默认语义）
- `tests/test_dead_exit_hysteresis.py`（18 例：零宽限逐位等价直通、宽限内保活不闪、超期真删、tile 跟随当前输入不锁名、人工行同样不锁名、保活项留在原位不插队、同位置易主退位不叠两条、`enter_min_frames=2` 延迟新牌、无 track_id 时按 seq/位置退化身份、无法定身份行不吞、不改输入对象、时间回退清状态、hold_min_hits/hold_states 收紧行为）
- `outputs/pkg_live/e_exit_hyst_eval.py`（链路复刻 + 基线核对 + 36 变体网格 + 保活行 GT 命中诊断 + 闪烁往返统计 + 留出单次终验）
- `outputs/pkg_live/e_exit_hyst_results.json`（全部原始数字）
- 本报告

## 8. `git status --short` 原文

````
?? mahjong/dead_dup_merge.py
?? mahjong/dead_exit_hysteresis.py
?? outputs/pkg_live/abpd_OFF_0.json
?? outputs/pkg_live/abpd_OFF_1.json
?? outputs/pkg_live/abpd_OFF_2.json
?? outputs/pkg_live/abpd_OFF_3.json
?? outputs/pkg_live/abpd_OFF_4.json
?? outputs/pkg_live/abpd_ON_0.json
?? outputs/pkg_live/abpd_ON_1.json
?? outputs/pkg_live/abpd_ON_2.json
?? outputs/pkg_live/abpd_ON_3.json
?? outputs/pkg_live/abpd_ON_4.json
?? outputs/pkg_live/bench_white_off.json
?? outputs/pkg_live/bench_white_on.json
?? outputs/pkg_live/d_dead_dup_eval.py
?? outputs/pkg_live/d_dead_dup_results.json
?? outputs/pkg_live/e_exit_hyst_eval.py
?? outputs/pkg_live/e_exit_hyst_results.json
?? outputs/pkg_live/main_deadledger_baseline_clean.json
?? outputs/pkg_live/main_deadledger_track_ab.json
?? outputs/pkg_live/main_deadledger_track_ab.py
?? outputs/pkg_live/main_hysteresis_view_ab.json
?? outputs/pkg_live/main_hysteresis_view_ab.py
?? outputs/pkg_live/main_ledger_churn_baseline.json
?? outputs/pkg_live/main_ledger_fullsnap_baseline.json
?? outputs/pkg_live/main_ledger_gt_baseline.json
?? outputs/pkg_live/main_locked_gate_ab.json
?? outputs/pkg_live/main_locked_gate_ab.py
?? outputs/pkg_live/main_monotonic_ledger_ab.json
?? outputs/pkg_live/main_monotonic_ledger_ab.py
?? outputs/pkg_live/main_rt_deadledger_ab_raw/
?? outputs/pkg_live/main_sf_guard_ab.json
?? outputs/pkg_live/main_sf_guard_ab.py
?? outputs/pkg_live/main_sf_guard_grid2.json
?? outputs/pkg_live/main_sf_guard_grid2.py
?? outputs/pkg_live/main_sf_guard_holdout.json
?? outputs/pkg_live/main_view_cands.pkl
?? outputs/pkg_live/main_view_order_test.py
?? outputs/pkg_live/main_view_order_test2.py
?? outputs/pkg_live/pdense_NEW_r4.json
?? outputs/pkg_live/pdense_OLD_r5.json
?? outputs/pkg_live/prof_1x_phases.json
?? outputs/pkg_live/report_d_dead_dup.md
?? outputs/pkg_live/rt_sweep_A_r0.json
?? outputs/pkg_live/rt_sweep_A_r5.json
?? outputs/pkg_live/rt_sweep_B.json
?? outputs/pkg_live/rt_sweep_C.json
?? outputs/pkg_live/rt_sweep_D.json
?? outputs/pkg_live/rt_sweep_E.json
?? outputs/pkg_live/rt_sweep_E_r1.json
?? outputs/pkg_live/rt_sweep_E_r3.json
?? outputs/pkg_live/rt_sweep_F.json
?? outputs/pkg_live/rt_sweep_G.json
?? outputs/pkg_live/rt_sweep_G_r2.json
?? outputs/pkg_live/rt_sweep_G_r4.json
?? tests/test_dead_dup_merge.py
?? tests/test_dead_exit_hysteresis.py
````
