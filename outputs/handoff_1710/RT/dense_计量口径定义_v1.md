# dense 追拍计量口径定义（RT/DS 统一版 v1.0）

> 2027-01-01 RT R7 轮落定；对齐对象：DS R5 自证（`DS_20270101_1715.md`）、DS R6 对账（`DS_20270101_1900.md`）、RT R4–R6 探针数据。
> 代码事实基线：commit `b863d8d`（`PLAY_DENSE_GAPS=(-0.6,-0.3)` 历史窗口）。

## 1. 三层计量口径（dense 链路）

| 层 | 定义 | 计数点 | 每事件理论上限 |
|---|---|---|---|
| **gap 档位** | 触发帧进入 dense 块后，`PLAY_DENSE_GAPS=(−0.6,−0.3)` 两档循环的迭代数（无论是否发起读取） | 代码审阅（live_server.py dense 块） | 2 |
| **aux 尝试** | `_aux_read(tt)` 实际发起的 `reader_aux.read_at` 调用（含失败/返回 None） | 探针 `wrapped_read_at`（seq>0 实例）| 2 |
| **grabbed（成功帧）** | `_aux_read` 返回非 None 且经 resize append 进 `recent_frames` 的帧 | 探针 aux_log（ok=True）| 2（=预算① PLAY_DENSE_MAX_FRAMES） |

**恒等关系**：`gap 档位 ≥ aux 尝试 ≥ grabbed`；`gap 档位 − aux 尝试` = 被 continue/break 跳过的档位（continue：tt 越界；break：实时 lag >2.3s 或 seek 失败）。

## 2. `_aux_read` 的三个调用点（关键口径澄清）

`_aux_read` 不止服务 dense 追拍（docstring 自述三用途）：
1. **dense 追拍**（触发帧 dense 块内，tt=t−0.6/−0.3）；
2. **t±0.35 回看探针**（暂停/回看补帧路径）；
3. **暂停补帧**（probes_left 路径）。

因此 **`_aux_read` 总调用数 ≠ dense 追拍数**。RT R7 单轮实测：`_aux_read` 总调用 48 = **dense 追拍 29**（触发帧 wall±1.5s 窗口内）+ **非 dense 19**（暂停探针/回看补帧）。

## 3. DS 与 RT 数字的对齐解释

| 数字 | 来源 | 口径 | 对齐 |
|---|---|---|---|
| DS"aux 读取 16 次"（165–185s） | DS R5 自证 | **gap 档位尝试数**：8 触发 × 2 档 = 16 | 与 RT"gap 档位"层对应 |
| DS"4 事件各 grabbed 2 帧、4 事件 0 grab" | DS R5 自证 | **grabbed 成功帧**：4×2 = 8 帧 | 与 RT"grabbed"层对应 |
| RT R7"aux_reads_total=48"（160–260s） | RT mini probe | `_aux_read` 总调用（含非 dense） | 含 19 次非 dense，**不可直接与 DS 16 对比** |
| RT R7"grabs 合计 29"（24 事件） | RT mini probe | dense 追拍成功帧 | **与 DS grabbed 同口径**，可直接对比 |
| RT R6"aux_reads_total=50 vs grabs 23" | RT mini probe | 同上（尝试含非 dense） | 差 27 = 非 dense 19 + 轮间波动 |

**统一表述规范**（后续报告引用 dense 追拍数时）：
- 引用"追拍成功帧数"用 **grabbed**（与 DS 可比）；
- 引用"档位尝试数"须注明 **gap 档位**；
- 引用 `_aux_read` 总调用必须注明 **含非 dense 调用**（暂停探针/回看补帧）。

## 4. 判定层口径（补充）

- **触发（dense_triggered）**：`_has_new_discard_track(res, run_t)` 返回 True——判据为条件链最后一项，触发即全部前置约束（playing/not fast/间隔≥2.0s/lag≤1.5s）通过；
- **0-grab 事件**：触发但 grabbed=0——成因三类：①相邻事件占用 `PLAY_DENSE_MIN_INTERVAL=2.0s` 配额（DS R6 结论）②实时 lag >2.3s break（target 持续推进，store 时点快照低估）③seek 失败（R7 全段 0 次）。

## 5. 实测数字总表（R7 单轮 160–260s，123 帧）

| 指标 | 值 |
|---|---|
| 触发（判定层通过） | 24 |
| gap 档位（24×2） | 48 |
| `_aux_read` 总调用（含非 dense） | 48 |
| dense 追拍 grabbed（成功帧） | 29（2帧×14、1帧×1、0帧×9） |
| seek 失败 | 0 |
| 未来帧违规 | 0 |
| 预算①每事件≤2帧 | 25/25 通过（R6）+ 24/24 通过（R7） |
| win 长度 ≥3（origin 门槛） | 触发事件内 14/42 次=33%，与 grabbed=2 一一对应 |
