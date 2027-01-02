# owner 归属显示数据层 v1——接口冻结（Qwen 第十五轮 2027-01-02）

状态：**接口先冻结**（本文档先于实现落盘；实现必须逐字段匹配本 schema，实现偏离即接口违规）。
基于版本：开工基线 `f65e5aa`（Qwen R14）。用户令：并行上屏（归属显示线可开工接线），扩段真机趟并入统一窗口不单独跑（离线预案冻结）。

## 1. 定位与纪律边界

- **影子转显示**：数据唯一来源 = 事件层影子五表（Observation/CandidateEvent/LedgerRow/TrackLink/OwnerResolution），经 `EventShadowHook` 只读快照进入视图装配。**不回写任何生产结构、不参与任何判定**——本层是显示数据层，不是判定层。
- **两级显示**：`settled`（已定）/ `provisional`（推断）/ `unresolved`（未决），分级规则见 §3.3，由 OwnerResolution 的 `source`+`confidence` 映射，不引入新求解。
- **开关默认关字节等价含 API**：`MAHJONG_OWNER_DISPLAY` 默认 `"0"`；关时 `view` 字典键集合与内容逐字节不变（连 `owner_display_v1` 键都不出现）。开时新增键为**纯增量**，既有键零改动。
- **归属关闭语义一致**：`owner_enabled=False` 时本层不产（与现有"归属关闭裁掉归属语义"条款一致）。
- **严格因果**：显示行必须 `first_t <= t_view`，影子表里比当前视图时刻更晚的行不得回显（禁未来帧泄漏，与 strict_causal_river 纪律同族）。
- **跨表行身份**：`row_key = "{tile}@{first_t 3位}"` 内容键（R11 教训：lid 编号跨表/跨趟漂移，身份必须用内容键）。

## 2. 接线拓扑（先冻结）

```
_auto_worker（默认关 If 块，MAHJONG_OWNER_DISPLAY）
  └─ 读 record._event_shadow_hook（影子钩子，须 MAHJONG_EVENT_LAYER_SHADOW=1 才存在）
  └─ owner_display.snapshot_for_display(hook) → res["owner_display_inputs"]（紧凑只读快照）
glasses.build_glasses_view（签名不变）
  └─ auto["owner_display_inputs"] 存在且 owner_enabled → owner_display.build_owner_display(...)
  └─ view["owner_display_v1"] = {...}（纯增量键；不存在时键缺席）
  └─ view["notes"] 末尾追加 1 行摘要（开时才有）
HUD 前端：notes 渲染零 JS 改动（notesEl 既有渲染路径）；结构化键供后续 chip 渲染消费（本轮不动模板）。
```

- 双开关语义：`OWNER_DISPLAY=1 且 EVENT_LAYER_SHADOW=1` 才有显示；只开 OWNER_DISPLAY 无影子输入 → 静默无显示（如实：不造假数据）。
- `_make_handler` 零改动（AST 守卫锁死）；接线只在 `_auto_worker` 白名单块（守卫 `_DEFAULT_OFF_HOOKS` 追加登记）。

## 3. `owner_display_v1` 冻结 schema

### 3.1 顶层（view["owner_display_v1"]）

| 字段 | 类型 | 语义 |
|---|---|---|
| `version` | str | 恒 `"owner_display_v1"` |
| `source` | str | 恒 `"event_shadow"` |
| `tier_counts` | dict[str,int] | `{"settled":int,"provisional":int,"unresolved":int}`（因果过滤后全量计数） |
| `contradiction_count` | int | 最新 resolution 带 contradiction 的行数 |
| `total_rows` | int | 因果过滤后进入显示口径的账本行数（非 superseded） |
| `shown_rows` | list[Row] | 按 first_t 升序取尾部 ≤ `limit`（默认 8）条 |
| `truncated` | bool | total_rows > len(shown_rows) |
| `shadow_frames` | int | 影子钩子已喂帧数（透传 EventShadowHook._frames，0=影子还没跑） |
| `summary_note` | str | 追加进 view["notes"] 的摘要行原文 |

### 3.2 Row（shown_rows 元素）

| 字段 | 类型 | 语义 |
|---|---|---|
| `row_key` | str | `"{tile}@{round(first_t,3)}"` 内容身份键 |
| `lid` | int | 影子表 lid（参考值，跨趟不稳定——身份以 row_key 为准） |
| `kind` | str | `"discard"` / `"meld"` / `"unknown"` |
| `tile` | str | 牌名 |
| `first_t` | float | 首见时刻（3 位） |
| `tier` | str | `settled` / `provisional` / `unresolved` |
| `owner` | str | ZONES 之一或 `""`（未决） |
| `owner_source` | str | 映射后来源标签（§3.3） |
| `confidence` | float | 最新 resolution 的 confidence（无 resolution=0.0） |
| `contradiction` | bool | 最新 resolution.contradiction 非空 |
| `note_text` | str | 单行显示文案（§3.4） |

### 3.3 两级映射规则（冻结）

resolution.source → tier / owner_source 标签：

| source | tier | 标签 |
|---|---|---|
| `hand_anchor`（conf 1.0） | settled | 手锚(硬) |
| `meld_relay`（conf 1.0） | settled | 副露接力 |
| `hand_internal`（conf 0.5） | provisional | 手牌差分(软) |
| `hand_anchor_f8_expired`（conf 0.4） | provisional | 手锚F8超时(降权) |
| `rotation` / `rotation_bwd`（conf 0.5） | provisional | 轮转推断 |
| `unresolved` / `meld_owner_unknown` / 无 resolution | unresolved | 未决 |

兜底：未知 source 一律 provisional（conf<0.5 时 unresolved），并保留原 source 字符串——显示层不静默丢证据。

### 3.4 文案模板（冻结）

- settled：`影子·已定 {tile} @{first_t:.2f}s → {owner}（{标签}）`
- provisional：`影子·推断 {tile} @{first_t:.2f}s ~ {owner}（{标签} 置信{confidence:.2f}）`
- unresolved：`影子·未决 {tile} @{first_t:.2f}s`
- summary_note：`影子归属显示（显示层，不改生产判定）：已定{X}行·推断{Y}行·未决{Z}行·冲突{C}行；列尾{N}/{总}行（owner_display_v1）`

### 3.5 紧凑快照 `owner_display_inputs`（res 内中间结构，不暴露给 API 前端消费契约）

`{"rows": [{lid,kind,tile,first_t,owner,owner_source,confidence,contradiction}], "shadow_frames": int}`
——worker 侧 O(行数+resolution 数) 构建，无 dump 全表拷贝（防每帧 dump 成本）。离线脚本用 `inputs_from_tables(dump_tables)` 产出同构输入。

## 4. 真机打开方式（验收用）

1. 会话级（推荐，不改全局默认）：启动前 `set MAHJONG_EVENT_LAYER_SHADOW=1` + `set MAHJONG_OWNER_DISPLAY=1`，再 `start_cpu_fast_workbench.bat`（或一键脚本）；preset 会话 `flag_overrides` 亦可（`_ov_flag_tail` 走 `river_live_preset.ov_flag`）。
2. HUD 顶部归属开关须为开（`owner_enabled=True`），否则本层不产（归属关闭语义）。
3. 验收画面：底部"提示"notes 区出现一行 `影子归属显示（显示层，不改生产判定）：已定X行·推断Y行·未决Z行·冲突C行…`；牌河既有显示零变化；`/api/glasses/<sid>` 响应出现 `owner_display_v1` 结构化键（供调试面板/后续 chip）。
4. 关（默认）：上述行不出现、API 无该键、payload 与基线逐字节一致。

## 5. 与既有判据/前缀规范的关系

- 本层显示数字 = **显示口径**，不是影子验收判据；对照既有首数时 agree 3/3 必须同报 denom 小样本声明（n=3<<60 无统计意义，不外推）。
- 引用定版 GT 一律注 sha16 `7e876951792313d2`；本层不直接读 GT（GT 对照只在离线量化脚本出现）。
- 留出段 280–320：本层不引入任何真机采集；离线量化只读既有 60–160 趟产物。

## 6. 验收物清单（本轮）

1. 本接口文档（先冻结，先落盘）。
2. `mahjong/owner_display.py`（新模块，纯函数+快照器）。
3. 接线：`flags.py` 登记 1 行；`live_server._auto_worker` 默认关 If 块；server 守卫 `_DEFAULT_OFF_HOOKS` 追加；`glasses.build_glasses_view` 消费（签名不变）。
4. 单测 `tests/test_owner_display_r15.py`：schema 逐字段钉死、tier 映射、因果过滤、superseded 排除、归属关闭不产、开关开/关 view 键面等价。
5. 考古报告 `7筒115.03归属考古_v1.md`（任务②）。
6. 离线量化 `owner_display_offline_quant.py + _report.json`（任务③，denom 小样本声明随报）。
