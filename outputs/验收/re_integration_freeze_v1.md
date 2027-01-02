# 四线接口冻结总表 v1（新1 第十五轮·并行上屏 · 离线预案冻结版）

- **冻结依据**：GT 已定版（`gt_checked_60-160_gt_v1.json` sha16=`7e876951792313d2`，引用注 sha，变更须新版本）；基线 1797 收集 / selfcheck 131 PASS；全部开关**默认关字节等价含 API**。本表冻结后改动须走"新版本"流程（版本号 v1→v2 + 变更行标注）。
- **冻结范围**：真机并行上屏相关的**非默认开关接口面**（六面，四主线+两辅助）；历史存量键（默认即生产行为）不在上屏矩阵内，见 `mahjong/flags.py` 注释。

## A. 接口冻结总表（模块/输入/输出/开关/负责人/版本）

| # | 模块 | 接口/输入 | 输出（上屏可见） | 开关（默认值） | 负责人 | 版本锚 |
|---|---|---|---|---|---|---|
| 1 | 事件层影子 `mahjong/event_shadow.py`（worker 只读钩子） | worker 帧流+证据（--stride 可降频采样） | 四表 append-only（Observation/CandidateEvent/LedgerRow/TrackLink）落 `MAHJONG_EVENT_SHADOW_LOG_DIR` | `MAHJONG_EVENT_LAYER_SHADOW=0` | **Qwen**（模块） | 1710 轮 `82bae32` |
| 2 | 影子 confirmed_rows 视图（同模块） | 影子行+输入面 confirmed 标志 | confirmed_rows（discard 行需 confirmed_names>=2 两帧一致门） | `MAHJONG_SHADOW_CONFIRM_GATE=0` | **DS** | R7 `4c8d1c1` |
| 3 | 影子 alias 空间门（同模块） | alias 候选+box | 归族需 box IoU≥0.55；缺失=不可验证拒归族+`alias_gate_rejects` 显式计数 | `MAHJONG_SHADOW_ALIAS_IOU=0` | **Qwen** | R9 `a0573b6` |
| 4 | 影子降频采样（同模块） | 步长 N | 每 N 帧落证据+喂影子；N=1 逐帧等价 | `MAHJONG_EVENT_SHADOW_STRIDE=1` | **Qwen** | R9 `a0573b6` |
| 5 | hint 供给面 `live_server.py`（HandStabilizer 构造注入） | stable_min 覆盖（""=2/"1"/"0"） | hint 供给量变化（假阳性由 #6 兜底） | `MAHJONG_HS_STABLE_MIN=""` | **DS** | R10 `0c910f3` |
| 6 | hint 牌名校验（同模块） | hint+前 2s 手牌观测 | 假 hint 不喂锚（1换1 形态判假） | `MAHJONG_HAND_HINT_TILE_CHECK=0` | **DS** | R3 `572387e` |
| 7 | meld 账本观测口径 `tm_melds.py`（只读视图） | table_memory 副露/牌河状态 | `meld_ledger_rows_observational()` 观测行全落含 tentative（默认关=调用即 RuntimeError） | `MAHJONG_MELD_LEDGER_OBS=0` | **DD** | 1740 `115447a` |
| 8 | 杠类分账（同模块） | 杠类 4 张组+claimed 弃牌证据 | gang_source 五值枚举分账（claimed_discard 吸收行/其余 gang_skipped 审计行） | `MAHJONG_GANG_SOURCE_LEDGER=0` | **DD**（方案新2） | 1730 `7f5e4a4` |
| 9 | 端到端节拍埋点 `glasses_js.py`+worker | 前端 URL `?beatprobe=1` + worker env | `window.__RT_BEAT` + S0 前端节拍/S2 读帧/S3 处理/S4 序列化/S5 追拍落行 | `MAHJONG_E2E_BEAT_PROBE=0`（worker env；前端仅 URL 门控，生产 URL 不带参数零额外逻辑） | **RT** | 1710 `b948e29` |
| 10 | 杠候选证据链影子 `mahjong/gang_candidate.py`（纯离线） | 帧流+账本流 run_shadow | A/B/C 分级候选+10 证据码 | `MAHJONG_GANG_CANDIDATE_SHADOW=0` | **新2** | 1720 `abbe803` |
| 11 | F8 hint 降权影子（同模块） | hint 超时流 | 降权 0.8/3.0s 门限 0.3 | `MAHJONG_F8_HINT_DECAY_SHADOW=0` | **新2** | 1720 `abbe803` |
| 12 | GT 校对工具 `tools/gt_review/`（纯离线 CLI） | 视频路径+work 目录 | gt_checked 导出（**定版 sha16=7e876951792313d2**） | `MAHJONG_GT_REVIEW_TOOL=0`（仅工具内打开视频门控） | **新3** | 1720 `631003c` |

**上屏矩阵（并行上屏一次窗口的建议开关组合）**：#1+#2（影子+确认门）+ #7+#8（账本观测）+ #9（节拍）同窗开启；#3/#4 按采集趟需求；#10/#11 离线复盘非上屏必需；#12 校对用。全部开关验证默认态为 0 后，上屏窗结束**必须全部回默认**（字节等价面复位）。

## B. 真机打开方式（一次窗口验四线，锁序遵 RT 清单 v3.3）

1. **前置预检**：`_cpu_slot` 锁空、判据段 60–160 封线、留出段 280–320 不越（trace/薄壳双层断言已实测拒跨越）；全部开关默认态核对（单测脚本见 §D）。
2. **块一（RT 节拍，持共享锁）**：worker 进程 env `MAHJONG_E2E_BEAT_PROBE=1` 启动 + 前端 URL 追加 `?beatprobe=1` → 浏览器控制台验证 `window.__RT_BEAT` 非 undefined → S0–S5 落行。
3. **块四（DS/Qwen/DD 影子面并行，不持锁双轨）**：worker env `MAHJONG_EVENT_LAYER_SHADOW=1 MAHJONG_SHADOW_CONFIRM_GATE=1 MAHJONG_MELD_LEDGER_OBS=1 MAHJONG_GANG_SOURCE_LEDGER=1` → 影子四表落盘 + confirmed_rows 出行 + meld 观测行输出。
4. **块五（ABBA stride，持锁）**：`MAHJONG_EVENT_SHADOW_STRIDE=2` 四腿 off→on2→on2→off（判读线预声明已落档 Qwen R13）。
5. **收尾（强制）**：全部上屏开关回默认 0/""/1 → 单测脚本复验默认态 → 产物归档 `outputs/` 对应面 → 窗口关闭。
- **打开方式汇总**：worker 侧一律环境变量（启动前 set / 采集脚本参数透传）；前端侧仅 RT 用 URL 参数；无任何开关需要改代码或改 flags.py 默认值。

## C. 验收画面说明（用户在屏幕上看到什么）

| 线 | 画面/位置 | 验收判据 |
|---|---|---|
| RT | 浏览器 DevTools Console | `window.__RT_BEAT` 存在且 S0 节拍持续更新；采集侧 beat_rows 出现 S0–S5 六段行 |
| DS/Qwen | 影子日志目录（EVENT_SHADOW_LOG_DIR） | 四表 JSONL 逐帧追加；CONFIRM_GATE 开启后 confirmed_rows 只含 confirmed_names≥2 行；ALIAS_IOU 开启后 `alias_gate_rejects` 计数出现 |
| DD | 对账脚本 stdout / 观测行导出 | `meld_ledger_rows_observational()` 返回行含 tentative；杠类 4 张组带 gang_source 五值枚举字段 |
| 新2 | 离线 run_shadow 输出 | A/B/C 候选分级表（A 级 gate=0.95） |
| 新3 | gt_review CLI | 打开视频动作可用（工具门控）；导出文件 sha16=7e876951792313d2 |
| 全局 | 窗口结束 | 六开关全部回默认、`describe_flags` 与冻结表一致、生产链路字节等价面复位 |

## D. 单测（验收辅助，argparse 防呆）

`outputs/验收/re_integration_gate_check.py`：只读核验——①冻结表 12 开关在 `mahjong/flags.py` 存在且默认值与表一致；②GT 定版 sha16 硬校验（不符即拒）；③DS 首数 json `plan_mode=false` 核验；④（`--strict`）全部 137 键默认值与本表快照比对。退出码 0=冻结态完好。

## E. 离线量化与 denom 口径（防混引）

见 `re_denom_calibration_v1.md`（DS 首数 denom=1 与 Qwen denom=3 口径差异落档）。**一切首数引用注线名+口径+denom+GT sha16=7e876951792313d2**；denom 小样本声明强制同报。

## F. 冻结声明

- 离线预案冻结：RT v3.3 / DS 线A线B 定版值 / DD 四口径 join / Qwen comparator_v3 均为本表引用的冻结版，执行期不再改预案；改动须新版本流程。
- 本表由新1 维护（监督面）；各线接口语义变更须先报大脑并同步本表 v2。

*冻结：2027-01-02 17:50；新1 第十五轮；接口先冻结、开关默认关字节等价含 API、判据先行、留出段 280–320 封存。*
