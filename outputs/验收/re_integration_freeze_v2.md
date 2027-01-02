# 四线接口冻结总表 v2（新1 第十六轮·接线冲刺 · 并行上屏）

- **v1→v2 变更**：纳入并行上屏**四新开关族（6 键）**——DS 中央二次识别（CENTRAL_REZOOM/REZOOM_DEBUG_VIEW）、RT 死牌冻结（DEAD_FREEZE_VIEW/DEAD_FREEZE_DELAY）、Qwen 归属显示（OWNER_DISPLAY）、DD 旁路副露（MELD_SIDEBAND）；v1 的 12 开关全部维持不变。基线更新：**1797→1836 收集 / selfcheck 131→144**（本轮实测）。
- **冻结依据**：GT 定版 sha16=`7e876951792313d2`（引用注 sha，变更须新版本）；全部开关默认关字节等价含 API；`re_integration_gate_check.py --strict` = **GATE PASS**（18/18 开关一致 + 工作区=HEAD 提交态 143 键无漂移）——**本 PASS 即真机上屏前置**。
- 基础面（12 开关/锁序/复位要求）沿用 v1（`re_integration_freeze_v1.md`）不改；本 v2 只增不改。

## A2. v2 新增四开关族（模块/输入/输出/开关/负责人/版本锚）

| # | 模块 | 接口/输入 | 输出（上屏可见） | 开关（默认值） | 负责人 | 版本锚 | 接线拓扑 |
|---|---|---|---|---|---|---|---|
| 13 | 中央二次识别 `mahjong/rezoom_vote.py` | frame+box+t+row_key（CentralRezoomVoter：zoom2.0/窗2.0s/票史12/min_conf0.30/agree_need2） | tile+conf+n_votes+vote_hist+changed+source=rezoom_vote_v1；DEBUG_VIEW 三联图预览 | `MAHJONG_CENTRAL_REZOOM=0` / `MAHJONG_REZOOM_DEBUG_VIEW=0` | **DS** | R15 `65aa250` | 生产主链零改动（模块零消费点，离线缓存量化 on=off Δ0） |
| 14 | 死牌冻结显示层 `mahjong/dead_freeze_view.py` | on_ledger_events 显式事件流+derive_events（confirmed 标记+delay 2.0s 准入） | freeze_table 深拷贝零跳动（removed/renamed/order_inv 全零） | `MAHJONG_DEAD_FREEZE_VIEW=0` / `MAHJONG_DEAD_FREEZE_DELAY=2.0` | **RT** | R15 `70c9b12` | live_server `_apply_river_tail_view` 末端 If 门块 11 行（开关 0 短路不 import，逐字节一致） |
| 15 | 归属显示数据层 `mahjong/owner_display.py` | 影子四表（两级 settled/provisional/unresolved 映射冻结） | `view[owner_display_v1]` 纯增量 9 键 schema+Row 11 键；**OWNER_DISPLAY=1 且 EVENT_LAYER_SHADOW=1 才显示，无影子不造假** | `MAHJONG_OWNER_DISPLAY=0` | **Qwen** | R15 `645e451` | `_auto_worker` 影子块后默认关 If 块 13 行+glasses 消费尾段（开关 0 不产 view 逐字节不变） |
| 16 | 旁路副露事件层 `mahjong/meld_sideband.py` | 鸭子类型只读快照（mem.melds/pending/_tracks/_gone，零写 mem） | 事件五类冻结（peng/ming_gang/an_gang_candidate/peng_gang/peng_pending）14 字段（candidate=true 只上屏候选态） | `MAHJONG_MELD_SIDEBAND=0` | **DD** | R15 `c2d9690` | tm_melds.py 冻结零改动（旁路新建，生产链路零 import） |

**v2 上屏矩阵（并行上屏开关组合）**：v1 组合（影子+确认门+账本观测+节拍）+ #13–#16 四族开关同窗开启；**每族独立开关、独立回默认**；收尾复位清单扩至 18 项。

## B2. 真机打开方式（v2 增量）

- 块六（RT 清单 v3.4 新增·死牌冻结上屏对照）：`MAHJONG_DEAD_FREEZE_VIEW=1`（DELAY=2.0 维持）→ 静止率判读线 ≥90%+镜头位移错位案例记录 → 产物 `real_dead_freeze_<日期>.md`。
- 归属显示：`MAHJONG_OWNER_DISPLAY=1` **必须伴随** `MAHJONG_EVENT_LAYER_SHADOW=1`（无影子不造假——双开关语义冻结）。
- 二次识别/旁路副露：`MAHJONG_CENTRAL_REZOOM=1` / `MAHJONG_MELD_SIDEBAND=1`（离线量化已定版：rezoom on=off Δ0 方向证据、sideband 冻结面 claim 型 8 条 solid_miss=0）。
- 窗口清单：RT **v3.4 四线版**（六块：块一节拍+块三+块四双轨+块五 ABBA+块二重启+**块六死牌冻结**），60–75 分钟，日期待用户指定。

## C2. 验收画面说明（v2 增量）

| 线 | 画面/位置 | 验收判据 |
|---|---|---|
| DS | rezoom_preview 三联图 / DEBUG_VIEW | 放大框+投票标注；on/off tile Δ0（离线定版） |
| RT | table_history 末端 | 冻结表零跳动（removed/renamed/order_inv=0），漏检帧不回填（显示稳定优先） |
| Qwen | glasses view `owner_display_v1` 键 | 两级 tier 标注（settled/provisional/unresolved）；无影子时**不出现该键**（不造假） |
| DD | sideband 事件导出 | 五类事件 14 字段；candidate=true 只上屏候选态不上屏实判 |

## D2. 单测与门禁（v2 状态）

- `re_integration_gate_check.py` 升 v2：FREEZE_TABLE 12→18 键；**--strict GATE PASS**（本轮实测，工作区=HEAD 143 键）；--bogus 拒收 ✓。
- 各线自带单测：DS rezoom 14 例 / RT dead_freeze 10 例 / Qwen owner_display 9 例 / DD sideband 6 例——全绿随各线 R15 报告；selfcheck 144（S23 十三断言，新3 R16）。
- flags 复算：**registered=143 / consumed=164 / violations=0 / zombies=0，exit 0**（四线消费点全部落位，上轮 MELD_SIDEBAND 僵尸瞬态已闭环）。

## E2. 离线量化与 denom（v2 口径）

- 各线离线量化首数已定版：DS rezoom（on=off Δ0，join-by-name 幸存者偏差如实申报）、RT churn off207→on0 全零、Qwen owner_display（settled-join 5/5 同向+两级显示价值点）、DD sideband（冻结面 8 条 solid_miss=0，GT 段内副露类=0 无分母改人工帧核对 n 小声明）。
- denom 口径防混引：沿用 `re_denom_calibration_v1.md` 三口径+各线新分母（settled-join n≤2/provisional n≤2/snap39/rows327）——**全部 <<60 小样本声明强制同报，不构成质量结论，分母扩大依赖 GT 扩段**。

## F2. 携行纪律执行记录（v2 附注）

- 五线 R15 携行零未声明（报告面逐 commit 核对全零）✓；但出现**"flags.py 整文件 staged 随批带入"灰区两例**：DD `c2d9690` 携 DS 两行（DD 声明"只加一行"与实际+3 不符→DS R15 补声明归属）；RT `70c9b12` 携 Qwen OWNER_DISPLAY 行（RT 声明"无携行"→Qwen R15 披露"被整文件 staged 随批带入"待追认）。**纪律 v1 增补条款建议**：共享文件（flags.py/live_server.py）提交前必须 `git diff --cached -- <共享文件>` 逐行核对，非本线行即时退回或声明——升 v2 待大脑追认。

*冻结：2027-01-02 18:45；新1 第十六轮；接线冲刺只做接线与可验证效果，离线预案冻结；gate check PASS=真机前置；接口先冻结、开关默认关字节等价含 API、留出段 280–320 封存。*
