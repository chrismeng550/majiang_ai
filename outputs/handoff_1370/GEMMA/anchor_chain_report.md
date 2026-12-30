# 归属锚链考古报告（GEMMA · 纯只读诊断）

日期：2026-12-30　仓库：`D:\ai\majiang_ai`　纪律：只读，未改任何生产/测试文件，未跑 pytest 之外命令，未碰 git。

背景：真机归属跨趟一致率 0.353（`outputs/handoff_1370/DD/report.md:19`），真机 owner_source 只有 turn/turn_recovered/origin/collision/det —— **hand 锚 0 次、meld 接管锚 0 次**（`outputs/handoff_1370/DD/owner_shadow_design.md:12`）。本报告把 hand 锚链、origin 锚链、meld 接管链逐环节追到 file:line，并给最小修法。

---

## 结论速览（三链状态）

| 链 | 状态 | 病根一句话 |
|---|---|---|
| hand 锚 | **断在源头第 0 环** | `hand_discard` 有产出，但喂给 `TableMemory.update` 的入口被 `MAHJONG_HAND_DISCARD_LABEL_HINT`（默认 0）整体短路 → `_hand_hint` 永远不设置 → `_hint_active` 恒 False → `ev_hand` 恒 False |
| origin 锚 | **产得出但只当弱证据，设计上就不进锁定** | origin 只参与 `_decide` 的归属猜测分支，判定结果无论多强都走 `zone_source="origin"` 且 `uncertain=not origin_strong`（0.80 强门槛），**没有任何一行把 origin 写进 `owner_locked` / `_next_turn` / `_anchored` 锁定判定** |
| meld 接管链 | **已接上但默认关 + 计数被过滤** | `_set_meld_override` 会同步 `_next_turn`（tm_melds.py:198-199），但 `live_meld_turn=live_tracking and env_flag_live("MAHJONG_LIVE_MELD_TURN")` 依赖环境；且副露牌本身在 `_rot_advance` 里被排除（table_memory.py:101），接棒只靠 override 不靠计数 |

---

## 一、hand 锚链：为什么真机 40s 内 0 次触发

### 链路逐环节（产生 → 消费）

1. **hand_discard 产生（真机有产出）**
   - v2 链路（默认开）：`live_hand_evidence.py:391-406` —— `is_discard` 成立（1 换 1 `settled_swap≥3帧` 或净少 1 张 `settled_less≥2帧` + `full_ok`）时 `return self._result(..., discard=removed[0], reason="discard", ...)`；摸切路径 `live_hand_evidence.py:382-384` 同样产出 `discard`。
   - v1 链路（回退）：`tm_hand_lock.py:65-66` —— `(one_swap or one_less) and stable_before>=stable_min and size_before>=min_hand` 时 `discard = removed[0]`。
   - live_server 侧取用：`live_server.py:995 _discard = hs.get("discard")`。

2. **消费分岔：内部 HandLock 吃掉了 discard，外部 TableMemory 被开关拦死**
   - `live_server.py:1008 if _discard and hand_lock.apply_discard(t, _discard):` —— discard 的唯一无条件消费方是 **HandLock（手牌锁定账本）**。
   - `live_server.py:1048-1052` 真正传给 `TableMemory.update` 的只有这一处：
     ```python
     tracked = memory.update(t, ..., hand_tiles=stable_tiles,
         hand_discard=(hs.get("discard") if _env_flag("MAHJONG_HAND_DISCARD_LABEL_HINT", "0") else None))
     ```
   - `MAHJONG_HAND_DISCARD_LABEL_HINT` 默认 "0"（`flags.py:124`，2026-12-27 为治"未翻亮先锁名"默认禁用）→ **真机 `hand_discard` 恒为 None**。
   - 旁证：`edge_link/server.py:133/631` 两条兼容适配器也硬编码 `hand_discard=None`。

3. **`_hand_hint` 设置点（被上一步短路）**
   - `table_memory.py:752-753`：`if hand_discard: self._hand_hint = (str(hand_discard), t)` —— hand_discard=None → `_hand_hint` 恒 None。
   - 消费点：`tm_turn.py:22-23 _hint_active` = `_hand_hint 非空 且 t-_hand_hint[1] <= hand_window(默认5.0s, tm_init.py:38/148)`。

4. **`_decide` 里 hand 证据的激活条件**
   - `table_memory.py:275 hand = tr.ev_hand if (replay and was_decided) else self._hint_active(t)` —— hint 恒 None → hand 恒 False。
   - 即使 hand 为 True，`table_memory.py:457-472` 还有轮转反 veto：`expected != "我"` 且 `_turn_certain` 时 hand 被降级为 False（:461）；`live_turn_recovery` 下才允许 hand 覆盖（:463-466），冲突时留空 `hand_conflict`（:470）。

5. **`ev_hand` 置真时刻**
   - 唯一主路径赋值：`table_memory.py:551 tr.ev_hand, tr.ev_claim, tr.ev_origin = hand, claim, used_origin` —— hand 只能来自 `_hint_active`。replay 重推时 `tm_turn.py:202-220` 要求 `tr.zone_source=="hand" and tr.ev_hand` 才作为强锚点重锚 `_next_turn`（:218）。
   - **因为第 2 环短路，真机 ev_hand 从未为 True，`owner_locked`（table_memory.py:593-594）自然也没机会由 hand 路径写入。**

### 判定：真机没喂 hand_discard，还是喂了条件不满足？
**是"没喂"** —— 上游手牌证据层实际产出了 discard（v2/v1 都有完整产出逻辑，且 HandLock 每次出牌都在消费它，见 live_server.py:1008），但 `live_server.py:1051` 的环境开关把喂给 TableMemory 的通道整体置 None。这不是 `_hint_active` 窗口（5s）或轮转 veto 的问题——**信号根本没过河**。

注意开关语义风险：`_env_flag`（flags.py:39-41）对**未设置**的环境变量取 default="0" → 关；但用户若显式 set 过该变量为任意非 0/false 值则会打开。真机判负跑法（start_cpu_fast_workbench.bat / river_live_preset.py:579-591 的 `cpu_river_preset_env()`）均未设置该键 → 关。

### 最小修法（不写代码）
- **改 `live_server.py:1051` 一行**：把"hand_discard 作牌名提示"与"hand_discard 作归属证据"两个用途解耦——归属用途不再受 `MAHJONG_HAND_DISCARD_LABEL_HINT` 门控（该开关继续管 table_memory.py:552-556 的 label 回填即可）。约 1-3 行。
- **风险**：中低。当初禁用是防"提前锁牌名"（注释 live_server.py:1042-1043），不是防归属判定；恢复归属通道后需确认 `_decide` hand 分支的轮转 veto（:459-470）与 hand_window=5s 不会引入"手牌误检→错钉相位"。建议首期只在 `live_turn_recovery` 开启时放开。

---

## 二、origin 锚链：origin_side/conf 到 owner_locked/轮转相位之间缺哪几行

### 采集与入轨（上游是通的）
- 追拍采集：`live_server.py:909-930`（主路径 `_estimate_origin_calibrated/_enhanced/detect_hand_origin`）+ `:1436-1440`（追拍帧挂账回填）、`:932-945`（pending_origins 按框回填）。
- 入轨：`table_memory.py:636-652`（update() 把 row 的 origin_* 装进 cands）→ `:115-127 _new_track` 写进 TileTrack → `:1174-1181 _observe` 未判定轨迹补记。
- 门槛：采集端 `ORIGIN_CAPTURE_MIN_CONF=0.60`（live_server.py:251，`live_origin.py:36-49 _origin_hint_usable`）；判定端 `origin_min_conf=0.60`、`origin_strong_conf=0.80`（live_sync.py:93，tm_init.py:59-60）。

### 断点：判定分支只产"弱归属"，无一行进锁定/相位
- `table_memory.py:286-291`：origin_ok / origin_strong 只在 `_decide` 内部作为**局部变量**。
- 三处使用全是"猜归属"级别：
  - 无上游时初值：`table_memory.py:426-428`（`zone_source="origin"`, `uncertain=not origin_strong`）；
  - claim 场景校验：`table_memory.py:440-445`；
  - 轮转场景：`table_memory.py:473-496` —— 与轮转一致时**弱 origin 故意不改来源**（:479-484，Step5B-R3 防恢复链断裂）；冲突时弱证据只降级为 `weak_conflict`（:491-493）。
- `owner_locked` 唯一写入点是 `table_memory.py:593-594`：`if self.live_tracking and zone in ZONES and not uncertain and not tr.user_fixed` —— origin 判定 `uncertain=not origin_strong`，conf≥0.80 才可能 uncertain=False；而真机 origin_conf 与 owner 一致率仅 0.28/0.30、right 侧从未出现（DD report.md:24-28），**实际达不到 0.80 强门**。
- 轮转相位侧：`_rot_advance`（tm_turn.py:105-118）的重锚白名单是 `tr.ev_hand or tr.user_fixed or tr.mark_key or zone_source in ("hand","claim","meld","turn_recovered","origin")`（:107-109、:115-116）——**zone_source=="origin" 只在"尚无锚点"分支（:105-112）能初始化计数器；一旦已有锚点，:115 的重锚白名单不含 "origin"**（只有 ev_hand/user_fixed/mark/claim）。`_anchored` 的置真条件（table_memory.py:597-601）也只认 hand/claim/user/mark/event，**不含 origin**。
- 设计意图明示：`tm_turn.py:210` 注释"手来向（origin）不算锚点——它与轮转冲突时本就应回待确认（origin_conflict）"。

### 判定
origin 链**不是断了而是被设计成弱证据**：采集→入轨→`_decide` 是通的，但从 `_decide` 到 `owner_locked`/`_next_turn`/`_anchored` 之间**没有任何一行代码把 origin 结果升级为锁定或相位重锚**。加上真机 origin 判别力（0.28）远低于 0.80 强门，等于永远只走 `uncertain=True` 的 origin 弱分支，HUD 上表现为 owner_unknown。

### 最小修法（不写代码）
- **改 `table_memory.py:593-594` 一处（约 +2~4 行）**：`uncertain=False` 且 `source=="origin"` 且 `origin_conf>=origin_strong_conf` 且 `origin_samples>=origin_strong_samples`（tm_init.py:123，默认 3）时也允许 `owner_locked=True`，并在 `_rot_advance` 重锚白名单（tm_turn.py:115-116）补 `"origin"`（强样本约束下）。**风险：中高** —— DD 数据显示 origin 跨趟不稳（left 74-88% 四家散布、两趟同侧结论相反，report.md:25-28），放开锁定会把感知偏置固化成错误锁定；必须先修采集端 right 缺失问题（report.md:49）。更稳的最小改法是只做"审计旁路"：给 row 加 `origin_agree_turn` 字段不动判定，等采集修好再升级。

---

## 三、meld 接管链：碰/杠事件是否喂进 _rot_advance

### 链路现状
1. **事件产生**：`tm_melds.py:243 _detect_melds`（live 主帧每帧调用，table_memory.py:1084）→ 确认后 `prev.claimed=True; prev.claimed_by=player`（:482-483、:505-506）。
2. **接棒锚点**：`_set_meld_override`（tm_melds.py:189-199）：`_meld_override=player`、`_next_override=player`、`_turn_certain=True`、`_anchored=True`，且 `live_rotation_counting` 开启时 **`_next_turn=player`（:198-199）——轮转计数器被重锚到副露者，这一步是接上的**。另一处直写 `_next_override=player`（:485-487）。
3. **开关门控**：`live_meld_turn=live_tracking and env_flag_live("MAHJONG_LIVE_MELD_TURN")`（live_sync.py:87）。`env_flag_live` 缺省 True（capabilities.py:189-196）→ **环境未设置时真机默认开**（flags.py:118 的 "" 默认值不影响 env_flag_live：`os.environ.get` 返回 None → default=True）。但 `_set_meld_override:191` 有 `if not self.live_meld_turn: return` 硬门——若会话把 MELD_TURN 置 0，整链归零。
4. **消费**：`_decide` 开头过期检查（table_memory.py:255-260，12s 超时）；`expected` 优先级 `_next_override > _meld_override > _next_turn`（:452-456）；消费即清（:606-609）；`_reattribute` 结尾恢复（tm_turn.py:232-238）。
5. **但计数路径本身把副露牌排除**：`_rot_advance`（tm_turn.py:101-102）`if tr.meld_id is not None or ... == "meld_zone": return` —— **副露牌不消耗轮转槽位**；`_advance_turn`（tm_turn.py:129-130）也跳过 meld_zone。这是有意设计（副露不是弃牌），副作用是：**接棒锚点完全依赖 `_next_turn=player` 的一次性重锚 + override 的 12s 时效**，锚点稀疏时（真机 meld 本就少，DD report.md:33）相位仍会漂。
6. **审计盲区**：接棒后的下一张牌走 `_decide` expected 命中 override，最终 `zone_source` 记 **"turn"**（table_memory.py:498），不是 "meld_takeover" —— DD 复盘看不到 meld 接管发生次数，等于链上发生了也数不出来（owner_shadow_design.md:24-25 同结论）。

### 判定
**事件→override→`_next_turn` 重锚这一段是接上的**（tm_melds.py:198-199）；断的是两处下游：① 真机 owner_source 里无 meld_takeover 可审计（记成 turn，table_memory.py:498）；② `_rot_advance` 排除副露牌 + override 12s 过期（table_memory.py:256-259）+ live_meld_turn 开关门控，三者叠加使接棒锚点在锚稀段起不到持续钉相位的作用。

### 最小修法（不写代码）
- **改 `_decide` 主路径收尾（table_memory.py:593-601 附近，约 +3~5 行）**：当 `live_meld_turn` 且本张 zone==消费掉的 `_meld_override`（或 hit `_next_override`）时，把 `zone_source` 记为 `"meld_takeover"` 而非 "turn"，并顺手把 `"meld_takeover"` 加进 `_rot_advance` 初始化白名单（tm_turn.py:109）与 `_last_strong_anchor`（tm_turn.py:88-89）清单。**风险：低** —— 纯诊断标注+白名单扩展，不改归属数值语义；对齐 owner_shadow_design.md:25 的建议。
- 开关层不建议动（env_flag_live 缺省已开）；若真机会话显式传过 MELD_TURN=0 需先核对 flag_overrides 快照。

---

## 四、给主线的优先级建议
1. **先修 hand 锚（live_server.py:1051 一行解耦，收益最大）** —— 手牌证据层每张出牌都在产 discard，只是没喂进 TableMemory；这是 0.353 拉升的第一杠杆（DD report.md:48 同判）。
2. **再补 meld_takeover 审计标注（table_memory.py:498 附近 +3~5 行）** —— 让接棒锚点可测量，再谈重同步。
3. **origin 锚暂缓升级为锁定** —— 先修采集端 right 缺失/跨趟翻转（感知层），否则锁定=固化噪声。
4. 修完重跑 `outputs/handoff_1370/DD/owner_drift_origin.py` 模拟，验证一致率随锚密度上升。

## 附：关键 file:line 索引
| 环节 | 位置 |
|---|---|
| discard 产出 v2 | mahjong/live_hand_evidence.py:391-406（摸切 :382-384） |
| discard 产出 v1 | mahjong/tm_hand_lock.py:65-66 |
| HandLock 消费 | mahjong/live_server.py:1008 |
| **喂 TableMemory 的唯一入口（被开关拦）** | **mahjong/live_server.py:1048-1052（开关 :1051）** |
| 开关默认 0 | mahjong/flags.py:124；语义 flags.py:39-41 |
| `_hand_hint` 设置 | mahjong/table_memory.py:752-753 |
| `_hint_active` | mahjong/tm_turn.py:22-23；hand_window tm_init.py:38/148 |
| hand 激活/轮转 veto | mahjong/table_memory.py:275、:457-472 |
| ev_hand 赋值 | mahjong/table_memory.py:551；replay 锚 tm_turn.py:202-220 |
| owner_locked 写入 | mahjong/table_memory.py:593-594 |
| origin 采集 | mahjong/live_server.py:909-930、:932-945、:1436-1440 |
| origin 入轨 | mahjong/table_memory.py:636-652、:115-127、:1174-1181 |
| origin 判定分支 | mahjong/table_memory.py:286-291、:426-428、:473-496 |
| origin 不作锚点的设计声明 | mahjong/tm_turn.py:210 |
| `_rot_advance` 重锚白名单 | mahjong/tm_turn.py:105-118 |
| `_anchored` 置真 | mahjong/table_memory.py:597-601 |
| meld 检测/接棒 | mahjong/tm_melds.py:243、:189-199、:482-487、:505-506、:527-530 |
| live_meld_turn 门控 | mahjong/live_sync.py:87；env_flag_live 缺省 True capabilities.py:189-196 |
| override 过期 | mahjong/table_memory.py:255-260；消费清除 :606-609 |
| 副露牌不进计数 | mahjong/tm_turn.py:101-102、:129-130 |
| takeover 记成 turn（审计盲区） | mahjong/table_memory.py:498 |
