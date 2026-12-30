# 归属第二档考古报告（GEMMA R15 · 纯只读诊断）

日期：2026-12-30　仓库：`D:\ai\majiang_ai`　纪律：只读，未改任何生产/测试文件，未跑 pytest 之外命令，未碰 git。
上轮（`outputs/handoff_1370/GEMMA/anchor_chain_report.md`）已定：hand 锚断在 `live_server.py:1051` 开关。本轮追三件事：① replay 重锚链会不会自动受益于 hand 解耦；② MELD_TURN 真机预设下的实际值；③ owner_confidence 打分与 HUD 隐藏链。

---

## ① `_reattribute`/`_last_strong_anchor` 重推链：hand 解耦后能否自动受益，还是还有第二道闸

### 消费的锚清单（重推时哪些算锚）
`_reattribute`（tm_turn.py:139-238）按链序逐张重判，锚分四类：
1. **event_frozen 牌**（tm_turn.py:166-185）：zone 确定 → `zone_conf=1.0`、`_turn_certain=True`、`_anchored=True`（:178）；
2. **user/mark 牌**（tm_turn.py:186-201）：`zone_source in ("user","mark")` → 同上，且 `live_rotation_counting` 开时重锚 `_next_turn=_next_of(zone)`（:198-199）；
3. **hand 牌**（tm_turn.py:202-220）：条件 `tr.decided and not tr.zone_uncertain and tr.zone in ZONES and tr.zone_source=="hand" and tr.ev_hand`（:202-205）→ 保持结论、`_anchored=True`（:216）、重锚 `_next_turn`（:217-218）。**注意 :210 注释明言 origin 不算锚点**；
4. **副露接棒恢复**（tm_turn.py:232-238）：`live_meld_turn and _meld_override in ZONES` → `_next_override=_meld_override`、`_next_turn=_meld_override`（:237-238）。

`_last_strong_anchor`（tm_turn.py:81-89）的强锚定义：`p.owner_locked or p.user_fixed or p.mark_key is not None or p.event_frozen or p.zone_source in ("hand","turn_recovered","origin")`（:88-89）——用于 `_decide` 的歧义降级传递（table_memory.py:346/:386）。

### replay 路径的完整证据流（hand 锚重放）
- `_decide(replay=True)` 时 hand 取历史证据：`table_memory.py:275 hand = tr.ev_hand if (replay and was_decided) else self._hint_active(t)`——**replay 不再读 `_hand_hint`，只看轨迹上已固化的 `ev_hand`**；
- 锁定牌快速通道：`table_memory.py:261-274`（`replay and live_tracking and tr.owner_locked and not user_fixed`）→ 直接当锚点沿用，`_rot_advance`（:273）；
- `ev_hand` 固化点：主路径唯一赋值 `table_memory.py:551 tr.ev_hand, tr.ev_claim, tr.ev_origin = hand, claim, used_origin`；hand=True 且判出"我"时 `owner_locked=True`（:593-594，live_tracking 下）。

### 结论：会自动受益，但有第二道闸
**受益路径成立**：上轮解耦 `live_server.py:1051` 后，`hand_discard` 进来 → `table_memory.py:752-753` `_hand_hint=(tile,t)` → `_decide` 实时路径 `_hint_active(t)=True`（tm_turn.py:22-23，hand_window=5s 内）→ 判出 `zone_source="hand"`、`ev_hand=True`（:551）→ 本帧与 replay 都有锚（:275 直读 ev_hand）→ `_reattribute` 第 3 类锚（tm_turn.py:202-220）自动生效，无需改 `_reattribute` 一行。

**第二道闸 = `ownership`（table_memory.py:122-123 / :145-146）**：`_reattribute` 与 `_advance_turn` 开头都先查 `if not self.ownership: return`——归属模块关着时整个重推链不跑。`ownership` 由 `live_sync.py:113 ownership=bool(cfg0.owner_toggle_allowed() and getattr(record,"owner_enabled",False))` 决定：真机 BASIC 档 `owner_toggle_allowed()=False`（capabilities.py:273-275，`PLAYER_OWNERSHIP` 需 INTERMEDIATE 档，:68/:140）→ **ownership=False → 即使 hand 锚解开，`_advance_turn/_reattribute` 整个不执行，一个锚都不会消费**。这与 DD 观测"真机 owner_source 只有 det/collision、大量行无归属"完全自洽。

次要闸（解锁 ownership 后才会遇到）：
- **`live_tracking` 前置**：`_reattribute` user=True 分支才解锁 owner_locked（tm_turn.py:147-149）；`owner_locked` 写入要求 `live_tracking and zone in ZONES and not uncertain`（table_memory.py:593-594）——live_tracking 默认开（flags.py:121），不拦；
- **hand 与轮转的冲突裁决**（table_memory.py:457-472）：`_turn_certain=True` 且 `expected!="我"` 时 hand 被降级（:459-461）；`live_turn_recovery` 开启时 hand 覆盖并触发 `_need_reattribute`（:463-466、:582-586）——recovery 默认开（flags.py:122，`_live_turn_recovery_enabled` live_server_flags.py:23-26），不拦；
- **`_hint_active` 窗口**：hand_window=5.0s（tm_init.py:38/:148），~1fps 主帧 + 确认延迟（min_hits=2，tm_init.py:31，live_sync.py:82 传 lock_min_hits=2）下 40s 内的多张本家出牌都可能超出 5s 窗口 → **窗口内错过的新牌走不到 hand 分支**。这是解耦后手锚触发率的上界（每张出牌只有 confirm_t 落在 discard 后 5s 内才吃到 hint；:552-556 消费后 `_hand_hint=None` 一次性清空）。

**修法建议（不写代码）**：第二道闸在产品层（capabilities 档位），不改 `_reattribute`；若要提升锚密度，把 hand_window 从 5.0 提到 ~8-10s 或让 `_hand_hint` 按牌名匹配多张候选消费（风险：窗口越长，手牌误检错钉相位的暴露面越大，需配 ev_hand 与轮转 veto 互校）。

---

## ② MAHJONG_LIVE_MELD_TURN：env_flag_live 缺省 True vs 会话 flag_overrides——真机 cpu_river_fast_rel 预设下实际值

### 读取链
- 构造点：`live_sync.py:87 live_meld_turn=live_tracking and _step5b_flag("MAHJONG_LIVE_MELD_TURN")`；`_step5b_flag` = `_LS.env_flag_live(name)`（live_sync.py:74-76）；
- `env_flag_live`（capabilities.py:189-196）：`v = e.get(name)`，`e = os.environ`（env 参数 None 时）；**v is None → default=True；v ∈ ("0","false","off","no","") → False**。

### flag_overrides 链路（关键：MELD_TURN 根本不在覆盖通道里）
1. 工作台预设：`app.py:845-866`——`cpu_river_fast_rel` → `cpu_river_fast_rel_preset_env()`（locked_label_audit.py:36-53）= `cpu_river_preset_env()`（river_live_preset.py:577-591，11 个键：RIVER_STABILIZER/RIVER_DISPLAY_HOLD/CPU_SPEEDUP/HAND_RECHECK_GAP/HAND_V2_GAP_S/ROI_GAP/NORMAL_TABLE_MODE/FAST_BUCKET_FIX/CLEAN_COPIES_FIXES/SURGICAL_REFRESH/LOCK_RECHECK）+ STRICT_LOCK_V2=0 + RELEASE_DRIFTED_LOCK=1 + RELEASE_DRIFT_PX/STREAK + ML_R12_RELEASE=1。**`MAHJONG_LIVE_MELD_TURN` 不在其中（cpu_river_fast 同样没有，:845-848 还额外强制 RELEASE_DRIFTED_LOCK=0）**；
2. 会话落盘：`app.py:867-876` → `register_session(flag_overrides=_preset_ov)` → `live_server.py:1602-1603 record.flag_overrides = {...}`；
3. worker 线程快照：`live_server.py:507-508 set_worker_flag_overrides(getattr(record,"flag_overrides",None))` → `river_live_preset.py:40-42` 存入线程 TLS；`ov_get`（:82-88）按 `record.flag_overrides > os.environ` 取——但这条通道只被 `_ov_flag_tail`/预设包装器使用（live_server.py:564-635、:441 等）；
4. **`_step5b_flag` 不走 TLS/record**：`env_flag_live` 直接读 `os.environ`（capabilities.py:192），`cpu_river_preset_env` 的注释也明说"不写全局环境变量"（river_live_preset.py:578）→ **flag_overrides 对 MELD_TURN 完全不可见**；
5. `FLAG_DEFAULTS` 里的 `"MAHJONG_LIVE_MELD_TURN": ""`（flags.py:118）**只是描述清单，不写回 os.environ**（flags.py:203-213 describe_flags 只读），对读取无影响。

### 结论：真机默认 MELD_TURN=开
- 真机跑法（工作台 cpu_river_fast_rel / cpu_river_fast 预设）不设置该环境变量，`os.environ.get` 返回 None → `env_flag_live` 落到 default=True → **`live_meld_turn=True`（前提 live_tracking=True，其默认开 live_server_flags.py:29-32）**；
- 即 **meld 接棒锚点在真机默认是开的**——`_set_meld_override`（tm_melds.py:189-199）会执行、`_next_turn` 会重锚。真机 meld 接管"0 触发"的原因不在开关，而在：① 识别端 meld 本就稀（DD report.md:33）；② 接棒后的弃牌 `zone_source` 记 "turn" 不可审计（table_memory.py:498，上轮已述）；③ ownership=False 时整条归属链不跑（见①）；
- 边界：用户在 HUD/环境显式设 `MAHJONG_LIVE_MELD_TURN=0` 或空串才会关（capabilities.py:196 空串也算关）。另注意 `_step5b_flag` 对 os.environ 的读取意味着**全局环境变量一旦被脚本 set 过会跨会话生效**，排查时先 `describe_flags()`（flags.py:203-213）看 current。

---

## ③ owner_confidence 打分 + HUD 不显示归属的完整开关链

### owner_confidence 打分（diagnostics.py:95-128，纯诊断不参与判定）
优先级从上到下：
1. `user_fixed/user/src∈(user,mark)` → **1.0**（:98-99）；
2. `owner_unknown or zone_uncertain or zone∉PLAYERS` → **0.0**（:101-104）——待确认行直接清零；
3. `row["zone_conf"]` 显式存在 → 取它（:105-110，clip 0~1）。**TableMemory 的 `_row` 恒输出 `zone_conf`（tm_state.py:178）→ 真机行几乎总走这条分支**，即 owner_conf 实际 = `table_memory.py:528-549` 的 zone_conf 打分表（user 1.0 / 空 0.0 / uncertain: hand 0.5·origin min(0.5,conf)·turn 0.55·claim 0.35·det 0.25 / 确定: hand 0.9·origin conf·turn 0.85·claim 0.45·det 0.3；弱 origin 冲突强制 0.4，:548-549）；:111-128 的 source 硬编码表只在**无 zone_conf 的回放行/外部行**兜底；
4. 消费点：`target_from_row`（diagnostics.py:263 `"owner_conf": owner_confidence(row)`）→ 诊断帧/JSONL（`_record_diag_frame` → `recorder.log_frame`，live_sync.py:315-319 → diagnostics.py:461-465/:495）与 `tm_state.py:180 row["owner_conf"]`。

### HUD 不显示归属的开关链（从权限到像素）
1. **档位硬顶**：`RuntimeConfig.tier`（capabilities.py:307 resolve_tier；默认 BASIC :168）→ `PLAYER_OWNERSHIP` 只在 INTERMEDIATE+（TIER_CAPABILITIES :82，CapabilitySpec :140）；
2. **会话开关**：`record.owner_enabled` 默认 False（live_session_record.py:59）+ 会话创建时 `owner_enabled=bool(_cfg_new.hud_owner_enabled())`（live_server.py:1592；`hud_owner_enabled = has(PLAYER_OWNERSHIP) and requested_owner_enabled`，capabilities.py:266-268，requested 缺省看 `MAHJONG_OWNER_ENABLED`，默认 False :310）；
3. **TableMemory 同步**：构造 `ownership=bool(cfg0.owner_toggle_allowed() and record.owner_enabled)`（live_sync.py:113）；HUD 开归属时 POST 同步：`live_routes_post_session.py:97-122`（BASIC 硬顶拒绝 :100-107；打开时 `_mem0.ownership=True` + `_reattribute(user=True)` :114-116）；
4. **payload 出口清空**：`live_server.py:1983 _owner_on = record.owner_enabled and _cfg_v.owner_toggle_allowed()` → 传 `build_glasses_view(..., owner_enabled=_owner_on)`（:1984-1988）、`view["owner_enabled"]/_owner_on` 写回 :1992-1995；**关归属时 ：1996-2007 把 diagnostics.targets 的 owner/owner_source/owner_conf 全部抹成 "unknown"/""/0.0**；
5. **视图层剥离**：`build_glasses_view` → `assemble_auto_inputs(auto, owner_enabled)`（glasses.py:132 → view_assemble.py:28-67）：关归属时副露清 player（:38-41）、桌面行剥 zone/zone_source 留 owner_hidden（:43-49）；`assemble_rivers_and_counter` 把自动牌全进"未归属"栏、pending 清空（view_assemble.py:108-139）；`_turn_for_view` 裁掉 next_player/last_player/turn_certain（view_rivers.py:135-150）；`view["owner_enabled"]` 写出（view_assemble.py:610）；
6. **前端**：`glasses_js.py:1803-1823 syncOwnerMode`——`data.owner_enabled === false` → 所有 river/副露/事件渲染走 `ownerOff` 分支（:248/:308/:434/:515/:1137/:1287/:1547 等），显示"归属已关 · 只显示牌名"（:1195）；**开关按钮本身受 `owner_toggle_allowed` 裁剪：BASIC 连按钮都不显示（:1805-1816、:1815 注释）**；点击走 `toggleOwnerMode` → `POST /api/glasses/<sid>/owner_mode`（:2158-2167）。

### 结论
HUD 不显示归属是**双闸**：产品闸（tier<BASIC 不可开、按钮隐藏）+ 会话闸（owner_enabled 默认 False，需手动点开）。真机判负跑法若从未点过"归属：开"，`ownership=False` → 归属链（_advance_turn/_reattribute/_decide 的 owner 分支）整体旁路——这也再次解释 0.353 复盘里 owner_source 只有 det/turn_recovered 的样本从何而来（大概率来自开关过归属的会话）。**任何锚点修复的收益都必须在 ownership 开启的会话里才能测量。**

---

## 附：本轮 file:line 索引
| 环节 | 位置 |
|---|---|
| _reattribute 锚消费 | mahjong/tm_turn.py:139-238（hand 锚 :202-220；origin 不算锚 ：210；meld 恢复 ：232-238） |
| _last_strong_anchor | mahjong/tm_turn.py:81-89 |
| replay hand 证据直读 | mahjong/table_memory.py:275；锁定牌快通道 ：261-274 |
| ev_hand 固化 / owner_locked | mahjong/table_memory.py:551、:593-594 |
| 第二道闸 ownership | mahjong/table_memory.py:122-123、:145-146；live_sync.py:113 |
| 档位硬顶 | mahjong/capabilities.py:68、:82、:140、:266-268、:273-275、:307-318 |
| env_flag_live 语义 | mahjong/capabilities.py:189-196 |
| live_meld_turn 构造 | mahjong/live_sync.py:74-76、:87 |
| 预设键清单（无 MELD_TURN） | mahjong/river_live_preset.py:577-591；mahjong/locked_label_audit.py:36-53；app.py:845-866 |
| flag_overrides 链 | app.py:867-876 → live_server.py:1602-1603 → worker 快照 live_server.py:507-508 → river_live_preset.py:40-42/:82-94 |
| FLAG_DEFAULTS 不回写 env | mahjong/flags.py:81、:118、:203-213 |
| owner_confidence 打分 | mahjong/diagnostics.py:95-128；zone_conf 输出 tm_state.py:178/:180 |
| zone_conf 判定侧打分表 | mahjong/table_memory.py:528-549（弱 origin 冲突 ：548-549） |
| 诊断帧消费 | live_sync.py:274-319 → diagnostics.py:461-465/:495；HUD 透传 live_server.py:2024-2051 |
| HUD 出口清空 | mahjong/live_server.py:1983-2007 |
| 视图层剥离 | mahjong/glasses.py:107-197；view_assemble.py:28-67/:108-139/:610；view_rivers.py:135-150 |
| 前端开关/裁剪 | mahjong/templates/glasses_js.py:1803-1823、:2158-2167；按钮 glasses_html.py:198/:374 |
| owner_mode POST | mahjong/live_routes_post_session.py:97-122 |
