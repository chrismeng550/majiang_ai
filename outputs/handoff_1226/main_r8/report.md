# 主线 r8：修复“绿背假手牌”与“有框但记牌丢牌/假归属横幅”（2026-12-26）

## 用户反馈（两张实时截图）
1. **t≈40.46s**：本家手牌全部绿背扣着、桌面没打牌，但底部 toast 显示“最新：自动识别 · 本家手牌 3 张”（白板/白板/2条），顶部还挂着“最新识别：本家手牌”。
2. **t≈67.2s**：桌面中央有 4 个麻将框（2 西风、2 北风），左上“未归属·已识别出牌”却只有 2 张（西风/北风）；顶部横幅写“上家 · 已打 北风”，底部 toast 写“最新：63.50s 上家 已打 北风”（且标了“归属已关”）。用户同时反馈记牌仍“每次重新识别、死牌记不住”。

## 根因取证（全部经代码与数据实锤）

### 1) 67.2s：学习库历史标记回放 + owner off 过滤规则互相打架导致丢牌与假归属
- `LiveServer.register_session` 在 `SYNC_MODE` 下调用 `load_mark_events` 把学习库 `marks` 表里的历史用户标记全部回放进 `doc.events`。该视频（`video_key=79c295051432`）`marks` 表有 **12 条**，其中 `id=18, t=63.499, player=上家, action=discard, tile=北风` 正是截图2里的“63.50s 上家 已打 北风”——**不是系统刚自动判出了归属，而是把 12-20 手动标记的旧记录回放上屏**。
- `latest_event` 直接取 `analysis_at(t).latest_event`（来自 `doc.events`），于是 owner off 时横幅/toast 仍显示“上家 · 已打 北风”。
- 同时 `live_server.table_marks(record)` 把这些事件喂给 `TableMemory.sync_marks`，把桌上同名且时间接近的轨迹绑定为 `zone_source='mark'`、`mark_key=...` → 行字段 `marked=True`（`sync_marks` 只在 `tr.label is None` 时填牌名，不改非空 label）。
- owner off 时，四个玩家栏 UI 明确隐藏（`不按方位显示，见“未归属”栏`），但 `未归属` 列表是从 `auto_unmarked`（排除了 `marked=True` 的行）构建的 → **被标记认领的物理牌在画面有框，却从唯一可见的记牌列表里消失**。这就是“4 个框只记 1~2 张”的直接原因。
- 副露/认领/手牌横带过滤也会让 `table_history` 与瞬时 `table` 框数不同；另外 63–83s 内 52.7s/63.5s/69.7s/72.2s/81.8s 等多条历史标记不断绑定/解绑轨迹，`auto_unmarked` 成员随之跳变，造成记牌列表“时有时无、像每次重新识别”的一部分抖动。

### 2) 40.46s：扣着的手牌绿背被闭集分类器硬判成牌名 + 缺口补漏绕门 + 6 秒窗口放大
- 闭集分类器只有 34 个牌类、没有“非牌/牌背”类，绿背会被高置信硬判为 `白板`（实测 det 0.945 / cls 0.99）。未锁定 `HandLock` 时 `own_hand` 直接用 `hand_tiles` 显示。
- 初版绿背门放在 `_repair_hand_rows` **之前**，实测 1x 复跑绿背期仍显示 `白板×2`（81% 帧）：排查发现 `_repair_hand_rows` 的**缺口补漏/拆框**（以及后面的 `_rescue_hand_oversize` 回收）在门后执行，会在绿背上补出 2 个合成框（`repaired=True`，绿像素占比 0.428/0.453）并标成 `白板`。
- 而 `live_server._glasses_payload` 实时分支有“未锁定时沿用 6 秒内 `hand_tiles` 最多的历史帧”兜底：只要 6 秒内有一帧被补出 2 张，后续即使连续 4 帧 `hand_rows=0` 也会一直把这 2 张顶上来显示（放大效应）。
- 离线逐 0.25s 抽帧确认本视频真实时间线：**38.5–41.75s 手牌全部扣着**，**42.0s 起玩家摊牌亮手牌**。

## 代码修复（全部默认开，均可 env 回退）

1. **`mahjong/glasses.py`**
   - owner off 构建 `未归属` 时默认包含被标记绑定的自动轨迹（`_src_unowned` 仅排除 `meld/predeal/claimed`，保留 `marked`），开关 `MAHJONG_UNOWNED_INCLUDE_MARKED`（默认 `"1"`，`"0"` 回退）。只改 `unowned` 显示列表，不改 `auto_unmarked`，因此 `tile_counter`（`events` + `extra_visible` 计算）不会把标记牌和自动牌重复计。
   - 新增 `_latest_event_for_view`：owner off 时剥离 `latest_event.player/from_player`，`text` 改写为 `"{ts:.2f}s 出牌 {tile}"`（owner on 完全不变）。
2. **`mahjong/glasses_page.py`**
   - ownerOff 顶部横幅 `latestEv` 分支改为 `最近记录 <牌名> · 未归属`，去掉“上家 · 已打”。
   - 非 discard 类型 tag 在 ownerOff 或 player 为空时不拼前导“·”。
3. **`mahjong/vision_auto.py`**
   - 新增 `_hand_back_gate_enabled()`（`MAHJONG_HAND_BACK_GATE` 默认 `"1"`）与 `_hand_back_reject(frame, rows)`：框内绿色占优像素 `(g > 1.25r) & (g > 1.15b) & (g > 70)` 占比 ≥ `MAHJONG_HAND_BACK_GREEN`（默认 `0.2`）则丢行。实测绿背框占比 0.41–0.45，真牌面手牌框全部 ≤0.032（0.2 阈值分离裕度很大）。纯 numpy，零额外模型开销。
   - 接入两处：手牌候选初筛后（减少 `_repair_hand_rows` 误锚点）+ **最终 `hand_tiles` 输出前复查**（堵住 `_repair_hand_rows` 补漏与 `_rescue_hand_oversize` 回收绕门）。
4. **测试**：`tests/test_owner_off_and_hand_back.py` 4 测（owner off `unowned` 含 marked 及回退开关；owner off `latest_event` 无 player 而 owner on 保留；绿背行含 `repaired=True` 被丢而米白行保留；绿背门默认开）。

## 验证结果

### 全量 pytest
- `1186 passed, 2 deselected`（2 个存量环境失败 deselect，`--basetemp` 隔离）。

### 1x 实时端到端 A/B（`verify_r8_1x.py`，38→72s 实跑 `_auto_worker`，SYNC_MODE + 临时复制的 `learning_dir` 回放全部 12 条真实用户标记，绝不写用户库）
| 指标 | A_before（`MAHJONG_HAND_BACK_GATE=0` + `MAHJONG_UNOWNED_INCLUDE_MARKED=0`） | B_after（生产默认全开） |
|---|---|---|
| 39.0–41.75s 纯扣手期 `own_hand` 非空比例 | **13/16 = 81.3%**（示例 `["白板","白板"]`） | **0/13 = 0%** |
| 66.89s / 66.94s 附近画面可见桌面牌 `table_tiles` | 4 张（西风/西风/北风/北风） | 4 张（北风/西风/北风/西风） |
| 同一时刻“未归属”记牌列表 `unowned` | **只有 1 张（`["北风"]`）** | **4 张（西风×2、北风×2）** |
| 63–69s 窗口平均 `unowned` 张数 vs 平均可见桌面框数 | **1.27 张 vs 4.63 框**（严重少记） | **4.67 张 vs 4.98 框**（一致） |
| 63–69s 窗口 `unowned` 漏掉 marked 轨迹的帧数 | **34/34 帧全漏**（前一轮测量） | **0 帧漏** |

> 注：A_before 保留了 `_latest_event_for_view`（它无独立 env 开关，有单测覆盖），所以两跑 `latest_text` 都是 `"63.50s 出牌 北风"`、无“上家”；修复前代码的原始 `latest_event` 为 `"63.50s 上家 已打 北风"`（单测 `test_owner_off_latest_event_has_no_player` 验证剥离逻辑）。

### 用户学习库隔离说明
- 早期取证脚本 `trace_live.py` 曾漏传临时 `learning_dir`，向用户 `hand_snapshots` 写入了 24 条记录（id 1223–1246，19:08:30–19:08:57）。已备份到 `main_r8/polluted_hand_snapshots_backup.json` 并按精确 id 删除清理；复核 `hand_snapshots` max id/count 恢复为 `1222/1222`，`marks` 12 条、`recognition_events` 68 条用户数据原样未动。本次正式 1x 验证全部使用临时复制的 `learning_dir`。

## 如实说明：还没解决什么
- **“死牌跳来跳去/每次重新识别”没有根治**。本次修掉了其中两个非常影响体感的来源（历史标记绑定导致的记牌列表漏牌/反复进出、绿背假手牌），但 B_after 实测 60–72s `unowned` 列表项级增减事件仍有 15 次/43 采样帧（A_before 更低只是因为列表只剩 ~1.3 张“空列表最稳定”的退化假象）。
- 剩余闪烁主要来自：`table_history` 视图链对 `occluded` / `hide_occluded` / `fp` 冲突 / 副露候选的**逐帧瞬时过滤**（牌被手挡一下或检测抖一下就整行从记牌消失，过几帧又出现，看起来像重新识别），以及轨迹重链/改名。
- **下一步（单模型主线建议优先级）**：
  1. **死牌稳定槽位（视图滞回）候选**：对已落定（连续 N 帧稳定、非副露/非认领）的桌面出牌建不可见不移除的滞回槽位——短暂 `occluded`/被挡只在槽位上标“暂被遮挡”而**不移出记牌列表**，仅在明确吃碰杠认领、移出桌面或用户删除时才移除；槽位牌名一旦落锁不因单帧分类抖动改名。注意：之前“严准入+永久保留”失败是因为轨迹串牌导致错名固化（P 0.885→0.531），所以必须先做**槽位级锁名 + 一牌一位独占**，不能简单放宽 `history_rows`。
  2. **评测指标修正**：现有 `labels_v4` 只标“当前可见牌”，会把“被手挡住但应继续记着的死牌”算成 FP（离线 P 与用户要的“死牌一直记着”方向相反）。需给评测加“死牌账本一致性/在位率/每秒闪烁事件”口径（人工抽查 2–3 段已确认牌河不变的片段），否则按旧 P 调参只会继续把死牌往“敢删”方向调。
