# 动态识别 P2（2026-12-22）：全屏观看 + 动态识别率/滞后 + 归属与副露修复

> 承接 P1（`a8709ab`）与 HUD v2（`4da9f71`）。本轮针对实机反馈：
> ①全屏看视频；②“谁打的”正确率低；③漏检/很多打出的牌没记住；④玩家手牌前的碰/吃/杠没识别到；⑤动态识别率低、滞后太强。
> 基准：`outputs/pkg_live/bench_dynamic.py --tag p2_live --segments 40:100,280:320 --speed 1.0` → `bench_p2_live.json`；
> 对照 `bench_p1_turn.json` / `bench_p0b.json`（同口径）。

## 1. 结论摘要

| 指标 | 40–100s p1 → p2 | 280–320s p1 → p2 |
|---|---|---|
| 结果帧率 `result_fps` | 0.817 → **1.033** | 0.70 → **1.00** |
| 滞后 p50 (s) | 2.02 → **1.17** | 1.92 → **1.48** |
| 滞后 p90 (s) | 2.97 → **1.87** | 3.27 → **2.36** |
| 单帧 analyze 均值 (ms) | 875 → **493** | 836 → **659** |
| 待确认占比 `uncertain_ratio` | 0.941 → **0.422** | 0.939 → **0.426** |
| 归属确定占比 `zone_certain_ratio` | 0.071 → **0.609** | 0.0 → **0.701** |
| 动态标注召回 `gt_recall` | 0.498 → **0.577** | 0.488 → **0.586** |
| 动态标注 Top1 `gt_top1` | 0.609 → **0.641** | 0.695 → 0.677（稀疏标注抽样波动，±0.05；见 §6） |
| 可见桌面行均值 | 4.83 → **6.46** | 11.20 → **13.33** |

- 牌河从“几乎全空/全待确认”变为**累计弃牌历史**：模拟 120–136s 期间 HUD 牌河稳定累积 10~19 张，四家都有已出牌记录（旧版只有 0~4 张且随遮挡消失）。
- 副露识别已覆盖实际视频：**我 碰 2万、上家 碰 白板、下家 碰 南风、下家 吃 2万** 均能识别并显示（同一组重复检测成新轨迹时会去重，不重复记副露）。
- 全屏：点顶栏/底部 `⛶ 全屏`、按 `F` 或双击画面进入沉浸全屏（隐藏顶栏/播控条，只留 HUD+视频）；`Esc`/右上角按钮退出；Fullscreen API 被内嵌浏览器拒绝时自动用 CSS 沉浸模式兜底；状态 localStorage 记忆。

## 2. 全屏观看（`mahjong/glasses_page.py`）

- 底部播控条新增 `⛶ 全屏`（`#btn-fullscreen-foot`），顶栏 `#btn-fullscreen` 保留；进入后隐藏 `.topbar` 与 `.controls`，只保留视频 + 6 大 HUD 浮卡 + 右上角 `⤢ 退出全屏`（`#btn-exit-immersive`）。
- 两层实现：先 `body.immersive`（纯 CSS 沉浸，任何环境可用）→ 再尝试 `document.documentElement.requestFullscreen()`；某些内嵌浏览器/预览面板拒绝 Fullscreen API 时不会卡住，仍是沉浸全屏。
- `F` 切换、`Esc` 退出、双击视频区域（不拦截 HUD 卡片/按钮）切换；进入状态写 `localStorage['mahjong_glasses_immersive_v1']`，刷新后保持。
- 顺带修复：`#hud-panel` 手动拖拽位置在窗口/全屏尺寸变化后可能落到屏幕外——新增 `clampHudPanel()` 在加载布局、resize、fullscreenchange 时拉回可见范围。
- 无头 Chrome 实测：点击 `#btn-fullscreen-foot` 后 `<body class="immersive">`，按钮文案变 `⤢ 退出全屏`。

## 3. 动态识别率 / 滞后：改了什么

| 改动 | 文件 | 效果 |
|---|---|---|
| 分类模型增加 **OpenVINO CPU** 推理路径（与 ONNX Runtime 输出逐元素对齐 maxdiff<1e-5；`MAHJONG_CLS_BACKEND=onnx` 可强制回退） | `vision_auto.py` | 分类 88 张裁片 641ms→344ms（~1.9×） |
| 手牌 YOLO 条件执行：D-FINE 已给出 ≥10 个手牌候选时不再跑 YOLO（抽测 118~311s 多数帧两者结果完全一致；D-FINE 不足时仍跑 YOLO 兜底） | `vision_auto.py` | 省 ~170ms/手牌帧 |
| 桌面分类旋转方向 4→3（0/90/180）：8 帧密集标注对照 Top1 0.948 vs 0.956（差 1 条），省 ~25% 分类耗时 | `vision_auto.py` | 牌多时省 60~90ms/帧 |
| 播放调度：`playing` 阈值 0.30→0.10（适配前端 0.38s 推时间）；识别比轮询快时先等 0.65s 而不是误当“暂停”去补拍 t±0.35s；手牌复核间隔 2.0→3.5s；ROI 局部放大检测按 `ROI_GAP=1.0s` 节流（保留小牌召回又不必每帧都做） | `live_server.py` | 浪费帧减少，滞后 p50 2.0→1.2s |
| 高置信（分类 conf≥0.75）新牌**首帧即锁定牌名**，第二帧起进 `known_boxes` 跳过重复分类 | `table_memory.py` | 首两帧耗时减半 |
| `known_boxes` 跳过分类的行标记 `cls_skipped`；这些行的 `conf/cls_conf` 不代表分类复核结果 | `vision_auto.py` / `table_memory.py` | 防“检测标签冒充分类结果”（见 §5） |
| 只有已锁定牌名 + 漏检 ≤2 帧 + 非移动的轨迹框才作为已知框；用户确认/标记优先 | `table_memory.py` | 已知框覆盖更稳 |

## 4. 漏牌 / 归属 / 副露：根因与修复

### 4.1 为什么之前“打了很多牌都没记住 / 谁打的正确率低”
1. **牌河只取当前可见桌面行**：牌被手挡一下/被推走后 `table` 里没了，就从各家牌河消失。→ 新增 `TableMemory.history_rows()`（含 `_gone` 已离开画面的确认牌），`build_glasses_view` 优先用 `auto.table_history` 合成牌河/记牌/待确认；`table_tiles` 仍只给学习模式画当前可见框。
2. **`pending_association` / `collision` 一旦标上几乎永不清除**：旧逻辑主关联歧义/单帧漏检就建永久待确认轨迹，`_mark_collision` 还把旁边静止的牌全牵连进碰撞区。→ 新增 `live_tracking=True`（`MAHJONG_LIVE_TRACKING=0` 可回退）：
   - 建轨迹前吸收同牌重复框/中心极近框（仅按中心距 0.30/0.18 张牌判断，**不再按“中心落在框内”吞掉**——实测会吞掉发财/东风这类互相套住的真实牌）；
   - fast 帧也允许建新轨迹（旧代码 `if free and not fast` 导致追赶帧里新打出的牌直接漏记）；
   - 碰撞只标记“本帧大幅移动且归属未锁定”的主体牌；`_resolve_live_flags` 对稳定 2 帧的碰撞/待确认轨迹自动解除重判；`_reattribute(user=False)` 自动重排保留已锁定归属（`owner_locked`），用户纠正/标记（`user=True`）才解锁整链重排；
   - live 模式不再因“上一张暂时被手挡住/漏检”触发 `claim` 待确认（视频里太常见，导致轮转链永远恢复不了）；轮转恢复步长在 live 服务调为 2 张（`turn_recover_streak=2`，`TableMemory` 默认仍为 3 保持兼容）；
   - 同帧两个相邻新框不再合并为一个“换框嫌疑”（旧逻辑会把副露一排的第二张吞掉）。
3. **副露没识别到**：
   - `MELD_ZONES["我"]` 旧坐标在左下角（x 0.02–0.34, y 0.47–0.585），而实测本家副露摆在立着手牌正上方横排（x≈0.41–0.71, y≈0.586–0.598）→ 已按 `labels_v3` 实测更新；
   - 旧 `_detect_melds` 只看 `first_t` 4 秒内的牌，副露摆久了永远漏 → live 模式改为扫描所有仍在副露带、未成组的轨迹（`misses<=1`），不限制首次出现时间；成组后按同玩家+同动作+同牌名+位置重合去重；
   - 副露候补牌不进轮转链、不当弃牌；若 6 秒内没凑成吃/碰/杠，自动回到普通牌判定（避免副露带里长期单牌卡待确认）。
4. **动态牌名漂移（这次定位的新根因）**：
   - 旧 `_box_in_known` 用“中心落在已知框外扩 15%”——牌堆里相邻牌中心只差 0.5–0.8 张牌，整排牌被当成“已识别”跳过分类，只剩检测模型标签（动态回放实测大量“东风→南风”“9万→6万”）；→ 收紧为 IoU≥0.30 或中心偏差≤0.25 且尺寸相近；
   - 旧“稳定错名刷新”拿 `row["tile"]`（可能是检测标签）当证据，跳过分类的行反复用检测错牌名刷新，锁死的正确牌名被改错；→ 跳过分类的行（`cls_skipped`）不再贡献票/刷新/reid 证据，刷新改用 `cls_tile` + `cls_conf≥0.65` 的分类证据；分类复核不同意当前牌名时暂不记为“已复核位置”，下一帧继续复核，凑齐连续证据刷新。

### 4.2 `ev_turn`：轮转确定的牌进入牌河
新增 `ev_turn`（`live_tracking` 下 `zone_source∈{turn,turn_recovered}` 且非待确认的牌）。`build_rivers` 把带 `ev_turn` 的行计入该玩家自动牌河与 `opponents.visible_tiles/discard_count`；旧静态行没有该字段，仍维持“只有轮转推断→待确认”的既有契约（`test_build_rivers_exposes_interleaved_chronological_order` 不变）。记牌器/未见牌也改为按弃牌历史扣减。

### 4.3 模拟实机（120–136s）效果
- 牌河稳定累积（如 t=133s：对家 4 张、上家 2 张、我 2 张、下家 2 张；含被手遮挡过的牌仍在）；
- 副露：`我 碰 2万`（120.1s）、`下家 碰 南风`、`上家 碰 白板`、`下家 吃 2万` 均能出现在 `melds`；
- 待确认从 18 张/90%+ 降到 2~8 张。

## 5. 动态基准对照（`bench_p2_live.json` vs `bench_p1_turn.json` vs `bench_p0b.json`）

| 指标 | 40–100 p0b | 40–100 p1 | 40–100 p2 | 280–320 p0b | 280–320 p1 | 280–320 p2 |
|---|---:|---:|---:|---:|---:|---:|
| result_fps | 0.95 | 0.817 | **1.033** | 0.75 | 0.70 | **1.00** |
| lag_p50 (s) | 1.42 | 2.02 | **1.17** | 1.73 | 1.92 | **1.48** |
| lag_p90 (s) | 2.31 | 2.97 | **1.87** | 2.67 | 3.27 | **2.36** |
| lag_over_3 | 0.031 | 0.098 | 0.036 | 0.063 | 0.119 | 0.059 |
| frame_ms_mean | 627 | 875 | **493** | 740 | 836 | **659** |
| frame_ms_fast / full | 206 / 708 | 544 / 999 | 266 / 515 | 188 / 1016 | 227 / 1152 | 262 / 707 |
| rows_mean | 5.33 | 4.83 | **6.46** | 11.97 | 11.20 | **13.33** |
| uncertain_ratio | 0.899 | 0.941 | **0.422** | 1.0 | 0.939 | **0.426** |
| zone_certain_ratio | 0.103 | 0.071 | **0.609** | 0.0 | 0.0 | **0.701** |
| gt_recall | 0.585 | 0.498 | **0.577** | 0.623 | 0.488 | **0.586** |
| gt_top1 | 0.586 | 0.609 | **0.641** | 0.543 | 0.695 | 0.677 |
| tentative_ratio_tracks | 0.233 | 0.299 | **0.180** | 0.147 | 0.189 | **0.141** |
| locked_ratio | 0.544 | 0.731 | **0.905** | 0.586 | 0.473 | **0.877** |

`uncertain_sources`（p2）：
- 40–100：`{turn: 713, det: 472, collision: 281, meld_zone: 95, turn_recovered: 18}`（p1：`{collision: 872, det: 817, turn: 612, origin_ambiguous: 201, meld: 81, claim: 11}`）
- 280–320：`{meld_zone: 954, turn: 461, collision: 383, det: 316, turn_recovered: 16}`（p1：`{det: 1935, collision: 986, turn: 960}`）

`uncertain_flags`（p2）：
- 40–100：`{collision: 515, pending_association: 175, conflict: 21}`（p1：`{collision: 1594, pending_association: 607, conflict: 281, ...}`）
- 280–320：`{collision: 810, pending_association: 270}`（p1：`{collision: 2889, pending_association: 1903}`）

## 6. 牌名准确率核对与遗留

- 静态单帧（17 帧密集标注，当前引擎默认路径）：208/218 = **95.4%**，与改动前一致，未因 OpenVINO/旋转数调整退化。
- 动态基准的 `gt_top1` 样本只有 5~7 个标注帧（`labels_v3` 在 280–320s 仅 304/308/311s 等几帧），且 45px 最近邻在“某张被遮挡漏检”时会整体错位匹配，单次运行波动可达 ±0.05~0.08：p2 中间多次运行 280–320s Top1 在 0.57~0.73 之间，最终正式跑为 0.677 vs p1 0.695；40–100s 最终跑 0.641 vs p1 0.609。
- 仍存在的动态难点：
  1. 280–320s 密集牌堆里**碰撞/推牌造成的轨迹身份交换**与重叠风牌混淆（`北风/红中/西风`）仍会偶发错牌名；静态分类器层面已 95%+，需要更好的跟踪/重识别或 GPU 微调检测分类模型；
  2. 标注只有牌名/位置，没有“谁打的”逐张 GT，本轮归属改善用 `zone_certain_ratio`（0→0.61/0.70）、待确认占比、牌河累计条数与模拟实机观察验证，尚缺逐张归属真值评测；
  3. CPU-only 下滞后 p50 已到 ~1.2–1.5s（p90 1.9–2.4s），进一步下降需要更快的检测器（当前 D-FINE 单次 172ms、双检测约 344ms 是硬底）或 GPU。

## 7. 测试

- 新增 `tests/test_live_dynamic_fixes.py`（8 例）：本家副露带坐标、长期副露扫描+重复副露去重、重复框吸收、弃牌历史在离开画面后保留、`owner_locked` 自动重排不变/用户重排解锁、`ev_turn` 进牌河（旧静态行仍 pending）、`table_history` 进 HUD 牌河/记牌器、全屏沉浸模式页面契约。
- 专项（页面+动态链路+识别过滤）：`177 passed`。
- 全量：`2 failed, 557 passed`（2 个既有环境失败：`tests/test_diagnostics.py::test_top3_probs_and_refine_debug_does_not_change_trusted_row`、`tests/test_hand_analysis.py::test_vision_auto_analyze_frame_with_mocked_models`；基线 549 passed + 新增 8 例），无新增失败；测试残留 `data/uploads/_pytest_realtime_tmp.mp4` 已清理。
- 前端 JS：`node --check` 通过；无头 Chrome 验证全屏按钮点击进入 `body.immersive`、按钮文案切换。

## 8. 开关与回退

- `MAHJONG_LIVE_TURN_RECOVERY=0`：关闭轮转链恢复（回退 P1 之前语义）。
- `MAHJONG_LIVE_TRACKING=0`：关闭本轮动态跟踪/副露扫描/历史牌河（`live_tracking=False`）。
- `MAHJONG_CLS_BACKEND=onnx`：关闭 OpenVINO 分类器，只用 ONNX Runtime。
- 全屏：`F` / 底部 `全屏` / 双击画面；退出 `Esc` / 右上角 `退出全屏`；`localStorage['mahjong_glasses_immersive_v1']` 记忆状态。
