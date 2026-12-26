# A_hud 交接报告 — 未归属 chip 修复 + 普通模式桌面牌名叠加层

代号 A_hud。范围：仅 `mahjong/glasses_page.py`（改）+ `tests/test_hud_unowned_overlay.py`（新增）+ 本目录证据。
未改 `glasses.py`（所需字段本已透传）、`live_server.py`、`table_memory.py`、`vision_auto.py`。

## 一、结论（先说）

1. **未归属栏"只显示计数、不显示牌名"是真 bug，已在真实浏览器复现并修复。**
   根因：`renderUnownedRiver()` 增量渲染里，`else` 新建 span 分支没有写 `keep[k]='used'`，而清理循环按 `keep[nk]!=='used'` 删除节点 → 每次新建的牌名 chip 当场被删，卡片只剩"N 张"计数。
   浏览器实测：复刻原逻辑 → chip 数 = **0**；修复后 → chip 数 = 计数、顺序一致、增减/空态/复用/改名都正确。
2. **普通模式默认开启"桌面牌名叠加层"（框+牌名）已实现并实测。** 之前画面无框是原设计（框只在学习模式画）。新层默认开、可关、持久化、学习模式自动让位、`pointer-events:none` 不挡点击。
3. **UI 修好 ≠ 识别变准。** 若某帧系统只认出 5 张，叠加层就如实显示 5 个框，未归属也就 5 个 chip。"打出 13 张只认 5 张"是感知/账本问题（不归 A_hud），见第五节。

## 二、改动文件与行级说明（`mahjong/glasses_page.py`）

- **A1 未归属 chip 修复**
  - 新增 `syncUnownedChip(node, it)`（在 `renderUnownedRiver` 上方）：统一同步 chip 的 `textContent` / `className`(含 `suitClass`) / `title`。
  - 重写 `renderUnownedRiver()` 增量段：
    - 新建与复用节点都调用 `syncUnownedChip` 并置 `keep[k]=true`（修复"chip 被当场删"）。
    - `wantKeys` 增加**重复 key 去重**（同 track_id 追加 `#occ`），避免节点丢失/残留。
    - `same` 短路分支改为**逐个同步内容**（同 track_id 牌名变化时更新文本），不再直接 return。
    - 空态占位 `<span class="muted">等待识别…</span>` 与 chip 互切正确（0→N 时占位被清理）。
- **A2 桌面牌名叠加层**
  - CSS：新增 `#table-overlay`（`position:absolute;inset:0;pointer-events:none;z-index:11`）与 `.tbox` / `.tbox .tname` / `.tbox.meld`（细描边 + 框下方牌名小标签，副露虚线弱化）。
  - HTML：工具栏加按钮 `#btn-table-overlay`（"🁢 桌面牌名：开/关"）；`.stage` 内、`#recog-layer` 前加 `<div id="table-overlay">`。
  - JS 状态：`tableOverlayOn` 默认开；`localStorage` 键 `mahjong_table_overlay` 持久化；URL 参数 `table_overlay=0/1` 覆盖。
  - JS 渲染：新增 `renderTableOverlay(data)`，复用 `boxToScreen`；`render()` 内 `renderLearnBoxes` 后调用；`setLearnMode` 切换与 `resize` 时重绘；按钮点击切换并持久化。
  - 测试钩子：仅当 URL 含 `hudTestHook=1` 时挂 `window.__hud`（生产访问不挂载）。

## 三、叠加层默认口径与理由（真实帧对比）

默认口径 = **只画"当前画面可见 + 已确认(confirmed 或非 tentative)"的桌面牌**；`predeal`/`claimed` 不画；`meld`（副露）画成虚线弱化。理由：原始检测精确率约 55%，全画未确认行会满屏假框。

真实帧（复用已跑好的生产 GPU 实时结果 `metrics_prod_gpu_40_100_40_100_raw.json`，对照 `labels_v4`，匹配半径 45px）：

| 时刻 | 口径 | 框数 | 真牌 | 假框 | 未知 |
|---|---|---|---|---|---|
| t=77.8s | confirmed（默认） | 9 | 7 | 2 | 0 |
| t=77.8s | all（含未确认） | 10 | 8 | 2 | 0 |
| t=81.75s | confirmed（默认） | 11 | 11 | 0 | 0 |
| t=81.75s | all（含未确认） | 11 | 11 | 0 | 0 |

结论：这两帧的"未确认行"本身也是真牌（账本 `table` 行已过检测置信门限），`all` 比 `confirmed` 仅多 1 个真框、不多假框。但为稳妥（避免其它帧低置信抖动刷屏），**默认仍取 confirmed**；已预留前端开关 `tableOverlayTentative`（默认 false），主线若要更激进可置 true。截图见下。

## 四、浏览器 DOM 断言结果（真实 Edge headless + CDP）

`hud_browser_test.py` → **25/25 通过**（`browser_test.json`）：
- BUG 复现：原逻辑 chip=0；修复后 8 chip、顺序正确、卡片可见。
- 同 view 复用节点（不重建）；同 track_id 改名同步文本；8→5→0(占位)→8(回退 key) 全对；重复 key 不丢不残留（5）；归属开启卡片隐藏。
- 叠加层：仅画 confirmed 可见牌（2 普通 + 1 副露 = 3），tentative/predeal/claimed 排除；每框有牌名；`pointer-events:none`；关闭清空/开启恢复；学习模式清空让位、退出重绘；真实按钮点击切换 + 写 localStorage。
- **控制台错误 0、外部网络请求 0**（页面离线自洽）。

## 五、测试结果与回归

- 目标子集改前 73 passed / 改后 73 passed（原子换回 `.orig` 校验，哈希一致），无新增失败。
- 新增 `tests/test_hud_unowned_overlay.py`：1 passed（Edge 缺失/无 websockets 时自动 skip）。
- 合并跑 `test_glasses / test_glasses_hud / test_live / test_user_fixes / test_live_ux_fixes / test_hud_unowned_overlay` → **74 passed**。

## 六、证据与截图（本目录相对路径）

- `browser_test.json`（25 项断言明细）
- `before_unowned_no_chips.png`（原逻辑：卡片有"8 张"计数但无 chip）
- `after_unowned_chips.png`（修复后：8 个牌名 chip）
- `after_table_overlay_on.png`（合成数据：叠加层 3 框含副露虚线）
- `real_overlay_t78_confirmed.png` / `real_overlay_t78_all.png`（真实 t≈78 两口径）
- `real_overlay_t816_confirmed.png` / `real_overlay_t816_all.png`（真实 t≈81.6 两口径）
- `calibers_real.json`（真实帧口径框数/真牌/假框）
- `glasses_page.py.orig` / `glasses_page.py.new`（改前/改后备份）
- 脚本：`hud_browser_test.py`、`real_shot.py`；`real_caliber.py` 为"自跑识别线程"版（因锁被占未运行，见第七节）

## 七、未解决 / 风险 / 说明

- **锁与并行**：`outputs/pkg_live/_rt_locks/heavy_eval.lockdir` 被 `C_perc_probe_full2`（pid 16212，GPU 计时基准）持有；按纪律未强删、未再起识别线程（并发会污染其基准）。真实帧口径改用**已跑好的生产结果**离线复算 + 浏览器渲染，未重跑识别。若主线要 A_hud 亲自跑识别线程版对比，请在锁空闲时运行 `real_caliber.py`。
- **UI≠识别**：叠加层/未归属只如实反映账本输出。"打出很多、只认几张"属感知(P)/账本(M)层，需 P/M 解决；A_hud 不背这个数。
- 叠加层坐标依赖 `frame_w/frame_h` 与画面 `naturalWidth` 一致（生产满足）；极端窗口尺寸下靠 `boxToScreen` 的 contain 映射，已用真实 1920×1080 帧验证。
- `tableOverlayTentative` 目前仅前端变量（默认 false），未做后端开关；如需产品化再议。

## 八、给主线的 200 字摘要

A_hud 完成：①修复未归属栏"只有计数不显示牌名"的确定性 bug（真实浏览器复现原逻辑 chip=0，修复后 chip=计数、增减/空态/改名/重复 key 全对）；②普通模式新增默认开启的"桌面牌名叠加层"（框+牌名，可开关持久化、学习模式让位、不挡点击），真实帧两口径对比显示默认 confirmed 假框最少。仅改 glasses_page.py + 新增 1 个 Edge 浏览器测试；25/25 DOM 断言通过、控制台 0 错、外部请求 0、相关测试 74 passed 无回归。未重跑识别（锁被 C_perc 占用），真实帧用既有生产结果复算。提醒：UI 修好不等于识别变准，认得少是感知/账本问题。
