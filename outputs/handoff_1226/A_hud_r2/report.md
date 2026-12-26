# A_hud_r2 报告：HUD 手牌识别顺序对齐画面左→右

时间：2026-12-26
角色：A_hud_r2（修复用户反馈“手牌识别的顺序还是乱的”）
结论：**已修复并验证通过。** 展示层按手牌框坐标从左到右对齐输出，摸牌插中间不再丢到末尾、理牌换位置立即跟画面、无框/张数不齐帧保持上一帧顺序不跳不乱。指定回归测试改前 **72 passed** → 改后 **72 passed**（新增 7 个单测，合计 79 passed）；Edge headless DOM 断言 **16/16 通过**，控制台 0 错误、外部请求 0。

---

## 1. 根因与真实数据复现

### 复现数据与口径
- 缓存 `outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl` 的 `hand` 字段经核查只是牌名字符串列表（无 `box`），不能用于坐标顺序复现。
- 改用今天 1x GPU 真实回放落盘的 `res` 原始记录 `outputs/handoff_1226/B_stab/out/run1_raw.json` / `run2_raw.json` / `run3_raw.json`（含 `input_t`、带框 `hand_rows`、生产输出 `hand_tiles`、`hand_locked`）。
- **为什么没有新跑 1x 回放**：复现前核查机器进程，发现用户工作台正在运行（`streamlit run app.py --server.port 8501`，PID 6100）。遵守“不抢用户工作台 GPU”的纪律，直接用已有的今天真实回放记录离线复现（纯 CPU 分析，不拿 GPU）。
- 脚本：`outputs/handoff_1226/A_hud_r2/scripts/repro_order.py`；结果 JSON：`outputs/handoff_1226/A_hud_r2/repro_order_stats.json`。

### 复现统计（`hand_tiles` 顺序 vs 当帧 `hand_rows` 按 box 中心 x 从左到右排序）
| 记录文件 | 有 `hand_tiles` 帧 | 无 `hand_rows`（`res["hand"]` 被清空） | 行数不等帧 | 带框可对齐帧 | 顺序不一致帧 | 顺序不一致率（可对齐帧中） | 其中纯顺序不同 / 多重集不同堆右端 |
|---|---|---|---|---|---|---|---|
| run1_raw.json | 64 | 51（79.7%） | 0 | 13 | 1 | **7.69%** | 0 / 1 |
| run2_raw.json | 113 | 81（71.7%） | 0 | 32 | 5 | **15.63%** | 2 / 3 |
| run3_raw.json | 126 | 88（69.8%） | 0 | 38 | 9 | **23.68%** | 7 / 2 |

真实样例（来自 `run3_raw.json` 等）：
- `t=46.72` / `t=47.11`（连续两帧）：
  - 当前输出 `hand_tiles`：`5筒 5筒 7万 西风 2筒 8万 1筒 2万 8万 2万`
  - 画面左→右框序：`5筒 5筒 7万 西风 2筒 8万 2万 8万 1筒 2万`
  - 多重集完全一致，纯顺序不跟画面。
- `t=75.86`：
  - 当前输出 `hand_tiles`：`1筒 2筒 5筒 5筒 2万 2万 4万 7万 8万 8万 5条 白板 7筒`
  - 画面左→右框序：`1筒 2筒 5筒 5筒 7筒 2万 2万 4万 7万 8万 8万 5条 3条`
  - 画面第 5 张是 `7筒`，标签里被排到倒数第 1 张（`7筒` 落到了最后）。

### 根因链（四层叠加）
1. **`HandLock` 层（内部状态顺序≠物理顺序）**：`apply_draw` 固定 `self.tiles.append(tile)`（摸到的牌永远排末尾，哪怕玩家把牌插到了中间）；`_contradicts` 只比 `Counter`（多重集不变不触发重锁），所以玩家**理牌换顺序**不会更新 `hand_lock.tiles`；初始顺序来自锁定帧观测列表顺序。
2. **`live_server._run` 的 `_stabilize_hand_display_order` 回退到末尾追加**：只有当框多重集与锁定多重集**完全相等**时才按框排序；一旦出现单张误认/漏检/摸牌瞬间，`kept + leftover` 保留旧顺序并把新增或变化牌**统一追加在最右端**（上面 `t=75.86` 的 `7筒` 被排到末尾正是此机制）。
3. **张数不一致整批清空 `res["hand"]`（`live_server.py` 第 3010–3011 行）**：`len(hand) != len(stable_tiles)` 就把手牌行清空 → 回放里约 **70%~80% 的有手牌帧 `hand_rows` 为空** → 传到视图的 `own_hand_rows` 为 `[]`，前端根本拿不到坐标框。
4. **前端渲染直接按 `data.own_hand` 原顺序画标签**：`glasses_page.py` 原 `var own = data.own_hand || []` 直接把内部锁定顺序画到底部标签，不参考 `own_hand_rows` 的框位置。

---

## 2. 改动文件与实现说明

| 文件 | 改动 | 说明 |
|---|---|---|
| `mahjong/glasses_page.py` | 新增 `orderOwnHandForDisplay` 与展示状态 `lastOwnDispOrder`；在 `render` 内用计算出的 `own` 渲染 `#hand-strip` 与 `#own-hand`；`window.__hud` 钩子（仅 `?hudTestHook=1`）补充 `orderOwnHandForDisplay` / `resetOwnDispOrder` | **不改写 `data.own_hand` 和 `data.own_hand_rows`**，不改 `view["own_hand"]` 语义；手牌纠错（`openLearnCard` 按 `own_hand_rows[idx]` 改 `lastView.own_hand[idx]`）与学习模式点击纠错路径完全保持原样。`hand_source === 'manual'` 时直接按用户输入顺序显示 |
| `mahjong/glasses.py` | 新增纯函数 `order_own_hand_for_display(own, hand_rows=None, prev_order=None)` | 与 JS 逐字同算法，供 Python 单测与跨语言一致性对照；**`build_glasses_view` 输出的 `view["own_hand"]` 保持不变**，不触发后端测试（如 `test_hand_analysis.py` 断言 `view["own_hand"] == hand14`）或手牌分析口径变化 |
| `mahjong/table_memory.py` | **未修改** | 有意不动 `HandLock` 顺序/重锁契约（保护 `test_memory_v2.py` / `test_user_fixes.py` / `test_step5b_turnchain.py`）。展示层即可实现物理顺序，无需冒险改内部状态 |
| `tests/test_hand_order_ui.py` | 新增，7 个测试 | 见第 3 节 |
| 禁改文件 | 未改 | 未改 `vision_auto.py`（工作区里该文件的 diff 是 C_perc_r3 并行加的白板误认抑制门，非本轮所为）/ `live_server.py` / `config`；未碰 `outputs/qa_0_75/`；未执行任何 git checkout/reset/add/commit/push 等操作 |

### 对齐算法细节（保证不丢牌、不重牌）
- **可对齐条件**：`own_hand_rows` 非空、行数 == `len(own_hand)` 且每行 `box` 为长度 ≥4 的数组。
  1. 行按 `(框中心x, box[0], 原索引)` 升序排列，作为从左到右的槽位；
  2. 用 `own`（牌名多重集池）逐槽位分配：该框行牌名在剩余池中则取走（同名牌按剩余池顺序稳定匹配），不在池中（如该框被误认成 `3条` 而锁定为别的牌）则该槽位暂记为空；
  3. 所有空槽位最后按从左到右顺序依次取池中剩余牌补齐（池中剩余牌保持 `own` 原相对顺序）。
  - 结果严格满足：`Counter(输出) == Counter(own)` 且长度相等；多重集一致时输出严格等于框从左→右牌名序列。
- **不可对齐（无框 / 行缺 box / 张数不一致）**：用 `prev_order` 筛出仍在 `own` 多重集里的牌并保留相对顺序（多重集计数保护同名牌），剩余新牌按 `own` 顺序补尾；`prev_order` 为空时退化为 `own` 原顺序；手牌清空（`own` 为空）时重置展示缓存，下一局重新建立物理顺序。

---

## 3. 测试结果与 DOM / 截图证据

### Python 测试（改前 vs 改后 passed 数）
| 范围 | 改前 | 改后 |
|---|---|---|
| 指定 5 文件：`test_hud_unowned_overlay.py`、`test_glasses.py`、`test_live.py`、`test_user_fixes.py`、`test_memory_v2.py` | **72 passed, 0 failed** | **72 passed, 0 failed** |
| 指定 5 文件 + 新增 `test_hand_order_ui.py`（7 个：顺序对齐、同名稳定与误认槽补齐、无框保持不跳、张数不一致保持、摸/打/碰全生命周期顺序、空/初始回退、200 组随机多重集性质） | — | **79 passed, 0 failed** |
| 扩展回归：`test_hand_order_ui.py` + `test_step5b_turnchain.py`（含 HandLock 契约）+ `test_hand_analysis.py` + `test_learning.py` + `test_saved_mode.py` | — | **74 passed, 0 failed** |

### Edge headless 浏览器 DOM 断言（不下载浏览器，本地 stub 服务）
脚本：`outputs/handoff_1226/A_hud_r2/browser_dom_test.py`
证据 JSON：`outputs/handoff_1226/A_hud_r2/browser_dom_test.json`
- **16/16 checks passed**：
  - 注入乱序 `own_hand` + 打乱的带框 `own_hand_rows` 后，`#hand-strip` 和 `#own-hand` 标签顺序都严格等于按 box x 排序的牌名序列（`1万 3万 5万 9筒 7筒 2条 4条 6条 8条 东风 南风 红中 红中 白板`）；刚摸的 `9筒` 在第 4 位而非末尾；
  - 输入 `view.own_hand` 未被修改（纠错索引不变）；
  - 连续无框帧、张数不一致帧（14 张 vs 12 行）保持上一次物理顺序不跳；
  - 玩家理牌换位后立即跟随新左→右顺序；打牌、碰牌后顺序正确；
  - Python 与 JS 算法 40 组随机向量输出 **100% 一致**（`mismatch=0`）；
  - 桌面牌名叠加层正常开启（`.tbox` 渲染）且切学习模式时正确让位（原 HUD 功能不回归）；
  - **控制台 0 错误，外部网络请求 0**（页面离线无 CDN）。

### 截图证据（均在 `outputs/handoff_1226/A_hud_r2/`）
- `before_order.png`：旧逻辑直接按乱序 `own_hand` 渲染（红中、1万、白板、东风……9筒 排末尾）；
- `after_order.png`：修复后渲染（1万、3万、5万、9筒……严格左→右）；
- `compare_hand_strip.png`：前后底部手牌标签条裁剪对比拼图（已目视核验文字清晰、顺序准确）。

---

## 4. 未解决风险与建议（如实）

1. **开局从未出现过“等数带框帧”时，首帧仍是内部 `own_hand` 顺序**：由于后端把约 70–80% 帧的 `hand` 行清空了，如果页面打开后一直没拿到过完整带框行，展示层没有坐标可参考，只能先按 `own_hand` 原顺序显示，直到首次出现张数匹配的框行后对齐为物理顺序（此后即使行被清空也能靠记忆保持物理顺序）。要彻底消掉首段窗口，需要后端不要在张数不符时把 `res["hand"]` 全量清空（涉及禁改的 `live_server.py`，本轮未动），或在线路层把上一帧完整 `hand` 行缓存进视图。
2. **误认槽位的牌名本身仍取决于识别/锁定内容**：本次只修“顺序”，不改变牌名对错。某框行牌名与锁定多重集不符时，该槽位是用剩余锁定牌补齐的，位置仍按该框坐标，但牌名是否该由锁定改为识别不在本轮范围。
3. **`own_hand` 与 `own_hand_rows` 原有索引差异未动**：学习模式点手牌框纠错是把行下标 `idx` 用于替换 `lastView.own_hand[idx]`，这在锁定顺序与行顺序不一致时本来就是潜在错位点；为保证“点击纠错功能零变化”未改动它，后续可单独评估。
