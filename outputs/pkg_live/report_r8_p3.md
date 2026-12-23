# R8-P3 模拟眼镜归属关闭显示修复 + 本家手牌漏检修复报告

日期：2026-12-23　范围：`mahjong/glasses.py`、`mahjong/glasses_page.py`、`mahjong/live_server.py`、`outputs/pkg_live/eval_hand.py`

## 1. 用户反馈的三个问题与结论

### 1.1 “归属也没关”（截图显示“对家 · 待确认 · 已打 白板”“新牌白板上桌…点待确认”）
**后端归属其实已经是关的**（运行中会话 `owner_enabled=False`、`pending=[]`、自动识别牌都在 `rivers['未归属']`），
但界面看起来像没关，原因有三处：
1. **后端泄漏归属语义**：`build_glasses_view` 归属关闭时虽然清空了 `pending`，但 `turn.last_placed` 仍原样返回
   `player="对家" / certain=false`；前端顶部提示据此渲染“对家 · 待确认 · 已打 白板”，底部 toast 渲染
   “新牌 白板上桌：还不确定是谁打的，点画面上方‘待确认’里的人物”。
2. **前端未按 ownerOff 屏蔽归属元素**：`renderTopAlert` 仍显示“出牌顺序不符逆时针轮转”标签；`renderSideCard`
   仍显示“已出 0 张 / 暂无出牌”；notes 里仍写“按轮转规则判定…拿不准的标‘待确认’”。
3. **全屏/沉浸模式隐藏了顶栏**：用户截图处于沉浸模式（`body.immersive .topbar{display:none}`），顶部的
   “归属：关”按钮不可见，也没有别处能看到归属状态，因此判定“归属没关”。

**修复**：
- 后端 `glasses.py` 新增 `_turn_for_view()`：归属关闭时 `last_placed` 只保留 `t/tile`（`player=""`、`certain=True`），
  去掉 `next_player/last_player/turn_certain` 等字段；notes 改为“只识别牌名、统一显示在未归属栏”，不再提“待确认/谁打的”。
- 前端 `glasses_page.py`：`renderTopAlert`/`renderSideCard`/toast/副露 chip/面板标题全部按 `owner_enabled===false` 分支，
  只显示“识别到 白板 · 未归属（已识别 N 张）”“归属已关：不按方位显示”等；`order_check` 告警在归属关闭时不显示。
- 沉浸模式右上角新增浮动按钮 `#btn-owner-float`（“归属：关/开”），与顶部按钮共用切换逻辑；
  非沉浸模式仍用顶栏按钮（归属关闭时 `待确认` 按钮隐藏）。

### 1.2 “打完的牌在哪统一显示”
原来归属关闭时，自动识别到的桌面牌只进 `rivers['未归属']`，而它只在右侧/底部抽屉的“牌河”面板里渲染
（`#hud-panel` 默认收起），沉浸模式下完全看不到。**新增常驻“未归属 · 已识别出牌”栏 `#hud-unowned-river`**
（左上角状态胶囊下方，`z-index:22`，沉浸/全屏同样显示）：
- 标题“未归属 · 已识别出牌”，右侧计数“N 张”，标签“归属已关 · 只显示牌名”；
- 所有自动识别牌按时间顺序平铺（虚线框 auto 样式，悬停显示 t 与“未归属”说明），空态提示“等待识别桌面打出的牌…”；
- 点击顶栏/浮动按钮开启归属后该栏自动隐藏，恢复四家方位牌河与待确认。

### 1.3 本家手牌漏检（截图 70.2s 显示“手牌 10 张”，实际 13 张）
**根因（三层）**：
1. **跨牌伪框规则误杀正常相邻手牌**（主因）：`live_server._filter_hand_rows` 的 Step 5B-R4 规则对按 x 排序后的每个框，
   只要“与左右邻居 IoU 都 ≥0.10”就整框删掉。实拍手牌相邻框正常 IoU 就有 0.06~0.18（第 7 张起普遍 ≥0.10），
   导致 13 张手牌从第 8 张起连续 4~5 张被删，实拍 t=66.81/69.77 只剩 8~10 张（8万/7万/8万被丢最多次）。
2. **横带中心容差偏紧**：`HAND_V2_BAND_CY_TOL=0.42`（×中位牌高），手牌被抬起/斜放时中心 y 偏 0.7 牌高即被删。
3. **首帧残缺 10 张会锁死基线**：`HandEvidenceTracker` 在 `n>=10` 时立即初始化并把 10 当静息张数（以为是 1 组副露），
   实拍 47.1s 首帧只认出 10 张后，直到 71.6s 才靠 `state_reset` 恢复 13 张；同时 `HandLock` 在未锁定时也接收了
   非完整帧（`hs.full` 为 False 仍传入），会锁定在 10 张。

**修复**：
- 跨牌伪框判定改为“宽度 ≥1.25×中位牌宽 **且** 与左右邻居 IoU 都 ≥0.12”（真正横跨两牌的宽框才删；
  实拍正常手牌最大宽度比 1.27 且不会两侧同时 ≥0.12）；
- `HAND_V2_BAND_CY_TOL` 0.42 → 0.85；
- `HandEvidenceTracker` 初始化：13/14 张立即建基线；10/7/4/1 张需连续稳定 ≥2 次且持续 ≥1.2s（兼容副露手牌）；
- `HandLock` 未锁定时也只在 `hs.full` 的完整手牌帧上更新。

## 2. 量化结果（40–100s，labels_v3 我手牌行，45px 一对一，40 帧 / 404 GT 行）

| 口径 | matched | correct | recall | Top1 | rate（全量正确） | rows_mean |
|---|---:|---:|---:|---:|---:|---:|
| 单帧 `analyze_frame` 原始（上限） | 391 | 389 | 0.9678 | 0.9949 | 0.9629 | 11.62 |
| 实时过滤·修复前（旧跨牌规则 0.10 + cy 0.42） | 281 | 280 | 0.6955 | 0.9964 | 0.6931 | 8.15 |
| 实时过滤·修复后（本轮） | 389 | 388 | **0.9629** | **0.9974** | **0.9604** | 11.43 |

- 实时过滤后手牌召回 **0.6955 → 0.9629（+26.7 个百分点）**，全量正确率 **0.6931 → 0.9604**，已贴近单帧上限 0.9629。
- 实时链路模拟（同一批 40 帧按时间喂 `HandEvidenceTracker + HandLock`）：修复前 47.1s 建 10 张基线、71.6s 才变 13 张；
  修复后 61.9s 首见 13 张即建立 13 张基线、64.1s 锁定 13 张；截图时刻 t≈69.8s 手牌为 13 张（与 GT 一致）。
- 剩余手牌漏检（live 15/404）：多为遮挡/瞬时帧（5条 4、2万 3、1筒 2、8万 2、5筒 2），属单帧检测上限；下一步靠多帧投票/手牌快照补回。

## 3. 一次能处理还是每次提升一些？
- **界面/归属显示/手牌漏检**：属于确定性规则/展示 bug，本轮**一次处理**完成（已修 + 单测 + 离线复评）。
- **动态牌名识别 ≥95%**：仍是感知层+记忆层的渐进提升，不能一次到位。当前统一口径 40–100s 约 0.755，
  单帧去噪上限约 0.926；剩余差距需要感知层（分类错判 13 条、真实漏检 18 条）继续做，
  已把这块拆成独立任务给 HY4 FLASH（见 `docs/HY4_FLASH_任务_动态牌名单帧感知层_20261223.md`）。

## 4. 测试
- `tests/test_step5a_hand.py`：新增 `keeps_real_13_tile_hand_with_adjacent_overlap`、`keeps_tilted_hand_with_large_cy_offset`、
  `init_waits_for_stable_rest_count_after_partial_frame`、`init_accepts_melded_10_tile_hand_when_stable`，更新跨牌用例为真实宽框。
- `tests/test_owner_mode.py`：新增 `owner_off_hides_attribution_in_turn_and_notes_and_page_has_unowned_bar`。
- 相关测试 72 passed；全量（排除两个存量失败文件 `test_diagnostics.py`/`test_hand_analysis.py`）634 passed。

## 5. 使用提示
- 运行中的 Streamlit 以 `--server.fileWatcherType none` 启动，**需要重启 `streamlit run app.py` 进程**后新界面/新过滤才生效；
  重启后浏览器刷新一次眼镜页即可。
