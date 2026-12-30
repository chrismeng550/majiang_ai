# GEMMA R23 只读考古报告 —— origin `right` 采集 bug + 前端轮询链（C6）

日期：2026-12-30 21:50　HEAD=b992da4　纪律：零生产/测试/config/data 改动；只读既有落盘；仅新建 outputs/handoff_1390/GEMMA/ 下 3 个文件（report.md、origin_right_quant.py、origin_right_quant.json）；零 git 写；未跑生产/真机；未触碰 data/learning/corrections.db。

---

## 0. 一页结论

**任务A（origin `right`）**：三类缺陷里，**缺陷①（遮挡不对称）证据最硬但只是间接支持；缺陷②（质心/先验偏置）在 v2.1 先验层找到了结构性嫌疑（贴底大臂 3.2 票吞掉 right）；缺陷③（中心返空）可降级——返空是保守设计且不丢样本**。本轮新发现一个**观测盲区**：`origin_side`/`origin_ambiguous`/`origin_samples` 从未落盘到任何既有日志（diag 导出只有 origin_zone/origin_conf，pkg_live 缓存连 origin 都没有），所以三类缺陷**无法逐次归因**，只能做分布级代理。**修 right 之前必须先补 3 个字段的诊断导出（约 3 行增量，无风险）**；修复本身建议排在 DD 接线基线采集之后，否则两个变量混跑、0.80 一致率门禁作废。

**任务B（前端轮询）**：真机显示节奏由 `glasses_js.py:162`（播放态 380ms 最小间隔 + pollBusy 单飞行）与 `:2764`（暂停态 900ms interval）决定，与 RT 遥测 dt≈0.78s 自洽。提频到 ~0.4s 的服务端成本可忽略（payload 为毫秒级内存+2 次 sqlite COUNT，识别线程 ONNX/opencv 不持 GIL，互抢风险低）；前端 everSeen 去重按 track_id/seq 永久生效、river_epoch 变更才重置，**提频不会制造重复闪烁**，只会更快呈现真实状态变化。改 2 个前端常量即可（380→~300、900→~500-600），不碰后端；现无任何轮询测试覆盖，需配模板源码断言。**建议紧随 DD 接线后执行，让 DD 的真机验收观测更细。**

---

## 任务A：origin `right` 采集 bug 考古

### A1 采集→settle 全链（file:line 逐条）

| 环节 | 位置 | 说明 |
|---|---|---|
| 帧积累 | mahjong/live_server.py:767-775 | 每分析帧缩图 640 宽进 `recent_frames`（deque maxlen=10，保 3.2s） |
| 追拍触发 | mahjong/live_server.py:1376-1442 | 播放中且 `_has_new_discard_track`（live_server_flags.py:119-124，`first_t` 距 t≤0.06 的非副露新行 ：107-116）→ 抓 t+0.3/t+0.6 各 ≤1 帧（≤2 帧/事件、全局间隔 ≥2.0s ：1385、PLAY_DENSE_* 常量 live_server.py:256-259），就地算 origin 挂账 `pending_origins`（:1434-1442，只留最后 8 条） |
| 密帧窗口 | mahjong/live_sync.py:322-333 | `_dense_frames_tail`：末尾相邻间隔 ≤0.45s 的连续段——origin 只在这个窗口里算 |
| 主路径计算 | mahjong/live_server.py:869-930 | 对非 known 框（fresh_boxes 例外 ：878-899）调 v2.1 `_estimate_origin_calibrated`（A=t±0.4 / B=t→t+0.65 双窗，live_origin.py:407-449；窗口常量 live_server.py:266-267）或 v2 `_estimate_origin_enhanced`（live_origin.py:177-238）或 v1 `detect_hand_origin`（table_regions.py:427-543） |
| v2.1 单窗 | mahjong/live_origin.py:312-404 | `_origin_predict_window`：肤色 blob（静态 `_origin_skin_blobs` :135-174）→ 轨迹关联（ORIGIN_LINK_PX=48，:330-353）→ 选"放牌手"轨迹（:354-365）→ 票：向量 1.0/0.85 + blob 几何先验 ×面积权重（:382-385）+ 首末位置 0.35（:386-388） |
| 几何先验 | mahjong/live_origin.py:265-309 | `_origin_blob_side_prior`：贴底大臂(≥2万px)→我 3.2；贴底小臂→right 0.8+bottom 0.6；贴顶+右+大臂→我 2.6；贴顶长条→left 1.1；只贴右→right 1.2；未贴边→最近边 0.5 |
| side 返空 | mahjong/live_origin.py:62-71 | `_side_from_origin_vector`：位移 < 0.035×short_side 时退回手位置距边；距边 ≥0.45 返 `""`——**缺陷③所在，但只影响向量票（add("") 不计票，:202-205），位置票仍在，不丢样本** |
| side 输出 | mahjong/live_origin.py:400-401 | `_origin_predict_window` 的 side 只从"放牌时刻帧"的贴边取（`kk["edges"]`），无贴边则空 |
| 可用判定 | mahjong/live_origin.py:36-49 | `_origin_hint_usable`：conf≥0.60（live_server.py:251）∧ samples≥2（calib 版 ≥1）∧ 非 ambiguous |
| 写行 | mahjong/live_server.py:921-930 | origin_zone/origin_conf/origin_side/origin_samples/origin_ambiguous 写进识别行 |
| 回填 | mahjong/live_server.py:932-945 + live_sync.py:336-360 | pending 按 TTL 2.0s（live_server.py:255）+框中心距离回填 |
| 进记忆 | mahjong/table_memory.py:119-127 | `_new_track` 继承 origin 五字段；origin_zone 不在 ZONES 则清零 |
| 判定消费 | mahjong/table_memory.py:286-296 | origin_ok：conf≥0.60 ∧ 非 ambiguous；origin_strong：conf≥0.80（live_sync.py:93 live 收紧为 0.80） |
| 三分支 | mahjong/table_memory.py:426-428（无轮转基准）/ :440-445（claim）/ :473-496（轮转） | 轮转一致：强 origin 定案、弱 origin 只佐证（:479-484，不换源防 turn_recovered 排除）；冲突：弱 origin 保留轮转标待确认（origin_weak_mode，:491-493）、强 origin 留空 origin_conflict（:495） |
| 重推地位 | mahjong/tm_turn.py:210 | **origin 不算锚点**（注释明言）；但算 `_last_strong_anchor` 的强来源之一（:89） |
| settle 输出 | mahjong/tm_state.py:127-129 | 行级输出 origin_zone/origin_conf/origin_side |
| diag 导出 | mahjong/diagnostics.py:287-288 | **只导出 origin_zone/origin_conf——origin_side/origin_ambiguous/origin_samples 全部不落盘** |

### A2 观测盲区与量化结果（origin_right_quant.py/json，本轮实测）

- **盲区实锤**：19 个 `data/diagnostics/diag_*.jsonl`（12-19/12-20 会话，1116 targets）全部无 origin_side/origin_ambiguous/origin_samples 字段（脚本 `has_origin_side_field=False`）；`outputs/pkg_live/` 两个缓存 rows 连任何 origin 字段都没有；handoff_1370/RT/telemetry.jsonl 只有 mem_update/white_gate/tail_view 三类。→ **DD v5 §3 的"origin_ambiguous 恒 0"在 diag 渠道不可验证（字段缺失），该结论只能来自真机影子的 history_rows 落盘渠道。**
- **玩家分布（diag 旧行级，v1 时代代码，972/1116=87.1% 行有 origin）**：对家 470（48.4%）/ 我 229（23.6%）/**下家 199（20.5%）**/ 上家 74（7.6%）。conf 直方图：**1.0 满票占 834/972（85.8%）**（v1 简单投票单侧支配的典型形态）。
- **关键对比信号**：v1 时代 right（下家）有 20.5%，而 DD R17（12-29，v2.1 校准层）真机影子 right **0 行**——**嫌疑强烈指向 v2.1 新增的 `_origin_blob_side_prior`/轨迹选择层，而不是 v1 的基础几何**（v1 的 right 判定 table_regions.py:509-513 三类嫌疑代码至今未变，但 v1 能出 right）。
- **位置错位代理**：画面右 1/3（cx≥1280/1920）的行只有 5 行（0.45%），其中 **0 行判下家**（2 行上家 cx=1360.8/1872.0、3 行对家 cx≈1638），错位率 5/5。样本极少只做方向性佐证：牌在右 1/3 时 origin 从未判成"下家"。
- **缺陷①遥测复算**：telemetry.jsonl occluded_mig 非零 **65/141=46.1%**、shift_px 非零 140/141——与 DD 引用一致（约半数分析帧发生遮挡迁移）。

### A3 三类缺陷裁决

| 缺陷 | 证据强度 | 裁决 |
|---|---|---|
| ① 遮挡不对称 | 中（间接） | 遥测 occluded_mig 46% 支持"遮挡频发"；且第一视角下家位于画面右下，其出手手臂 blob 与本家手臂同区，先验层 `_origin_blob_side_prior` 贴底大臂直接判"我 3.2"（live_origin.py:290-292）——**下家的手经常被先验规则"合法地"吃掉**。这是遮挡（物理）与先验（规则）的复合作用，两者都偏害 right。 |
| ② 质心/先验取点偏 | 中（结构性嫌疑） | v1（简单几何）能出 right 20.5%、v2.1（先验+轨迹打分）出 0 的版本差是本轮最强的新证据。先验票权：right 最大独立票源仅"只贴右 1.2"（:303-304），而"贴顶+右+大臂→我 2.6"（:288-289）、"贴底大臂→我 3.2"直接覆盖右下角区域。轨迹选择打分（:354-365 `(amax**0.5)/(20+dist)`）可能让本家手臂（离牌近、面积大）抢走"放牌手"轨迹。 |
| ③ 中心附近返空 | 低（可降级） | `live_origin.py:71` 返 "" 是保守设计且只丢向量票不丢样本（位置票 ：386-388 仍在）；v1 同样有该退路（table_regions.py:509-515 先向量后 `_side_of_point` 兜底，v1 还多一层"按位置最近边"兜底而 v2.1 单窗的 side 只认贴边 ：400-401）。不是 right 缺席的主因。 |

**注**：v1→v2.1 还有一个 side 输出语义差异——v1 `detect_hand_origin` 的 side 有 `_side_of_point` 位置兜底（table_regions.py:514-515），v2.1 `_origin_predict_window` 无贴边直接返空（:400-401）；而 player 判定 v2.1 依赖先验票。right 的缺席发生在 player/vote 层（v2.1），不只是 side 字段。

### A4 修法建议排序（含与 DD 接线关系）

1. **前置（先做，无风险）：补观测导出**。`diagnostics.py:287-288` 附近给 `target_from_row` 增导出 `origin_side`/`origin_ambiguous`/`origin_samples`/`origin_votes`（track 上都有，tm_state.py:123-129 已输出 origin_side，纯透传约 3 行）。不改判定链、不碰 DD 任何文件；可与 DD 接线验收**同趟采集**，一次真机 ABBA 同时归因三类缺陷。
2. **等 DD 基线采完再修**：origin 修复会改变 origin 票分布与 settle 源，若与 hand 锚接线混跑，DD 的"跨趟一致率 ≥0.80、hand 锚槽率 ≥15%"门禁就失去基线意义。顺序：DD 接线→真机采基线（顺带新 diag 字段）→再修 origin→复测。
3. **首选修法：先验细分**。`_origin_blob_side_prior` 贴底分支按 nx 细分：贴底且 nx 明显偏右（如 ≥0.62）时降"我 3.2"或拆出 right 票。风险：直接动 tests/test_step5a_origin.py:313-333（先验几何规则断言）与 :346-358（贴底大臂→我）；"我"的召回可能被削（可接受：hand 锚优先级更高、且误判"我"会被轮转 veto，误判 right 目前完全无票）。不碰 live_server/flags/DD 文件，与 hand 锚接线**零代码冲突**。
4. **次选：轨迹选择打分**（:354-365）加"贴底大臂 blob 与候选牌距离/时序互斥"惩罚。改动面更大、且当前无 blob 级落盘可验证，不建议先动。
5. **不修：中心返空**（缺陷③）保持现状；如要加 v1 式位置兜底（:400-401 返空时退最近边），属低风险小改，但收益上限就是 side 字段好看一点，不动 player 票。
6. **定位边界**：按 DD v5 §3 原话，修好 right 也**替代不了 hand/meld 绝对锚**——origin 只是轮转佐证/冲突裁决源（table_memory.py:473-496），right 修复的收益是"减少弱 origin 冲突误判与 origin_conflict 留空"，不是归属主证据。

---

## 任务B：前端轮询链分析（C6，只评估）

### B1 轮询节奏全部决定因素（file:line）

| 决定因素 | 位置 | 当前值/逻辑 |
|---|---|---|
| 播放态 poll 下限 | mahjong/templates/glasses_js.py:155-165 | rAF loop 内 `if (ts - lastPollTs > 380) poll()`——**380ms 最小间隔** |
| poll 并发控制 | glasses_js.py:167-178 | `pollBusy` 单飞行：fetch 未返回时新 poll 只置 `pollAgain`；返回后立即补一拍 → 实际周期 = max(380ms, fetch 往返) |
| 暂停态 poll | glasses_js.py:2764 | `setInterval(function(){ if (!playing) poll(); }, 900)`——**900ms** |
| 路由入口 | mahjong/live_routes_get.py:41-91 → mahjong/live_server.py:2054-2067 | `_serve_glasses_api`：`record.target_t=t`（:2060-2061，**轮询同时驱动识别线程追帧游标**）→ `_glasses_payload` |
| payload 成本 | live_server.py:1835-2052 | analysis_at（内存）+ auto_lock 拷贝（:1839-1842）+ **每次无条件 `recognition_summary`/`legacy_summary` 各开一次 sqlite 连接做 COUNT（:1847-1849；learning_recognition.py:412-443）** + build_glasses_view（内存组装）+ JSON 序列化 |
| fresh/stale 判定 | live_server.py:236-237（AUTO_FRESH_TOL=3.0/AUTO_STALE_TOL=8.0）、:1856、:1917-1929（causal_ok：res_t−t≤0.15 ∧ t−res_t≤8.0）、:1929 fresh=(t−res_t)≤3.0 | 前端滞后显示阈值 1.5s（glasses_js.py:1113/:1484） |
| 视频画面 | mahjong/live_mjpeg.py:34-102 + live_server.py:2139-2170 | MJPEG 流独立节流（speed 节流、max_output_fps=25），**与 poll 无关；poll 只更新识别覆盖层/HUD 数据**——所以 blink 窗口 ≈ 后端状态变化到下一次 poll 取回的延迟 |
| 新增去重 | glasses_js.py:1221-1251 | `trackUnownedNew` 按 `track_id`/`seq+t` 键写入 `_unOwnedEverSeen`（**只增不删**），river_epoch 变更才重置（:1229-1239）；toast 按 `lastToast` 文本去重（:1582-1585） |
| 页面装配 | mahjong/templates/glasses_html.py:519-529 | 六段 JS 顺序拼接；hud_js_poll 为最后一段 |

RT 遥测交叉验证：真机 dt 中位 0.781s ≈ 处理 0.30s + 前端 380ms 间隔+RTT（handoff_1380/RT/report.md:45）——与源码常量自洽。

### B2 提频 0.75s→0.4s 的三面评估

1. **服务端负载：可忽略**。payload 无模型推理；大头是 2 次 sqlite COUNT（学习库库小，毫秒级）+内存组装+JSON。按单次 payload ~5-20ms 估，QPS 1.33→2.5 新增 CPU ≈ 每秒 ~12ms ≈ 1.2% 单核。参考 RT 帧预算（frame_budget.json 100 帧，frame_total 均值 302.8ms）：识别线程一帧的 1/20。**可顺带优化**：`:1847-1849` 的两个 summary 每 poll 无条件查库，可改 saved_mode/学习库变更时缓存——本轮不动手，仅建议。
2. **CPU 抢占：风险低**。ThreadingHTTPServer 每请求一线程（live_server.py:1496-1500 daemon_threads），payload 的 GIL 持有是短促的（JSON/sqlite）；识别线程的 detect/cls 大头在 OpenCV/onnxruntime C 扩展内执行（GIL 已释放）。提频不会明显降识别吞吐——但门禁里仍建议带一条"处理帧率不得下降 >5%"防回归。
3. **everSeen/去重不会变成新闪烁源**。`_unOwnedEverSeen` 永久去重 + epoch 重置（:1229-1251），toast 文本去重（:1582）——提频只会让"真实的状态变化"更早呈现（blink 可见窗口从 ~0.7-0.8s 压到 ~0.4-0.5s），不会重复播报，也不会在内容不变时重绘 toast。高频全量 render（innerHTML）增加的是纯前端 DOM 重建成本，非闪烁。**唯一新增曝光**：后端 blink（摘行→重现）若发生在两次 poll 之间且自愈，0.4s 间隔更容易捕捉到"中间态"——这是把已有闪烁看得更清，不是制造新闪烁；若要缓解应走 RT 线的"状态保留/摘行抑制"，与本参数正交。

### B3 接线建议（不改代码，供主线裁决）

| 项 | 建议 |
|---|---|
| 改哪个常量 | ① glasses_js.py:162 `380` → **300**（播放态）；② glasses_js.py:2764 `900` → **500**（暂停态）。纯前端常量，不动后端、不新增 env 开关；如需可配置再加 URL 参数（页面模板已支持参数解析模式，如 :2753 `_tParam`） |
| 保守替代值 | 若担心低端设备 render 压力：380→340、900→600；收益略小、同样安全 |
| 配套测试 | 现状 0 轮询测试覆盖（tests/ 全量 grep 无 setInterval/380 命中）。最小配两件：a) 模板源码断言新常量存在（仿 test_hud_stability_fixes.py:46-52 的 `render_glasses_page` 字符串断言风格：`"380"` 旧值不存在 + 新值存在 + `pollBusy` 单飞行结构未破坏）；b) `_glasses_payload` 既有 test_glasses/live 动态用例回归即可，无需新后端用例 |
| 门禁口径 | 真机 1x ABBA 两趟错峰：a) "新牌落桌→HUD 呈现"端到端延迟 p50 从 ~0.78s → **≤0.6s**（telemetry/录像对齐口径）；b) 处理帧率（RT frame_budget 口径）下降 ≤5%；c) AUTO_FRESH_TOL/AUTO_STALE_TOL（3.0/8.0）与 0.15s 前向容差（:1856/:1921-1923）**一律不动**——提频让 t 更贴近 res_t，fresh 命中率只会略升；d) 全量 pytest 1662 基线不回退（前端常量不触后端测试，守卫零牵连） |
| 与 DD/RT 关系 | 与 DD 接线（live_server:1051/flags/新模块）**零文件交集**；与 RT C1/C3（识别提速 302.8→~255-270ms）正交且可叠加：dt = max(处理, 轮询)，两边各压各的。审阅裁决已判"提频收益先于 CPU 提速"（主线第十五轮 §5-7） |

---

## 接线优先级建议（GEMMA 视角，供主线裁决）

1. **DD 方案①接线**（主线已裁决通过）——先行，不带任何 origin 改动，保住基线。
2. **前端轮询提频**（任务B，两个前端常量 + 1 个模板断言测试）——紧随 DD 或同趟：DD 真机验收的 blink/一致率观测都会受益于更细的显示粒度；改动最小、无守卫牵连。
3. **origin 观测补采**（diag 导出 origin_side/origin_ambiguous/origin_samples/origin_votes，~3 行）——与 DD 验收同趟采集：一次真机 ABBA 同时拿到 hand 锚基线与 right 缺席归因数据。
4. **origin right 修复**（先验细分 `_origin_blob_side_prior`）——**最后动**：等 DD 基线采完，单独一轮接线+复测，避免与 hand 锚变量混合。不与 DD 文件冲突，但共用真机观测通道。

---

## 附：红线自查

- 未改 mahjong/、tests/、config/、models/、data/ 任何文件（新建仅 outputs/handoff_1390/GEMMA/ 下 report.md、origin_right_quant.py、origin_right_quant.json）。
- 零 git 写操作；未跑 `_auto_worker`/生产/真机；quant 脚本只读 `data/diagnostics/*.jsonl`（只读 jsonl，未开 corrections.db）、`outputs/handoff_1370/RT/telemetry.jsonl`、`outputs/pkg_live/*.pkl`。
- 未引用 280–320s 留出段做任何调参论证（脚本断言与引用数据均不含该段）。
- 所有论断带 file:line；量化数字可由 origin_right_quant.py 复算。
