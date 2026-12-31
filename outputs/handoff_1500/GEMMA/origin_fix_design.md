# origin 三 bug 修复设计稿（GEMMA 1500 轮，设计轮禁接线）

日期：2026-12-31　HEAD=`3b10ccd`　纪律：零生产/测试改动、零 git 写、禁读 cache_dyn_280_320.pkl、不跑真机、不写 corrections.db。

---

## 0. 一页结论

**三 bug 一句话**：right 恒 0 的主因是 v2.1 先验表"贴底大臂→我 3.2"吞掉下家出手臂 + side 字段只认贴边；ambiguous 恒 0 的主因是 0.35 歧义线 × `origin_ambiguous` 只在"可用判定失败"之外才落盘的写入不对称，真歧义几乎全被 0.8 折 conf 压到 0.60 可用线下、以"无 origin"形态消失而非 ambiguous 形态暴露；先验细分的前提是 hand 锚常开后 origin 必须降级为弱证据——给先验表与锚权重关系矩阵（§3），origin 修复对跨相位一致率的预期贡献区间 **+2~+6pp（非 0.8 线替代方案，详见 §4）**。

---

## 1. 阶段①：origin 先验链全量考古（file:line 清单）

### 1.1 采集→消费全链（2026-12-31 HEAD 复核，1400 接线后）

| 环节 | 位置 | 关键逻辑 |
|---|---|---|
| 帧积累 | `live_server.py:767-775` | 每分析帧缩 640 宽入 `recent_frames`（deque maxlen=10） |
| 追拍触发 | `live_server.py:1376-1442` | 播放中 `_has_new_discard_track`（`live_server_flags.py:119-124`）→ 抓 t+0.3/t+0.6 各 ≤1 帧，就地算 origin 挂 `pending_origins`（:1434-1442） |
| 密帧窗口 | `live_sync.py:322-333` | `_dense_frames_tail`：末尾相邻间隔 ≤0.45s 连续段 |
| 主路径 | `live_server.py:869-930` | 非 known 框（fresh_boxes 例外 :894-895）→ v2.1 `_estimate_origin_calibrated`（:912-914）/ v2 / v1 |
| v2.1 双窗 | `live_origin.py:407-449` | A=t±0.4 主窗、B=t→t+0.65 追拍窗；窗口常量 `live_server.py:266-267`；两窗一致 raw=0.5(rA+rB)+0.15；B 强冲突 veto（ORIGIN_B_VETO=0.65, `live_server.py:265`） |
| v2.1 单窗 | `live_origin.py:312-404` | 静态肤色 blob（:135-174）→ 轨迹关联 ORIGIN_LINK_PX=48（:330-353）→ 选"放牌手"轨迹（:354-365，打分 `(amax**0.5)/(20+dist)×(0.6+0.4×min(1,len/3))`）→ 票：向量 1.0/0.85（:374-381）+ 先验×面积权重（:382-385）+ 首末位置 0.35（:386-388） |
| **先验表** | `live_origin.py:265-309` | `_origin_blob_side_prior`：贴底+顶→bottom 2.6（:286-287）；贴顶+右+大臂(≥2万px)→bottom 2.6（:288-289）；**贴底大臂→bottom 3.2（:290-292）**；贴底小臂→right 0.8+bottom 0.6（:293-295）；贴左→left 1.3（:296-297）；贴顶长条→left 1.1 / 短条→top 1.1（:298-302）；只贴右→right 1.2（:303-304）；未贴边→最近边 0.5（:305-308） |
| 向量 side | `live_origin.py:62-71` | 位移 <0.035×short_side → 退手位最近边；距边 ≥0.45 返 `""`（**中心返空**，add("") 不计票 :202-205，位置票仍在） |
| **side 输出** | `live_origin.py:400-401` | `_origin_predict_window` 的 side **只从放牌时刻帧的贴边取（kk["edges"]），无贴边直接返 ""**——v1 有 `_side_of_point` 位置兜底（`table_regions.py:514-515`），v2.1 没有 |
| 歧义判定 | `live_origin.py:396`（单窗）| `ambiguous = second >= 0.35 × total`（票第二占比线）；单窗 empty 默认 ambiguous=True（:320） |
| conf 校准 | `live_origin.py:246-252` + `live_server.py:263-264` | ORIGIN_CALIB_TABLE 分箱插值：raw 0.55→0.62、0.65→0.72、0.80→0.82 |
| 可用判定 | `live_origin.py:36-49` | `_origin_hint_usable`：conf≥ORIGIN_CAPTURE_MIN_CONF=0.60（`live_server.py:251`）∧ samples≥2（calib ≥1）∧ 非 ambiguous |
| 写行 | `live_server.py:921-930` | **不对称点**：usable 才写 origin_zone/conf/side/samples（:921-925）；ambiguous 单独写 `origin_ambiguous=True`（:926-930）——**amb 但 conf<0.60 的样本两样都不写**，行上无任何痕迹 |
| 回填 | `live_server.py:932-945` | pending 按 TTL 2.0s（:255）+框中心距回填；ambiguous 同样透传（:944-945） |
| 进记忆 | `table_memory.py:119-127` | `_new_track` 继承五字段；origin_zone 不在 ZONES 清零 |
| 判定消费 | `table_memory.py:286-296` | `origin_ok = use_origin ∧ origin_zone ∧ conf≥origin_min_conf(0.60, tm_init.py:59) ∧ 非 ambiguous`；`origin_strong = conf≥origin_strong_conf`（live 收紧 0.80，`live_sync.py:93`） |
| 三分支 | `table_memory.py:426-428/:440-445/:473-496` | 无轮转基准→origin 可定 zone（:426-428）；claim 同侧→采信（:440-445）；轮转一致：强定案/弱佐证（:479-484）、冲突：弱保留轮转待确认（origin_weak_mode，tm_init.py:114 默认关）/强留空 origin_conflict（:495） |
| 重锚地位 | `tm_turn.py:210` | **origin 不算重锚锚点**（注释明言）；但 zone_source="origin" 进 `_last_strong_anchor` 强来源（:89/:109） |
| meld 票 | `tm_melds.py:236-237/:430-431` | origin_zone 作副露候选票 +conf 权重 |
| 输出/观测 | `tm_state.py:127-129` + `diagnostics.py:287-293` | 行级输出 zone/conf/side；diag 已补采 side/ambiguous/samples/votes（DD R20 顺手做，纯导出） |

### 1.2 消费位阶结论：修 origin 能买到什么、买不到什么

- **能买到**：① `table_memory.py:426-428` 无轮转基准时（冷启动/断链后第一张牌）origin_ok 直接定 zone——right 修好后下家第一张牌不再洪水留空；② 轮转冲突分支（:473-496）的裁决质量：弱 origin 冲突不再把"其实是下家"的牌标成待确认/origin_conflict；③ meld 候选票（tm_melds）多一路正确证据；④ `origin_ambiguous` 真实暴露后，:358-362 的 `origin_ambiguous → owner_unknown` 路径从"恒不触发"变成可用的保守降级。
- **买不到**：① **重锚**——`tm_turn.py:210` 明确 origin 不进重锚白名单，轮转相位失步仍只能靠 hand/meld 绝对锚；② **强归属**——origin_strong 在 live 已收紧到 0.80（live_sync.py:93），校准表顶格 0.92，只有双窗一致的高亲信样本能到；③ **跨相位一致率的主盘**——1390 实测 origin_override 模拟 +0.0pp（0.3529→0.3529，n_origin_both=4 槽太少），origin 只是佐证源。

### 1.3 三个 bug 的机制定位（考古层结论）

| bug | 机制 | 关键行 |
|---|---|---|
| **right 恒 0** | 三票层复合：① 先验表"贴底大臂→我 3.2"覆盖右下角区域——第一视角下家的出手手臂常与本家手臂同区/同 blob，被"合法"吃掉；② right 最大独立票源仅"只贴右"1.2，结构上压不过任何 bottom 票；③ side 字段无贴边返 ""（:400-401），即使 player 判对 side 也可能空 | `live_origin.py:290-292/:303-304/:400-401` |
| **ambiguous 恒 0** | 双重过滤：① 真歧义时 conf 被打 8 折+校准，几乎必然 <0.60 可用线；② 写行逻辑里 ambiguous 分支（:926-930）只写 origin_ambiguous=True 但**不写 zone/side**，而 diag 渠道旧行只有 zone/conf——最终在 diag 里既无 zone（usable 失败）也无 ambiguous 字段（旧版未导出），呈现为"该行无 origin"而非"ambiguous" | `live_origin.py:229-230/:396` + `live_server.py:921-930` |
| **先验过强** | "贴底大臂→我 3.2"是在 hand 锚不存在时代设计的强先验（当时 origin 是唯一归属证据）；hand 锚常开（DD R20 已入库）后锚才是绝对证据，origin 强先验反而会在锚缺失帧与锚证据竞争 | `live_origin.py:290-292` vs `live_server.py:1051`（hand 锚解耦已入库） |

---

## 2. 阶段②：三个 bug 的修复设计

### 2.1 通用前提：代码路径在 `cpu_river_fast_rel` 预设 + BASIC 档下是否执行（口径纪律）

- **BASIC 档（ownership=False）下 origin 判定链整段不执行**：`live_sync.py:113` `ownership=bool(cfg0.owner_toggle_allowed() and record.owner_enabled)`，BASIC 无 PLAYER_OWNERSHIP 权益（capabilities.py 等级映射）→ `ownership=False` → TableMemory 不跑归属（tm_init.py:115）。**但注意**：origin **采集**（live_server.py:869-930 写行）在 ownership 前面、不受 ownership 门控——BASIC 档会采 origin 进行数据但**不消费**（origin_ok 分支整段在归属判定内）。因此：
  - **BASIC 档真机只能验证"采集端修复"**（right/ambiguous 的行级分布），**验证不了"消费端收益"**（归属一致率）。
  - **修复的真机验证必须绑 ownership 开启会话**（中级档+owner_enabled=True），否则一致率门禁测不到。设计稿所有回归口径按"采集指标 BASIC 可测 / 消费指标须 ownership"双轨标注。

### 2.2 bug① right 恒 0

**根因假设**（按 1390 证据强度排序）：
- 主因 H1：先验表贴底分支把下家出手臂判成"我"（遮挡不对称 occluded_mig 46% 佐证——下家手臂与桌沿/本家臂重叠成大 blob）；
- 次因 H2：right 独立票 1.2 结构性弱势，票比上压不过 bottom 任何 2.6/3.2 票；
- 辅因 H3：side 字段只认贴边（:400-401），即使 player 判对 side 也空——影响 side 字段统计与 origin_right_quant 的"位置错位"代理口径。

**改法**（设计，不接线；两案互斥按优先级）：

- **方案 R-A（首选）：先验贴底分支按 nx 细分**。
  改 `_origin_blob_side_prior`（live_origin.py:290-295）：
  ```
  贴底大臂（area≥20000）：
    nx ≥ 0.62（明显偏右）→ {"right": 2.2, "bottom": 1.0}   # 右下角大臂更可能是下家伸进
    否则                  → {"bottom": 3.2}                  # 现状保持
  贴底小臂：现状保持（right 0.8 > bottom 0.6）
  ```
  阈值 0.62 的依据：1390 right_third 代理口径用 cx≥1280/1920=0.667；取 0.62 留半档容差，待真机 votes 数据回归后再钉。
  - **开关**：新 env `MAHJONG_ORIGIN_PRIOR_NX`（默认 0=逐字节现行为；=1 启用细分）。默认关=零行为变更，符合守卫纪律。
  - **回归口径**：a) `tests/test_step5a_origin.py:313-333` 几何规则断言在默认关下不变；开=1 下 :315 断言改写（`_blob(["bottom"], area=30000)` 拆 nx 两态）；b) 离线：1390 `origin_right_quant.py` 复跑，`right_player_share` 从 0.2047（v1 旧数据代理）到 v2.1 真机新数据应有 right>0；c) 真机（ownership 会话）：right 出现率 ≥5%（现 0 基线），下家跨趟一致率不降。
  - **风险**：① "我"的召回被削——右下角本家大臂（nx≥0.62 的贴底臂）可能被判 right；缓解：误判 right 会进轮转冲突分支标待确认（不会错定案），而现状误判"我"直接强票定案，**两害相权 current 更危险**；② 撞 `test_step5a_origin.py:315`（贴底大臂→我）与 :346-358（predict_window bottom big arm）——需同步改写，接线轮处理；③ nx 阈值拍脑袋风险——先观测后钉死，开关默认 0 保底。

- **方案 R-B（次选，仅当 R-A 真机仍 0）：遮挡退回 ambiguous**。
  改 `_origin_predict_window` 轨迹选择（:354-365）：候选轨迹的"放牌手"blob 若与另一轨迹面积差 <20% 且距离 <ORIGIN_LINK_PX（多手/遮挡特征），不给该轨迹投票权、窗口判 ambiguous。
  - **开关**：`MAHJONG_ORIGIN_OCCL_AMB`（默认 0）。
  - **回归口径**：ambiguous 出现率 >0；right 不保证（这是降级方案：判不了就明说判不了）。
  - **风险**：ambiguous 率可能过冲（把正常单手也标歧义）→ origin 可用样本下降；依赖 2.3 的 ambiguous 通道修好才有意义。**R-B 排后在 R-A 与 bug② 修复之后。**

- side 字段兜底（低风险小改，可随 R-A 同轮）：`_origin_predict_window` :400-401 返空时退 `_side_of_point(kk["nx"], kk["ny"])`（v1 同款兜底，table_regions.py:514-515 先例）。不改 player 票，只让 side 字段统计不再空。开关随 `MAHJONG_ORIGIN_PRIOR_NX` 同捆。

**两缓存可重算性评估**：`cache_dyn_40_100_s3.pkl` / `cache_dyn_40_100.pkl`（DD ABBA 缓存）行里存的是 origin_zone/origin_conf（consume 侧），**不含 side/samples/votes/原始帧**——先验细分改的是采集端投票，**两缓存上 origin_side 不可重算**，离线只能重算"origin_zone 消费侧"（票已定），R-A 的效果只能真机验证。1390 `origin_right_quant.py` 的 diag 分布代理亦同（旧行无 side 字段）。

### 2.3 bug② ambiguous 恒 0

**根因假设**：
- H1（写入不对称，实锤）：`live_server.py:921-930`——ambiguous 但 conf<0.60 的样本只写 `origin_ambiguous=True` 不写 zone/side；旧 diag 渠道只导出 zone/conf → ambiguous 样本在 diag 呈现为"无 origin"。**DD R20 已补采 origin_ambiguous/votes 字段（diagnostics.py:289-293），观测通道已修，只等真机数据。**
- H2（歧义线过松，结构性）：0.35×total 的 second 票线 + conf 打 8 折再过校准表——真歧义样本 conf 落 0.45-0.55 区间，被 `_origin_hint_usable` 的 0.60 线拦掉后，"无 origin"与"ambiguous"两个计数都不涨（ambiguous=True 的行 :926-930 会写，但 usable 失败的行 zone 空 → 表记忆层 :288 origin_ok=False → diag 只有 zone 字段的旧渠道看不到差异）。
- H3（single-window empty 默认 True 的稀释）：单窗 empty 返回 ambiguous=True（:320）但 player=""，走 :926 需要 origin 非 None 且 ambiguous=True——empty dict 也会写 origin_ambiguous=True！核对 :926 `if origin.get("ambiguous")`：empty 的 ambiguous=True → **每张无法判定的新牌行都会写 origin_ambiguous=True**。若真机 ambiguous 恒 0，说明真机连这个 empty 路径都没走到（没有非 known 新牌进 origin 采集，或采集段异常被 :907 suppress 吞掉）——**这是接线轮必须先用真机数据核实的口径**。

**改法**（分两步，第一步纯观测已就位）：

- **步骤 1（已完成，无需动）**：diag 补采 origin_side/ambiguous/samples/votes（diagnostics.py:287-293）。真机轮先跑一趟，核实 H3：若 `origin_ambiguous=True` 行存在但 zone 全空 → ambiguous 通道本身通，恒 0 是"真歧义从未发生"或"0.35 线太松"；若 ambiguous 全 0 且 zone 也全空 → 采集段根本没触发（追拍/密帧窗口问题，另案）。
- **步骤 2（接线轮，观测后定参）**：真歧义可操作定义给三个候选口径，真机数据回来后按 votes 分布选：
  - V1：`second/total ≥ 0.35`（现行）不变，但 ambiguous 行**加写 zone/conf**（live_server.py:926-930 补 `row["origin_zone"]=origin["player"]`？——**不加**，改记忆层：`table_memory.py:288` origin_ok 的 `not tr.origin_ambiguous` 保持，但 diag 已能区分）；
  - V2：`second/total ≥ 0.40`（收紧，减少假歧义）+ ambiguous 但 top 票 ≥0.55×total 的"轻歧义"降级为弱可用（conf 8 折改为 9 折，仍低于 strong 线）；
  - V3：按 votes 分布熵定义：`-Σp·log p ≥ 1.1`（四家均匀熵上限 ln4≈1.386）判真歧义——最可操作但可解释性差，备选。
  - **回归口径**：真机 ambiguous 率落在 5-20%（0 恒死 / >20% 过冲都对不上）；`tests/test_step5a_origin.py:132-137`（两票冲突→ambiguous）保持通过。
  - **开关**：`MAHJONG_ORIGIN_AMB_POLICY`（0=现行为，1/2/3=V1/V2/V3）。
  - **风险**：ambiguous 行进 `table_memory.py:358-362` 会标 `zone_source="origin_ambiguous"`+owner_unknown——率过冲会洪水化 owner_unknown；必须与 V2 的收紧同捆上线。

### 2.4 bug③ 先验细分：先验表 × 锚权重关系矩阵

**原则**：hand 锚（DD R20 已接线）是唯一绝对证据；origin 是弱证据（佐证/冲突裁决/meld 票），其先验强度必须与锚的存在性联动降权。

**关系矩阵**（设计目标态，接线轮实现）：

| 场景 | hand 锚状态 | origin 先验票权 | origin_conf 可用线 | 裁决语义 |
|---|---|---|---|---|
| S1 | 锚在（_hand_hint 消费窗内 / hand_seen 近帧） | ×0.5（先验票整体折半） | 0.60 不变 | 锚定案，origin 只作一致性检查 |
| S2 | 锚刚过（≤2 轮前有锚，轮转可信） | ×0.7 | 0.65 | 轮转+origin 互证，冲突标待确认 |
| S3 | 无锚无轮转基准（冷启动/断链） | ×1.0（全额） | 0.60 | origin 是唯一侧别证据，right 修复收益最大场景 |
| S4 | meld 接棒已锚 | ×0.6 | 0.60 | meld+origin 双弱证互证 |
| S5 | origin 与强锚冲突 | ×0 | —（不采信） | 锚赢，origin 记 conflict 观测不参与判定 |

- **落点**：矩阵不该进 `_origin_blob_side_prior`（纯几何函数，无状态）；落点在 `_origin_predict_window` 的 add() 权重层（live_origin.py:368-371）或调用侧 `live_server.py:912` 前的窗口组装——**推荐调用侧**：给 `_estimate_origin_calibrated` 传 `prior_scale` 参数（默认 1.0），live_server 按 S1-S5 查表传入。纯函数零状态性质保住（AST 审计红线）。
- **开关**：`MAHJONG_ORIGIN_ANCHOR_AWARE`（默认 0=现行为；=1 启用矩阵）。S1-S5 的判定输入（锚状态）live_server 侧全有（hand 锚接线后 `_hand_hint`/`hand_seen` 状态在 record 上）。
- **回归口径**：a) 默认关=全量 1682 基线零回退；b) 开=1：构造 S1/S3/S5 三态单测（锚在时 origin 不翻锚案、无锚时 origin 可定案、冲突时锚赢）；c) 真机 ABBA：S3 场景（断链后首牌）owner_unknown 率下降、S5 场景锚案零被翻。
- **风险**：prior_scale 进函数签名会撞 `test_server_arch_guards` 的 AST 逐字守卫（live_origin 函数逐字钉死）——**必须走窄白名单**（新参数默认值 1.0=行为不变，豁免登记 `_DEFAULT_OFF_HOOKS` 同款纪律）；或完全不动签名、在 live_server 侧对返回 votes 做后缩放（零签名变更，**推荐后者**，接线轮二选一）。

### 2.5 口径纪律自查（每案已核）

- R-A：改 `_origin_blob_side_prior`——**采集端**，BASIC 档真机可验证分布（origin 采集不受 ownership 门控），消费收益须 ownership。
- bug② 步骤 2：改写行/记忆层——同上双轨。
- 2.4 矩阵：改调用侧投票权重——**消费端**，BASIC 档完全测不到，回归口径全部绑 ownership 会话。
- 三案均默认关=逐字节空操作，符合 `_DEFAULT_OFF_HOOKS` 守卫纪律。

---

## 3. 阶段③：与 hand 锚的关系结论（给主线）

1. **三条独立证据线**：hand 锚（绝对证据，锚=归属）、轮转（相对证据，锚间插值）、origin（感知证据，出手时刻的手位）。修 origin 不动锚链，锚链修不好 origin 也兜不住相位失步。
2. **origin 修复对跨相位一致率的预期贡献区间：+2~+6pp**。依据：1390 `owner_drift_origin.json` stage4_simulate `origin_override` 在两趟都有 origin 的 4 槽上 +0.0pp（0.3529→0.3529）——现状 origin 数据量（87% 行有 origin 但 right 0、错位率高）对一致率无贡献；修好 right/ambiguous 后 origin 可用率估计从"约一半行但半数错"升到"可用行略少但方向对"，S3 场景（无锚首牌）是主要增益窗口。**上限受制于**：origin 只在轨迹早期/追拍窗口可用（fresh 例外也要 first_t≤1.2s），覆盖率天花板 ~50% 行；0.80 强线在 live 收紧后 origin 单独定案的行更少。
3. **0.8 一致率线的主杠杆仍是 hand 锚召回**（DD 1400 的 K 系列候选），origin 修复是**正交的置信度修补**：减少弱 origin 冲突误判、减少 origin_conflict 留空、给 meld 票加路——**不许把 origin 修复吹成 0.8 线的替代方案**。
4. **顺序纪律不变**：1390 A4 的顺序（DD 基线→观测→origin 修复→复测）已被主线执行到"观测补采完成"一步；本轮设计稿是下一步的施工图，接线轮必须等真机新数据（diag 4 字段）落盘后按 §2.3 步骤 1 核实 H3 再动 步骤 2。

---

## 4. 阶段④：真机验证准备包

见同目录 `origin_new_data_analyze.py`（骨架，对未知字段容错，真机 diagnostics 落盘后直接跑）。脚本设计要点：
- 输入：`data/diagnostics/diag_*.jsonl`（glob 最新 N 个，按会话分组）；
- 四表输出：right 分布（side×player 交叉）、ambiguous 通道健康（H3 裁决：zone 空但 ambiguous=True 的行数）、votes 分布（真歧义定义选型 V1/V2/V3 的参数依据）、先验票占比（bottom 大臂票 vs right 票，R-A 阈值 nx=0.62 的回归依据）；
- 未知字段容错：`.get()` 链 + 类型守卫，字段缺失计 `missing_*` 计数不报错；旧格式（无 origin_* 字段）会话自动跳过并提示。

---

## 5. 红线自查

- 零生产/测试/config/data 改动（新建仅 `outputs/handoff_1500/GEMMA/` 下 3 文件）；
- 零 git 写；未读 cache_dyn_280_320.pkl；未跑真机；未写 corrections.db；
- 全量基线本轮未跑（设计轮零代码改动，上一轮 1682 passed/3 skipped 为参照）。
