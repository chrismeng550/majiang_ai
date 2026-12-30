# 打牌归属（PLAYER_OWNERSHIP）生产接线设计稿 —— 影子原型结论驱动

作者：DD（辅助模型）　日期：2026-12-29　状态：**设计稿，未接线**（capabilities.PLAYER_OWNERSHIP 仍 INTERMEDIATE 关）

## 0. 为什么需要这份稿（影子原型的关键度量）
用真机生产臂 pass JSON（`ab_stab_1x`/`ab_decay_1x` 的 `pass_*_rel_r12.json`，行=tile/box/track_id/seq）离线跑归属：

| 度量 | ab_stab | ab_decay | 含义 |
|---|---:|---:|---|
| 轮转链归属 **跨趟一致率** | **0.087** | **0.077** | 离线用 seq 顺序重算轮转 → 换一趟就翻脸，**会疯狂"重新识别"** |
| 进入侧(位置)归属 **跨趟一致率** | **0.909** | **0.875** | 位置锚定很稳，**不会重新识别** |
| 轮转 vs 进入侧 agreement | 0.36–0.43 | 0.27–0.38 | 纯轮转与位置证据**近随机**（4 家基线 0.25） |
| 进入侧象限分布 | 左29/右31/中13/下7/上5 | 左32/右32/中15/下5/上4 | 牌河横向宽，**我/对家(上下)几乎分不开** |
| blink 槽占比 | 4–5/趟 | 1–6/趟 | seq 稳定但 track_id 会变（**归属绝不能绑 track_id**） |

**结论**：从"账本行 + seq 顺序"离线**重建**归属不可行——轮转依赖弃牌计数/顺序（漏检即整体错位）且无 meld 标记；位置稳但分辨率不足以分 4 家。归属必须由**在线轮转链状态**产出，而不是离线从 seq 反推。

## 1. 正解：归属来自在线轮转链状态，按 seq 槽位戳记
生产 `TableMemory` 已经在算 `zone / zone_source / owner_locked / owner_unknown / ev_hand / ev_claim / ev_origin`（轮转链 + 手来向 + 手牌锚点）。影子原型的错误是**离线重算**轮转；正解是**读取在线状态并落到 seq 槽位**。

### 1.1 每槽位携带归属三元组（新增，仅影子列，不改判定）
在 `history_rows()` 行（以及 pass/HUD 输出）为每个 seq 槽位附：
```
owner:        "我"|"下家"|"对家"|"上家"|""      # 在线轮转链/手锚判定
owner_source: "hand"|"turn"|"turn_recovered"|"origin"|"meld_takeover"|""  # 证据来源
owner_conf:   0..1                              # 置信（hand 锚最高，纯轮转次之，origin 兜底）
owner_stable: bool                              # 该槽位跨帧 owner 是否已稳定（防闪烁）
```
来源可信度次序（生产已有语义）：`hand`（本家手牌减少，最强锚）> `meld_takeover`（碰/杠后牌主接管下一手）> `turn`/`turn_recovered`（轮转链）> `origin`（手来向，兜底、常 ambiguous）。

### 1.2 与 R12 槽位交接的配合（关键，否则归属"重新识别"）
R12（`ml_r12_stale_release_cand`）释放旧身份时，后继（新行或本帧检测）**继承旧行 `seq/first_t`**。归属必须**跟着 seq 走、不跟 track_id 走**：
- 释放/接手发生时，把旧槽位的 `owner/owner_source/owner_conf` 一并随 seq 交接给后继轨迹；
- 若后继是 `det` 模式新建，`_new_track` 后按继承的 seq 复位 owner 三元组；
- 红线：owner 是**槽位属性**，身份换绑（blink/R12 接管）不得清空或重算 owner，除非 owner_source=="origin" 且未稳定。

### 1.3 meld 接管（影子原型缺的那块）
pass 行无 meld 标记，所以离线纯轮转错。在线 `tm_melds._detect_melds` 已知吃/碰/杠与牌主：
- 碰/杠成立 → 该玩家成为下一个出牌人（轮转指针置为其下家方向起点）；
- 在轮转链分配 owner 时消费 meld 事件，`owner_source="meld_takeover"`；
- 影子列对"meld 断链点前后"的 owner 打 `owner_stable=False` 直到链重新确定。

## 2. 接线方案（分步、可回退、默认关）
1. **影子阶段（先做，零风险）**：`capabilities.PLAYER_OWNERSHIP` 门控；`_auto_worker` 每帧把 `record.table_memory` 的 per-seq owner 三元组写入 `res["table_history"]` 行的新字段 + 一份 `res["owner_audit"]`（seq→owner/source/conf/stable）。**HUD 不显示**，只落 pass JSON。真机跑几趟，用本影子的 `cross_pass_consistency` 口径测**在线 owner 跨趟一致率**（目标 ≥0.95，远高于离线的 0.087）。
2. **进入侧做校验器**：把位置象限（本原型 ②）作为 owner 的**独立交叉验证**，agreement 低或 owner_source=="origin" 的槽位标低置信、HUD 用问号/灰显。不参与判定，只标注。
3. **HUD 影子列**：`glasses_page.py` 未归属栏每行加"谁打的"小标签，仅当 `owner_stable and owner_conf≥阈值` 才显示，避免闪烁。
4. **回退**：`MAHJONG_PLAYER_OWNERSHIP=0`（默认）→ 完全不产出 owner 字段，行结构与现状逐位一致。

## 3. 门禁与验收（接生产前必须过）
- 在线 owner 跨趟一致率 ≥0.95（同视频多趟，按 seq 槽位对齐）——这是"会不会重新识别"的硬指标。
- 进入侧 agreement ≥0.6（在线 owner 与位置证据的一致性，远高于离线纯轮转的 ~0.4）。
- owner 字段不改变 tile/seq/first_t/box（纯附加，回归 `tests/test_table_memory.py` 全绿）。
- 严格锁下 owner 不因身份换绑漂移（与 R12 联测）。

## 4. 风险与未决
- 轮转链正确性依赖**弃牌顺序正确**：漏检一张会让后续 owner 全错位（离线 0.087 就是这么崩的）。在线有 meld 事件 + 手锚能纠偏，但**首帧/严重遮挡段的顺序仍是最脆弱点**。
- 进入侧分辨率不足（我/对家分不开）：不能单独定 4 家，只能校验；真正分 我/对家 要靠 `hand`（本家手牌减少）与 meld 来向。
- 建议：**先只做在线 owner 影子 + 跨趟一致率测量**，用真机数据决定 owner_source 阈值，再谈 HUD 显示。
