# 打牌归属（PLAYER_OWNERSHIP）生产接线设计稿 v2 —— 在线归属链离线验证驱动

作者：DD　日期：2026-12-29　状态：**设计稿 v2，未接线**（capabilities.PLAYER_OWNERSHIP 仍关）
本 v2 取代 `outputs/handoff_1340/DD/owner_shadow_design.md`（R15），新增 R16 在线链验证结论与 HUD 展示条件。

## 0. v1→v2 的关键更新（R16 在线链验证数字）
R15 证明"离线从 seq 反推轮转"死路（跨趟 0.087）。R16 改为**驱动真实 TableMemory(ownership=True)** 读在线 owner 字段，稠密/稀疏缓存 × 起始相位 40/50/60s：

| 指标（目标） | 稠密 40/50/60 | 稀疏 40/50/60 | 结论 |
|---|---|---|---|
| 槽位落定率 | .70/.74/.68 | .83/.87/.92 | 可用（~70–92%） |
| **落定后改写率（目标 0）** | 0/.065/.039 | **.15/.15/.044** | **未达标**（稀疏 15%） |
| 落定后回落 unknown 率 | .23/.23/.23 | .05/.05/.13 | 稠密偏高 |
| **跨相位一致率（目标 ≥0.9）** | **0.571** | **0.50** | **未达标** |
| owner_source 分布 | turn 26–27 / turn_recovered 4 | turn 18–23 / turn_recovered 2 | 几乎纯轮转 |

**根因**：缓存行**无 origin_zone/origin_side**（手来向数据不在缓存里），且回放无真实手牌减少事件 → 在线 owner 只剩**轮转链**这一条腿。而轮转链：(1) 相位不自我锚定（换起点→指针错位→跨相位仅 0.5）；(2) 落定后仍会被后续轮转改写（稀疏 15%）。

## 1. 结论：在线链"能不能用"取决于最强锚点在不在
- **轮转链单独用 = 不够**（跨相位 0.5、改写非 0）。
- 生产真机有两条离线没有的强锚：`ev_hand`（本家手牌减少=我打的，最强）与 `origin_zone/origin_side`（手来向）。这两条能把相位钉死、能在 meld 处纠偏。
- 因此：**归属链的可行性不能靠离线缓存证明，必须真机带 origin/hand 数据验证**；但设计要确保这两条锚点被正确串联并优先。

## 2. v2 接线方案（分步、默认关、可回退）
### 2.1 每 seq 槽位携带归属四元组（在线产出，非离线重算）
`history_rows()` 行（→ pass/HUD）为每 seq 槽位附：
```
owner:          "我"|"下家"|"对家"|"上家"|""
owner_source:   "hand"|"meld_takeover"|"turn_recovered"|"turn"|"origin"|""   # 优先级从高到低
owner_conf:     0..1
owner_locked:   bool        # 落定且稳定（生产已有 owner_locked 语义）
```
优先级：`hand`（本家手牌减少）> `meld_takeover`（碰/杠牌主接管下一手）> `turn_recovered`（轮转恢复）> `turn`（纯轮转）> `origin`（手来向兜底）。

### 2.2 与 R12 槽位交接配合（否则接管即重新识别）
R12 释放旧身份、后继继承 `seq/first_t` 时，**owner 四元组随 seq 继承**：`_new_track` 后按继承的 seq 复位 owner/owner_source/owner_conf/owner_locked；身份换绑（blink/R12 接管）**不得清空或重算 owner**，除非 owner_source=="origin" 且未 locked。

### 2.3 meld 接管（在线链最缺、离线测不到的一块）
`tm_melds._detect_melds` 已知吃/碰/杠与牌主 → 置轮转指针为该玩家接管下一手，`owner_source="meld_takeover"`。R16 的"落定后被轮转改写"多数正是 meld 处链未接管导致。

### 2.4 相位锚定（治跨相位 0.5）
纯轮转无绝对锚 → 换起点就错位。修法：以**第一个 `hand`/`meld_takeover` 强锚**重置轮转指针；无强锚期间 owner 标 `owner_locked=False`（不显示、不计入稳定）。

## 3. HUD 影子列展示条件（v2 明确）
```
显示"谁打的"当且仅当：
    owner_locked == True
    and owner_conf >= OWNER_HUD_MIN_CONF (默认 0.80)
    and owner_source in {"hand","meld_takeover","turn_recovered","turn"}
    and not owner_unknown
否则显示占位"?"（灰显），绝不让 owner 在 HUD 上跳变（改写/回落期间不显示）。
```
影子阶段先只落字段不显示，真机测跨趟/跨相位一致率达标后再开 HUD。

## 4. 验收门（接生产前必须过，真机）
- 在线 owner **跨相位一致率 ≥0.9**（带 origin/hand 锚，非离线的 0.5）。
- **落定后改写率 = 0**（owner_locked 后绝不改；R16 稀疏 0.15 必须清零，靠 meld 接管 + locked 冻结）。
- 落定后回落 unknown 率 ≤0.05。
- owner 字段为纯附加，不改 tile/seq/first_t/box（回归 `tests/test_table_memory.py` 全绿）。
- 回退 `MAHJONG_PLAYER_OWNERSHIP=0`（默认）→ 行结构逐位不变。

## 5. 风险
- 轮转链正确性依赖弃牌顺序：漏检一张仍会位移，唯有 hand/meld 强锚能纠偏 → **origin/hand 数据质量是归属上限**。
- 缓存离线**无法证明**达标（缺 origin）；本 v2 的结论是"设计方向对、但必须真机带 origin/hand 复验跨相位与改写率"。
- 建议主线：先在真机 rel 配置开 `ownership` 影子（落 owner 四元组到 pass，不显示），用本 R16 脚本口径测真机跨相位一致率与改写率，过门再上 HUD。
