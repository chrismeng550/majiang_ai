# 打牌归属（PLAYER_OWNERSHIP）生产接线设计稿 v3 —— 真机终审数字驱动

作者：DD　日期：2026-12-29　状态：**设计稿 v3，未接线**（capabilities.PLAYER_OWNERSHIP 关）
本版用**真机 2 趟 60–100s（带 origin/hand 数据）**的终审数字，取代 v2（离线缓存推断）。

## 0. 真机终审结论（先给数字）
真机 2 趟同段（60–100s，`麻将素材1.mp4`，ownership=True，rel 预设）：

| 指标（目标） | pass0 | pass1 | 判定 |
|---|---:|---:|---|
| 跨趟归属一致率(locked) | — | — | **无法测**：pass1 owner_locked=0%（锁定态不可复现） |
| 跨趟归属一致率(attrib) | **0.353**（17 槽） | | **远低于 ≥0.9** |
| 落定率(locked) | 0.372 | **0.000** | 两趟差异巨大 |
| 落定后改写率(locked) | 0.000 | — | locked 后不改（好），但 locked 太少 |
| 落定后改写率(attrib) | **0.535** | **0.634** | 归属反复翻转（目标≈0） |
| owner_source 分布(行) | turn716/turn_recovered155/origin8/collision6/det36 | turn791/origin27/collision18 | **几乎纯轮转** |
| origin 数据在不在 | origin_conf>0 占行 45%、origin_side 非空 415 | 57%、497 | **在**（比缓存强） |
| hand 锚触发 | **0**（无 "hand" 来源） | **0** | 最强锚没出现 |

**判定：不通过。** 真机虽有 origin 数据，但归属仍**纯轮转驱动**、跨趟仅 0.35、attrib 落定后改写 53–63%、且 locked/hand 锚基本不触发 → **归属链在真机上不可复现、会"重新识别"，不能进 HUD**。

## 1. 根因（v3 精确版）
1. **没有绝对锚 → 轮转相位漂移**：owner_source 全是 `turn`/`turn_recovered`，`hand`（本家手牌减少=我打的）**一次没触发**。没有 hand/meld 绝对锚，轮转指针相位随"这趟多检/漏检一张"整体位移 → 同 seq 两趟差一个玩家（实测 seq7 西风 我↔下家、seq8 2条 下家↔对家）。
2. **origin 数据在场但没被用来锁**：origin 只作弱 `owner_source`（8/27 行），没参与 `owner_locked` 判定；且 origin_side 与归属的映射未接。
3. **CPU 1x 非确定性**：两趟 turn_recovered 155 vs 0、locked 328 vs 0 —— 同一视频两跑差异巨大，说明链对帧时序/追赶极度敏感。

## 2. v3 接线方案（在 v2 基础上，按真机根因修正）
### 2.1 必须先补"绝对锚"，否则一切白搭
- **hand 锚**：本家手牌减少（`ev_hand`/`_hand_hint`）→ 该弃牌 owner=我，且**把轮转指针钉死**（其后 turn 计数从"我的下一家"起）。当前真机 hand 锚 0 触发 → 先查 `MAHJONG_HAND_V2`/手牌减少判定在本段是否工作（这是归属稳定性的前置，不是归属本身）。
- **meld 接管**：碰/杠成立 → 牌主接管下一手，`owner_source="meld_takeover"` 并重置指针。当前 dist 无 meld_takeover → 确认 `tm_melds` 事件是否喂进轮转。
- **origin 侧锚**：用 origin_side（左/右/上/下）把"进入侧"接成 owner 的**绝对校验/初值**，而非仅弱来源。

### 2.2 owner 四元组随 seq 继承（配合 R12）
R12 释放/接管时 owner（含 owner_locked）随 seq 继承，身份换绑不清 owner。（同 v2）

### 2.3 HUD 影子列展示条件（v3 收紧）
```
显示 owner 当且仅当：
    owner_locked == True
    and owner_conf >= 0.80
    and owner_source in {"hand","meld_takeover","turn_recovered","turn","origin"}
    and not owner_unknown
```
真机现状：locked 仅 0–37%、且不可复现 → 满足此条件的极少，HUD 几乎全灰显"?"。**这正是安全默认**（宁可不显示也不跳变）。但意味着"能显示的归属"目前太少，根子在 2.1 的锚点缺失。

## 3. 验收门（不变，真机）
- 跨趟一致率 ≥0.9（locked 口径）。
- 落定后改写率 ≈0。
- hand/meld 锚在真机确有触发（owner_source 出现 hand/meld_takeover 且占比可观）。
- 两趟 CPU 1x 差异可控（turn_recovered/locked 不出现 155 vs 0 这种量级差）。

## 4. 下一步（给主线，按优先级）
1. **先修 hand 锚为何 0 触发**（手牌减少→我打的→钉相位的链路）——这是归属可复现的前提，比调归属逻辑本身更根本。
2. 修 meld 接管是否喂进轮转（dist 无 meld_takeover）。
3. 接 origin_side → owner 校验/初值。
4. 之后再谈 HUD 影子列；当前 locked 不可复现，接了也是大面积灰显。

## 5. 风险
- CPU 1x 的非确定性本身会污染"跨趟一致率"——建议 GPU 机或多次取多数，降低帧时序噪声。
- 本终审仅 2 趟 60–100s；结论方向明确（不可复现），但绝对数字需更多趟/GPU 机复核。
