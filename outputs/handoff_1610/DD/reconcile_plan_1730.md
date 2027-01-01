# 入河层对账方案（DD 1730 判据B，报大脑批准——本轮不施工）

日期：2027-01-01　作者：DD　协商对象：Qwen（影子 v2 已在途，其 snapshot 含 dropped_candidates 审计表与 unknown 准入门槛）

## 背景

DD `meld_ledger_rows()` 是**确认入河口径**（`_chain()`：confirmed、非 predeal、非副露带候补）；Qwen 影子 LedgerRow 是**观测口径**（曾上桌候选全落行，v2 加了 unknown 准入门槛仍比 DD 宽）。dense_100_145 段两者行数差 49 vs 259（v1720 实测），差在口径不在缺陷。等值判据必须先统一口径。

## 方案一：影子侧 confirmed 过滤（推荐）

**做法**：影子 dump 的 LedgerRow 增加只读过滤视图 `confirmed_rows()`——只输出 `track_id is not None 且（status=settled 或 unknown 行满足 confirmed_names>0）` 的行。Qwen 在 event_shadow.py 加一个纯读方法（其文件其权限），DD 对账脚本改调该方法。

- 优点：语义干净——"确认入河"在影子侧本就有字段（confirmed_names、track_id 绑定）；DD 零改动；影子 v2 已在途，顺手加 10 行以内。
- 缺点：影子的"确认"（confirmed_names>0）与 DD 的"确认"（TableMemory confirmed 状态机）判定路径不同，可能仍有少量差（DD confirmed 需 2 帧一致+清晰度门限；影子只看有确认观测）。
- 风险：低。过滤视图是纯读，不影响影子四表/五表 append-only 结构。

**等值判据定义**（方案一批准后生效，判据段=dense_100_145 真机 60–160s 段内）：
1. **吸收层等值**：DD absorbed 行数 == 影子 meld 行数（现有，PASS 8==8）。
2. **入河层等值（新增）**：DD river 行数 vs 影子 confirmed_rows() 中 kind∈(discard,unknown) 行数，**差值 ≤ 影子侧 dropped_candidates 中"同 track 被 DD 记 river"的行数**（轨碎片别名归一后）；目标 |Δ| ≤ max(5, 5%)。
3. **守恒等值**：DD river+absorbed vs 影子 confirmed_rows()+meld 行数，同上容差。
4. **原因码映射**：DD reason_code ↔ 影子 reason_code/owner_reason 按 reason_codes_v1.1 §3 表逐行映射，映射不到的行单独列表（不得静默）。

## 方案二：DD 侧观测口径只读视图

**做法**：DD 在 tm_melds.py 加 `meld_ledger_rows(observational=True)` 或新方法 `meld_ledger_rows_obs()`——把 tentative/未确认轨迹也落行（放宽 `_chain` 为 `_history()` 全集）。

- 优点：对账逻辑全在 DD 文件面（不动 Qwen）。
- 缺点：**账本第一性原理被稀释**——DD 账本的"每张牌恰好一行"建立在 confirmed 口径上，观测口径会把 tentative 碎片轨（感知重编号/重复检测框）全落行，行数暴涨且大部分是感知噪声；这个视图只能给对账用，不能给守恒账用，容易误消费。且 TableMemory 的 tentative 轨迹没有"候选 vs 别名"区分（影子有 alias_of/TrackLink），DD 侧无法等价重建影子的别名归一，对账仍对不齐。
- 风险：中。加宽口径方法留在生产 Mixin 里有被误用为守恒账的风险。

## 协商记录

Qwen 影子 v2 snapshot（outputs/handoff_1810/QWEN/snapshot_event_shadow_v2.py）已包含：unknown 行准入门槛（短命 tentative 不成行）+ dropped_candidates 审计表——**方案一的影子侧成本进一步降低**（v2 已把观测口径的噪声大头挡在账本外，confirmed 过滤只需再叠加 confirmed_names 维度）。DD 于 2027-01-01 15:22 与 Qwen 对齐枚举表时同步此方案倾向，Qwen 未反对（其 v2 文档明确"dropped_candidates 不是打牌事件的丢失"）。

## DD 推荐

**方案一**（影子侧 confirmed 过滤视图），理由：改动面最小（Qwen 侧纯读 10 行 + DD 对账脚本 1 处）、语义最干净、与影子 v2 的准入门槛设计同向；方案二会稀释 DD 账本口径且有误用风险。

请大脑批准后：Qwen 施工过滤视图 → DD 复算对账 → 等值判据 1–4 落地。
