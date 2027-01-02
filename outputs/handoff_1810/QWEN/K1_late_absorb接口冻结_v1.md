# K1 修复：late-absorb 手锚——接口冻结 v1（Qwen 第十六轮 2027-01-02）

状态：**接口先冻结**（本文档先于实现落盘）。派工：K1 吸收时序修复（unknown 先落定后桌行仍可吸收手锚，开关门控+单测+7筒案例回归）。用户令并行上屏、**再不行考虑放弃**：本轮只做接线与可验证效果，离线预案冻结。
基于版本：开工基线 `645e451`（Qwen R15）。

## 1. 问题回顾（考古已定案的断点）

`7筒115.03归属考古_v1.md` K1 机制（dense_100_145 实测）：
1. 手差分候选 91（7筒@113.8，obs_frames 3）在 114.1 按 unknown 门槛先落定 → `lid48 unknown hand_inferred_no_track`（status 关闭）；
2. 桌候选 98（7筒 track149@115.3）115.9 settled → `lid51`；
3. **两条既有吸收路径全部失效**：
   - `_absorb_hand_provenance`（候选建立时）与 `_settle_pass` 尾部 absorb 循环都只吞 `status=="open"` 手候选——91 已 closed；
   - 即使挂上 internal 锚也无用：`_owner_pass` 的 `fixed` 只收 `hand_anchor`（外锚 1.0 硬）与 `meld_relay`，**internal 0.5 软锚不进 fixed**，行仍落 gap 被轮转填充 → 116.5 相位重算判给下家。

**结论**：K1 修复必须同时补两环——落定侧让 closed 的 hand-inferred unknown 行向晚到桌行提供手证据链；owner 侧让该证据以软固定点身份阻断轮转。

## 2. 开关与常量（冻结）

| 项 | 值 | 说明 |
|---|---|---|
| 开关 | `MAHJONG_SHADOW_LATE_ABSORB` 默认 `"0"` | 构造时读一次 env（`MAHJONG_SHADOW_ALIAS_IOU` 同型）；flags.py 登记 |
| 窗口 | `LATE_ABSORB_WINDOW_S = 4.0` | 与既有 absorb 窗口 4.0s 同源常量 |
| 新 link kind | `late_absorb`（入 `KIND_LINK`） | left=(ledger, unknown_lid) right=(ledger, discard_lid)；**不触发** `_superseded_lids`（非 rename_supersedes），unknown 行本体不改写（append-only 维持） |
| 新 resolution source | `hand_internal_late`（conf 0.5） | owner 显示层经 R15 冻结的未知 source 兜底 → 自动落 **provisional**（owner_display 零改动） |
| 计数器 | `late_absorb_links`（门开才入 summary） | 默认关 summary 形状与 R15 逐字节一致 |

默认关字节等价含 API：门 0 → 不落任何 link、不进 fixed、零计数差异、表哈希与基线逐字节一致。

## 3. 落定侧（`_settle_pass` 行落定后追加，门控）

桌 discard 行（track_id 非空）落定后，按序查 `self.rows`：
`kind=="unknown"` 且 `track_id is None` 且 `reason_code=="hand_inferred_no_track"` 且 同牌名 且 `|u.first_t - row.first_t| ≤ 4.0` 且 本桌行未被吸收过 →
`append link ("ledger", u.lid) → ("ledger", row.lid)` kind=`late_absorb`，reason 注明时刻对；每桌行至多吸 1 条；`late_absorb_links += 1`。

不做的事（边界冻结）：不删除/不改写 unknown 行；不回填桌行 anchor 字段（v2 link-only 纪律保持）；不动 `_key_taken`/supersede/rename 链；unknown 行自身的 owner 填充不变。

## 4. owner 侧（`_owner_pass` fixed 构造追加 elif，门控）

循环外建 `la_map = {right.lid: left.lid}`（只读 links）。fixed 构造循环中 meld 分支之后、既有 `hand_anchor` 硬锚分支之后：

```
elif self.late_absorb_anchor and row.lid in la_map:
    fixed[row.lid] = ("我", "hand_internal_late", 0.5, contra)
```

- contra：既有 resolution 期望他人且 conf≥0.5 时显式记 `轮转期望 X，late-absorb 手差分锚改判 我（软 0.5）`（与 hand_anchor contra 同族，不覆盖旧 resolution 行，append-only）。
- 语义声明：**0.5 软锚进 fixed 是本修复的特批口径**（既有 internal 软锚不进 fixed 是缺口的一半）——手差分证据（我手少了一张该牌）+同名桌行 4s 窗，构成"我打"的软证据固定点；与 F8 病灶（外锚超时把下家牌锚成我）不同族：内源证据零超时问题（差分即时自产）。
- 误吸风险如实申报：我手某牌消失 4s 内恰好对家打同名牌 → 对家桌行被锚成我。防线=窗口 4.0s + 判读线 L3（见 §6）实测净变化；若净负面 → 放弃候选。

## 5. 7筒案例回归口径（冻结）

1. **合成用例**（新文件 `tests/test_shadow_late_absorb_r16.py`）：复刻时序——手牌 12.0 少一张 7筒（差分候选）→ 桌 7筒 13.5 出现 confirmed≥2 → 14.0 前后 unknown 先落（obs_frames≥3 达门槛）→ 15.6 桌行 settled。断言：
   - 门开：`late_absorb` link 存在；lid 最新 resolution = 我/hand_internal_late/0.5（contra 视轮转历史）；
   - 门关：同序列两遍——无 late_absorb 行、无新 link、owner 走原轮转、两遍哈希全等且与不含本改动的等价基线一致。
2. **dense_100_145 真素材回放 AB**（新脚本 `k1_late_absorb_replay_ab.py`，克隆 `replay_shadow_v2.py` 驱动，`--gate off|on`，argparse 防呆）：
   - off 趟 dump_hash 必须 == 在库 `shadow_tables_v2_dense_100_145.json` 口径（默认关字节等价实证）；
   - on 趟：7筒@115.3 行最新 resolution 应为 我/hand_internal_late；lid48 late_absorb link 出现；
   - 同报 GT join（±2.0s 同牌，comparator_v2 GT_DT 口径）off/on 对照 + **denom 小样本声明**（GT 定版 11 条/非 unknown 8 条 ≪ 60）。

## 6. 判读线预声明（判据先行，先于实跑）

- **L1 机制线**：dense on 趟 `late_absorb_links ≥ 1`（7筒对触发）。=0 → 机制未触发，修复无效。
- **L2 目标线**：7筒@115.3 行 off=下家 → on=**我**（与定版 GT agree）。不成立 → 修复无效。
- **L3 副作用线**：on vs off 全表 GT join——**不一致行数净增 > 0 即副作用显形**（新错一个比修对一个更重要）。
- **L4 覆盖线**：owner_covered 降幅 > 5pp（gap 重分割导致 unresolved 激增）即副作用显形。
- **放弃条款（派工"再不行考虑放弃"落档）**：L1 或 L2 不成立，或 L3/L4 任一显形 → 本线**建议放弃**该修复：开关维持默认 0 存档、不进真机块七接线，如实写放弃报告；不迭代调窗（调窗属调参，须再派工）。

## 7. 真机打开方式与验收画面（块七增补项）

- 打开：会话级 `MAHJONG_EVENT_LAYER_SHADOW=1` + `MAHJONG_OWNER_DISPLAY=1` + `MAHJONG_SHADOW_LATE_ABSORB=1`（preset `flag_overrides` 或启动前 env）。
- 验收画面：115s 前后牌河区 notes 里 7筒 行由 `影子·推断 7筒 … ~下家（轮转推断 置信0.50）` 变 `影子·推断 7筒 … ~我（hand_internal_late 置信0.50）`（tier 仍 provisional——修复不改分级只改归属）；影子 summary 出 `late_absorb_links`。
- 判读线 L1–L4 在真机趟同步复核（并入窗口块七，见窗口清单）。

## 8. 与既有口径的关系

- R15 冻结维持：**provisional 不进 agree 分母**——late_absorb 行是 provisional（0.5），不进 comparator settled-agree 分母；其正确性经本报告 §5-2 的 GT join 对照单独数（off/on 各自报）。
- GT 引用注 sha16 `7e876951792313d2`；留出段 280–320 禁入（回放脚本 assert）。
- 影子默认关纪律：本开关不改任何既有 `MAHJONG_*` 默认值；`event_shadow.py` 非 AST 锁面，改动配单测+byte_equiv。
