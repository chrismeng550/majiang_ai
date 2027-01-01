# gang_source 判定函数接口说明（给 DD 账本联调 · 新2 第三轮 2027-01-01）

> 代码：`mahjong/gang_candidate.py`（纯函数，无副作用，无 I/O；新2 独占文件面）。
> 联调样例：`outputs/新2/gang_source_integration_sample.py` → `gang_source_integration_sample.json`。
> 纪律：新2 **未改** `mahjong/tm_melds.py`（DD 文件面）。DD 1730 轮已把五值枚举接进
> `meld_ledger_rows()`（`MAHJONG_GANG_SOURCE_LEDGER` 默认 "0" 门控），本文件只提供接口约定与样例。

## 1. 函数清单（全部纯函数、确定性、可单测）

| 函数 | 签名 | 返回 | 说明 |
|---|---|---|---|
| `gang_source_of` | `(meld, *, claimed_tiles=(), has_prior_peng_same_tile=False, same_time_peng_duplicate=False, hand_same_tile_drop4=False)` | `str`（5 值之一） | 核心判定，顺序从硬到软（见 §2） |
| `gang_ledger_effect` | `(gang_source: str)` | `{"discard_kept": bool, "rows": 0\|1, "reason_code": str}` | 账本影响：仅 `claimed_discard` 记 1 笔；非法值 → `invalid_gang_source:<v>` |
| `same_time_peng_duplicate` | `(meld, melds, *, tol_s=1.0)` | `bool` | 同刻（\|Δt\|≤1s）同玩家同牌另有 peng |
| `prior_peng_same_tile` | `(meld, melds, *, tol_s=1.0)` | `bool` | 同玩家同牌更早时刻（t' < t−1s）已有 peng |
| `track_first_t_span` | `(track_ids, slots)` | `float \| None` | 从账本 slots 取 this[tid]["first_t"] 的 max−min（<2 个有效值 → None） |
| `gang_source_for_ledger_meld` | `(meld, melds=(), *, slots=None, claimed_tiles=(), hand_same_tile_drop4=False, tol_s=1.0)` | `{"gang_source", "gang_ledger_effect", "evidence", "evidence_codes", "tier"}` | **推荐一次调用**：自动判同刻碰/先验碰/claimed/轨迹跨度弱矛盾证据 |

常量：`GANG_SOURCE_VALUES = (claimed_discard, hand_self_drawn, peng_upgrade, duplicate_of_peng,
unknown_no_discard_evidence)`；`LEDGER_PENG_TOL_S = 1.0`；`TRACK_SPAN_SAME_T = 0.5`；
`TRACK_SPAN_LARGE_T = 2.0`。

## 2. 判定顺序（`gang_source_of`，从硬到软）

1. `same_time_peng_duplicate` → **`duplicate_of_peng`**（重复副露先于一切；即使有 claimed 也判重复）
2. `meld["from_track_id"] is not None` 或 `meld["tile"] in claimed_tiles` → **`claimed_discard`**
3. `hand_same_tile_drop4` → **`hand_self_drawn`**
4. `has_prior_peng_same_tile` → **`peng_upgrade`**
5. 其它 → **`unknown_no_discard_evidence`**

账本效果（`gang_ledger_effect`）：

| gang_source | discard_kept | rows | reason_code |
|---|---|---|---|
| `claimed_discard` | true | 1 | `""` |
| `hand_self_drawn` | false | 0 | `gang_source:hand_self_drawn` |
| `peng_upgrade` | false | 0 | `gang_source:peng_upgrade` |
| `duplicate_of_peng` | false | 0 | `gang_source:duplicate_of_peng` |
| `unknown_no_discard_evidence` | false | 0 | `gang_source:unknown_no_discard_evidence` |
| 其它字符串 | false | 0 | `invalid_gang_source:<值>` |

## 3. 输入约定（DD meld dict）

必需/可选键（与现 `mem.melds` 条目一致）：
`id, t, player, action, tile, tiles, from_track_id, track_ids`；
`claimed_tiles` = `[c.get("tile") for c in ledger["claimed"]]`；`slots` = `ledger["slots"]`
（`str(track_id) -> {"tile", "first_t", ...}`）。

边界：
- `tile == ""`（他家暗杠未观到牌名）→ 不作 claimed 命中；`from_track_id is not None` 仍算 claimed 证据。
- `from_track_id` 为 `None` 才算「无 prev 证据」；`0` 不是合法 track id 但按 `is not None` 保守视为有证据。
- 时间窗：`same_time_peng_duplicate` 与 `prior_peng_same_tile` 都以 1.0s 为界（`tol_s` 可调）。

## 4. DD 现行用法与推荐用法对照（实测，ledger_pass_00/01 真机 60–160s）

DD 现行（`tm_melds.py` L676 附近）：

```python
from mahjong.gang_candidate import gang_source_of, gang_ledger_effect
_dup = any(str(o.get("action") or "") == "peng" and
           str(o.get("player") or "") == str(m.get("player") or "") and
           str(o.get("tile") or "") == str(m.get("tile") or "") and o is not m
           for o in self.melds)
src = gang_source_of(m, same_time_peng_duplicate=_dup)
effect = gang_ledger_effect(src)
```

推荐（补齐 time 窗 / 先验碰 / claimed / 轨迹跨度证据，一次调用）：

```python
from mahjong.gang_candidate import gang_source_for_ledger_meld
claimed_tiles = [c.get("tile") for c in claimed]     # 账本 claimed 列表
res = gang_source_for_ledger_meld(
    m, self.melds,
    slots=slots,                     # 无 slots 时可传 None，仅缺轨迹跨度证据
    claimed_tiles=claimed_tiles,
)
src, effect = res["gang_source"], res["gang_ledger_effect"]
```

### 实测样例（`gang_source_integration_sample.json`）

| 趟 | meld | t | 玩家 | action | 牌 | DD 现行 `_dup` → src | 推荐全证据 src | 证据码 | `meld_ledger_rows` gate0→gate1 |
|---|---|---|---|---|---|---|---|---|---|
| pass00 | id5 | 98.766 | 下家 | gang | 南风 | duplicate_of_peng | duplicate_of_peng | same_time_peng_duplicate, track_first_t_span_large(13.859s) | 5→5 行（**无 gang_skipped，见 §5 发现①**） |
| pass01 | id1 | 78.875 | 上家 | ming_gang | 白板 | duplicate_of_peng | duplicate_of_peng | same_time_peng_duplicate, track_first_t_span_small(0.0s) | 9→9 行（absorbed id1 → **gang_skipped `gang_source:duplicate_of_peng`**） |

两种调用对这两条真机杠类记录结论一致（均 `duplicate_of_peng`，0 笔打牌）→ DD 现行最小接线已能收回「多记 1 行」；
推荐调用额外给出 tier（两条均 C）与完整证据码，可写入审计行/对账。

## 5. 联调发现（需 DD / 大脑裁决，新2 不改 tm_melds.py）

1. **`action == "gang"` 不进 `meld_ledger_rows`**：DD 的 `claim_actions = ("chi","peng","ming_gang")` 不含
   `"gang"`，所以 ledger_pass_00 的 `action="gang"`（南风，下家）在 gate0 / gate1 都不出任何行（既无
   absorbed 也无 gang_skipped）。新2 的 `gang_source_of` 能判它（`duplicate_of_peng`）；是否把 `"gang"`
   纳入 claim_actions 由 DD 决定（纳入后 gate1 会多一行 gang_skipped，gate0 行为需同步确认）。
2. **`_dup` 未加时间窗**：DD 现行 `_dup` 只要同玩家同牌有 peng 就判重复（不卡时间）。真机两趟两条杠类
   都是同刻（Δt=0），结论不受影响；若历史上存在「先碰、后加杠」，无窗会把 `peng_upgrade` 误判成
   `duplicate_of_peng`。建议换用 `same_time_peng_duplicate(m, self.melds, tol_s=1.0)`。
3. **claimed 证据未接入**：DD 现行只传 `same_time_peng_duplicate`，没传 `claimed_tiles`；有 `from_track_id`
   时仍会走 `claimed_discard`（`gang_source_of` 第 1 条判断），但「claimed 列表命中而 from_track_id 为空」
   的形态会被判 `unknown_no_discard_evidence`。若账本 claimed 列表在出账时可得，建议走全证据入口。
4. `gang_skipped` 审计行不是打牌行：对账公式 `打牌总数 = 入河行 + 吸收行` 不受影响（0 笔）。

## 6. 契约与稳定性

- 纯函数：不读环境变量、不写文件、不依赖全局状态；同输入恒同输出（可哈希）。
- 五值枚举字符串是稳定契约（已写入 flags/测试），新增值必须先改 `GANG_SOURCE_VALUES` 并通知 DD/大脑。
- 新2 侧测试：`outputs/新2/selftest_gang_generator.py`（88 项，含本文件 8 项联调辅助函数断言）与
  `outputs/新2/selftest_gang_candidate.py`（34 项，含 `gang_source_of` 决策序）全过。
