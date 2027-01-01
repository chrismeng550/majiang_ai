# Qwen event_shadow v2 在途冻结快照 → 移交 DS 清单

- **冻结时点**：2027-01-01 16:21（新1 第四轮，任务①）
- **冻结范围**：主工作区在途三文件（M 态活体快照）
- **快照位置**：`outputs/handoff_1810/QWEN/inflight_snapshot/`；zip 包 `outputs/验收/mj_qwen_inflight_1621.zip`，**SHA256 前缀 `9e939b54c81e`**
- **与 Qwen 自留快照一致性**：`outputs/handoff_1810/QWEN/snapshot_{event_shadow_v2,event_shadow_hook_v2,test_event_shadow_v2}.py` 与活体**逐字节一致**（diff 全空，三文件三方验证）

## 冻结文件 SHA256

| 文件 | SHA256 前缀 |
|---|---|
| `mahjong/event_shadow.py` | `3ca7908fadeb3e90` |
| `mahjong/event_shadow_hook.py` | `aacf6298d6ec946f` |
| `tests/test_event_shadow.py` | `3123bf3edac48abb` |

## 测试态时间线

| 时点 | test_event_shadow.py 状态 | 备注 |
|---|---|---|
| 第二基线 62a1b5d | 15 用例全绿 | 基线内口径（v1） |
| 01-01 15:35（上轮监督） | **5 failed / 18 passed** | 5 failed 明细未落盘；已知 1 项 = `test_determinism_same_input_same_hash`，其余 4 项时点数据已失（Qwen 自修后不可复现，如实声明） |
| 01-01 15:45（RT 全量口径） | 28 用例全绿（推出） | RT 1764 = 1751 + 13 净增 |
| **01-01 16:21（本轮冻结）** | **28 passed / 0 failed** | 用例 15→28（净增 13），v2 自绿 |

## v2 自检证据（新1 复跑，16:21）

| 自检 | 结果 |
|---|---|
| `smoke_shadow_v2.py` | **ALL SMOKE V2 OK**（含 J owners 轮转锚硬约束 conf 1.0、K reason codes v2 八码） |
| `byte_equiv_shadow_v2.py` | exit 0，**verdict=BYTE_IDENTICAL_FLAG_OFF_EQUIVALENT**（默认关等价，含 API 面） |

## v2 关键语义（DS 接手须知）

1. **reason codes v2 八码**：`expired_unsettled / hand_inferred_no_track / hint_expired_f8 / hint_unmatched / meld_absorbed / meld_no_prev_track / meld_prev_owner_unknown / no_tile_evidence`；drop 两码（`transient_hand_diff / transient_tentative`）。**已按 DD `reason_codes_v1.md` 枚举表对齐**（meld_no_prev_track / meld_prev_owner_unknown 拆档落地，即 DD 判据A 的 4 条对齐请求中 2 条已闭环）。
2. **`hint_expired_f8` 码** = 新2 F8 降权方案的影子侧落地（超时 hint 降权链）。
3. **锚硬约束**：owners 轮转（我/下家/对家/上家）+ hand_anchor conf 1.0 的锚硬约束合成场景（smoke J）。
4. **净增用例 13 个**（28−15）：合并后预期基线数 = 1751 + 13 = **1764**（RT 15:45 全量已按此口径验证过一次全绿）。
5. **跨线耦合**：新2 `selftest_gang_candidate.py` 的 CandidateEvent 17 字段对齐断言依赖本 v2——v2 合并后该断言在基线上转绿（主工作区在途态已证 34/34）。

## 移交 DS 的行动清单

1. **先向大脑确认交接合法性**：Qwen v2 至今**无交付报告**（docs/交付报告/ 无 Qwen v2 文件）——本清单只冻结"代码态"，不构成验收。DS 接手影子线前需大脑拍板：按快照接手 or 催 Qwen 补报告后接手。
2. **DS 侧衔接点**（DS R2 诊断 §已完成.5 已给输入）：影子 hint 队列消费与 DS 的 `MAHJONG_HAND_HINT_TILE_CHECK`（hint 牌名校验，判别力 3 假全杀/1 真保留）对齐——影子侧 hint 消费前建议接同一牌名校验，防 2/3 假 hint 污染影子锚。
3. **合并门槛**：v2 合并前重跑 `pytest tests -q`（当前主工作区口径）确认全绿；合并后基线数预期 1751+13=1764（若 DS R3 已合并则为 1764+10=1774）。
4. **红线下传**：v2 重放脚本 `assert "280_320" not in path.name` 保持；影子只读不回写生产结构；corrections.db 零写入。
5. **Qwen 遗留未闭环项**（来自 v1 报告 + v2 代码观察）：owner 归属求解未做（第二版）、`claimed_by` 回填合规性待裁决、真机影子采集未跑（C1 覆盖率判据仍 FAIL 归因 hint 供给）。

*冻结与移交：新1（第四轮）· 2027-01-01 16:21·基线 62a1b5d/1751*
