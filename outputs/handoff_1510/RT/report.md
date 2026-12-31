# RT 第十九轮（1510）：K1 保守档接线（locked_boxes misses 上限 2→3）离线门禁报告

**结论一句话：门禁如实 FAIL——开关只把 known 命中率抬高 +1.2~2.6pp（行/帧 +0.15~0.18），但错名吞并专项证实风险不对称：新增吞并 336 次中 240 次（71%）是「检测标签≠锁定牌名」的高危吞并（北风被南风框吞、1筒被7筒框吞），dense_100_145 口径 dP+5.96pp 的同时 dR−6.67pp、order_inv +80；建议开关维持默认 0 留档，known 提速路线转向 K2（AFL 微调）或承认 cls 段无免费午餐。**

- 开关：`MAHJONG_KNOWN_SUPPLY_WIDE` 默认 "0"（flags.py 登记 + tm_history.locked_boxes 参数化 + 默认关逐字节等价有单测）。
- 全量 pytest：**1698 passed, 3 skipped**（基线 1691 + 新增 7；0 failed，flaky 未误报）。
- 纪律：HEAD=9d904e4 包含 fce713b（r26）✔（网络临时故障，本地已满足，未写 git）；禁读 280_320 ✔（脚本 assert）；不改容差/moving/OCCLUDED/过滤链顺序 ✔；fast 零触碰 ✔；未写 corrections.db ✔。

---

## 1. 阶段①：接线内容

| 文件 | 改动 |
|---|---|
| `mahjong/tm_history.py` | `locked_boxes` 内 max_miss 参数化：`MAHJONG_KNOWN_SUPPLY_WIDE=1 且 live_tracking` 时 3，否则原逻辑（动态 2 / 静态 0）逐字节等价；OCCLUDED 过滤、moving 判定、exclude_ids、warp 全部原样 |
| `mahjong/flags.py` | 登记 `"MAHJONG_KNOWN_SUPPLY_WIDE": "0"` |
| `tests/test_known_supply_wide.py`（新 7 用例） | 默认关基线等价（misses≤2）/ 开时 misses=3 回供 / 静态链路不受影响 / moving/removed/exclude_ids 过滤零变化 / recheck 短路不变 / warp 照常 |

**供给链核对（任务书要求）**：放宽只影响 known 列表长度（misses=3 的轨迹多进一个框）；`pick_recheck_ids` 生产默认 budget=0 短路返回 [] 不受影响（有单测）；`_box_in_known` 容差 0.30/0.25 未动；fast 路径零触碰（locked_boxes 不分 fast，但 fast 帧判定链未改）。无 AST 守卫命中 tm_history（test_main_arch_tm_history 只钉方法归属与冒烟，不逐字钉 locked_boxes 方法体）。

## 2. 阶段②：离线双口径门禁（FAIL）

三缓存 A/B（只差本开关），1390 同款全链视图口径（`offline_ab_1510.py` → `offline_ab.json`）：

| 口径 | base P | cand P | dP | dR | dTop1 | d_order_inv | d_removed | 命中率 | 新增吞并(高危) | 门禁 |
|---|---|---|---|---|---|---|---|---|---|---|
| dense_40_100_s3 | 0.7133 | 0.7133 | **0.0** | 0.0 | 0.0 | 0 | 0 | 36.7→37.9%（+1.19pp） | 18（**11**） | **PASS** |
| dense_100_145 | 0.8571 | 0.9167 | **+5.96** | **−6.67** | +5.96 | **+80** | −9 | 65.3→67.9%（+2.58pp） | 308（**219**） | **FAIL**（dR<0 + order_inv↑ + dP>0.5 超限） |
| sparse_40_100 | 0.5602 | 0.5618 | +0.17 | +0.32 | +0.15 | **+1** | −2 | 24.3→26.2%（+1.99pp） | 10（**10**） | **FAIL**（order_inv↑） |

**overall_pass = False**。

### 错名锁死专项（任务书②，不许只报平均值）

新增吞并 336 次（cand 命中但 base 未命中的行）中 **240 次（71%）检测标签与该位置轨迹锁定牌名不一致**——这正是「西风→南风」型事故的前兆：放宽后新 known 框把检测标签与锁定牌名不同的行吞掉，跳过复核后检测标签直接进轨迹。高频对：`(8万,2万)×13`、`(北风,南风)×7`、`(1筒,7筒)×7`、`(东风,西风)×6`。dense_100_145 的 dR−6.67pp 与 order_inv+80 就是这些吞并的直接后果（吞错行→位置牌名错→顺序翻转）。

### 根因

misses 2→3 放出来的轨迹是「连续漏检 3 帧的牌」——1500 探针的 truly_new-有邻近组里，这部分牌的框经 motion warp 外推后与当帧检测框的对齐误差恰恰最大（牌可能被手扫过/半遮挡挪位）。用它们当 known 框，吞掉的复核里 7 成是「新牌或已变位的牌」，负收益集中在牌桌变动多的段（100-145s）。

### 帧耗时节省（任务书④，未做真机趟）

按命中增量反推：d_hit +1.2~2.6pp ≈ 每帧 0.15~0.18 行 × 10.7ms ≈ **1.6~1.9ms/帧**——远低于 1500 轮理论空间 25ms（那含 truly_new-邻近组的供给扩容，而那 44% 正是本实测里吞并事故的来源）。**省时与正确率不可兼得，本开关两个口径都拿不到净收益。**

## 3. 阶段③：ABBA 真机（跳过）

门禁未过，按任务书条件条款不跑真机。

## 4. 阶段④：测试

- 新单测 7 用例全绿；全量 **1698 passed, 3 skipped**（basetemp=outputs/handoff_1510/RT/.pytest_full；flaky 四件套未误报）。
- 无 AST 守卫命中（tm_history 无逐字守卫；未碰 live_server/_auto_worker 与 vision_analyze）。

## 5. 建议（交主线裁决）

1. 开关维持默认 0 留档（默认关逐字节等价有单测证明，不构成行为风险）；
2. **known 提速路线就地终结**：K1 保守档 FAIL + K3 容差方向 8.9ms 收益不足 + 激进档（OCCLUDED 保留）风险更大不再提——cls 段 17% 份额没有免费午餐，known_boxes 机制本身已在正确率/耗时帕累托前沿上；
3. 提速资源建议转回 1400 报告的 C6（前端轮询频率，真机 dt 瓶颈）与 GEMMA 轮已接线的 300/500ms 节奏的实际收益复测。
