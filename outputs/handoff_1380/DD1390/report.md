# DD R22→DD1390 交接报告：hand 出牌锚归属解耦（方案①）生产接线 + 离线/真机验收

日期：2026-12-30　角色：DD　仓库：`D:\AI-Projects\mahjong_ai_v1`（HEAD b992da4 / 主线 r22 审阅裁决）
范围：按主线第十五轮审阅通过的「hand 出牌锚归属解耦方案①」接入生产链，离线 + 真机 1x 验收。
基线：全量 pytest 1662 passed（b992da4）；本报告落盘后保持稳定，不做任何 git 写操作。

## 结论（一句话，给数字）
**方案①接线代码正确、离线验收复现审阅结论（稠密 0.571→0.689、稀疏 0.500→0.756），全量回归 1681 passed；但真机 1x 验收 FAIL（2/5 口径不达）**——hand 锚槽率 **0.0%（A/B 两臂皆 0，要求 ≥15%）**、跨趟一致率 A=0.533/B=0.400（要求 ≥0.80）、owner_locked 槽数 **0（未复现）**；无剧透 ✅（A 臂 hand label 写入 0）。**根因：真机本家出牌检出（HandStabilizer）召回不足，与设计稿 v5 §4 第 5 条预判一致。未放宽 hand_window/阈值硬凑，如实报 FAIL，等主线裁决。**

## 一、接线内容（改了哪几处、各管什么）

| 文件 | 改动 | 说明 |
|---|---|---|
| `mahjong/flags.py` | FLAG_DEFAULTS 加 1 行 | 新开关 `MAHJONG_HAND_LABEL_HINT` 默认 `"0"`（只门控 discard 牌名写 label，归属照喂） |
| `mahjong/live_server.py` | `_auto_worker` 内白名单 If 块（memory 建立后 3 行） | 按新开关 install_hand_anchor_hint(memory, enabled=...)；**1051 行 hand_discard 传参一字未改** |
| `mahjong/hand_anchor_hint.py` | **新建** 91 行 | 实例级包装 memory.update：归属照喂触发 hand 强锚；enabled=False 时无条件回滚 `label_source=="hand"` 的牌名写入（归属保留、不剧透） |
| `tests/test_hand_anchor_wiring.py` | **新建** 7 测试 | a) discard 只锚一次即清；b) 无剧透断言；c) 默认关牌名视图与旧链路一致；另覆盖 flag 默认注册、安装幂等 |
| `tests/test_server_arch_guards.py` | `_DEFAULT_OFF_HOOKS` 加 1 项 | 白名单机制（默认关钩子豁免），断言未放宽 |

- **解耦语义**：`hand_discard` 恒喂 TableMemory → `_hand_hint` → `_hint_active` → hand 强锚（`_anchored`/`_turn_certain`/`_next_turn` 重锚），与牌名开关无关；`MAHJONG_HAND_LABEL_HINT=0` 时 label 回滚为 None（牌名仍走正常识别锁名，绝不提前剧透）。
- **红线自查**：未改 table_memory.py（AST STAY 守卫锁死）、未改任何既有开关默认值、未改 1051 行字面量、未动过滤链固定顺序、未删 9 个 *_cand/ml_* 候选、未写用户学习库（真机用临时 learning_dir）、280-320s 留出段未触碰（cache 名无 `280_320`）。无 git 写操作。

## 二、离线验收（复现审阅结论，PASS）

驱动：`outputs/handoff_1380/DD1390/hand_anchor_wired_ab.py`（复用 hand_anchor_ab.py + install_hand_anchor_hint），三臂 + 密度扫描，结果落盘 `hand_anchor_wired_ab.json`。

| 缓存 | A基线(不注入) | B_wired_default(注入,label门控) | B_label_on(注入+label开) | 审阅复现 |
|---|---:|---:|---:|---:|
| 稠密 `cache_dyn_40_100_s3` | 0.5714 | 0.6000 | **0.6889** | ✅ 精确复现 0.6889 |
| 稀疏 `cache_dyn_40_100` | 0.5000 | 0.6957 | **0.7561** | ✅ 精确复现 0.7561 |

- B_label_on 与审阅 A/B 完全一致（0.6889 / 0.7561）；A 臂复现 R16 基线（0.5714 / 0.5000）。
- **hand 锚槽率（离线）**：稠密 4.9%（15 detected→2 hand 槽/相位）、稀疏 8.3%（6 detected→2 hand 槽/相位）——**锚已进入归属链**（owner_source_dist 出现 hand:2），但检出样本少，槽率远低于 15% 口径。
- **密度扫描**（稠密，注入 15/6/3/0 个）→ 一致率 0.689/0.589/0.514/0.571：锚越多一致率越高，低密度锚净负预警复现。
- B_wired_default(0.600/0.6957) 与 B_label_on 的差：label 回滚降低「按 tile 配对」的配对率（真实归属不受影响）——**生产默认关是有代价的**，但要先守住不剧透铁律。

## 三、真机 1x 验收（两趟 ABBA，60–100s，FAIL 2/5）

驱动：`outputs/handoff_1380/DD1390/owner_1x_abba.py`（父进程持 MAIN.lock、独立子进程、临时 learning_dir/games_dir、会话 ownership 显式开 intermediate+owner_enabled=1、旁路采集 owner_snapshots，ABBA 两臂各 2 趟，40s wall/趟）。结果：`owner_abba_dd1390_owner_abba_summary.json`。

| 口径（设计稿 v5 §4） | 要求 | A（label_hint=0，2趟） | B（label_hint=1，2趟） | 判定 |
|---|---|---:|---:|---:|---|
| hand 锚槽率 | ≥15% | **0.0%**（0/18, 0/21 decided 槽） | **0.0%**（0/21, 0/17） | **FAIL** |
| 跨趟一致率 | ≥0.80 | 0.5333（15 公共 tid） | 0.4000（15 公共 tid） | **FAIL** |
| owner_locked 可复现 | 有锁定槽 | 0 槽 | 0 槽 | **FAIL** |
| 无剧透（label_hint=0 臂） | 0 写入 | 0 写入（spoil 样本空） | — | ✅ PASS |
| 身份层不回退（P/R/Top1） | 与基线可比 | 0.382/0.321/0.441；0.502/0.453/0.590 | 0.451/0.379/0.521；0.386/0.321/0.445 | 无基线对照，见下 |

- 身份层「不回退」：无 b992da4 之前同段同条件的基线数字可对照（审阅基线为 R16 离线 0.5714 跨相位，不是真机身份 P/R），本报告**不宣称不回退**，把 4 趟原始 P/R/Top1 留给主线对照。
- churn 高（transitions 95–97、removed_events 28–42、removed/100 转 29.5–43.8）：同段固有，A/B 无系统性差异。

## 四、FAIL 根因与依据（不硬凑）

**hand 锚槽率 0.0% 的直接原因：真机 60–100s 段，HandStabilizer 从相邻帧 hand 集合算出的 discard 检出为 0**（owner_hand_anchor_tids 恒 0）→ hand 强锚一次未触发 → owner_locked 无从产生（owner_locked 依赖 hand 锚链）→ 跨趟一致率也无 hand 锚贡献（0.4–0.53 是 turn/turn_recovered 的底噪）。

依据（三重）：
1. **离线同驱动**：HandStabilizer 在稠密缓存全检出仅 15 个 discard、稀疏仅 6 个；真机实时帧（60–100s）检出为 0——**召回瓶颈在检出器，不在接线**（离线 B 臂注入 15 个后一致率立即到 0.689，证明锚链路本身工作）。
2. **owner_snapshots 全程 hand_anchored=0**：60–100s 每帧 n_tracks 5–7、zones 大量 zone_uncertain=true（det/turn 底噪），无任何 `zone_source=="hand"` 轨迹。
3. **A/B 同型失败**：label_hint 开关只门控牌名，对归属锚触发无影响——两臂 hand_anchor=0 说明不是门控逻辑问题，是上游检出。

**已排除项**：接线正确性（wiring 7 测试 + 离线 B_label_on 精确复现）；ownership 二道闸（owner_toggle_allowed=true、owner_enabled=true 均已确认开）；discard 传参（1051 行未改，且真机子进程走的就是这条路径）。

## 五、给主线的下一步（按预判交付，未自行调参）

1. **HandStabilizer 召回瓶颈是 0.8 的主障**：设计稿 v5 §4 预判「若槽率上不去，报告 HandStabilizer 召回瓶颈数据，不要放宽 hand_window 或阈值硬凑」——本报告照此执行。建议另案：遮挡下的 one_less 检出（对照 R19 报告「右遮挡不对称、occluded_mig 46%」），或加副露/meld 绝对锚作为第二证据链。
2. **接线本身可保留**：代码层 + 离线验收 PASS，默认关无剧透；是否默认开由主线裁决（建议维持默认 0，等召回上来再评估 B 臂收益）。
3. **身份层基线缺口**：如需严格证明「不回退」，需补跑 b992da4 同段同条件的真机 A 臂基线，或由主线提供 RT/R19 存档对照。

## 红线自查
- 未碰生产代码（除 3 处白名单接线 + flags 一行）、未碰 table_memory.py、未碰 vision_*/tm_*/view_*/templates/config/models/data。
- 未写用户学习库（临时 learning_dir）；cache 名无 `280_320`；280-320s 留出段未调参。
- 无 git 写操作；报告落盘后不再改动。
- 被证伪如实写 FAIL，未调口径凑过。
