# R8-P12：归属关闭泄漏修复 + 探针模型回退 + 阶段C评估（2026-12-23 晚）

> 用户反馈：① B 阶段完成后动态识别准确率仍低；② 归属开关已关，HUD 仍自动归属到某玩家。
> 本轮只做三件事：修归属泄漏、查清当前准确率真实基线、评估 R8-P11C 是否值得做。未改识别核心算法。

## 1. 归属关闭仍显示玩家归属：根因与修复

**根因**：`TableMemory(ownership=False)`（R8-P8）只关掉了 `_advance_turn` / `_reattribute` 的轮转判定，
但 **`_detect_melds` 仍按副露带把碰/吃/杠判给某一家**（`tr.zone = player`、`melds[].player = "上家"`），
`build_glasses_view` 只把“弃牌”搬进“未归属”，**副露没有处理**。于是归属关着时 HUD 仍出现：
- 副露按玩家分组显示“上家 碰 白板”、侧栏/牌河/备注里也有“上家”；
- 桌面牌行仍带 `zone`，手牌框全部被标“归属待确认”样式；
- 识别诊断叠加层仍显示 owner；`_ensure_table_memory` 的 `ownership` 缺省还是 `True`。

**修复**（都在展示层剥离，不动 `TableMemory` 内部判定，打开开关后可恢复）：
- `mahjong/glasses.py::build_glasses_view`：`owner_enabled=False` 时
  - `auto_melds` 去掉 `player / from_player / uncertain`，置 `owner_hidden=True`（动作/牌名保留，仍能显示“碰 白板”）；
  - `auto_table_all` 去掉自动判定的 `zone / zone_source / zone_uncertain`（**用户手动纠正/标记过的牌保留其手选归属**）；
  - 备注里“识别到副露”不再打印玩家名。
- `mahjong/glasses_page.py`：`renderLearnBoxes` 归属关闭时不再加 `uncertain` 样式与“归属待确认”提示；
  `autoMeldChip` 不显示 `←玩家`；`renderMarkedEvents` / `renderSideCard` 归属关闭时防御性剥离副露玩家。
- `mahjong/live_server.py`：`_ensure_table_memory` 的 `ownership` 缺省 `True → False`（与默认关一致）；
  归属关闭时诊断 `targets` 的 `owner/owner_source/...` 置空。
- 新增单测 `tests/test_glasses.py::test_owner_off_hides_meld_player_and_table_zone`；
  `tests/test_glasses.py`、`test_learning.py`、`test_user_fixes.py` 中 3 个断言“自动归属显示”的旧用例改为显式 `owner_enabled=True`。

**验证**：真实白板碰几何（三张白板在上家副露带，`ownership=False`）→ 视图 `melds=[('', 'peng', '白板', '', owner_hidden=True)]`，
所有玩家 `rivers` 为空、`未归属` 无重复、`opponents` 出牌数 0、`table_tiles` 不带 zone、备注不含“上家”。

## 2. 当前动态识别真实基线：发现部署探针模型被换成了 v4（回退）

用当前代码重建离线缓存（201 帧 / 0.3s，40–100s）重跑 `eval_phase_b.py`：

| 分类模型 | 40–100s 稠密（A / A+B） | recall | Top1 | 280–320s 端到端 | 280–320s 单帧上限 |
|---|---:|---:|---:|---:|---:|
| `_v3full.onnx`（report_v3 记录，已恢复为 `mahjong-cls-ed-s-224-probe.onnx`） | **269/351 = 0.7664** | 0.8746 | 0.8762 | 60/97 = 0.6186 | 85/97 = 0.8763 |
| `_v4full.onnx`（修复前实际部署的 probe） | 261/351 = 0.7436 | 0.8604 | 0.8642 | 64/97 = 0.6598 | 83/97 = 0.8557 |

- 修复前 `models/mahjong-cls-ed-s-224-probe.onnx` 与 `models/_v4full.onnx` 的 md5 相同（`57c6f0…`），
  不是 report_v3 的 `_v3full.onnx`（`e95394…`）；`tests/test_probe_model.py::test_probe_model_matches_head_weights` 当时失败。
  **已备份 `models/_probe_v4_backup.onnx` 并恢复 v3**，该测试 6 passed，40–100s 回到报告值 0.7664（+8 条）。
- **B 阶段（_revive_gone 放宽）没有任何提分**：A 与 A+B 在重建缓存上完全一致（0.7664 / 0.6186）；
  `revivals=1`（45px 内无 GT，unknown）、`false_revival=0`、`new_via_revived=0` —— 属防御性改动。
- **280–320 口径提醒**：此前报告里的 0.8557 与本次实测的**单帧上限**（0.8557~0.8763）一致，
  而当前代码端到端只有 0.6186~0.6598（记忆层/关联把 90 个已配对框丢到 75 个）。该段数字需按统一端到端口径复核，
  不能再用 0.8557 作为端到端基线。

## 3. 当前错误结构（40–100s 稠密，v3，官方行优先 45px 口径）

`gt=351，正确 269（76.64%），错判 38，漏检 44，配对 307`。

- **错判 38**：`det_wrong_other` 36（单帧检测/分类本身就错）+ `det_right_final_wrong` 2（检测对、记忆改错）。
  - 混淆 Top：西风→白板 6、9万→北风 4、北风→西风 3、8条→9万 3、北风→白板 2、1条→2条 2、红中→北风 2。
  - 轨迹标志：`strong_refresh` 来源 25/38、`moved` 28/38、`label_conflict` 20/38、`collision` 16/38。
- **漏检 44**：90px 内同牌名 24（框中心偏 >45px）、90px 内相邻错牌占位 13、无框/远 7。
  - 漏检牌名：白板 9、北风 6、发财 4、西风 4、南风 4、2万 3、8万 2、红中 2。
- 结论：**记忆层把对的改错只剩 2 条；主矛盾是单帧感知（分类/框中心）+ 漏检，不是轨迹身份**。

## 4. 阶段 C（牌池局部推移补偿）评估

**可以做，但别当提分主力**：
- 技术上低风险：改动集中在 `TableMemory` 关联/转移（`_pair_transfers` / `handover`），可加“本帧 ≥2 条已确认轨迹同向位移
  ≥0.75 张牌 → 对该局部区域给位移先验 + 一对一约束”，并保留 `jump_guard` 不放宽；可写单测 + 三缓存 A/B。
- 预期收益很小：C 解决的是“轨迹身份漂移/推移后错配”，而当前这类错误只有 **2/351（0.57pp）**；
  B 的位移复活在离线缓存 **0 次触发**；`moved` 的 28 条错例都是单帧标签错（`strong_refresh` 写入），不是身份错。
  乐观估计 C 最多 +1~2 条（≤0.6pp），到不了 95%。
- 建议：若闲置模型要做，限定范围与验收（见下），不达标就按 P10 纪律回退；主线放到下面四项。

## 5. 真正该做的（按 ROI）

1. **单帧分类/检测（最大头，36/38 错判）**：v3 探针已是 CPU 线性头；继续提需要 GPU 骨干微调/旋转增广（当前环境无 GPU，登记阻塞），
   或做推理侧多裁剪/校准。注意 `strong_refresh` 25/38 错例来自单帧强刷：可试“强刷需 2 帧一致/或 det 与 cls 同向且高质量”
   （但直接关 strong_refresh 会掉：v3 关掉 0.7464 < 0.7664，必须做条件收紧的 A/B）。
2. **框中心偏移/去重（漏检 24+13 条）**：同牌名 90px 内已有预测但中心偏 >45px；以及相邻牌占位。
   做框中心校准/回归或去重门控，比继续调记忆更值。
3. **实时采样**：live 仍约 1fps（事件时追拍），离线 0.9s→0.3s 差 11.7pp；活动期 0.3–0.5s 加密对实机体验直接。
4. **280–320 端到端复核**：先查清 90→75 配对丢失在哪一步（`_strip_cls` 已知框跳过分类 / 关联 / 锁定），这是留出段的大坑。

## 6. 给闲置模型的阶段 C 提示词（可选，有边界）

> 工作目录 `D:/AI-Projects/mahjong_ai_v1`。只改 `mahjong/table_memory.py` 的 `_pair_transfers`/`handover` 关联逻辑与新增单测；
> 不改 `ownership`、副露、HUD、模型文件。先读 `outputs/pkg_live/report_r8_p11a.md`、`report_r8_p11b.md`、本文件。
> 任务：实现“局部推移补偿”——当本帧有 ≥2 条已确认、非保护轨迹的位移向量同向（cos≥0.9）且幅度在 0.75~1.8 张牌时，
> 对该局部邻域内的检测使用该位移作为匹配先验（预测位置 = 旧框 + 中位位移），并要求一对一、落点已有活轨迹时不认领；
> 不改变 `jump_guard_dist`、不继承异牌名（仍走 reid）、不生成新事件。新增 ≥4 个单测（同向多轨迹推移正确跟随、无同向证据不触发、
> 落点有主不抢、异牌名不继承）。
> 验收：跑 `eval_phase_b.py`（缓存 `cache_dyn_40_100_s3.pkl`、`cache_dyn_280_320.pkl`）A vs A+C 三口径，
> 40–100s 稠密 ≥0.7664、280–320 ≥0.6186、false_revival=0；不达标就回退并如实写报告 `outputs/pkg_live/report_r8_p11c.md`。

## 7. 测试

- 新增 1 个单测；修复 3 个断言归属显示的旧用例（显式开启归属）。
- 全量（排除 2 个存量环境失败用例）：**731 passed, 2 deselected**（57s，退出码 0）；日志 `outputs/pkg_live/pytest_after_owner_fix.log`。
