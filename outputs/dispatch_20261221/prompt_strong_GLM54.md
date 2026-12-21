# 强模型（GLM-5.4）开发包提示词（P1 / P3 / P2，按顺序做）

> 用法：整段复制给 GLM-5.4 会话。三个包按 P1 → P3 → P2 顺序做，每包做完先自验再提交一次 git commit（不推送），然后开始下一包。额度有限：只读下面给出的文件与行号范围，不要通读大文件，不要跑识别推理（除非 P2 最后一步明确要求）。

---

你是一名谨慎的 Python 工程师，在一个**第一视角麻将桌面实时识别**项目上做三个明确的开发包。

## 环境与硬性约束

- 工作目录 `D:\ai\majiang_ai`，Git 分支 `main`。Python 用 `.venv/Scripts/python.exe`，命令带 `-X utf8`。
- 只许写这些文件（其他一律不动）：`mahjong/table_memory.py`、`mahjong/vision_auto.py`、`mahjong/glasses.py`、`mahjong/live_server.py`、`mahjong/glasses_page.py`、新测试文件 `tests/test_jump_guard_v2.py`、`tests/test_label_calibration.py`、新模块 `mahjong/label_calibration.py`、新配置 `config/label_calibration.json`、新文档 `docs/pending回退排查_20261221.md`、`outputs/calib/` 下新文件。**不改** `outputs/eval_bench/`、`outputs/pkg_*`、`config/vision_eval.json`、任何既有测试文件。
- 红线：`data/learning/`、`data/uploads/`、`data/games/` 是用户数据不可改删；验证识别要用临时目录；`git push` 不许执行（用户自己推）。
- 全量测试基线：`474 passed, 2 failed`（两个失败是既存环境失败：`tests/test_diagnostics.py::test_top3_probs_and_refine_debug_does_not_change_trusted_row`、`tests/test_hand_analysis.py::test_vision_auto_analyze_frame_with_mocked_models`）。你的每一步都不得新增失败。
- 视频文件名注意：文档里的 `data/uploads/麻将素材1.mp4` 在本机叫 `data/uploads/沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4`（同一段视频）。只在 P3 复现时用到它。
- 项目原则（不许破坏）：已锁定/用户确认/绑定事件（`user_fixed` / `mark_key` / `event_frozen`）的轨迹牌名与归属绝不被自动改写；拿不准标"待确认"（`zone_uncertain=True`）不硬判；对外接口 `analyze_frame` / `TableMemory.update` / `build_glasses_view` 的字段保持兼容。

## 共享数据（主模型已备好，不要重跑）

`outputs/eval_bench/dump/labeled.jsonl`（59 个已标注帧，每行一帧）由 `scripts/eval_dump.py` 生成，字段：
- `frame/t_ms/frame_idx/scene/frame_w/frame_h/n_dets/elapsed_s`；
- `hand`: 每行 `{tile,conf,box,probs:[34]}`（probs 是 0° 单裁剪的 34 维概率，近似值）；
- `table`: 每行 `{tile,zone,conf,box,det_id,det_conf,det_tile,roi,class_top3,cls_conf,cls_tile,rot_probs:[[34]×4]}`（`rot_probs` 顺序 = 0°/90°/180°/270°，34 维顺序见 `labeled.meta.json` 的 `cls_tiles`）；
- `det_diag`：全部原始检测（含被过滤的）。

真值 `outputs/eval_bench/labels.jsonl`（294 条，字段 frame/t_ms/tile/cx/cy/zone/occluded/orient）。评分脚本 `outputs/eval_bench/score.py`（45px 最近邻配对；对比模式 `--baseline ... --candidate ...`，**必须**同时传 `--report`/`--per-class` 指到新路径，避免覆盖共享报告）。基线成绩：Top1 167/294=56.8%（`outputs/eval_bench/second_score_notes.md`）；dump 的 debug 口径 173/294=58.8%。混淆大头：西风→南风 16、8万→7万 5、西风→北风 4、发财→3筒 4。

---

## P1 串牌守卫收尾（`mahjong/table_memory.py` + 新测试）

背景：2026-12-20 审计（`outputs/failure_audit_20261220/README.md`）确认 5 起轨迹串牌，现有 `jump_guard_dist=1.6` 守卫只拦住 3 起，剩两类：

**类 (a) 同牌名长跳、落点已有别的在桌轨迹**（案例24，74.960s）：T12 北风从 `[742,353,855,417]` 跳 2.6 张牌到 `[1036,378,1150,426]`，落点画面里有**另一张活的北风**；现守卫对"新检测牌名高置信一致"的长跳放行 → 旧轨迹占用落点、落点真牌的轨迹被顶掉。日志在 `outputs/pkg_track_lifecycle/summary.md` 的 jump 表。

**类 (b) 近距离（0.9~1.6 张牌）转移、新检测牌名高置信且与旧牌名不同**（案例12，67.314s）：T10 北风位移 1.33 张牌到发财牌位，检测标签=发财（conf 高）；当前距离 < `jump_guard_dist` 直接继承旧身份"北风/对家"，直到 69.268 才 `tile_changed`（人工早已纠正为发财/我）。正确行为：这种情况下旧牌名应尽快释放、按新证据重识别。

代码位置（先读这些再动手）：
- `mahjong/table_memory.py:2066-2204` `_pair_transfers`（串牌守卫块在 2119-2130：`dist > jump_guard_dist and not protected` 时要求同牌名且 `d_conf >= jump_guard_label_conf`）；
- `:2206-2241` `_transfer`（转移后清空 reid 状态）；`:566-589` `_maybe_reid`（多帧复核改判：`lock_votes=1.5`、`lock_share=0.70`、`reid_hits>=2`）；`:591-640` `_update_settle`；`:2243` `_mark_collision`；
- 参数定义 `:405-414`（`transfer_dist=4.0`、`jump_guard_dist=1.6`、`gate=0.45`、`handover_dist=0.90`）。
- 既有测试（必须保持通过）：`tests/test_transfer_collision.py:45`（9万推 3.75 张牌转移成功）、`:74`（9万推到 x=300，旁边 3筒@180/7条@260 不顶替）、`:301`（2.9 张牌异牌名不继承）、`:323`（长跳低置信同牌名不认领）。

实现要求：
1. 类 (a)：在 `_pair_transfers` 里，长跳（`dist > jump_guard_dist`）即使同牌名高置信，也要检查落点：若新检测框与**另一条活轨迹**（非本轨迹、非 hidden/predeal/claimed/gone）的 `settled_box`/`box` 中心距 ≤ `gate`（0.45 张牌），视为"落点已有主"，不转移（该检测交给主关联去匹配）。这个规则必须让上述 4 个既有测试继续通过（推算过：9万→x=300 距 7条@260 是 0.5 张牌 > gate，能通过）。
2. 类 (b)：距离在 `(max(gate,handover_dist), jump_guard_dist]` 且 `d_tile != tr.label` 且 `d_conf >= jump_guard_label_conf` 时：位置照常跟过去（复用 `_transfer` 的位置/状态处理），但**不再直接继承旧牌名**——置 `reid_active=True`、`reid_votes` 以新检测牌名作为首票、`zone_uncertain=True`（归属先不推进轮转）；随后连续 ≥2 帧新检测牌名一致且 conf≥0.5 → 采纳新牌名（走 `_maybe_reid` 现有逻辑，把 `reid_hits` 门槛考虑进去）；若后续帧证据反转回旧牌名，按现有冲突规则保留旧牌名与候选。protected（user/mark/event_frozen）轨迹一律不适用。
3. 新测试写进 `tests/test_jump_guard_v2.py`（参考 `tests/test_transfer_collision.py` 顶部的 `_det/_mem/_settle` 辅助函数写法）：至少覆盖 ①同牌名长跳但落点 0.4 张牌内有活轨迹 → 不转移；②1.3 张牌转移 + 异牌名 conf0.9 → 2 帧后牌名变为新牌名、期间 `zone_uncertain=True`、不产生第二条牌河事件；③同场景 conf0.3 → 维持旧行为；④protected 轨迹不被类 (b) 改写。
4. 验证：`.venv/Scripts/python.exe -X utf8 -m pytest tests/test_jump_guard_v2.py tests/test_transfer_collision.py tests/test_identity_events.py tests/test_memory_v2.py tests/test_table_memory.py -q` 全绿后跑全量 `pytest -q`（对照 474P/2F 基线）。commit 信息注明"串牌守卫收尾：落点占位检查 + 近距异牌名释放重识别"。

---

## P3 "confirmed 又弹回 pending" 排查与修复

现象（用户报告，还没查过）：某张牌已在牌河里显示（如 发财/我，confirmed），之后又回到 HUD 顶部"待确认"条。真值证据样例见 `outputs/pkg_region_eval/region_eval.md`（79.6~82.9s，track 10 发财 我 confirmed 稳定）。

已知代码事实（先按行号读）：
- `mahjong/glasses.py:374-431` `build_rivers`：进牌河需同时满足 ①非 `zone_uncertain` ②`witnessed`（ev_hand/ev_origin/user/user_fixed/persisted_event）③`trusted_owner`（zone_source ∈ hand/origin/user/mark 或 persisted_event 且 zone 合法）；否则进 pending，reason 为 `action_unverified`/`owner_unverified`/`zone_uncertain`。
- `mahjong/table_memory.py:1059-1250` `_decide`：上游牌 `collision`/`zone_uncertain` 时下游 `chain_uncertain`（1144-1146）→ 即使本牌有手牌证据也会走 `hand_conflict` 分支变 uncertain（1179-1182）；`_reattribute`（1532-1576）在用户动作后重推全链；`_need_reattribute` 在 `update()` 内每帧消费（1961-1962）。
- 疑似路径（逐条验证，找到真凶）：
  - H1：上游某张牌进入碰撞/待确认 → 下游已 confirmed 的牌在下一帧 `_decide` 时被 `chain_uncertain` 拉回 uncertain → HUD 弹回 pending；上游解除后若没有触发 `_reattribute`（检查 `_retract_vanished`/碰撞解除路径是否都置了 `_need_reattribute`），就一直 pending。
  - H2：`_reattribute` 重推时把原来 `zone_source="turn"` 且确定过的牌改成 uncertain（顺序变化或 `_turn_certain` 复位），没有"已稳定结论优先保持"的记忆。
  - H3：saved/实时混合回放（`mahjong/live_server.py` 搜 `saved_mode` / `saved_id`）里回放行与实时行切换时 `event_id`/`saved_id` 缺失 → `witnessed` 翻转。
- 排查步骤：①写一个最小单测（新文件 `tests/test_pending_regression.py`）复现"上游碰撞 → 下游 confirmed 牌弹回 uncertain → 上游解除 → 是否自动恢复"；②用 `python scripts/diag_video.py --video "data/uploads/沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4" --start 78 --end 84 --step 0.5`（临时学习目录，不碰用户库）看 `data/diagnostics/diag_*_summary.json` 的 transitions/owner 变化核对真实视频行为；③按真凶修最小的一刀：优先方向是"保证解除路径都触发 `_need_reattribute`"与"已经确定且有手牌/事件证据的牌，上游短暂碰撞解除后自动恢复"，**不要**放宽 `build_rivers` 的证据门槛（那是防止乱进牌河的闸门）。④如果结论是"行为符合设计但 HUD 体验差"，改为在 `glasses_page.py` 待确认条上给带 `ev_hand`/事件证据的行显示"复核中(上次归属: X)"的样式并写明理由。
- 交付：修复 + 测试 + `docs/pending回退排查_20261221.md`（现象、根因、证据日志路径、修复、前后对比）。全量 pytest 对照基线。commit 一次。

---

## P2 类先验/偏置校准（放在 P1/P3 之后做）

目标：把"西风→南风"等系统性偏置用**可配置的后处理**纠正，不硬改模型。全部离线实验只用 dump（已有 34 维概率），不跑推理；最后一步才接入代码并跑一次 59 帧验证。

步骤：
1. 在 `outputs/calib/` 写实验脚本 `offline_calib.py`：从 `labeled.jsonl` + `labels.jsonl` 按 45px 最近邻配对（可 `sys.path.insert(0,"outputs/eval_bench"); import score` 用它的 `match_labels_preds`/`score`）。**离线复现生产判定**：每行 table 用 `det_tile/det_conf` + `rot_probs` 重演 `_refine_table_rows` 的决策（`mahjong/vision_auto.py:919-989`：det_conf≥0.65 为 trusted，仅四方向全一致且最高 conf≥0.80 才改判；否则 3 方向一致≥0.30 或 2 方向一致≥0.55 采纳分类牌名）。自检：离线复现的 Top1 应在 56~59% 之间（对不上说明重演有错，先修重演）。
2. 依次实验并记录（每策略输出 Top1 + orient 分层 + 混淆对变化到 `outputs/calib/report.md`，候选 preds 存 `outputs/calib/preds_<策略>.jsonl`，用 score.py 对比模式评分）：
   - S0 复现基线；S1 "trusted 检测标签永不改判"（dump 的 debug 口径已证明 58.8%，量化确认）；
   - S2 每类 logit 先验校正：`score' = log(p) + b_c`，`b_c` 由 294 条标注的混淆统计拟合（留一验证或按帧划分 44/15 防 过拟合，两套数字都报）；
   - S3 定向规则（西风/南风、发财/3筒、1条/8筒的 margin 罚分）；
   - S4 概率融合改进（rot_probs 四方向加权投票 vs 现行硬投票，可与 S2 叠加）。
   - 成功门槛：294 条 Top1 ≥ 180（+13，即"南风改判西风"的廉价收益水平）且 orient 各分层不恶化超过 2 行，写明每个策略的得失。
3. 选最优策略接入：新模块 `mahjong/label_calibration.py`（加载 `config/label_calibration.json`，含 `enabled` 开关、每类调整参数；`enabled=false` 时完全直通），在 `vision_auto._refine_table_rows` 的牌名采纳处挂一个纯函数调用（只影响桌面牌；手牌流程不动）；写 `tests/test_label_calibration.py`（参数生效、开关关闭直通、配置缺文件直通）。
4. 最终验证：`.venv/Scripts/python.exe -X utf8 scripts/eval_dump.py dump --labeled --out outputs/eval_bench/dump/labeled_calib.jsonl`（约 2 分钟，唯一一次允许的推理），再 `scripts/eval_dump.py check --dump outputs/eval_bench/dump/labeled_calib.jsonl --no-baseline` 报告新 Top1；同时跑 `python -m mahjong.vision_eval` 确认 6 帧手牌成绩仍是 6/6 不变（手牌不许受影响）。数字写进 `outputs/calib/report.md` 结尾。commit 一次。

验收回报（每包完成后输出）：改动文件清单、测试结果（passed/failed 数）、关键数字（P2 是各策略 Top1）、commit hash。有任何一步与本文描述不符（行号漂移、测试名变化），以实际代码为准并在回报里说明。
