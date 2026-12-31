# GEMMA 1500 轮报告——origin 三 bug 修复设计稿（设计轮禁接线）

**结论：三 bug 修复设计全部做透——right 恒 0 首选"贴底先验按 nx≥0.62 细分"（R-A，开关 MAHJONG_ORIGIN_PRIOR_NX 默认 0）、ambiguous 恒 0 根因=写入不对称+0.35 线过松（观测通道已就位，接线轮按真机 votes 分布在 V1/V2/V3 三定义中选型）、先验×锚权重五场景矩阵给出（S1 锚在×0.5 … S5 冲突×0，开关 MAHJONG_ORIGIN_ANCHOR_AWARE 默认 0），预期贡献 +2~+6pp 非 0.8 线替代方案；分析脚本骨架已自测通过；零生产/测试改动、零 git 写。**

- 开工 HEAD：`3b10ccd`（≥ af5550a ✅；git pull 遇 GitHub SSL 抖动，本地已在最新任务书提交上，origin/main 同点）
- 交接目录：`outputs/handoff_1500/GEMMA/`（3 文件：本 report.md、origin_fix_design.md、origin_new_data_analyze.py）

## 交付物清单

| 文件 | 内容 |
|---|---|
| `report.md` | 本文件（结论一句话 + 五阶段要点 + 红线自查） |
| `origin_fix_design.md` | 阶段①考古全链 file:line 清单 + 阶段②三 bug 修复设计（根因→改法→开关→回归口径→风险）+ 阶段③锚关系结论 + 先验×锚权重矩阵 |
| `origin_new_data_analyze.py` | 阶段④真机数据离线分析骨架（四表输出：side×player 交叉 / ambiguous 通道健康 H3 裁决 / votes 熵与 second 占比 / 先验票形态；未知字段容错、旧格式自动跳过）；已对合成新格式行自测 PASS，对现存旧 diag（20261221）冒烟跑通并正确提示"旧格式无验收意义" |

## 五阶段要点

1. **考古（阶段①）**：origin 采集→消费全链 20+ 环节 file:line 清单（design §1.1）。关键定位——right 恒 0 主因=先验表"贴底大臂→我 3.2"（live_origin.py:290-292）覆盖右下角 + right 独立票仅 1.2（:303-304）结构性弱势 + side 无贴边返空（:400-401）；ambiguous 恒 0=写入不对称（live_server.py:921-930：usable 失败的歧义样本两样都不写）×旧 diag 渠道无字段（DD R20 已补采 diagnostics.py:289-293）；消费位阶=origin 不进重锚白名单（tm_turn.py:210）、只作三分支佐证/meld 票（table_memory.py:426-496、tm_melds.py:236/:430）。
2. **修复设计（阶段②）**：三案各带根因假设→改法→env 开关（默认 0=逐字节空操作）→回归口径→风险，全部核过 `cpu_river_fast_rel`+BASIC 档口径——**origin 采集不受 ownership 门控（BASIC 可测分布），消费端收益必须 ownership 开启会话**（design §2.1）。R-B（遮挡退 ambiguous）排次选；side 兜底小改可随 R-A 同捆。
3. **锚关系（阶段③）**：三条独立证据线互不替代；预期贡献 +2~+6pp（依据 1390 owner_drift_origin stage4：origin_override 现状 +0.0pp，n_origin_both=4 槽太少）；0.8 一致率主杠杆仍是 hand 锚召回（DD 1400 K 系列），origin 修复是正交置信度修补。
4. **真机准备包（阶段④）**：骨架已落盘可跑；接线轮真机数据一到，四表直接产出 H3 裁决（ambiguous 通道是否触发）与 R-A 阈值 nx=0.62 的回归依据。
5. **落盘（阶段⑤）**：零生产/测试/config/data 改动；零 git 写；全量基线未跑（设计轮零代码改动，参照上轮 1682 passed/3 skipped）。

## 红线自查

- ✅ 禁 git 写 ✅ 设计轮禁改 mahjong/ 与 tests/（零改动）✅ 禁读 cache_dyn_280_320.pkl ✅ 不跑真机 ✅ 不写 corrections.db ✅ 已知 flaky 未涉（未跑全量）
- ⚠️ git pull 两次网络失败（GitHub SSL handshake），`git log origin/main` 确认本地 HEAD=origin/main=3b10ccd，无落后，任务书内容完整可用。
