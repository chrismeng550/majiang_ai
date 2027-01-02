# live_arch 0/200 统计力说明（新1 第十一轮补档）

- **背景**：第十轮修复A（`_strip_event_ids` 剥除集扩 `created_at/updated_at`）后，受控复现窗 N=200 实测 **0 命中**（修复前 N=200 命中 1，点估计 0.5%）。本补档给出该 0/200 的统计力口径，避免"0 命中=已根治"的过度声明。

## 1. 二项模型下 0/200 的含义

- 设单次运行假阳性率为 p。修复后 200 次独立运行 0 命中的似然：`(1-p)^200`。
- **若修复完全无效（p=0.5% 保持）**：200 次至少命中 1 次的概率 = `1-(1-0.005)^200 ≈ 63.3%`。观察到 0 命中，与"p 仍为 0.5%"不矛盾（36.7% 概率本来就会 0 命中）——**单靠 0/200 不能断言 p=0**。
- **Clopper–Pearson 95% 置信上界**（0/200）：`p ≤ 1-(0.05)^(1/200) ≈ 1.49%`。即 0/200 仅在 95% 置信下排除 p>1.49% 的世界。

## 2. 检出力（power）视角

- 若 p 维持修复前水平 0.5%，要达到 95% 检出概率需 N ≈ `ln(0.05)/ln(0.995) ≈ 598` 次；N=200 的检出概率仅 ≈63.3%。
- 本轮 N=200 系任务书指定值；若大脑需要经验口径更强的"根治"证明，可补 N=600 窗（预计耗时 ≈17 分钟，循环器 `--n 600` 即可，脚本已 argparse 防呆）。

## 3. 结论的正确表述（三层证据合并）

0/200 **单独不构成根治证明**；根治结论由三层证据合并支撑：

1. **机制证据（决定性）**：差异字段唯一来源已钉死为 `created_at/updated_at` 挂钟戳（确定性探针 HIT：sync 面 raw_diffs 恰为该两字段；剥除三字段后 bak/new 逐位零差异）；修复A 将其纳入剥除集后，**假阳性的机制来源在结构上不存在**——p>0 需要存在另一个未知的差异源，而字段级 diff 全量走查（86 条路径全部访问）未发现其他真实差异字段。
2. **经验证据（一致性）**：修复后 0/200 与机制结论一致；且修复前同窗口命中 1/200（iter148 野外捕获）证明该窗口对真实复现**有检出能力**（非"窗口无效导致假 0"）。
3. **回归证据**：全量 1797 passed（含该守卫 4 用例）+ 守卫不弱化变异自检 4 项全过（真实字段变异仍被抓）。

**定版表述建议**："live_arch bit_identical flaky 的已钉死机制来源（挂钟戳跨秒）已结构性消除；N=200 经验窗口 0 命中（95% CP 上界 p≤1.49%）与机制结论一致；如需经验口径更强的证明可补 N=600 窗。"

## 4. 复现命令

```bash
# 修复后窗（0/200）
.venv/Scripts/python.exe -X utf8 outputs/验收/re_livearch_repro.py --n 200 --yes --basetemp-root outputs/_pt_livearch_r10_post --summary-out outputs/验收/re_livearch_repro_post.json
# 修复前窗（1/200，归档 iter148）
.venv/Scripts/python.exe -X utf8 outputs/验收/re_livearch_repro.py --n 200 --yes --summary-out outputs/验收/re_livearch_repro_pre.json
```

原始输出：`outputs/验收/re_livearch_repro_pre.json` / `re_livearch_repro_post.json` / `re_livearch_diff_iter148.json` / `re_livearch_clock_probe.json`。

*补档生成：2027-01-02 14:35；新1 第十一轮。*

## 5. 大脑裁决归档（2027-01-02 第十二轮）

- **裁决：不补 N=600 窗**。定版表述采用 §3 三层合并口径（机制证据决定性 + 经验一致 + 回归证据），"定版表述建议"段落转为**正式定版表述**：
  > "live_arch bit_identical flaky 的已钉死机制来源（created_at/updated_at 挂钟戳跨秒）已结构性消除；N=200 经验窗口 0 命中（95% CP 上界 p≤1.49%）与机制结论一致；修复A diff 存证 re_livearch_fixa.patch，守卫不弱化变异自检 4 项全过。"
- 本 flaky 结案归档：faildump 插件 live_arch 家族保留至下一基线后可退役（大脑第十一轮裁决项③的自然延续）；rule_arch 家族不动。
