# 大脑裁决落地：f7462bb 追认正式第三基线（签署记录）+ 各线报数口径通知

- **签署**：大脑第七轮派工令（2027-01-01 19:58）："f7462bb 追认正式第三基线签署，报数口径 1783+增量，Qwen 缺口注记保留"。
- **落地时点**：2027-01-01 20:0x（新1 第七轮任务①）
- **追认对象**：commit `f7462bb`（分支 `baseline/new1-frozen-1740`，包 `mj_baseline3_1740_f7462bb.zip` SHA256 前缀 `d88136d5d324`，干净 HEAD 计数=工作区计数=**1783 passed / 0 failed / 0 skipped**，旧机器缓存两枚在位口径）
- **追认依据**：`outputs/验收/re_baseline3_endorsement_checklist.md`（9 项交付对账：8 项报告齐备；唯一缺口 Qwen 1810 v2 无报告，按 **DS R4（DS_1640）宣告接管影子 v2** 闭环追认，Qwen 补报告降级为归档义务，**缺口注记保留**如下）

## Qwen 缺口注记（保留条目）

> 第三基线内 Qwen 1810 v2 影子交付（commit `61aea27`，event_shadow v2 + hook v2 + 28 用例）**无 Qwen 交付报告**；追认依据=新1 冻结快照（SHA 3ca7908/aacf6298/3123bf3e，包 9e939b54c81e）+ 28 用例全绿 + 默认关字节等价 BYTE_IDENTICAL_FLAG_OFF_EQUIVALENT + smoke V2 OK + DS R4 接管闭环。Qwen 归档义务保留：补交 v2 交付报告（含 C1/C3/C4 判据口径与 claimed_by 合规性裁决记录）。

## 各线报数口径通知（即刻生效）

1. **基线数 = 1783**（第三基线 f7462bb，干净 worktree 口径，旧机器基准缓存两枚在位；缺缓存环境 1780 passed + 3 skipped，报数须注明缓存状态）。
2. **报数格式 = 基线数 + 本线增量**：如"1783 + 本线 N 用例 = 预期 M"，并附本线 collect 增量清单；**禁止只报主工作区绝对数**（主工作区含各线在途，绝对数随时点漂移）。
3. **basetemp 规范**：全量回归 basetemp 必须用 **ASCII 路径**（如 `outputs/_pt_<轮次>`）；`outputs/验收/` 等中文路径会触发 rule_arch 历史缺陷（已修复 `_norm` ensure_ascii，但统一 ASCII 口径仍为规范，防同类风险复发）。
4. **flags 纪律**：新开关登记 flags.py + 追加后立即 git diff 存证入交付报告；检查脚本 `scripts/check_flags_registry.py` 守卫常驻（registered=133/consumed=154/violations=0/zombies=0 终态，Any 新违规即 FAIL）。
5. **gt 命名**：gt_v1 首段预标 / gt_v2 扩段预标 / gt_checked_v1 校对后产物，不混用（GEMMA/新3 已合规执行）。

## 追认后基线链

| 基线 | commit | 计数 | 状态 |
|---|---|---|---|
| 第一 | `4a0dea1`（baseline/new1-frozen-1710） | 1743 | 已并入 main |
| 第二 | `62a1b5d`（baseline/new1-frozen-1720） | 1751 | 已并入 main |
| **第三（本签署）** | **`f7462bb`（baseline/new1-frozen-1740）** | **1783** | **正式基线 ✓** |

*记录：新1 第七轮 · 2027-01-01 · 大脑签署引用：第七轮派工令*

## 补充（新1 第八轮，2027-01-01 22:1x）：基线包仓外留档更新

- 主线已完成基线 zip 剥离（tag `pre_zip_strip_1b266e4` 标记剥离前状态；.gitignore 增补 `outputs/验收/mj_baseline*.zip`——GitHub 单文件 100MB 硬限）。
- 三个基线包现留档于**仓外** `D:/AI-Projects/baseline_zips_backup/`：mj_baseline_1710_4a0dea1.zip / mj_baseline2_1720_62a1b5d.zip / mj_baseline3_1740_f7462bb.zip。
- **第三基线包 SHA256 复验未变**（f7462bb 包前缀 d88136d5d324，移动未重生成）——追认记录的包引用路径自此以仓外目录为准，仓内 git 历史按剥离后状态（zip 不入库）。
