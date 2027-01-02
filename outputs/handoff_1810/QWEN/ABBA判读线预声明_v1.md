# stride2 ABBA 真机窗口判读线预声明 v1

（Qwen 1810 第十一轮任务②。**先于任何实跑**声明判读线；脚本 `run_1x_abba_stride2.py` 维持就绪状态，本轮未跑——dry-run 复核见交付报告自检段。排期归属：RT 清单 v2 块五，须大脑批准统一窗口。）

## 1. 实验结构（不变）

- 四腿：off → on_s2 → on_s2 → off（ABBA 配对，控制顺序效应）。
- 每腿：真机 1x 判据段 60–160（`trace_1x_shadow`，cpu_river_fast_rel preset，临时 learning_dir，封线断言）。
- 持锁：`outputs/pkg_live/_cpu_slot/MAIN.lock`（O_EXCL）+ msvcrt 内核锁；错峰序按 RT 清单 v2 §1。

## 2. 判读线（预声明，先于数据）

记 A = {leg1_off, leg4_off} fps，B = {leg2_on_s2, leg3_on_s2} fps。

| 代号 | 量 | 线 | 判读 |
|---|---|---|---|
| N1 | 噪声带 off = \|fps₁−fps₄\|/mean(A) | 报告实测值，不设上限否决 | 噪声带 >3% 时本轮 ABBA 不给显著性结论，只报点估计+带 |
| N2 | 噪声带 on2 = \|fps₂−fps₃\|/mean(B) | 同上 | 同上 |
| E1 | 处理效应 = (mean(B)−mean(A))/mean(A) | **若 \|E1\| ≤ max(N1,N2)：效应不分离**，stride2 吞吐增益判定"在噪声内"（不等于无效，等于本机不可分辨） | |
| E2 | 效应方向 | E1 预期为 **正**（stride2 少喂帧 → 吞吐回升），参照单趟 −5.58% 反号预期 ≈ +5% 量级；若 E1 为负且超噪声带 → 立即停报大脑（与机理矛盾=实验异常） | |
| Q1 | 语义面（离线重放同证据）：discard 行数 / rename 链数 / owner 覆盖 相对 off 腿损失 | discard ≤−7 行、rename ≥8 链、owner 覆盖 ≥80.8%（= 0.913−9.8pp，第八轮 stride2 模拟上界） | 任一破线 → stride2 常开候选**降级**，即使吞吐 E1 达标 |
| S1 | 影子表确定性：同腿重放两遍哈希全等 | 必须全等 | 不全等 = 采集/重放管道 bug，本轮作废回报 |

## 3. 判读输出格式（预声明）

`abba_summary.json` 必含：四腿 fps/帧数/meta sha、N1、N2、E1、Q1 三量、S1 布尔、终判三选一直白写：**采纳 stride2 常开候选 / 效应不可分辨 / 否决**。任何"接近/大致"表述禁止。

## 4. 边界

- 判读线以上全部先于实跑落档（本文件即存证，sha 入交付报告）。
- 留出段 280–320 禁入（脚本断言）；真机趟不常开任何 flag 默认值（on 腿走 `--stride 2` 透传 env，会话级）。
- 门 `MAHJONG_SHADOW_ALIAS_IOU` 与 ABBA 正交：四腿全部门默认关。
