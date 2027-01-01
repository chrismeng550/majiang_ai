# DS 修复轮 R3：真机 A/B 窗口执行清单（终版；真机窗口与 Qwen/RT/新2 统一排，DS 不单独占用）

- 脚本：`outputs/handoff_1400/DS/r2_realab_5flags.py`（R3 终版：定位臂加趟触发判定已内建；冒烟证据 2027-01-01，AST/ARMS/flags登记/arm_metrics 全过）
- 段：60–160s；视频 `data/uploads/麻将素材1.mp4`；poll_gap=0.30
- 独占锁：`outputs/pkg_live/_cpu_slot/DS_AB.lock`（脚本自动取/放；发现被占先与并行方确认再删）
- 学习库：tempfile 隔离，不写 corrections.db；留出段 280–320s 禁用（脚本 assert）

## 1. 前提检查（每趟启动前过一遍）

| # | 检查项 | 通过标准 | 不通过处置 |
|---|---|---|---|
| P1 | GT 校对状态 | gt_checked_v1（首段 60–160s 双人校对+仲裁导出）就绪 → 可跑全判读；未就绪 → 照跑（缓存快照），只判读锚覆盖/供给/剧露三个 GT 无关指标 | 未就绪不阻塞采集，判读降级 |
| P2 | 归属链开 | `MAHJONG_USER_TIER=intermediate` + `MAHJONG_OWNER_ENABLED=1`（脚本已内建） | 脚本缺省即过 |
| P3 | CPU 槽位空闲 | `outputs/pkg_live/_cpu_slot/` 无 DS_AB.lock 及他方锁 | 等并行方跑完 |
| P4 | 磁盘 | outputs 剩余 > 2GB（每趟快照 json 约 1–3MB） | 清理后跑 |
| P5 | 留出段封存 | start/end 不含 280–320（脚本 assert 兜底） | 改参数 |

## 2. 趟序与开关组合（9 趟）

| 趟 | 臂 | F1 下界 | F2 predeal | F4 FIFO | F5/F6 匹配清 | F3 手动reset | 目的 |
|---|---|---|---|---|---|---|---|
| 1 | A0 | 0 | 0 | 0 | 0 | 0 | base（ABBA） |
| 2 | A4 | 1 | 1 | 1 | 1 | 1 | 全开（ABBA） |
| 3 | A0 | 0 | 0 | 0 | 0 | 0 | base（ABBA） |
| 4 | A4 | 1 | 1 | 1 | 1 | 1 | 全开（ABBA） |
| 5 | A1 | 1 | 0 | 0 | 0 | 0 | F1 定位 |
| 6 | A2 | 0 | 0 | 1 | 0 | 0 | F4 定位 |
| 7 | A3 | 0 | 0 | 0 | 1 | 0 | F5/F6 定位 |
| 8 | A5 | 1 | 1 | 0 | 1 | 1 | 全开−F4（F4 豁免判读对照） |
| 9 | A6 | 0 | 0 | 0 | 0 | 1 | F3 手动链（错锚不升验证） |

执行命令：
```
./.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r2_realab_5flags.py --start 60 --end 160
```
（`--passes-abba 2` 为默认；预计 CPU 墙钟 9 趟 × 100s 视频段，1x 处理比实时慢，总 15–20 分钟。）

## 3. 失败重跑规则

| 场景 | 判定 | 处置 |
|---|---|---|
| HEALTH FAIL（子进程 rc=2：frames<10 或 auto_error） | 脚本自动跳过该臂继续 | 当轮结束后对该臂单臂重跑（`--arm` 直跑子进程），失败趟 json 不删除（留档） |
| 锁被占 | parent 启动即拒 | 与锁主确认后删锁重跑 |
| 中途断电/Ctrl-C |趟 json 缺失 | 重跑缺的臂（ABBA 主对必须 2+2 成对；缺一趟则主对判读降为单趟，报告中标注） |
| 判读线临界 | 见 §4 加趟触发 | 自动列出建议，人工确认后加跑 |

## 4. 判读线复述（对齐派工单四判据）

| 判据 | 口径 | 判读线 |
|---|---|---|
| 本家召回 | GT 校对存活事件中 owner=我 的槽被正确归属比例 | A4 − A0 ≥ +10pp 有效；≥ +20pp 强有效 |
| 锚覆盖 | owner_source=="hand" 的 settle 槽占比 | A4 ≥ 15%（现状 A0 ≈ 6.4%） |
| 错锚率 | settle owner ≠ GT owner（分母=GT 对齐槽；arb=disputed 记分母不计分子） | ≤ 5% 硬线，超线臂不可合并 |
| F4 豁免错锚增量 | A4 vs A5（或 A2 vs A0）错锚率差 | > 2pp → F4 豁免引入新错锚，升裁决；≤ 2pp → 无害 |

跨趟对齐口径铁律：一律（牌名, first_t±2s），严禁 seq。
定位臂加趟触发（R3 终版，脚本自动输出 `retrigger_advice`）：某定位臂锚覆盖与 A0 的 |Δ| ≤ 3pp → 该臂加 2 趟；3pp < |Δ| ≤ 5pp → 观察（GT 判读需要时再加）；|Δ| > 5pp → 不加趟。

## 5. 采集项（145–160s 供给面，无缓存不编数）

- 145–160s 无离线缓存，r2_hint_supply_diag 的供给面数字只覆盖 60–145s。
- 采集方式：A/B 任一趟（建议 A0 趟 1）的 frames 快照已含每帧手牌张数与 rows；跑完后从 `r2_realab_A0_0.json` 抽 145–160s 帧统计张数分布与 hint 产出（脚本 `arm_metrics` 扩展或一次性脚本），补进供给诊断。
- 160–360s（gt_v2 扩段）：同上，随真机窗口统一采（GEMMA 64c7b0 已复用 1610/MAIN 帧快照做了预标；供给面量化待其缓存复用分析）。
