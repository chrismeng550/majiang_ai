# RT 1500 轮：K3 known 匹配探针接线 + 卡点定位报告

**结论一句话：命中率差额卡点定位为「资格过滤/供给不足」而非「匹配容差」——未命中 309 行中 tolerance_miss（放宽容差即命中）仅 18%，truly_new 占 78%（其中 44% 有邻近 known 痕迹=供给被资格过滤踢出的证据）；K1 放容差的收益上限仅 8.9ms/帧（低于预估 13ms），应转向 known 供给扩容（locked_boxes 资格过滤放宽）。**

- 开关：`MAHJONG_KNOWN_MATCH_PROBE` 默认 0（flags.py 登记 + live_server 钩子块 + 守卫白名单 1 行）。
- 全量 pytest：**1691 passed, 3 skipped**（基线 1678+9 探针新增+4 守卫适配；3 flaky 未误报）。
- 纪律：git pull ✔（HEAD=28a5f33）；真机跑完放锁 ✔（_cpu_slot 空）；探针纯观测零判定交互 ✔。

---

## 1. 接线内容（阶段①）

| 文件 | 改动 |
|---|---|
| `mahjong/rt_known_match_probe.py`（新） | 纯函数 `probe_known_match`（单行 vs known 集画像：best_iou/best_center/best_ratio/verdict）+ `install_known_match_probe`（实例级包装 `GlassesVision._stage_table_refine`，只记数据不改判定；stats 计数 + 最近 64 帧明细环形缓冲） |
| `mahjong/live_server.py` | `_auto_worker` 钩子装配区追加默认关块（`_rl_env_flag(record, "MAHJONG_KNOWN_MATCH_PROBE", "0")`，与历轮 8 个候选块同款） |
| `mahjong/flags.py` | 登记 `"MAHJONG_KNOWN_MATCH_PROBE": "0"` |
| `tests/test_rt_known_match_probe.py`（新） | 9 用例：开关 0 空操作 / flag 解析 / 四种 verdict / 判定透传（todo+cls_skipped 与未装探针一致）/ stats 计数 / 幂等 |
| `tests/test_server_arch_guards.py` | `_DEFAULT_OFF_HOOKS` 白名单 +1 行（`MAHJONG_KNOWN_MATCH_PROBE`） |

容差带口径（探针只读参照生产阈值）：生产命中 = IoU≥0.30 或（中心距≤0.25 且面积比 0.55-1.8）；**tolerance_miss** = 生产不中但放宽带（IoU≥0.15 或 中心距≤0.45 且比 0.30-2.5）命中——提高容差就能吃到；**truly_new** = 放宽带也够不着。

## 2. 真机采集（阶段②）

生产臂 60–100s（`麻将素材1.mp4`，cpu_river_fast_rel 预设 + 探针开），70 处理帧，`probe_known_match.json`：

| 指标 | 全量（70 帧） |
|---|---|
| 进 refine 层行数 rows_all | 865（12.4 行/帧） |
| known 命中（prod_hit） | 556（**命中率 64.3%**） |
| 未命中 | 309 行 |

**未命中 309 行的分解（卡点定位核心）**：

| 类别 | 行数 | 占比 | 含义 |
|---|---|---|---|
| tolerance_miss | 57 | **18%** | 放宽容差即可命中（IoU p50=0.21，最高 0.30 就差一线） |
| truly_new | 241 | **78%** | 放宽带也够不着 |
| no_known | 11 | 4% | 本帧 known 空（首帧等） |

**truly_new 再拆（双峰）**：
- **完全孤立 56%**（IoU≤0.01 且中心距≥0.9）：真新牌（刚打出的牌/被手挡后重现身）——这部分本来就该复核，不该省。
- **有邻近痕迹 44%**（100/228，中心距 p50=0.69、IoU p50=0.084）：存在「差一点能命中」的 known 框——这是**资格过滤把短暂 moving/misses 1-2 的轨迹踢出供给**的信号（牌还在原位、known 里却没有它）。

## 3. K1 方向裁决（阶段③）

- **改匹配容差这头（原 K1 方案）**：收益上限 = tolerance_miss 0.83 行/帧 × 10.7ms ≈ **8.9ms/帧**，且放宽 IoU 0.30→0.15 会把相邻牌错吞进 known（_box_in_known docstring 记录的「西风→南风锁死」事故正是容差过宽导致）——**收益低于 1400 轮预估的 13ms，风险不对称，降级为不推荐**。
- **改 known 供给这头（新推荐）**：truly_new 中 44% 有邻近痕迹（1.56 行/帧）+ tolerance_miss 0.83 行/帧 ≈ **2.4 行/帧 × 10.7ms ≈ 25ms/帧 的理论空间**，靠 locked_boxes 资格过滤放宽（misses 上限 2→3 + moving 抖动豁免 + OCCLUDED 短暂保留）实现，不动匹配容差（保持 0.30/0.25 不变，不碰错名锁死风险）。
- 注意：供给扩容的 25ms 是理论空间；实际受「放出来的 known 框是否与检测框对齐（warp 误差）」制约，建议下一轮接线时按「先 misses 上限 2→3（保守档）→ 门禁配对 → 再 OCCLUDED 保留（激进档）」两步走。

## 4. 数字汇总表

| 口径 | 数值 |
|---|---|
| known 命中率（真机 70 帧，行均） | 64.3%（1390 budget 为 68-73%，同段波动内） |
| 未命中行卡点 | 容差带内 18% / 供给外 78% / known 空 4% |
| truly_new 中「供给不足疑似」 | 44%（1.56 行/帧） |
| 改容差收益上限 | 8.9ms/帧（<13ms 预估） |
| 改供给理论空间 | ~25ms/帧（2.4 行/帧） |

## 5. 纪律核对

- mahjong/ 改动 = rt_known_match_probe.py（新，纯观测模块）+ flags.py（1 行登记）+ live_server.py（默认关钩子块 8 行，守卫白名单已登记）；tests/ 改动 = test_rt_known_match_probe.py（新 9 用例）+ test_server_arch_guards.py（白名单 1 行）。默认关时逐字节不变（守卫 AST 比对 18 passed）。
- 全量 pytest 1691 passed/3 skipped ✔（basetemp=outputs/handoff_1500/RT/.pytest_full）；flaky 三件套未误报。
- 真机一趟采集完成，RT.lock 已释放（_cpu_slot 空）；未读 cache_dyn_280_320.pkl ✔；未跑 fast 路径改动 ✔。
