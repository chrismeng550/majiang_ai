# 主线 r9（2026-12-28 晚）：副露牌被当成打出的牌 + 手牌顶边细条误检治理

> 用户反馈：继续处理死牌重新识别；并且「玩家手副牌识别成打的牌了——3 个一样是碰、3 个连着的（任意顺序）是吃、4 个一样是杠」。
> 本文记录 1x 真实取证、根因、改动（`mahjong/meld_guard.py` + `live_server._apply_river_tail_view`）、单测/全量/真机前后对比与回退方法。

## 一、结论（先看这里）

1. **副露牌被当成打出的牌：实锤，根因是固定副露带多边形只覆盖早期机位。**
   - 旧实现只把中心落在 `table_regions.MELD_ZONES`（按 1920×1080 早期机位标定）的行从牌河剔除。
   - 镜头转动/玩家手位变化后，下家/上家/我的副露排会落到多边形外（1x 实测 156–166s 的 `1万`、196–206s 的 `7筒/1筒/1万/5万` 都进了 `table_history` 与未归属列表），或者一部分在多边形内、一部分在外（在外零散牌凑不成一组，`_detect_melds` 也漏）。
2. **手牌被当成打出的牌：实锤，根因是「立着手牌顶边」被误检成细横条。**
   - 1x 实测 133.265s：`9万 [1348,668,1467,686]`（高 18px/宽 119px，中心 y=0.627H）、`9条 [564,656,701,686]` 等细条落在手牌顶边上沿；因中心 y 略小于手牌带阈值 0.64H，且锁定期 `res["hand"]=[]` 使手牌框兜底为空，漏过 `_filter_hand_band_history`，以“打出的牌”进了未归属（且反复出现）。
3. **修复**：
   - 新增 `mahjong/meld_guard.py`：按用户规则（3 同=碰、3 同花色连续=吃（任意顺序/不要求放中间）、4 同=杠）在副露候选区域（原副露带多边形 + 屏幕外围副露带）里做去重→共线连排→牌型成组→多帧确认，把**整条副露排**（含牌名残缺/噪声的尾牌）从 `table_history` 剔除，并把成组副露登记进 `memory.melds`（HUD「副露」栏显示，不再算打出的牌）。
   - `filter_hand_edge_slivers`：剔除屏幕下部（中心 y≥58%H）高 ≤5.5%H、宽 ≥1.4×高 的极扁横条（手牌顶边误检）。
   - 默认开启，均可回退：`MAHJONG_MELD_GUARD=0`、`MAHJONG_HAND_EDGE_SLIVER_GUARD=0`。
   - 顺手把工作台/一键脚本默认预设切到已验证最优的 `cpu_river_fast_rel`（下拉框仍可切回 `cpu_river_fast` / `prod_default`）。
4. **验证**：单测 8 项 + 全量 **1533 passed, 3 deselected**（基线 1526）；真实 CPU 1x 前后对比：手牌细条 12→0，外围副露漏进牌河 19→3 / 36→7，未归属列表 churn 下降（见下表）；离线标准缓存 40–100 稠密/稀疏与 100–145 指标零变化（缓存段无此类漏检，未伤 P/R/Top1）。

## 二、1x 真实取证（`outputs/handoff_1226/main_r9/trace_1x_meld*.json`）

脚本 `trace_1x_meld.py`：独立临时 `learning_dir`（不写用户库）、会话级 `cpu_river_fast_rel` 预设、0.35s 轮询 `/api/glasses` + `rec.auto_result`（`table_history` / `melds` / `table_tracks`）。

### 修复前
| 窗口 | 现象（实锤） |
|---|---|
| 126–135s | 133.265s `hist` 出现 `9万 [1348,668,1467,686]`、`9万 [1248,664,1365,686]`、`9条 [564,656,701,686]`（细条）；最终未归属含 `9万×2、9条×2` |
| 156–166s | `1万 [1478,480,1613,523]`（下家副露排尾段，x=0.80、y=0.46 在多边形外）持续在 `hist`/未归属（tid25/26/27） |
| 196–206s | `7筒 [1371,480,1476,540]`、`1筒 [1247,492,1376,549]`、`1万 [1493,482,1625,525]`、`1万 [1540,517,1670,562]`、`5万 [1583,554,1670,608]` 持续在 `hist`/未归属 |

### 修复后（同一窗口、同一预设）
| 窗口 | 手牌细条行 | 外围副露漏入牌河行 | 未归属增删事件 | 新增/消失 | 末态未归属张数 |
|---|---:|---:|---:|---:|---:|
| 126–135s | 12 → **0** | 4 → **0** | 12 → **11** | 28/10 → **20/6** | 18 → 14 |
| 156–166s | 0 → 0 | 19 → **3** | 13 → 12 | 31/7 → 30/9 | 24 → 21 |
| 196–206s | 0 → 0 | 36 → **7** | 14 → **10** | 55/22 → **45/18** | 33 → 27 |

- 156–166s 末态副露：`peng 白板 上家 (meld_guard)`、`peng 南风 下家 (meld_guard)` 等；196–206s 末态副露：`chi 3条 我 (meld_guard)`、`peng 南风 下家 (meld_guard)`、`peng 白板 上家 (meld_guard)`。
- 残余漏项：156–166s 的 `1万`（多帧确认 2 帧期间短暂出现 3 次，确认后剔除）、196–206s 的 `7筒 [1371,480,1476,541]`（位于牌河右缘/副露排之间，未落入同一连线，保守不吞）。

## 三、改动清单

| 文件 | 改动 |
|---|---|
| `mahjong/meld_guard.py`（新） | `meld_region_of_box` / `dedupe_tiles`（IoU≥0.55 或中心距≤0.12 才并重复框，避免并掉相邻副露牌）/ `find_lines`（共线+间距≤1.25 张牌）/ `_segment_line`（DP 切分 3 碰/吃、4 杠，可处理 6/9/12 张连排）/ `detect_meld_lines`（按玩家区域分组、排除手牌细条、无牌型兜底要求≥4 张紧贴共线）/ `MeldGuardState`（多帧确认，2 帧）/ `apply_meld_guard`（剔除副露排并登记 `memory.melds`、标记轨迹 `meld_id`、不重复登记、保护用户行）/ `filter_hand_edge_slivers` |
| `mahjong/live_server.py` | `_apply_river_tail_view` 在骰盅门之后、稳定器之前接入：`filter_hand_edge_slivers`（`MAHJONG_HAND_EDGE_SLIVER_GUARD` 默认 1）+ `apply_meld_guard`（`MAHJONG_MELD_GUARD` 默认 1）；`_auto_worker`/`_make_handler` 等被 AST 守卫锁定的函数一字未改 |
| `mahjong/flags.py` | 登记 `MAHJONG_MELD_GUARD="1"`、`MAHJONG_HAND_EDGE_SLIVER_GUARD="1"` |
| `app.py` / `scripts/start_cpu_fast_glasses.py` / `start_cpu_fast_glasses.bat` | 默认预设改为 `cpu_river_fast_rel`（工作台下拉框第一项/一键脚本默认；仍可显式选 `cpu_river_fast`、`prod_default`） |
| `tests/test_meld_guard.py`（新） | 8 项纯合成单测：牌型（任意顺序吃/碰/杠）、区域/细条过滤、跨多边形副露排检测与 2 帧确认、中央牌河连续牌不误吞、无牌型 4 张连线兜底、已有副露不重复登记、用户行保护、`_apply_river_tail_view` 接线与 `flag_overrides` 回退 |

### 副露守卫边界（防误吞真牌）
- 候选只在「原副露带多边形」或「外围副露带」：下家 x≥0.70、上家 x≤0.32、我 y∈[0.52,0.67] x∈[0.22,0.86]、对家 y≤0.22 x∈[0.28,0.72]；**中央牌河不参与**。
- 实测 GT 河牌落在这些外围带的只有 13/558 行（且不构成牌型/连线），不会被吞。
- 多帧确认（2 帧）后才剔除/登记；用户标记/手动行永不剔除。

## 四、验证

- 单测：`pytest tests/test_meld_guard.py` → **8 passed**。
- 守卫测试：`test_server_arch_guards.py`、`test_table_arch_guards.py`、`test_rt_arch_sync.py`、`test_rt_arch_correct.py`、`test_rt_arch_worker.py`、`test_ledger_meldzone_and_handover.py` 等 **43 passed**。
- 全量：`pytest -q -p no:cacheprovider tests`（deselect 3 项旧机器路径遗留快照）→ **1533 passed, 3 deselected**（119s）。
- 离线标准缓存（`exp_guard_offline.py`）：40–100 稠密/稀疏、100–145 的 P/R/Top1 与 churn 在 guard/sliver 开与关下**完全一致**（这些缓存段无副露尾段/手牌细条漏检，零副作用）；`min_age_s=0.6` 试验会掉 P/R，未采用。
- 真机：见第二节表（1x 前后对比，临时学习库，未写用户 `data/learning/corrections.db`）。

## 五、回退方法

- 运行期一键回退：设 `MAHJONG_MELD_GUARD=0`（整体关副露守卫+细条过滤）或 `MAHJONG_HAND_EDGE_SLIVER_GUARD=0`（只关细条过滤）。
- 代码回退：删除 `mahjong/meld_guard.py`、`tests/test_meld_guard.py`，把 `mahjong/live_server.py` 中 `_apply_river_tail_view` 新增的 `MAHJONG_MELD_GUARD` 块删除，`mahjong/flags.py` 删两行键；预设默认改回 `cpu_river_fast`（`app.py` 列表顺序、`scripts/start_cpu_fast_glasses.py` 默认值、`start_cpu_fast_glasses.bat` 的 `PRESET`）。

## 六、遗留与下一步

1. **死牌行级闪烁仍未根治**：196–206s 仍有 `东风/9万/8筒/7筒/1筒/2条/北风` 等行在 `table_history` 里反复进出（来源是 `apply_fp_filter` 的 `low_conf_scope=unsettled`/`conflict` 与 `_dedup_history_positions`/`copies` 逐帧判定）。F1/P4 已证明数据层放宽会掉 P；正交方向是前端对 1–2 帧短暂消失做视觉淡出/短保持（不改数据），需要浏览器 DOM 测试配合。
2. 156–166s 仍有 1 张 `1万` 尾牌在多帧确认窗口内短暂出现；可评估把「连线内已有副露锚点」的确认降到 1 帧（当前已有 `line_has_existing` 立即接受，但 156–166s 该排当时尚无锚点）。
3. 280–320s 留出段未用本轮改动调参；GPU 机按 `docs/业务主线双模型审查与真机叠加复验总结_20261228.md` 第 6 节脚本一次性复验。
