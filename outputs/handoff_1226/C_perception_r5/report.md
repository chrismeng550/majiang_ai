# C_perc_r5 报告 — 漏检/非牌FP 分桶 + 合并框拆分候选（证伪，默认关）

代号 C_perc_r5。HEAD=`4d062ed`。范围：仅 `mahjong/vision_auto.py`（新增候选，默认关）+ `tests/test_perc_r5_split.py`（新增）+ 本目录证据。
**未改** `table_memory.py`/`live_server.py`（ML_r10 域）、`glasses*`、`config`、模型/规则。改前备份 `vision_auto.py.bak_before`；改后 sha `D4B41D59…`。

## 一、结论（先说）

1. **漏检主桶 = 挤牌重叠**（稠密 12/17、稀疏 17/38），但取证显示这是**检测框偏移/漏框**，不是"一个宽框盖两张牌"的可拆合并框。
2. **候选 `MAHJONG_SPLIT_MERGED`（接入 det_box_split 拆合并框）在本数据上被证伪**：稠密/稀疏各自只触发 **1 次**拆分，账本 P/R/Top1 与感知层 hit/miss/FP **完全不变（Δ=0）**。→ **保持默认关**。
3. **非牌 FP 桶不可靠**（稠密 451 条里大量是高 det/高 face 的"北风/西风"，几乎必是未标注真牌，与 r2 tile_gate 失败同源），不宜作门控目标。
4. 白板抑制（r3 默认开）未回归（单测锁定 + 全量 1153 passed）。

## 二、分桶（`buckets.json`，纯 CPU，稠密+稀疏 v5 + labels_v4 45px，剔除白板门已治的白板）

稠密 `cache_dyn_40_100_s3_v5`：GT=505，命中 468，错名 20，漏检 17（3.37%）。
- 漏检原因：挤牌重叠 **12**、低det/位移被滤 3、无检测框 1、遮挡 1。
- 非牌 FP（剔白板门）451，按牌名：白板96、北风64、西风47、发财39、3筒32…（多数 det/face 偏高 → 疑未标注真牌）。
- 错名对 Top：西风→北风 4、西风→? 3、北风→东风 2（风向牌混淆为主）。

稀疏 `cache_dyn_40_100_v5`：GT=505，命中 457，错名 10，漏检 38（**7.52%，即用户说的"~7.5%"**）。
- 漏检原因：挤牌重叠 **17**、无检测框 12、低det/位移 8、遮挡 1。
- 漏检样例：挤牌(60.75 北风 距71px、67.43 北风 距55px、77.3 西风 距49px)；无框(66.81 发财 x1277、74.33 西风 x1242、79.1 白板 x418/472 — 偏左右两侧)。

**判定**：主桶"挤牌重叠"的 GT 牌，缓存里最近保留框在 **49–76px**（>45 匹配圈）——即检测把两张挤牌定到了偏移/合并中心，属**框定位/漏框**，不是"单框含两牌"的可拆情形。

## 三、候选设计与实现（`MAHJONG_SPLIT_MERGED`，默认关）

- 复用现成模块 `mahjong/det_box_split.py::split_rows`（纯函数、四道门：宽/高≥1.7×中位 + 贯穿暗缝 + 子框尺寸 + 子框分类置信≥0.30 + 不与他行重复，宁缺毋滥）。
- 接入 `analyze_frame`：`_dedupe_rows` 之后、可见性分级之前，开启时对 `table_rows` 调 `split_rows(rows, frame, classify=引擎分类闭包)`，把合并宽框拆成两张并分类，补回被挤掉的漏检；事件计入 `rejected["box_split"]`。
- **关闭时逐字节不变**：`_split_merged_enabled()` 默认 `"0"`，不调用 split，`table_rows` 与返回完全同原逻辑。

## 四、验证（GPU，`safe_lock`，`split_ab.json`；MAHJONG_WHITE_FIX 默认开）

对两缓存逐帧套用 split（生产同参 classify）→ split-on 行，再走**同一** TableMemory 回放 + `L.eval_frames`：

| 口径 | 配置 | P | R | Top1 | 感知 hit/miss/fp | split事件 |
|---|---|---|---|---|---|---|
| 稠密 | baseline | 0.7339 | 0.8012 | 0.9291 | 831/65/439 | — |
| 稠密 | split 开 | 0.7339 | 0.8012 | 0.9291 | 831/65/439 | **1** |
| 稀疏 | baseline | 0.5544 | 0.4985 | 0.7951 | 302/11/145 | — |
| 稀疏 | split 开 | 0.5544 | 0.4985 | 0.7951 | 302/11/145 | **1** |

- **Δ P/R/Top1 = 0.0000（双口径）**，fixed/broken = 0，churn 不变；感知层 hit/miss/fp 也一致。
- 原因：det_box_split 的严格门（≥1.7×中位 + 贯穿暗缝 + 子框 conf）在 40–100s 只命中 1 框；主桶"挤牌重叠"是框偏移/漏框，不产生可拆的"单框含两牌"，故拆不动。
- **未达"双不降且至少一项双涨"** → 候选**默认关**，作为**已证伪**记录。

## 五、1x

候选在双口径是 Δ=0 的 no-op，1x 只会重复确认"无效果"；且验证时 ML_r10 曾持锁跑重活（按纪律等待，未抢）。故未单独跑 1x（对 no-op 候选无信息增量）。白板抑制的 1x 有效性已在 r4 确认。

## 六、测试与回归

- 新增 `tests/test_perc_r5_split.py`：**8 passed**（`_split_merged_enabled` 默认关、`_det_box_split` frame=None 原样返回浅拷贝、split_rows 抛错→原样返回不报错、空行、白板门仍默认开、fast_wind 仍默认关、tile_gate 仍默认关、providers 无 DML）。
- 全量 pytest（`--basetemp=outputs/handoff_1226/_pt_r5tmp2`，deselect 两个存量环境用例）：**1153 passed, 2 deselected**（96.47s）。
- 说明：首轮全量曾出现 1 个 `test_table_memory.py::test_quality_weighting_blurry_frame_does_not_refresh_locked_label` 失败；经核实**与本改动无关**——该用例直接构造 TableMemory 合成帧、不经 `analyze_frame`；单独跑、与我的测试文件合跑、以及二次全量均通过（属既有顺序/状态相关 flake）。

## 七、给主线的下一步建议（主桶真正成因）
1. 挤牌重叠漏检是**检测框定位/漏框**，后处理（拆框/门控）无解；正解在检测器（框精度/稠密场景召回）或"相邻双框保留"的 NMS 策略——但放宽 NMS 易增 FP，需检测层数据支撑。
2. 非牌 FP 桶被标注稀疏严重污染（高 det/face 的"北风/西风"多为未标注真牌），要治 FP 先补标注或用独立负样本，闭集 softmax 门（r2）已证不可行。
3. 错名桶以风向牌混淆为主（西风↔北风↔东风），与 r4 错例2 同源，属 fast/锁名 + 记忆层，归 ML 线。

## 200字摘要
C_perc_r5 先分桶：漏检主因是"挤牌重叠"（稠密12/17、稀疏17/38，稀疏总漏检7.52%），但取证显示是检测框偏移/漏框（最近保留框距49–76px），非"单框含两牌"的可拆合并；非牌FP桶被标注稀疏污染（高det/face的北风/西风多为未标注真牌）不可靠。据主桶做了候选 `MAHJONG_SPLIT_MERGED`（接入现成 det_box_split 拆合并框，默认关，关闭逐字节不变）。双口径+感知验证：split 仅触发1次/缓存，P/R/Top1 与 hit/miss/fp **Δ=0**，**证伪、保持默认关**。8新测通过，全量1153 passed（一次 table_memory 失败经核实为既有顺序 flake，与本改动无关）。未改 table_memory/live_server。
