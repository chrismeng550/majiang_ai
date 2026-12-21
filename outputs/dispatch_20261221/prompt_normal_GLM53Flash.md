# 一般模型（GLM-5.3-Flash）分析包提示词（F1 / F2，按顺序做）

> 用法：整段复制给 GLM-5.3-Flash 会话。两个包都是**纯离线数据分析**：不跑识别模型、不改任何代码、只写自己的输出目录。按 F1 → F2 顺序做，每包做完回报一次再开始下一包。额度有限：按提示词给的路径直接做，不要探索仓库其他文件。

---

你是一名数据分析助手，在一个麻将识别项目上做两个离线分析包。识别引擎已经由主模型跑好，所有数据都在本地文件里，你只做统计、出报告、给结论。

## 环境与硬性约束

- 工作目录 `D:\ai\majiang_ai`。Python 用 `.venv/Scripts/python.exe`（3.12），命令带 `-X utf8`；可用 numpy/pandas/标准库（无 scipy/sklearn/torch）。
- **只许写** `outputs/pkg_orient_occ/`（F1）与 `outputs/pkg_multiframe/`（F2）两个目录下的新文件；其余一律只读。
- 绝对禁止：改 `mahjong/`、`app.py`、`config/`、`outputs/eval_bench/` 下任何既有文件；跑任何识别/推理；联网。
- 特别注意：`outputs/eval_bench/score.py` 直接用命令行跑会把默认报告写到 `outputs/eval_bench/report.md` / `per_class.csv`（共享文件，不许覆盖）。两个办法任选：①把它当模块导入（`import sys; sys.path.insert(0,"outputs/eval_bench"); import score`，调用 `score.score(labels, preds)` 拿结果自己写报告）；②命令行加 `--report outputs/pkg_xxx/xx.md --per-class outputs/pkg_xxx/xx.csv` 显式指到自己目录。
- 脚本（每个包一个，放在自己的输出目录里）要能被主模型重跑复算你报告里的每个数字。

## 数据说明（都已存在，先各看一眼再动手）

- 真值：`outputs/eval_bench/labels.jsonl`，294 行（59 帧），字段 `{frame,t_ms,tile,cx,cy,pts,zone,occluded,orient}`；`orient` 取值 正/横/斜/倒，`occluded` 取值 无/部分；`tile` 为"未知"的行不参与 Top1。
- 识别 dump：`outputs/eval_bench/dump/labeled.jsonl`（59 行 JSONL，每行一帧）。每帧的 `table` 数组里每张桌面牌有：
  - `tile`（最终牌名）/`conf`（最终置信度）/`box`[x1,y1,x2,y2]/`zone`；
  - `det_tile`/`det_conf`（检测头原始标签与置信度）、`cls_tile`/`cls_conf`/`class_top3`（分类复核结论与 Top3）；
  - `rot_probs`：**4 行 × 34 维**分类概率，顺序 = 0°/90°/180°/270° 旋转后的裁剪图（即 rot_probs[0] 是原方向）。
  - 34 维的类别顺序见 `outputs/eval_bench/dump/labeled.meta.json` 的 `cls_tiles`（例：下标 0 是"1条"，末 7 个依次是 东风/发财/北风/红中/南风/西风/白板——一切以 meta 为准，不要硬编码）。
  - 每帧的 `hand` 数组是本家手牌行，有 `probs`（单方向 34 维，近似值），**没有** rot_probs。
- 配对规则与评分口径：`outputs/eval_bench/score.py`（同帧中心最近邻 ≤45px 配对；未配对 label=漏检）。已算好的参考成绩：总 Top1 167/294=56.8%，朝向分层 正 61.2%/横 59.5%/**斜 32.0%/倒 0/8**，遮挡 **部分 1/9**；混淆对 `outputs/eval_bench/second_score_notes.md` 与 `outputs/eval_bench/report.md`。

---

## F1 朝向/遮挡错例拆解（输出 `outputs/pkg_orient_occ/`）

问题：斜放牌 Top1 只有 32%、倒放 0/8、半遮挡 1/9。要回答：这些错例**卡在哪一层**（裁剪没对准 / 方向没转对 / 分辨率太小 / 遮挡信息缺失），以及各自的**可修复上限**有多大。

步骤（写 `outputs/pkg_orient_occ/analyze.py` 完成）：
1. 用 score.py 的配对逻辑把 labels 与 dump 的 table+hand 行配对（≤45px，同帧）。每条配对记录：label 的 tile/orient/occluded/zone、pred 的 tile/det_tile/det_conf/cls_tile/cls_conf/class_top3、是否命中、box 宽高（换算像素）、来自 table 还是 hand。
2. 产出 `errors.csv`：全部非正确行（按 dump 口径：配对 245 中错 72 条 + 漏检 49 条 = 121 行；原基线 preds 口径漏检是 52，差异来自 dump 的 debug 保留标签，不影响你的分析），列含上述字段 + 漏检标记。
3. **旋转天花板量化**（只对 table 行，hand 行没有 rot_probs）：对每条错例，检查 4 个方向的 `rot_probs`：①哪个方向的 argmax 命中真值（记下方向与该方向 conf）；②"任一方向 argmax 命中"的比例 = 旋转可修复上限；③现行"4 方向投票"为什么没选对（票数分散？票对但 conf 低被门槛拦了？）——按 横/斜/倒 分组统计。同理统计"4 方向平均概率后 argmax 命中"的比例（这接近"旋转增广训练"的收益上限）。写进 `rotation_ceiling.csv`。
4. **遮挡拆解**：occluded=部分 的 9 条逐条列出：真值是否出现在 class_top3、det 标签是什么、box 是否只框到半张牌（对比同帧完整牌的中位宽高）。给出"输出'未知'而非硬猜"能挽回几条 Top1（错→未知不加分，但能阻止错误牌名进记牌器——量化它阻止了哪些错误牌名）。
5. **裁剪检查**：从 `outputs/eval_bench/frames/<frame>` 裁出每条 斜/倒 错例的 box 区域并放大 3 倍存 `crops/`（文件名含 frame、真值、预测、方向），人工可核对；用脚本统计错例 box 的宽高比分布（是否横竖颠倒——宽高比 >1.5 的横条框直接 stretch 喂分类器是现行做法，统计横竖颠倒比例）。
6. 写 `outputs/pkg_orient_occ/report.md`：①斜/倒/横/正 × 命中/漏检表；②旋转天花板结论（"四方向里至少一个方向能认对"占多少——这决定 4 向增广训练值不值）；③遮挡 9 条逐条结论；④错例按 根因分层（方向/裁剪/分辨率(box高<40px)/遮挡）的计数表；⑤给主模型的 3 条可执行建议（按预期收益排序）。每个数字注明来自哪个 CSV。
- 验收并回报：errors.csv 行数、旋转可修复上限百分比（整体 + 斜/倒分开）、遮挡 9 条的结论一句话各一条、报告路径。

---

## F2 多帧投票离线实验（输出 `outputs/pkg_multiframe/`）

问题：现行桌面牌是单帧判定（检测标签 + 四方向分类投票），`table_memory` 里虽有跨帧票数锁定（`lock_votes=1.5/lock_share=0.70`），但牌名本身没有跨帧概率融合。要用数据回答：**跨帧概率/投票融合能涨多少分，值不值得实现**。

数据：`outputs/eval_bench/dump/labeled_off-500_-250_0_250_500.jsonl`（59 帧 × 5 个偏移 [-500,-250,0,250,500]ms，每行的 `offset_ms` 字段标偏移；`offset_ms=0` 行与 `labeled.jsonl` 同帧同位置）+ `labels.jsonl` + `labeled.meta.json`。

步骤（写 `outputs/pkg_multiframe/vote.py` 完成）：
1. 以 labels 的每条标注为锚（或用 offset=0 的 dump 行，两者按 45px 配对），在每个偏移的 dump 里找同帧 ≤45px 的行（每个偏移最多一条，找不到记缺失）。把 5 个偏移的 `rot_probs` 各自按方向平均成 34 维单向量（table 行）或直接用 `probs`（hand 行），得到每条标注最多 5 个时间点的概率向量。
2. 逐条实现并对比这些策略（都只改 `tile_pred`，位置不动，因此漏检/误检不变）：
   - V0 单帧（offset=0 的现行 tile 字段）——基线；
   - V1 五帧 34 维概率求平均 → argmax；
   - V2 conf 加权平均（权重 = 该行最终 conf）；
   - V3 牌名多数投票（每个时间点取 argmax 牌名，平票时取 conf 高的）；
   - V4 融合后"低置信不猜"：V1/V2 的 argmax 概率 < 阈值（扫 0.25/0.30/0.40）时改输出"未知"——报告 Top1 与"未知率"两列（未知不计入 Top1 分母，按 score.py 口径）。
3. 每个策略的 preds 写成 jsonl（schema 同 labels + tile_pred/score/method 字段，只含 59 帧配对位置），用 score.py（按"环境与硬性约束"的方式，别覆盖共享报告）评分，把 总 Top1 / orient 分层 / occluded 分层 / 混淆对 Top5 写进 `outputs/pkg_multiframe/report.md`，重点回答：①相对 V0 涨多少（基线 56.8%）；②斜/倒/横分层各涨多少（融合的主要受益者应该是它们）；③V4 的最优阈值与未知率；④偏移 ±0.5s 内位置漂移有多大（每个偏移配对成功率——漂移大说明生产里要按轨迹投票而不是按位置）。
4. 结论一节明确建议：值得/不值得实现进 `table_memory`（那里已有 `votes/reid_votes` 票数结构，说明该在哪个环节加概率融合），以及建议的投票窗口（±0.25s 够不够——可把 5 偏移拆成 {0,±250} 与 {0,±500} 两个子集再跑一次 V1 对比）。
- 验收并回报：各策略 Top1 一览表、最优策略与它的 orient 分层、配对成功率、建议一句话、报告与 CSV 路径。
