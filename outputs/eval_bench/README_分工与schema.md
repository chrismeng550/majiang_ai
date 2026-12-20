# 评测集分工与标注 schema（第 0 步）

两个模型 + 用户人工标注并行，目录所有权分开，互不覆盖：

| 谁 | 负责 | 只写这些目录 |
|---|---|---|
| 闲置模型 | 抽帧清单 + 标注小工具 + 评分脚本（评测集三件套） | `outputs/eval_bench/`（frames/、label_tool/、score.py、report.md、per_class.csv） |
| 主模型（我） | 模板配准原型 + 四角/透视矫正（第 1、2 步），后续接入 `vision_auto` | `outputs/template_lab/`、`mahjong/` |
| 用户 | 按工具标注 300–400 帧 | `outputs/eval_bench/labels.jsonl` |

## 标注 schema（labels.jsonl，一行一张牌，UTF-8）

```json
{"frame":"f0001_0004100ms_rot.jpg","t_ms":4100,"tile":"北风","cx":412,"cy":386,
 "pts":[[365,337],[459,337],[459,436],[365,436]],"zone":"上家","occluded":"部分","orient":"倒"}
```

字段：
- `frame`：`outputs/eval_bench/frames/` 下的文件名；`t_ms`：毫秒时间戳。
- `tile`：34 类之一（1万…9万、1筒…9筒、1条…9条、东风/南风/西风/北风/红中/发财/白板）；看不清写 `"未知"`。
- `cx`,`cy`：牌中心像素坐标（1920×1080 坐标系）。
- `pts`：四角顺时针 [[x,y]×4]，未标四角时为 `null`。
- `zone`：`我手牌/我副露带/上家副露带/对家副露带/下家副露带/中间出牌区/牌墙/区域外`，工具按 (cx,cy) 用 `outputs/region_design/regions.json` 自动填，可手改。
- `occluded`：`无` / `部分`；`orient`：`正` / `横` / `倒` / `斜`。

规则：牌墙/牌背不标；完全被挡住的牌不标；只露一部分的标可见那张并 `occluded=部分`；一张牌一行；空帧不写行。

## 预测 schema（preds.jsonl，评分脚本用）

与 labels 同字段，另加 `tile_pred`（预测牌名）、`score`（置信度，可空）、`method`（如 baseline / template）。评分脚本按同帧中心最近邻配对（距离阈值 0.5 张牌宽）。
