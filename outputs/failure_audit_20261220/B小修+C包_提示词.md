# B 包小修 + C 包 提示词（直接复制给闲置模型）

## 一、B 包小修（只改 `confusion_pairs.md` 的分类表 case_id 列）

> 工作目录 `D:/AI-Projects/mahjong_ai_v1`。只读 `data/learning/corrections.db`（`mode=ro` + `query_only=ON`），**不要写库**，不要改 `mahjong/`、`app.py`、`config/`，不要训练模型。
> `outputs/pkg_corrections/annotations_dedup.csv` 的 36 组合并结果保持不变，不要重算、不要重出。
> 只修 `outputs/pkg_corrections/confusion_pairs.md` 的「手牌类 / 桌面类 / 误检类」三张分类表的 `case_id` 列：每行的 `case_id` 只能列**属于该类别**的案例（手牌=hand+hand_tile，桌面=table，误检=table_hide），次数列不动，总表不动。
> 已知要改的两处：手牌类「南风→西风 2」应为 `C002;C022`（去掉 C025）；桌面类「南风→西风 1」应为 `C025`（去掉 C002;C022）。其余行请按同一规则逐行自查。
> 完成后回报：改了哪几行、改前→改后、三张分类表各自的次数合计是否与总表一致。

## 二、C 包（失败案例时间轴 HTML）

> 工作目录 `D:/AI-Projects/mahjong_ai_v1`。**只读** `outputs/failure_audit_20261220/识别失败片段记录.csv` 和 `outputs/failure_audit_20261220/screenshots/`，不要修改这些文件，不要改 `mahjong/`、`app.py`、`config/`，不要训练模型、不要联网。
> 任务：生成单文件静态页 `outputs/pkg_timeline/index.html`，把 CSV 的 29 行内联成 JSON（字段名保持中文原样，不要增删或编造字段），按 `时间戳_毫秒` 升序排成时间轴。
> 页面要求：
> 1. 顶部筛选：「失败类别」多选（取 CSV 里出现的全部类别）；「遮挡」「轻微碰撞」「旋转」三个开关，打开时只显示该列为「是」的记录；另显示当前命中条数 / 29。
> 2. 每条卡片显示：序号、毫秒时间戳（并附秒，如 43340 ms / 43.340 s）、失败类别、识别输出、真实牌名 / 真实玩家 / 真实动作、四项姿态标志（轻微碰撞/遮挡/旋转/头部晃动）、错误现象、备注、截图缩略图。
> 3. 截图用相对路径 `../failure_audit_20261220/screenshots/<截图文件去掉 screenshots/ 前缀后的文件名>`，点击缩略图弹层放大（ESC 或点击遮罩关闭）。
> 4. 中文界面、浅色主题、响应式；不引入 CDN、外部字体或任何联网资源。
> 验收并回报：生成的卡片数（应为 29）、每张截图是否加载成功（29/29）、随便举 2 个筛选组合的命中条数、是否出现 404 或控制台报错。
