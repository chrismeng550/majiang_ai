# 重构任务 A（LEARN_arch）：等价拆分 `mahjong/learning.py`（2386 行）

> 项目根：`D:\ai\majiang_ai`；Python：`.venv\Scripts\python.exe -X utf8`。
> 本任务属于**纯等价重构**：目标是把臃肿的 `learning.py` 拆成企业级单一职责模块，便于以后定位问题与扩展功能；**严禁改变任何现阶段逻辑、输出、异常、副作用或导入路径**。

## 0. 硬边界（违反即视为失败）
1. **只允许新建/修改以下文件**：
   - 新建 `mahjong/learning_core.py`、`mahjong/learning_corrections.py`、`mahjong/learning_marks.py`、`mahjong/learning_recognition.py`、`mahjong/learning_annotations.py`（如需更细粒度可再新建 `mahjong/learning_*.py`，但不得改动边界外文件）；
   - 修改 `mahjong/learning.py` **仅作为门面（Facade）**：所有顶层符号 re-export，**不得留下任何函数体/类体实现**；
   - 新建 `tests/test_learn_arch_guards.py`（守卫与等价性测试）；
   - 新建报告 `docs/并行重构A_LEARN_arch学习库拆分_20261228.md`。
2. **严禁修改任何其他现有文件**：特别是 `mahjong/live_server.py`、`mahjong/table_memory.py`、`mahjong/live_routes.py`、`mahjong/river_live_preset.py`、`app.py`、任何已有 `tests/*.py`、`.gitignore`、`README.md`。另一个模型正在同时拆 `mahjong/rule_db.py`，协调者正在同时拆 `mahjong/live_routes.py`，**文件边界零重叠**。
3. **严禁 git 写操作**（不 commit / add / stash / checkout / restore）；严禁加载 ONNX、解码视频、跑 1x ABBA 或占用 `outputs/pkg_live/_cpu_slot/MAIN.lock`。
4. 拆前/拆后等价性对照使用的旧版备份只能从 `git show HEAD:mahjong/learning.py` 读到系统临时目录，**不要写入仓库、不要提交备份文件**。

## 1. 模块职责划分（依赖单向无环）

```
learning_core.py  ←  learning_corrections.py / learning_marks.py / learning_recognition.py / learning_annotations.py
                  ←  learning.py（门面 re-export 全部符号）
```

- **`learning_core.py`**：常量与 schema、DB 连接/初始化、几何与裁片纯工具。
  - 常量：`PROJECT_ROOT`, `DEFAULT_LEARNING_DIR`, `DB_NAME`, `LEARNING_VERSION`, `LEGACY_VERSION`, `EXEMPLAR_SIZE`, `EXEMPLAR_MIN_SCORE`, `EXEMPLAR_MARGIN`, `NON_TILE_SIZE`, `NON_TILE_MIN_SCORE`, `NON_TILE_MIN_SCORE_OTHER`, `NON_TILE_LABEL`, `MOVED_NOTE`, `ANNOTATION_CONTEXTS`, `ANNOTATION_CONTEXT_LABELS`, `ANNOTATION_MIN_SCORE`, `ANNOTATION_MIN_SCORE_OTHER`, `ANNOTATION_MIN_SCORE_NONTILE`, `ANNOTATION_MIN_SCORE_NONTILE_OTHER`, `_SCHEMA`
  - 函数：`_now`, `resolve_dir`, `video_key`, `connect`, `_columns`, `init_schema`, `schema_version`, `_parse_box`, `crop_box`, `tile_descriptor`, `appearance_descriptor`, `_save_crop`, `_delete_crop`
- **`learning_corrections.py`**：用户纠错入库、把纠错应用到自动识别行、样本覆盖与 `TileLearner`。
  - 常量：`_KIND_LABELS`, `_SOURCE_PRIORITY`, `_source_rank`
  - 函数：`record_hand_correction`, `record_table_correction`, `_iou`, `_match_table_row`, `apply_corrections_to_auto`, `lookup_track_fix`, `apply_exemplar_overrides`, `mark_non_tile_rows`, `list_corrections`, `delete_correction`, `clear_corrections`, `legacy_summary`, `purge_legacy`, `learning_summary`, `_tile_distance`（若 `learning_annotations` 也用，把它放 `learning_core` 避免反向依赖）
  - 类：`TileLearner`
- **`learning_marks.py`**：人工标记 CRUD 与事件加载。
  - 函数：`add_mark`, `list_marks`, `delete_mark`, `load_mark_events`
- **`learning_recognition.py`**：识别事件与手牌快照持久化（saved_mode 回放数据源）。
  - 函数：`save_recognition_event`, `save_recognition_rows`, `list_recognition_events`, `update_recognition_event_player`, `update_recognition_event`, `delete_recognition_events_near`, `delete_recognition_event`, `clear_recognition_events`, `save_hand_snapshot`, `latest_hand_snapshot`, `clear_recognition_data`, `recognition_summary`, `get_recognition_event`, `saved_max_ids`, `saved_near`
- **`learning_annotations.py`**：标注入库/查询与 `AnnotationLearner` / 标注覆盖。
  - 函数：`record_annotation`, `list_annotations`, `delete_annotation`, `annotations_count`, `_default_annotation_embedding`, `apply_annotation_overrides`
  - 类：`AnnotationLearner`
- **`learning.py`（门面）**：只做 `from .learning_xxx import (...)`，把拆前 `learning.py` 中**全部**顶层名字（含所有下划线开头的私有符号与两个类）逐一 re-export；模块 `__doc__` 可更新说明拆分，但**不得有 `def`/`class` 定义**。注意 `mahjong/live_server.py:122/157`、`mahjong/table_regions.py:40`、`mahjong/diagnostics.py:57` 都从 `mahjong.learning` 导入符号，必须逐一保持可用且身份 `is` 一致。

> 若某函数被多个新模块共用，把公共依赖下沉到 `learning_core.py`，**禁止子模块之间循环 import**；所有 `learning_*.py` 顶层 import 不得反向导入 `learning.py`。

## 2. 等价性验收（必须实测并写进报告）
1. **符号全覆盖与身份守卫**（`tests/test_learn_arch_guards.py`）：
   - 用 `git show HEAD:mahjong/learning.py` 取出拆前源码，用 `ast.parse` 收集拆前所有顶层函数/类/常量名；断言新 `mahjong.learning` 对**每一个名字**都有属性，且 `getattr(learning, n) is getattr(owner_module, n)`（函数/类对象身份一致，不是重新定义或包装）。
   - 断言 `mahjong/learning.py` 的 AST 中 `FunctionDef`/`ClassDef` 数量为 0。
   - 断言新模块顶层没有 `from .learning import`。
2. **拆前 vs 拆后行为等价**（在临时 SQLite 学习目录上实跑，不碰用户 `data/learning`）：
   - 动态加载 `git show HEAD:mahjong/learning.py` 到临时文件（系统 temp 目录，跑完删除）作为 `bak` 模块；
   - 对相同输入序列分别调用 `bak` 与 `mahjong.learning` 的：`init_schema` / `schema_version` / `record_hand_correction` / `record_table_correction` / `apply_corrections_to_auto` / `lookup_track_fix` / `add_mark` / `list_marks` / `load_mark_events` / `save_recognition_event` / `list_recognition_events` / `latest_hand_snapshot` / `learning_summary` / `TileLearner` / `AnnotationLearner` 等代表性 API，断言返回值/异常/数据库表内容逐位一致（可用 `sqlite3` dump 两张临时库做字节或行级比对）。
3. **回归测试全过**（至少运行，实际命令写进报告）：
   ```bash
   .venv/Scripts/python.exe -X utf8 -m pytest -q \
     tests/test_learn_arch_guards.py tests/test_learning.py tests/test_saved_mode.py \
     tests/test_project.py
   ```
   另建议加跑：`tests/test_rt_arch_records.py`、`tests/test_rt_arch_sync.py`、`tests/test_strict_lock_v2.py`、`tests/test_river_live_preset.py` 验证无跨模块副作用。

## 3. 报告要求（`docs/并行重构A_LEARN_arch学习库拆分_20261228.md`）
写清：拆分前后行数、每个新模块的职责与包含符号清单、依赖方向、守卫测试结果、行为等价对照结果、回归测试通过数、有无任何行为差异（必须为「无」），以及后续定位/扩展该层时该改哪个文件的速查表。

## 4. 交付纪律
- 不要改变任何函数签名、默认值、SQL 语句、异常文本、返回值结构；**只搬代码，不重写逻辑**，连注释一并搬走更好定位。
- 完成后用简短结论回报：新建文件列表、各模块行数、回归测试通过数、等价性结论、遗留风险（应为无或如实说明）。
