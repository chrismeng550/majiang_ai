# 并行重构 A（LEARN_arch）：`mahjong/learning.py` 纯等价拆分报告

日期：2026-12-28
范围：仅 `mahjong/learning.py` → 门面 + 5 个 `mahjong/learning_*.py` 子模块；新增守卫测试与本报告。
结论：**无行为差异**。全部顶层符号（78 个定义 + 20 个导入可见名 = 98 个）通过门面原样 re-export，对象身份与拆前一致；函数/类源码逐字一致；62 次代表性 API 调用与临时 SQLite 库行级 dump 与拆前完全一致。

## 1. 拆分前后行数

| 文件 | 拆分前 | 拆分后 | 说明 |
| --- | ---: | ---: | --- |
| `mahjong/learning.py` | 2386 | 248 | 纯门面：原始 docstring + 分组 re-export + `__all__`；`FunctionDef`/`ClassDef` 数量 = 0 |
| `mahjong/learning_core.py` | — | 351 | 常量、schema、DB 连接、几何/裁片/描述子纯工具 |
| `mahjong/learning_corrections.py` | — | 968 | 纠错入库/回放、样本覆盖、`TileLearner` |
| `mahjong/learning_marks.py` | — | 138 | 动作标记 CRUD 与事件加载 |
| `mahjong/learning_recognition.py` | — | 552 | 识别事件与手牌快照持久化 |
| `mahjong/learning_annotations.py` | — | 458 | 手动框选标注与 `AnnotationLearner` |
| 合计 | 2386 | 2715 | 增量来自各模块独立 docstring、最小导入块与门面 re-export 清单；**实现代码逐行照搬，未增删/改写任何逻辑** |

守卫测试：`tests/test_learn_arch_guards.py`（369 行，新建）。

## 2. 模块职责与符号清单（78 个原有顶层定义，零重叠、全覆盖）

### `learning_core.py`（34 个）
职责：常量与 `_SCHEMA`、DB 连接/初始化/版本、几何与裁片描述子、裁剪文件删除与框距计算（公共依赖下沉）。
- 常量：`PROJECT_ROOT`, `DEFAULT_LEARNING_DIR`, `DB_NAME`, `LEARNING_VERSION`, `LEGACY_VERSION`, `EXEMPLAR_SIZE`, `EXEMPLAR_MIN_SCORE`, `EXEMPLAR_MARGIN`, `NON_TILE_SIZE`, `NON_TILE_MIN_SCORE`, `NON_TILE_MIN_SCORE_OTHER`, `NON_TILE_LABEL`, `MOVED_NOTE`, `ANNOTATION_CONTEXTS`, `ANNOTATION_CONTEXT_LABELS`, `ANNOTATION_MIN_SCORE`, `ANNOTATION_MIN_SCORE_OTHER`, `ANNOTATION_MIN_SCORE_NONTILE`, `ANNOTATION_MIN_SCORE_NONTILE_OTHER`, `_SCHEMA`
- 函数：`_now`, `resolve_dir`, `video_key`, `connect`, `_columns`, `init_schema`, `schema_version`, `_parse_box`, `crop_box`, `tile_descriptor`, `appearance_descriptor`, `_save_crop`, `_delete_crop`, `_tile_distance`

> `_delete_crop` 按任务书下沉至 core（供 `delete_correction`/`clear_corrections`/`purge_legacy` 复用）；`_tile_distance` 按任务书「若 annotations 也用则下沉」的约定置于 core，避免 annotations 与 corrections 互相依赖。

### `learning_corrections.py`（16 个）
职责：用户纠错入库、自动识别回放叠加、轨迹级修正查找、样本近邻分类器与样本覆盖、纠正管理/旧版清理、学习库汇总。
- 常量：`_KIND_LABELS`
- 函数：`record_hand_correction`, `record_table_correction`, `_iou`, `_match_table_row`, `apply_corrections_to_auto`, `lookup_track_fix`, `apply_exemplar_overrides`, `mark_non_tile_rows`, `learning_summary`, `list_corrections`, `delete_correction`, `clear_corrections`, `legacy_summary`, `purge_legacy`
- 类：`TileLearner`

### `learning_marks.py`（4 个）
职责：动作标记（出牌/吃/碰/杠/胡）CRUD 与回放事件加载。
- 函数：`add_mark`, `list_marks`, `delete_mark`, `load_mark_events`

### `learning_recognition.py`（17 个）
职责：识别事件与手牌快照持久化（saved_mode 回放数据源）、来源优先级判定、查询/更新/删除/汇总。
- 常量/函数：`_SOURCE_PRIORITY`, `_source_rank`, `save_recognition_event`, `save_recognition_rows`, `list_recognition_events`, `update_recognition_event_player`, `update_recognition_event`, `delete_recognition_events_near`, `delete_recognition_event`, `clear_recognition_events`, `save_hand_snapshot`, `latest_hand_snapshot`, `clear_recognition_data`, `recognition_summary`, `get_recognition_event`, `saved_max_ids`, `saved_near`

> 说明：任务书职责清单把 `_SOURCE_PRIORITY`/`_source_rank` 列在 corrections 下，但拆前仅有 `save_recognition_event` 使用它们；为保持单模块单向依赖（`learning_core ← 4 个子模块`，子模块之间零耦合），实际归 `learning_recognition`，门面身份不变。

### `learning_annotations.py`（7 个）
职责：手动框选标注入库/查询/撤销、兜底特征、`AnnotationLearner` 与标注覆盖。
- 函数：`record_annotation`, `list_annotations`, `delete_annotation`, `annotations_count`, `_default_annotation_embedding`, `apply_annotation_overrides`
- 类：`AnnotationLearner`

### `learning.py`（门面，248 行）
仅 `from .learning_xxx import (...)` + `__all__`（98 个名字）；保留原模块 docstring 并追加拆分说明，不含任何 `def`/`class`。对外导入路径 `mahjong.learning.<name>` 完全不变（`live_server.py`、`table_regions.py`、`diagnostics.py`、既有测试使用的 `learning.closing` 等导入符号均已覆盖）。

## 3. 依赖图（单向无环）

```
learning_core.py  (仅 stdlib + numpy + 可选 cv2)
   ▲       ▲        ▲        ▲
   │       │        │        │
learning_corrections / learning_marks / learning_recognition / learning_annotations
   ▲       ▲        ▲        ▲
   └───────┴────────┴────────┘
          learning.py  (纯门面 re-export 98 个名字)
```

- 子模块之间无 import，无顶层 `from .learning import`，无反向依赖。
- 局部 `from .rules import get_tile_spec`、`from .events import Event`、`from .rules import validate_event_errors` 与原文件保持原位、逐字未改。

## 4. 守卫与等价性证据

`tests/test_learn_arch_guards.py`：4 个测试全部通过。

1. **符号全覆盖与身份守卫**：`git show HEAD:mahjong/learning.py` 取拆前源码，AST 收集 78 个顶层函数/类/常量；动态加载拆前模块取 98 个顶层可见名。逐一断言门面具备全部名字；函数/类与拥有它的子模块 `is` 一致；所有 `mahjong` 函数/类的 `inspect.getsource` 与拆前逐字一致；导入模块 `is` 一致，常量值一致（`PROJECT_ROOT`/`DEFAULT_LEARNING_DIR` 校验推导关系）。
2. **门面无实现体**：AST 遍历 `FunctionDef`/`AsyncFunctionDef`/`ClassDef` 数为 0，顶层仅 `ImportFrom`/`__all__`/docstring。
3. **无反向导入与无环**：所有子模块 AST 无 `from .learning import`；子模块间依赖集合 ⊆ `{learning_core}`。
4. **拆前 vs 拆后实测等价**：在系统临时目录加载拆前源码为 `mahjong._learning_arch_bak`，两套独立临时 `learning_dir`（不碰用户 `data/learning`），执行相同输入序列的 **62 次代表性 API 调用**，覆盖 `init_schema`/`schema_version`/`record_hand_correction`/`record_table_correction`/`apply_corrections_to_auto`/`lookup_track_fix`/`TileLearner`/`apply_exemplar_overrides`/`mark_non_tile_rows`/`add_mark`/`list_marks`/`delete_mark`/`load_mark_events`/`save_recognition_event`/`save_recognition_rows`/`list_recognition_events`/更新与删除事件/手牌快照/`learning_summary`/`record_annotation`/`list_annotations`/`AnnotationLearner`/`apply_annotation_overrides`/`legacy_summary`/`purge_legacy` 等；对时间戳、裁剪文件名 uuid、备份时间戳与临时目录做归一化后，返回值逐项相等；两张临时 SQLite 库的表结构、索引与全部行内容行级 dump 完全相等。

**行为差异：无。**

## 5. 回归测试

命令与结果（Python：`.venv/Scripts/python.exe -X utf8`）：

```bash
.venv/Scripts/python.exe -X utf8 -m pytest -q \
  tests/test_learn_arch_guards.py tests/test_learning.py \
  tests/test_saved_mode.py tests/test_project.py
# 36 passed
```

附加跨模块副作用验证：

```bash
.venv/Scripts/python.exe -X utf8 -m pytest -q \
  tests/test_learn_arch_guards.py tests/test_learning.py tests/test_saved_mode.py \
  tests/test_project.py tests/test_rt_arch_records.py tests/test_rt_arch_sync.py \
  tests/test_strict_lock_v2.py tests/test_river_live_preset.py
# 72 passed
```

> 期间曾观察到 `test_saved_mode.py::test_auto_worker_hybrid_keeps_running_and_resumes_realtime` 一次时序敏感失败（1.6s sleep 窗口，多任务并行 CPU 竞争所致），单独复测及完整重跑均通过；与本次纯搬运重构无因果关系。

## 6. 后续定位/扩展速查表

| 要改什么 | 打开哪个文件 |
| --- | --- |
| 阈值、版本号、建表语句/迁移、DB 路径解析 | `mahjong/learning_core.py` |
| 牌面裁剪、颜色/梯度描述子、裁剪图删除、框距 | `mahjong/learning_core.py` |
| 整手/桌面纠正入库、时间窗回放、轨迹级修正查找 | `mahjong/learning_corrections.py` |
| 样本近邻分类器 `TileLearner`、样本覆盖、误检负样本标记 | `mahjong/learning_corrections.py` |
| 纠正记录查看/撤销/清空、旧版 v1 隔离与清理、学习库汇总 | `mahjong/learning_corrections.py` |
| 动作标记 CRUD、学习标记转 Event | `mahjong/learning_marks.py` |
| 识别事件/手牌快照读写、saved_mode 截止线与附近判定 | `mahjong/learning_recognition.py` |
| 手动框选标注、兜底特征、`AnnotationLearner`、标注覆盖 | `mahjong/learning_annotations.py` |
| 新增/调整对外导出符号 | `mahjong/learning.py`（仅 `import` 与 `__all__`） |
| 校验拆分层等价性与依赖方向 | `tests/test_learn_arch_guards.py` |

遗留风险：**无**。未修改任何边界外文件，未执行 git 写操作、ONNX 加载、视频解码或 1x/锁目录相关操作。
