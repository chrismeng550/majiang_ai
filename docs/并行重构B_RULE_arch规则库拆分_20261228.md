# 并行重构 B（RULE_arch）：`mahjong/rule_db.py` 等价拆分报告（2026-12-28）

## 1. 结论与硬边界遵守情况

- **结论**：纯等价拆分完成，**无任何行为差异**。拆前 1898 行单文件拆为 3 个单一职责子模块 + 1 个 107 行纯门面；62 个顶层符号（50 个函数 + 12 个常量）逐一 re-export，函数/常量源码文本与 `HEAD` 版逐字一致，对象身份一致。
- 仅新建/修改允许范围内的 6 个文件：`mahjong/rule_db_schema.py`、`mahjong/rule_db_query.py`、`mahjong/rule_db_cli.py`、`mahjong/rule_db.py`（门面）、`tests/test_rule_arch_guards.py`、本报告。
- 未修改其他现有文件，未执行任何 git 写操作，未加载 ONNX/解码视频/跑 1x/占用 `outputs/pkg_live/_cpu_slot/MAIN.lock`，未覆写仓库真实 `data/rules/mahjong_rules.db`；拆前源码仅由 `git show HEAD:mahjong/rule_db.py` 读到系统临时目录，所有对照均使用系统临时 sqlite 文件。

## 2. 拆分前后行数

| 文件 | 拆前行数 | 拆后行数 | 说明 |
| --- | ---: | ---: | --- |
| `mahjong/rule_db.py` | 1898 | 107 | 纯门面：仅 re-export，无 `def` / `class` 定义；保留 `if __name__ == "__main__": sys.exit(main())` |
| `mahjong/rule_db_schema.py` | — | 716 | 常量、DDL、种子校验与建库 |
| `mahjong/rule_db_query.py` | — | 771 | 查询、检索、统计、上下文、运行配置导出、练习出题 |
| `mahjong/rule_db_cli.py` | — | 437 | CLI 输出辅助、`cmd_*`、参数解析与 `main` |
| `tests/test_rule_arch_guards.py` | — | 256 | 守卫与等价性测试（7 项） |

## 3. 模块职责与符号清单

### 3.1 `mahjong/rule_db_schema.py`（20 个定义：12 常量 + 8 函数）
- 职责：模块级路径/标签常量、17 张表的 `SCHEMA_STATEMENTS` DDL、`_TABLE_NAMES` 清表顺序、连接与建表、种子 JSON 校验/发现/写入、`build_db` 重建；另承载被 `build_db` 与 `stats` 共用的 `_stats_with_conn`（公共依赖下沉，避免子模块间循环导入）。
- 常量：`PROJECT_ROOT`, `DEFAULT_SEED_DIR`, `DEFAULT_SEED_PATH`, `DEFAULT_DB_PATH`, `SEED_SCHEMA`, `FLOWER_TILES`, `RULE_CATEGORY_LABELS`, `STATUS_LABELS`, `SOURCE_KIND_LABELS`, `PRACTICE_KIND_LABELS`, `SCHEMA_STATEMENTS`, `_TABLE_NAMES`
- 函数：`connect`, `init_schema`, `_json_list`, `validate_seed`, `discover_seed_paths`, `_insert_seed`, `build_db`, `_stats_with_conn`

### 3.2 `mahjong/rule_db_query.py`（22 个函数）
- 职责：规则集/规则条目/番种/差异/计分模型/核实问答/待确认问题/练习题查询，全文检索，统计与完整上下文，运行配置导出与随机练习出题。
- 函数：`list_rule_sets`, `get_rule_set`, `get_active_rule_set`, `select_rule_set`, `_source_map`, `list_sources`, `list_rule_items`, `get_rule_item`, `list_variants`, `list_fan_types`, `get_fan`, `list_scoring_models`, `list_verification_questions`, `list_open_questions`, `list_practice_items`, `search_rules`, `stats`, `rule_context`, `_pick_variant`, `export_runtime_config`, `_fan_cards`, `practice_quiz`
- 同时 re-export 依赖的 schema 常量/辅助与 `build_db` 供 CLI 使用（保持依赖单向）。

### 3.3 `mahjong/rule_db_cli.py`（20 个函数）
- 职责：JSON/标签/番值输出辅助、15 个 `cmd_*` 子命令、`build_parser`、`main`。
- 函数：`_print_json`, `_status_label`, `_format_fan_value`, `cmd_build`, `cmd_list`, `cmd_show`, `cmd_rules`, `cmd_fans`, `cmd_variants`, `cmd_questions`, `cmd_gaps`, `cmd_search`, `cmd_select`, `cmd_active`, `cmd_export_config`, `cmd_context`, `cmd_quiz`, `cmd_stats`, `build_parser`, `main`

### 3.4 `mahjong/rule_db.py`（门面，0 个定义）
- 仅 `from .rule_db_cli / .rule_db_query / .rule_db_schema import (...)`，覆盖全部 62 个拆前顶层符号（含 `_TABLE_NAMES`, `_json_list`, `_source_map`, `_stats_with_conn`, `_insert_seed`, `_pick_variant`, `_fan_cards`, `_print_json`, `_status_label`, `_format_fan_value` 等全部私有符号）与 `if __name__ == "__main__": sys.exit(main())`；保留原模块文档字符串并追加拆分说明。

## 4. 依赖方向（单向无环）

```
rule_db_schema.py  ←  rule_db_query.py  ←  rule_db_cli.py  ←  rule_db.py（门面）
   （常量/DDL/建库）     （查询/导出/练习）    （CLI）            （re-export 全部符号）
```
- `rule_db_schema` 仅依赖标准库；
- `rule_db_query` → `rule_db_schema` + `mahjong.events` / `mahjong.rules` / `mahjong.tiles`；
- `rule_db_cli` → `rule_db_query`；
- 三个子模块顶层均无 `from .rule_db import` 或任何反向导入 `rule_db.py`；无循环 import。

## 5. 等价性证据

守卫测试 `tests/test_rule_arch_guards.py`（7 passed）：

1. **源码逐字一致**：用 AST 抽取 `git show HEAD:mahjong/rule_db.py` 的 62 个顶层符号与函数/常量源码文本，逐一与三个子模块中对应定义比对，**0 处差异**（函数签名、默认值、SQL、异常文本、注释原样搬运）。
2. **符号覆盖与对象身份**：门面对 62 个符号全部具备属性，且 `getattr(rule_db, n) is getattr(owner_module, n)` 全部成立；门面 AST 中 `FunctionDef` / `AsyncFunctionDef` / `ClassDef` 数量为 0。
3. **无反向依赖**：三个子模块 AST 顶层Import 均不含 `rule_db`。
4. **CLI 用法一致性**：`rule_db.build_parser().format_usage()` 与 `format_help()` 与拆前 bak 模块逐字一致，15 个子命令集合一致；15 条代表性 CLI 子命令在独立临时 DB 上退出码与 stdout（归一化临时 db 路径后）逐字一致；实跑 `python -m mahjong.rule_db --help / build / stats / list` 正常。
5. **API 与 sqlite dump 等价**：`git show HEAD:mahjong/rule_db.py` 动态加载到系统临时目录为 `mahjong._rule_db_bak`（两份独立临时 DB，跑完删除）：
   - `init_schema` 后 `iterdump()` 逐行一致；
   - `validate_seed`（全部 2 个种子）、`build_db`（`seed_paths` 双种子合并）、`stats`、`list_rule_sets`、`get_rule_set`、`get_active_rule_set`、`list_sources`、`list_rule_items`、`get_rule_item`、`list_variants`、`list_fan_types`、`get_fan`、`list_scoring_models`、`list_verification_questions`、`list_open_questions`、`list_practice_items`、`search_rules`、`rule_context`、`export_runtime_config`（默认 + 变体覆盖/计分模型）、`practice_quiz`（固定 seed）返回值逐位一致；
   - 4 类 `ValueError` 异常文本一致；
   - 建库后两张 sqlite 数据库 `iterdump()` 导出逐行一致。

## 6. 回归测试结果

实际命令：

```bash
.venv/Scripts/python.exe -X utf8 -m pytest -q \
  tests/test_rule_arch_guards.py tests/test_rule_db.py tests/test_project.py
```

结果：**38 passed**（`test_rule_arch_guards.py` 7 + `test_rule_db.py` 27 + `test_project.py` 4）。

加跑推荐项：

```bash
.venv/Scripts/python.exe -X utf8 -m pytest -q \
  tests/test_rule_arch_guards.py tests/test_rule_db.py tests/test_project.py tests/test_rt_arch_records.py
```

结果：**45 passed**（含 `test_rt_arch_records.py` 7 项），无跨模块副作用。

> 备注：并行期间曾单独跑 `tests/test_learning.py`，其中 2 项失败源于另一模型正在重构 `mahjong/learning.py` 时门面缺少 `closing`（`tests/test_learning.py:637`），与本任务文件边界无关；另有 1 次 `test_all_python_files_compile` 遇到并发进程写 `__pycache__` 的瞬时 `PermissionError [WinError 5]`，上述指定回归集重跑已全部通过。

## 7. 行为差异

**无**（逻辑、签名、默认值、SQL、异常文本、CLI 参数与输出、数据库内容全部等价）。

## 8. 后续定位 / 扩展速查表

| 要改什么 | 改哪个文件 |
| --- | --- |
| 新增/修改表结构、字段、DDL、清表顺序 | `mahjong/rule_db_schema.py` |
| 路径常量、分类/状态/来源/练习标签字典 | `mahjong/rule_db_schema.py` |
| 种子 JSON 校验、种子发现、写入与 `build_db` | `mahjong/rule_db_schema.py` |
| 查询过滤、全文检索、统计口径、上下文组装 | `mahjong/rule_db_query.py` |
| 导出运行配置、变体选择、练习抽题/番种卡片 | `mahjong/rule_db_query.py` |
| CLI 子命令、参数与帮助文本、终端输出格式 | `mahjong/rule_db_cli.py` |
| 新增顶层公开/私有符号 | 在对应 `rule_db_*.py` 定义后，同步加入 `mahjong/rule_db.py` re-export 列表，并更新 `tests/test_rule_arch_guards.py` 的符号覆盖断言 |
| 排查 `python -m mahjong.rule_db` 入口行为 | `mahjong/rule_db.py`（`__main__`）+ `mahjong/rule_db_cli.py`（`main`） |
