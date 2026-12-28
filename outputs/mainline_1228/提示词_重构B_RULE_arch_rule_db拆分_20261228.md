# 重构任务 B（RULE_arch）：等价拆分 `mahjong/rule_db.py`（1898 行）

> 项目根：`D:\ai\majiang_ai`；Python：`.venv\Scripts\python.exe -X utf8`。
> 本任务属于**纯等价重构**：把臃肿的 `rule_db.py` 拆成企业级单一职责模块，便于以后定位规则库问题与扩展功能；**严禁改变任何现阶段逻辑、输出、异常、CLI 参数或导入路径**。

## 0. 硬边界（违反即视为失败）
1. **只允许新建/修改以下文件**：
   - 新建 `mahjong/rule_db_schema.py`、`mahjong/rule_db_query.py`、`mahjong/rule_db_cli.py`（如需更细粒度可再新建 `mahjong/rule_db_*.py`）；
   - 修改 `mahjong/rule_db.py` **仅作为门面（Facade）**：所有顶层符号 re-export，**不得留下任何函数体实现**；
   - 新建 `tests/test_rule_arch_guards.py`（守卫与等价性测试）；
   - 新建报告 `docs/并行重构B_RULE_arch规则库拆分_20261228.md`。
2. **严禁修改任何其他现有文件**：特别是 `mahjong/live_server.py`、`mahjong/learning.py`、`mahjong/live_routes.py`、`mahjong/river_live_preset.py`、`app.py`、任何已有 `tests/*.py`、`.gitignore`、`README.md`。另一个模型正在同时拆 `mahjong/learning.py`，协调者正在同时拆 `mahjong/live_routes.py`，**文件边界零重叠**。
3. **严禁 git 写操作**（不 commit / add / stash / checkout / restore）；严禁加载 ONNX、解码视频、跑 1x ABBA 或占用 `outputs/pkg_live/_cpu_slot/MAIN.lock`。
4. 拆前/拆后等价性对照使用的旧版备份只能从 `git show HEAD:mahjong/rule_db.py` 读到系统临时目录，**不要写入仓库、不要提交备份文件**；不要覆写仓库内真实 `data/rules/mahjong_rules.db`，所有测试用临时 sqlite 文件。

## 1. 模块职责划分（依赖单向无环）

```
rule_db_schema.py  ←  rule_db_query.py  ←  rule_db_cli.py  ←  rule_db.py（门面 re-export 全部符号）
```

- **`rule_db_schema.py`**：常量、DDL、种子校验与建库。
  - 常量：`PROJECT_ROOT`, `DEFAULT_SEED_DIR`, `DEFAULT_SEED_PATH`, `DEFAULT_DB_PATH`, `SEED_SCHEMA`, `FLOWER_TILES`, `RULE_CATEGORY_LABELS`, `STATUS_LABELS`, `SOURCE_KIND_LABELS`, `PRACTICE_KIND_LABELS`, `_TABLE_NAMES`（以及文件中 82–282 行 DDL / 常量字典等全部模块级常量）
  - 函数：`connect`, `init_schema`, `_json_list`, `validate_seed`, `discover_seed_paths`, `_insert_seed`, `build_db`
- **`rule_db_query.py`**：规则库查询、检索、统计、上下文、运行时配置导出与练习出题。
  - 函数：`list_rule_sets`, `get_rule_set`, `get_active_rule_set`, `select_rule_set`, `_source_map`, `list_sources`, `list_rule_items`, `get_rule_item`, `list_variants`, `list_fan_types`, `get_fan`, `list_scoring_models`, `list_verification_questions`, `list_open_questions`, `list_practice_items`, `search_rules`, `_stats_with_conn`, `stats`, `rule_context`, `_pick_variant`, `export_runtime_config`, `_fan_cards`, `practice_quiz`
- **`rule_db_cli.py`**：命令行输出辅助、`cmd_*` 子命令、`build_parser` 与 `main`（保持 `python -m mahjong.rule_db ...` 全部参数与输出完全一致）。
  - 函数：`_print_json`, `_status_label`, `_format_fan_value`, `cmd_build`, `cmd_list`, `cmd_show`, `cmd_rules`, `cmd_fans`, `cmd_variants`, `cmd_questions`, `cmd_gaps`, `cmd_search`, `cmd_select`, `cmd_active`, `cmd_export_config`, `cmd_context`, `cmd_quiz`, `cmd_stats`, `build_parser`, `main`
- **`rule_db.py`（门面）**：只做 `from .rule_db_xxx import (...)`，把拆前 `rule_db.py` 中**全部**顶层名字（含所有下划线开头的私有符号与常量）逐一 re-export；模块 `__doc__` 可更新说明拆分，但**不得有 `def` 定义**。

> 若某函数被多个新模块共用（如 `_json_list` / `_source_map`），把公共依赖下沉到 `rule_db_schema.py`，**禁止子模块之间循环 import**；所有 `rule_db_*.py` 顶层 import 不得反向导入 `rule_db.py`。注意 `rule_db.py` 原尾部的 `if __name__ == "__main__": main()` 入口必须保留等价行为，或由门面导入 `main` 后调用。

## 2. 等价性验收（必须实测并写进报告）
1. **符号全覆盖与身份守卫**（`tests/test_rule_arch_guards.py`）：
   - 用 `git show HEAD:mahjong/rule_db.py` 取出拆前源码，`ast.parse` 收集拆前**全部**顶层函数/常量名；断言新 `mahjong.rule_db` 对每一个名字都有属性，且 `getattr(rule_db, n) is getattr(owner_module, n)`（函数对象身份一致，不是重新定义或包装）。
   - 断言 `mahjong/rule_db.py` 的 AST 中 `FunctionDef` 数量为 0。
   - 断言新模块顶层没有 `from .rule_db import`。
   - 断言 `build_parser()` 的 `format_usage()` 与拆前逐字一致（可在临时文件加载旧版模块比对）。
2. **拆前 vs 拆后行为等价**（在临时 sqlite 文件 + 原种子目录上实跑，不碰仓库真实 DB）：
   - 动态加载 `git show HEAD:mahjong/rule_db.py` 到系统临时目录作为 `bak` 模块（跑完删除临时文件）；
   - 对 `bak` 与新 `rule_db` 分别用**独立临时 db 路径**调用 `init_schema` / `build_db` / `stats` / `list_rule_sets` / `get_rule_set` / `list_rule_items` / `search_rules` / `rule_context` / `export_runtime_config` / `practice_quiz` / `validate_seed`，断言返回值逐位一致，且两张临时 sqlite 数据库用 `iterdump()` 导出逐行一致。
3. **回归测试全过**（至少运行，实际命令写进报告）：
   ```bash
   .venv/Scripts/python.exe -X utf8 -m pytest -q \
     tests/test_rule_arch_guards.py tests/test_rule_db.py tests/test_project.py
   ```
   另建议加跑：`tests/test_learning.py`、`tests/test_rt_arch_records.py` 验证无跨模块副作用。

## 3. 报告要求（`docs/并行重构B_RULE_arch规则库拆分_20261228.md`）
写清：拆分前后行数、每个新模块的职责与包含符号清单、依赖方向、守卫测试结果、行为等价对照结果（含 sqlite dump 比对）、CLI 用法一致性、回归测试通过数、有无任何行为差异（必须为「无」），以及后续定位/扩展该层时该改哪个文件的速查表。

## 4. 交付纪律
- 不要改变任何函数签名、默认值、SQL 语句、异常文本、输出格式或 CLI 参数；**只搬代码，不重写逻辑**，连注释一并搬走更好定位。
- 完成后用简短结论回报：新建文件列表、各模块行数、回归测试通过数、等价性结论、遗留风险（应为无或如实说明）。
