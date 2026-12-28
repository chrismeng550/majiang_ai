# -*- coding: utf-8 -*-
"""麻将规则知识库（SQLite）。

本模块把“麻将玩法规则”做成可查询、可选择、可导出、可练习的数据库系统：

1. 建库：从 ``config/rules/`` 下全部种子（如 ``hainan_mahjong_v1.json``、
   ``qiqihar_mahjong_v1.json``）生成 ``data/rules/mahjong_rules.db``
   （SQLite，标准库，无需额外依赖），多玩法同库、按 ``rule_set_id`` 隔离；
2. 查询：规则条目、番种表、计分模型、地域差异、来源、核实问答、待确认问题；
3. 选择玩法：``app_settings`` 保存当前选中的规则集，支持以后扩展其他麻将玩法；
4. 导出运行配置：把规则集导出为现有 :mod:`mahjong.rules` 可加载的配置字典
   （结构通过 ``validate_rules_config`` 校验），供状态机 / 后续规则引擎使用；
5. 练习：按种子中的练习题与番种卡片生成随机抽题，供命令行自测。

命令行入口::

    python -m mahjong.rule_db build                      # 加载 config/rules/ 下全部种子
    python -m mahjong.rule_db list
    python -m mahjong.rule_db show qiqihar_mahjong
    python -m mahjong.rule_db rules --rule-set hainan_mahjong --category scoring
    python -m mahjong.rule_db fans --rule-set qiqihar_mahjong -v
    python -m mahjong.rule_db gaps --rule-set qiqihar_mahjong
    python -m mahjong.rule_db search 宝牌 --rule-set qiqihar_mahjong
    python -m mahjong.rule_db select qiqihar_mahjong
    python -m mahjong.rule_db export-config --rule-set qiqihar_mahjong --out config/qiqihar_rules_researched.json
    python -m mahjong.rule_db quiz --rule-set qiqihar_mahjong --n 5 --show-answers

等价重构说明：本文件仅为门面（Facade），全部顶层符号由以下子模块 re-export：
``rule_db_schema``（常量/DDL/建库）、``rule_db_query``（查询/导出/练习）、
``rule_db_cli``（命令行）。依赖单向无环，不含任何函数实现体。
"""
from __future__ import annotations

import sys

from .rule_db_cli import (
    _format_fan_value,
    _print_json,
    _status_label,
    build_parser,
    cmd_active,
    cmd_build,
    cmd_context,
    cmd_export_config,
    cmd_fans,
    cmd_gaps,
    cmd_list,
    cmd_quiz,
    cmd_questions,
    cmd_rules,
    cmd_search,
    cmd_select,
    cmd_show,
    cmd_stats,
    cmd_variants,
    main,
)
from .rule_db_query import (
    _fan_cards,
    _pick_variant,
    _source_map,
    export_runtime_config,
    get_active_rule_set,
    get_fan,
    get_rule_item,
    get_rule_set,
    list_fan_types,
    list_open_questions,
    list_practice_items,
    list_rule_items,
    list_rule_sets,
    list_scoring_models,
    list_sources,
    list_variants,
    list_verification_questions,
    practice_quiz,
    rule_context,
    search_rules,
    select_rule_set,
    stats,
)
from .rule_db_schema import (
    _TABLE_NAMES,
    _insert_seed,
    _json_list,
    _stats_with_conn,
    DEFAULT_DB_PATH,
    DEFAULT_SEED_DIR,
    DEFAULT_SEED_PATH,
    FLOWER_TILES,
    PRACTICE_KIND_LABELS,
    PROJECT_ROOT,
    RULE_CATEGORY_LABELS,
    SCHEMA_STATEMENTS,
    SEED_SCHEMA,
    SOURCE_KIND_LABELS,
    STATUS_LABELS,
    build_db,
    connect,
    discover_seed_paths,
    init_schema,
    validate_seed,
)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
