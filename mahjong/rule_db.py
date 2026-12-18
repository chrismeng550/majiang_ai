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
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .events import ACTIONS, PLAYERS
from .rules import validate_rules_config
from .tiles import TILE_SETS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEED_DIR = PROJECT_ROOT / "config" / "rules"
DEFAULT_SEED_PATH = PROJECT_ROOT / "config" / "rules" / "hainan_mahjong_v1.json"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "rules" / "mahjong_rules.db"
SEED_SCHEMA = "mahjong_rule_db_seed/v1"

FLOWER_TILES = ("春", "夏", "秋", "冬", "梅", "兰", "竹", "菊")

RULE_CATEGORY_LABELS = {
    "setup": "牌局准备",
    "turn": "行牌流程",
    "action": "鸣牌与操作",
    "win": "胡牌条件",
    "scoring": "计分结算",
    "special": "特殊规则",
    "fan": "番种",
}

STATUS_LABELS = {
    "confirmed": "已确认（用户资料+多源一致）",
    "variant": "存在地域/平台差异（已取默认）",
    "pending": "待确认",
    "researched": "资料已整理，待视频确认",
    "answered": "已答",
    "partial": "部分已答（存在差异）",
    "open": "待确认",
}

SOURCE_KIND_LABELS = {
    "user_provided": "用户提供",
    "encyclopedia": "百科",
    "platform_rule": "平台规则",
    "competition_rule": "赛事规则",
    "media": "媒体",
    "guide_site": "攻略站",
    "app_store": "应用商店",
    "doc": "文档",
}

PRACTICE_KIND_LABELS = {
    "rule": "规则",
    "fan": "番种",
    "fan_card": "番种卡",
    "scenario": "情景题",
    "scoring": "计分",
    "variant": "差异",
}


# ---------------------------------------------------------------------------
# 数据库结构
# ---------------------------------------------------------------------------

SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS rule_sets (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        family TEXT,
        region TEXT,
        version TEXT,
        status TEXT,
        status_label TEXT,
        players INTEGER,
        tile_count_default INTEGER,
        summary TEXT,
        notes TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sources (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        url TEXT,
        publisher TEXT,
        kind TEXT,
        reliability TEXT,
        accessed_at TEXT,
        notes TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS rule_items (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        rule_set_id TEXT NOT NULL REFERENCES rule_sets(id) ON DELETE CASCADE,
        category TEXT NOT NULL,
        key TEXT NOT NULL,
        title TEXT NOT NULL,
        value TEXT,
        status TEXT,
        detail TEXT,
        config_field TEXT,
        UNIQUE (rule_set_id, key)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS rule_item_sources (
        rule_item_id INTEGER NOT NULL REFERENCES rule_items(id) ON DELETE CASCADE,
        source_id TEXT NOT NULL REFERENCES sources(id),
        PRIMARY KEY (rule_item_id, source_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS rule_variants (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        rule_set_id TEXT NOT NULL REFERENCES rule_sets(id) ON DELETE CASCADE,
        rule_key TEXT NOT NULL,
        code TEXT NOT NULL,
        name TEXT NOT NULL,
        value TEXT,
        detail TEXT,
        is_default INTEGER NOT NULL DEFAULT 0,
        UNIQUE (rule_set_id, rule_key, code)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS rule_variant_sources (
        variant_id INTEGER NOT NULL REFERENCES rule_variants(id) ON DELETE CASCADE,
        source_id TEXT NOT NULL REFERENCES sources(id),
        PRIMARY KEY (variant_id, source_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS fan_types (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        rule_set_id TEXT NOT NULL REFERENCES rule_sets(id) ON DELETE CASCADE,
        code TEXT NOT NULL,
        name TEXT NOT NULL,
        aliases TEXT,
        definition TEXT,
        criteria TEXT,
        is_win_requirement INTEGER NOT NULL DEFAULT 0,
        scope TEXT,
        fan_min REAL,
        fan_max REAL,
        fan_default REAL,
        unit TEXT,
        stacking TEXT,
        conflicts TEXT,
        status TEXT,
        notes TEXT,
        UNIQUE (rule_set_id, code)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS fan_sources (
        fan_id INTEGER NOT NULL REFERENCES fan_types(id) ON DELETE CASCADE,
        source_id TEXT NOT NULL REFERENCES sources(id),
        PRIMARY KEY (fan_id, source_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS fan_value_notes (
        fan_id INTEGER NOT NULL REFERENCES fan_types(id) ON DELETE CASCADE,
        source_id TEXT NOT NULL REFERENCES sources(id),
        note TEXT NOT NULL,
        PRIMARY KEY (fan_id, source_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS scoring_models (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        rule_set_id TEXT NOT NULL REFERENCES rule_sets(id) ON DELETE CASCADE,
        code TEXT NOT NULL,
        name TEXT NOT NULL,
        description TEXT,
        formula TEXT,
        status TEXT,
        is_default INTEGER NOT NULL DEFAULT 0,
        UNIQUE (rule_set_id, code)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS scoring_model_sources (
        model_id INTEGER NOT NULL REFERENCES scoring_models(id) ON DELETE CASCADE,
        source_id TEXT NOT NULL REFERENCES sources(id),
        PRIMARY KEY (model_id, source_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS verification_questions (
        id TEXT NOT NULL,
        rule_set_id TEXT NOT NULL REFERENCES rule_sets(id) ON DELETE CASCADE,
        question TEXT NOT NULL,
        status TEXT,
        answer TEXT,
        evidence TEXT,
        config_field TEXT,
        PRIMARY KEY (id, rule_set_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS verification_question_sources (
        question_id TEXT NOT NULL,
        rule_set_id TEXT NOT NULL,
        source_id TEXT NOT NULL REFERENCES sources(id),
        PRIMARY KEY (question_id, rule_set_id, source_id),
        FOREIGN KEY (question_id, rule_set_id)
            REFERENCES verification_questions(id, rule_set_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS open_questions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        rule_set_id TEXT NOT NULL REFERENCES rule_sets(id) ON DELETE CASCADE,
        topic TEXT,
        question TEXT NOT NULL,
        why_it_matters TEXT,
        default_choice TEXT,
        status TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS open_question_sources (
        open_id INTEGER NOT NULL REFERENCES open_questions(id) ON DELETE CASCADE,
        source_id TEXT NOT NULL REFERENCES sources(id),
        PRIMARY KEY (open_id, source_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS practice_items (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        rule_set_id TEXT NOT NULL REFERENCES rule_sets(id) ON DELETE CASCADE,
        kind TEXT,
        question TEXT NOT NULL,
        answer TEXT,
        explanation TEXT,
        rule_refs TEXT,
        difficulty INTEGER
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS app_settings (
        key TEXT PRIMARY KEY,
        value TEXT
    )
    """,
)

_TABLE_NAMES = (
    "practice_items",
    "open_question_sources",
    "open_questions",
    "verification_question_sources",
    "verification_questions",
    "scoring_model_sources",
    "scoring_models",
    "fan_value_notes",
    "fan_sources",
    "fan_types",
    "rule_variant_sources",
    "rule_variants",
    "rule_item_sources",
    "rule_items",
    "sources",
    "rule_sets",
    "app_settings",
)


def connect(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """打开（必要时创建）规则库连接。"""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    """创建全部表（幂等）。"""
    for statement in SCHEMA_STATEMENTS:
        conn.execute(statement)
    conn.commit()


def _json_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [text]
    if isinstance(parsed, list):
        return [str(v) for v in parsed]
    return [str(parsed)]


# ---------------------------------------------------------------------------
# 种子校验与建库
# ---------------------------------------------------------------------------

def validate_seed(seed: Mapping[str, Any]) -> list[str]:
    """校验种子结构、来源引用与唯一性，返回中文错误列表。"""
    errors: list[str] = []
    if not isinstance(seed, Mapping):
        return ["种子顶层必须是 JSON 对象"]
    if seed.get("schema") != SEED_SCHEMA:
        errors.append(f"种子 schema 应为 {SEED_SCHEMA}，实际为 {seed.get('schema')!r}")

    rule_sets = seed.get("rule_sets") or []
    sources = seed.get("sources") or []
    if not rule_sets:
        errors.append("rule_sets 不能为空")
    if not sources:
        errors.append("sources 不能为空")

    rule_set_ids = [str(rs.get("id")) for rs in rule_sets if isinstance(rs, Mapping)]
    if len(rule_set_ids) != len(set(rule_set_ids)):
        errors.append("rule_sets 的 id 不能重复")
    source_ids = [str(s.get("id")) for s in sources if isinstance(s, Mapping)]
    if len(source_ids) != len(set(source_ids)):
        errors.append("sources 的 id 不能重复")
    source_set = set(source_ids)
    rule_set_set = set(rule_set_ids)

    def check_sources(row: Mapping[str, Any], where: str) -> None:
        for sid in row.get("source_ids") or []:
            if sid not in source_set:
                errors.append(f"{where} 引用了不存在的来源：{sid}")
        notes = row.get("value_notes")
        if isinstance(notes, Mapping):
            for sid in notes:
                if sid not in source_set:
                    errors.append(f"{where} 的 value_notes 引用了不存在的来源：{sid}")

    def check_rule_set(row: Mapping[str, Any], where: str) -> None:
        rid = row.get("rule_set_id")
        if rid is not None and rid not in rule_set_set:
            errors.append(f"{where} 引用了不存在的规则集：{rid}")

    seen_keys: set[tuple[str, str]] = set()
    for idx, row in enumerate(seed.get("rule_items") or []):
        where = f"rule_items[{idx}]"
        for field in ("rule_set_id", "category", "key", "title"):
            if not row.get(field):
                errors.append(f"{where} 缺少字段：{field}")
        check_rule_set(row, where)
        check_sources(row, where)
        ident = (str(row.get("rule_set_id")), str(row.get("key")))
        if ident in seen_keys:
            errors.append(f"{where} 的 key 重复：{row.get('key')}")
        seen_keys.add(ident)

    seen_variants: set[tuple[str, str, str]] = set()
    for idx, row in enumerate(seed.get("rule_variants") or []):
        where = f"rule_variants[{idx}]"
        for field in ("rule_set_id", "rule_key", "code", "name"):
            if not row.get(field):
                errors.append(f"{where} 缺少字段：{field}")
        check_rule_set(row, where)
        check_sources(row, where)
        ident = (str(row.get("rule_set_id")), str(row.get("rule_key")), str(row.get("code")))
        if ident in seen_variants:
            errors.append(f"{where} 的 rule_key+code 重复：{row.get('rule_key')}/{row.get('code')}")
        seen_variants.add(ident)

    seen_fans: set[tuple[str, str]] = set()
    for idx, row in enumerate(seed.get("fan_types") or []):
        where = f"fan_types[{idx}]"
        for field in ("rule_set_id", "code", "name", "definition"):
            if not row.get(field):
                errors.append(f"{where} 缺少字段：{field}")
        check_rule_set(row, where)
        check_sources(row, where)
        ident = (str(row.get("rule_set_id")), str(row.get("code")))
        if ident in seen_fans:
            errors.append(f"{where} 的 code 重复：{row.get('code')}")
        seen_fans.add(ident)
        low, high = row.get("fan_min"), row.get("fan_max")
        if low is not None and high is not None and float(low) > float(high):
            errors.append(f"{where}（{row.get('code')}）fan_min 大于 fan_max")

    for idx, row in enumerate(seed.get("scoring_models") or []):
        where = f"scoring_models[{idx}]"
        for field in ("rule_set_id", "code", "name"):
            if not row.get(field):
                errors.append(f"{where} 缺少字段：{field}")
        check_rule_set(row, where)
        check_sources(row, where)

    for idx, row in enumerate(seed.get("verification_questions") or []):
        where = f"verification_questions[{idx}]"
        for field in ("id", "rule_set_id", "question"):
            if not row.get(field):
                errors.append(f"{where} 缺少字段：{field}")
        check_rule_set(row, where)
        check_sources(row, where)

    for idx, row in enumerate(seed.get("open_questions") or []):
        where = f"open_questions[{idx}]"
        for field in ("rule_set_id", "question"):
            if not row.get(field):
                errors.append(f"{where} 缺少字段：{field}")
        check_rule_set(row, where)
        check_sources(row, where)

    for idx, row in enumerate(seed.get("practice_items") or []):
        where = f"practice_items[{idx}]"
        for field in ("rule_set_id", "question", "answer"):
            if not row.get(field):
                errors.append(f"{where} 缺少字段：{field}")
        check_rule_set(row, where)

    return errors


def discover_seed_paths(seed_dir: str | Path = DEFAULT_SEED_DIR) -> list[Path]:
    """返回种子目录下全部合法种子 JSON（按文件名排序）。"""
    directory = Path(seed_dir)
    if not directory.exists():
        return []
    paths: list[Path] = []
    for path in sorted(directory.glob("*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data.get("schema") == SEED_SCHEMA:
            paths.append(path)
    return paths


def _insert_seed(conn: sqlite3.Connection, seed: Mapping[str, Any]) -> None:
    """把一个种子中的全部数据写入已建表的数据库连接（不提交事务）。"""
    for rs in seed.get("rule_sets") or []:
        conn.execute(
            """INSERT OR REPLACE INTO rule_sets
               (id, name, family, region, version, status, status_label, players,
                tile_count_default, summary, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                rs["id"], rs["name"], rs.get("family"), rs.get("region"),
                rs.get("version"), rs.get("status"), rs.get("status_label"),
                rs.get("players"), rs.get("tile_count_default"),
                rs.get("summary"), rs.get("notes"),
            ),
        )

    for src in seed.get("sources") or []:
        conn.execute(
            """INSERT OR REPLACE INTO sources
               (id, title, url, publisher, kind, reliability, accessed_at, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                src["id"], src["title"], src.get("url"), src.get("publisher"),
                src.get("kind"), src.get("reliability"), src.get("accessed_at"),
                src.get("notes"),
            ),
        )

    for item in seed.get("rule_items") or []:
        cur = conn.execute(
            """INSERT INTO rule_items
               (rule_set_id, category, key, title, value, status, detail, config_field)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                item["rule_set_id"], item["category"], item["key"], item["title"],
                item.get("value"), item.get("status"), item.get("detail"),
                item.get("config_field"),
            ),
        )
        item_id = cur.lastrowid
        for sid in item.get("source_ids") or []:
            conn.execute(
                "INSERT OR IGNORE INTO rule_item_sources (rule_item_id, source_id) VALUES (?, ?)",
                (item_id, sid),
            )

    for variant in seed.get("rule_variants") or []:
        cur = conn.execute(
            """INSERT INTO rule_variants
               (rule_set_id, rule_key, code, name, value, detail, is_default)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                variant["rule_set_id"], variant["rule_key"], variant["code"],
                variant["name"], variant.get("value"), variant.get("detail"),
                1 if variant.get("is_default") else 0,
            ),
        )
        variant_id = cur.lastrowid
        for sid in variant.get("source_ids") or []:
            conn.execute(
                "INSERT OR IGNORE INTO rule_variant_sources (variant_id, source_id) VALUES (?, ?)",
                (variant_id, sid),
            )

    for fan in seed.get("fan_types") or []:
        cur = conn.execute(
            """INSERT INTO fan_types
               (rule_set_id, code, name, aliases, definition, criteria,
                is_win_requirement, scope, fan_min, fan_max, fan_default, unit,
                stacking, conflicts, status, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                fan["rule_set_id"], fan["code"], fan["name"],
                json.dumps(fan.get("aliases") or [], ensure_ascii=False),
                fan.get("definition"), fan.get("criteria"),
                1 if fan.get("is_win_requirement") else 0,
                fan.get("scope"), fan.get("fan_min"), fan.get("fan_max"),
                fan.get("fan_default"), fan.get("unit"), fan.get("stacking"),
                fan.get("conflicts"), fan.get("status"), fan.get("notes"),
            ),
        )
        fan_id = cur.lastrowid
        for sid in fan.get("source_ids") or []:
            conn.execute(
                "INSERT OR IGNORE INTO fan_sources (fan_id, source_id) VALUES (?, ?)",
                (fan_id, sid),
            )
        for sid, note in (fan.get("value_notes") or {}).items():
            conn.execute(
                """INSERT OR REPLACE INTO fan_value_notes (fan_id, source_id, note)
                   VALUES (?, ?, ?)""",
                (fan_id, sid, str(note)),
            )

    for model in seed.get("scoring_models") or []:
        cur = conn.execute(
            """INSERT INTO scoring_models
               (rule_set_id, code, name, description, formula, status, is_default)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                model["rule_set_id"], model["code"], model["name"],
                model.get("description"), model.get("formula"), model.get("status"),
                1 if model.get("is_default") else 0,
            ),
        )
        model_id = cur.lastrowid
        for sid in model.get("source_ids") or []:
            conn.execute(
                "INSERT OR IGNORE INTO scoring_model_sources (model_id, source_id) VALUES (?, ?)",
                (model_id, sid),
            )

    for q in seed.get("verification_questions") or []:
        conn.execute(
            """INSERT OR REPLACE INTO verification_questions
               (id, rule_set_id, question, status, answer, evidence, config_field)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                q["id"], q["rule_set_id"], q["question"], q.get("status"),
                q.get("answer"), q.get("evidence"), q.get("config_field"),
            ),
        )
        for sid in q.get("source_ids") or []:
            conn.execute(
                """INSERT OR IGNORE INTO verification_question_sources
                   (question_id, rule_set_id, source_id) VALUES (?, ?, ?)""",
                (q["id"], q["rule_set_id"], sid),
            )

    for oq in seed.get("open_questions") or []:
        cur = conn.execute(
            """INSERT INTO open_questions
               (rule_set_id, topic, question, why_it_matters, default_choice, status)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                oq["rule_set_id"], oq.get("topic"), oq["question"],
                oq.get("why_it_matters"), oq.get("default_choice"), oq.get("status"),
            ),
        )
        open_id = cur.lastrowid
        for sid in oq.get("source_ids") or []:
            conn.execute(
                "INSERT OR IGNORE INTO open_question_sources (open_id, source_id) VALUES (?, ?)",
                (open_id, sid),
            )

    for p in seed.get("practice_items") or []:
        conn.execute(
            """INSERT INTO practice_items
               (rule_set_id, kind, question, answer, explanation, rule_refs, difficulty)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                p["rule_set_id"], p.get("kind"), p["question"], p.get("answer"),
                p.get("explanation"),
                json.dumps(p.get("rule_refs") or [], ensure_ascii=False),
                p.get("difficulty"),
            ),
        )


def build_db(
    seed_path: str | Path | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
    reset: bool = True,
    seed_paths: Optional[Sequence[str | Path]] = None,
) -> dict[str, Any]:
    """从种子 JSON 构建（或重建）规则数据库，返回统计摘要。

    种子选择优先级：``seed_paths``（多个） > ``seed_path``（单个） > 自动发现
    ``config/rules/`` 下全部种子。多个种子会合并进同一个数据库，规则集 id 与
    来源 id 不允许重复。
    """
    if seed_paths is not None:
        files = [Path(item) for item in seed_paths]
    elif seed_path is not None:
        files = [Path(seed_path)]
    else:
        files = discover_seed_paths()
    if not files:
        raise FileNotFoundError(f"未找到规则种子文件（目录：{DEFAULT_SEED_DIR}）")

    seeds: list[tuple[Path, dict[str, Any]]] = []
    seen_rule_sets: set[str] = set()
    seen_sources: set[str] = set()
    for file in files:
        if not file.exists():
            raise FileNotFoundError(f"规则种子文件不存在：{file}")
        with open(file, "r", encoding="utf-8") as f:
            seed = json.load(f)
        errors = validate_seed(seed)
        if errors:
            raise ValueError(f"规则种子校验失败（{file}）：" + "；".join(errors))
        for rs in seed.get("rule_sets") or []:
            if rs["id"] in seen_rule_sets:
                raise ValueError(f"规则集 id 重复：{rs['id']}（{file}）")
            seen_rule_sets.add(str(rs["id"]))
        for src in seed.get("sources") or []:
            if src["id"] in seen_sources:
                raise ValueError(f"来源 id 重复：{src['id']}（{file}）")
            seen_sources.add(str(src["id"]))
        seeds.append((file, seed))

    with closing(connect(db_path)) as conn:
        if reset:
            for table in _TABLE_NAMES:
                conn.execute(f"DROP TABLE IF EXISTS {table}")
        init_schema(conn)
        for _, seed in seeds:
            _insert_seed(conn, seed)
        first_rule_set = str((seeds[0][1].get("rule_sets") or [{}])[0].get("id") or "")
        existing = conn.execute(
            "SELECT value FROM app_settings WHERE key = 'active_rule_set_id'"
        ).fetchone()
        valid_ids = {
            str(rs["id"]) for _, seed in seeds for rs in (seed.get("rule_sets") or [])
        }
        if existing is None or existing["value"] not in valid_ids:
            conn.execute(
                "INSERT OR REPLACE INTO app_settings (key, value) VALUES ('active_rule_set_id', ?)",
                (first_rule_set,),
            )
        conn.commit()
        stats = _stats_with_conn(conn)
    stats["db_path"] = str(Path(db_path))
    stats["seed_paths"] = [str(f) for f, _ in seeds]
    stats["rule_set_ids"] = sorted(valid_ids)
    return stats


# ---------------------------------------------------------------------------
# 查询：规则集与选择
# ---------------------------------------------------------------------------

def list_rule_sets(db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """列出全部规则集。"""
    with closing(connect(db_path)) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM rule_sets ORDER BY id")]


def get_rule_set(
    rule_set_id: Optional[str] = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> Optional[dict[str, Any]]:
    """获取指定规则集；不传 id 时返回当前选中的规则集。"""
    rid = rule_set_id or get_active_rule_set(db_path)
    if not rid:
        return None
    with closing(connect(db_path)) as conn:
        row = conn.execute("SELECT * FROM rule_sets WHERE id = ?", (rid,)).fetchone()
        return dict(row) if row else None


def get_active_rule_set(db_path: str | Path = DEFAULT_DB_PATH) -> Optional[str]:
    """返回当前选中的规则集 id（保存在 app_settings）。"""
    with closing(connect(db_path)) as conn:
        row = conn.execute(
            "SELECT value FROM app_settings WHERE key = 'active_rule_set_id'"
        ).fetchone()
        if row and row["value"]:
            exists = conn.execute(
                "SELECT 1 FROM rule_sets WHERE id = ?", (row["value"],)
            ).fetchone()
            if exists:
                return str(row["value"])
        fallback = conn.execute("SELECT id FROM rule_sets ORDER BY id LIMIT 1").fetchone()
        return str(fallback["id"]) if fallback else None


def select_rule_set(
    rule_set_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """选择当前玩法规则（写入 app_settings）；规则集不存在时抛 ValueError。"""
    with closing(connect(db_path)) as conn:
        row = conn.execute("SELECT * FROM rule_sets WHERE id = ?", (rule_set_id,)).fetchone()
        if row is None:
            available = [r["id"] for r in conn.execute("SELECT id FROM rule_sets ORDER BY id")]
            raise ValueError(
                f"未知规则集：{rule_set_id}（可用：{'、'.join(available) or '无'}）"
            )
        conn.execute(
            """INSERT INTO app_settings (key, value) VALUES ('active_rule_set_id', ?)
               ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
            (rule_set_id,),
        )
        conn.commit()
        return dict(row)


# ---------------------------------------------------------------------------
# 查询：规则条目 / 番种 / 差异 / 计分 / 问答 / 练习 / 来源
# ---------------------------------------------------------------------------

def _source_map(conn: sqlite3.Connection, link_table: str, fk_col: str) -> dict[int, list[str]]:
    mapping: dict[int, list[str]] = {}
    for row in conn.execute(f"SELECT {fk_col} AS fid, source_id FROM {link_table}"):
        mapping.setdefault(int(row["fid"]), []).append(str(row["source_id"]))
    return mapping


def list_sources(db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """列出来源资料。"""
    with closing(connect(db_path)) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM sources ORDER BY id")]


def list_rule_items(
    db_path: str | Path = DEFAULT_DB_PATH,
    rule_set_id: Optional[str] = None,
    category: Optional[str] = None,
    status: Optional[str] = None,
    search: Optional[str] = None,
) -> list[dict[str, Any]]:
    """列出规则条目（可按分类、状态、关键词过滤）。"""
    rid = rule_set_id or get_active_rule_set(db_path)
    sql = "SELECT * FROM rule_items WHERE rule_set_id = ?"
    params: list[Any] = [rid]
    if category:
        sql += " AND category = ?"
        params.append(category)
    if status:
        sql += " AND status = ?"
        params.append(status)
    if search:
        sql += " AND (title LIKE ? OR key LIKE ? OR value LIKE ? OR detail LIKE ?)"
        like = f"%{search}%"
        params.extend([like, like, like, like])
    sql += " ORDER BY id"
    with closing(connect(db_path)) as conn:
        source_map = _source_map(conn, "rule_item_sources", "rule_item_id")
        result = []
        for row in conn.execute(sql, params):
            item = dict(row)
            item["source_ids"] = source_map.get(int(row["id"]), [])
            result.append(item)
        return result


def get_rule_item(
    key: str,
    db_path: str | Path = DEFAULT_DB_PATH,
    rule_set_id: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """按 key 获取单条规则。"""
    rid = rule_set_id or get_active_rule_set(db_path)
    with closing(connect(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM rule_items WHERE rule_set_id = ? AND key = ?", (rid, key)
        ).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["source_ids"] = [
            r["source_id"]
            for r in conn.execute(
                "SELECT source_id FROM rule_item_sources WHERE rule_item_id = ?", (row["id"],)
            )
        ]
        return item


def list_variants(
    db_path: str | Path = DEFAULT_DB_PATH,
    rule_set_id: Optional[str] = None,
    rule_key: Optional[str] = None,
) -> list[dict[str, Any]]:
    """列出地域/平台差异项。"""
    rid = rule_set_id or get_active_rule_set(db_path)
    sql = "SELECT * FROM rule_variants WHERE rule_set_id = ?"
    params: list[Any] = [rid]
    if rule_key:
        sql += " AND rule_key = ?"
        params.append(rule_key)
    sql += " ORDER BY rule_key, is_default DESC, id"
    with closing(connect(db_path)) as conn:
        source_map = _source_map(conn, "rule_variant_sources", "variant_id")
        result = []
        for row in conn.execute(sql, params):
            item = dict(row)
            item["is_default"] = bool(row["is_default"])
            item["source_ids"] = source_map.get(int(row["id"]), [])
            result.append(item)
        return result


def list_fan_types(
    db_path: str | Path = DEFAULT_DB_PATH,
    rule_set_id: Optional[str] = None,
    scope: Optional[str] = None,
    only_win_requirement: bool = False,
    search: Optional[str] = None,
) -> list[dict[str, Any]]:
    """列出番种表（含别名、番数区间、各来源取值、来源）。"""
    rid = rule_set_id or get_active_rule_set(db_path)
    sql = "SELECT * FROM fan_types WHERE rule_set_id = ?"
    params: list[Any] = [rid]
    if scope:
        sql += " AND scope = ?"
        params.append(scope)
    if only_win_requirement:
        sql += " AND is_win_requirement = 1"
    if search:
        sql += " AND (name LIKE ? OR aliases LIKE ? OR definition LIKE ? OR code LIKE ?)"
        like = f"%{search}%"
        params.extend([like, like, like, like])
    sql += " ORDER BY id"
    with closing(connect(db_path)) as conn:
        source_map = _source_map(conn, "fan_sources", "fan_id")
        notes_map: dict[int, dict[str, str]] = {}
        for row in conn.execute("SELECT fan_id, source_id, note FROM fan_value_notes"):
            notes_map.setdefault(int(row["fan_id"]), {})[str(row["source_id"])] = str(row["note"])
        result = []
        for row in conn.execute(sql, params):
            item = dict(row)
            item["aliases"] = _json_list(row["aliases"])
            item["is_win_requirement"] = bool(row["is_win_requirement"])
            item["source_ids"] = source_map.get(int(row["id"]), [])
            item["value_notes"] = notes_map.get(int(row["id"]), {})
            result.append(item)
        return result


def get_fan(
    code: str,
    db_path: str | Path = DEFAULT_DB_PATH,
    rule_set_id: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """按 code 获取单个番种。"""
    fans = list_fan_types(db_path=db_path, rule_set_id=rule_set_id)
    for fan in fans:
        if fan["code"] == code:
            return fan
    return None


def list_scoring_models(
    db_path: str | Path = DEFAULT_DB_PATH,
    rule_set_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """列出计分模型。"""
    rid = rule_set_id or get_active_rule_set(db_path)
    with closing(connect(db_path)) as conn:
        source_map = _source_map(conn, "scoring_model_sources", "model_id")
        result = []
        for row in conn.execute(
            "SELECT * FROM scoring_models WHERE rule_set_id = ? ORDER BY is_default DESC, id", (rid,)
        ):
            item = dict(row)
            item["is_default"] = bool(row["is_default"])
            item["source_ids"] = source_map.get(int(row["id"]), [])
            result.append(item)
        return result


def list_verification_questions(
    db_path: str | Path = DEFAULT_DB_PATH,
    rule_set_id: Optional[str] = None,
    status: Optional[str] = None,
) -> list[dict[str, Any]]:
    """列出 18 项规则核实问答。"""
    rid = rule_set_id or get_active_rule_set(db_path)
    sql = "SELECT * FROM verification_questions WHERE rule_set_id = ?"
    params: list[Any] = [rid]
    if status:
        sql += " AND status = ?"
        params.append(status)
    sql += " ORDER BY id"
    with closing(connect(db_path)) as conn:
        result = []
        for row in conn.execute(sql, params):
            item = dict(row)
            item["source_ids"] = [
                r["source_id"]
                for r in conn.execute(
                    """SELECT source_id FROM verification_question_sources
                       WHERE question_id = ? AND rule_set_id = ? ORDER BY source_id""",
                    (row["id"], rid),
                )
            ]
            result.append(item)
        return result


def list_open_questions(
    db_path: str | Path = DEFAULT_DB_PATH,
    rule_set_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """列出待确认的差异/遗漏问题。"""
    rid = rule_set_id or get_active_rule_set(db_path)
    with closing(connect(db_path)) as conn:
        source_map = _source_map(conn, "open_question_sources", "open_id")
        result = []
        for row in conn.execute(
            "SELECT * FROM open_questions WHERE rule_set_id = ? ORDER BY id", (rid,)
        ):
            item = dict(row)
            item["source_ids"] = source_map.get(int(row["id"]), [])
            result.append(item)
        return result


def list_practice_items(
    db_path: str | Path = DEFAULT_DB_PATH,
    rule_set_id: Optional[str] = None,
    kind: Optional[str] = None,
) -> list[dict[str, Any]]:
    """列出练习题。"""
    rid = rule_set_id or get_active_rule_set(db_path)
    sql = "SELECT * FROM practice_items WHERE rule_set_id = ?"
    params: list[Any] = [rid]
    if kind:
        sql += " AND kind = ?"
        params.append(kind)
    sql += " ORDER BY id"
    with closing(connect(db_path)) as conn:
        result = []
        for row in conn.execute(sql, params):
            item = dict(row)
            item["rule_refs"] = _json_list(row["rule_refs"])
            result.append(item)
        return result


# ---------------------------------------------------------------------------
# 全文检索
# ---------------------------------------------------------------------------

def search_rules(
    query: str,
    db_path: str | Path = DEFAULT_DB_PATH,
    rule_set_id: Optional[str] = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """在规则条目、番种、差异、计分模型、问答、待确认项、练习题与来源中检索。

    多个关键词（空格/逗号分隔）之间为 AND 关系。
    """
    text = (query or "").strip()
    if not text:
        return []
    tokens = [
        t for t in text.replace("，", " ").replace(",", " ").replace("、", " ").split() if t
    ] or [text]
    rid = rule_set_id or get_active_rule_set(db_path)
    results: list[dict[str, Any]] = []

    with closing(connect(db_path)) as conn:
        specs = (
            ("rule_item", "rule_items", "title", ("key", "title", "value", "detail"), "key", True),
            ("fan", "fan_types", "name", ("code", "name", "aliases", "definition", "criteria", "notes"), "code", True),
            ("variant", "rule_variants", "name", ("rule_key", "code", "name", "value", "detail"), "code", False),
            ("scoring_model", "scoring_models", "name", ("code", "name", "description", "formula"), "code", True),
            ("question", "verification_questions", "question", ("id", "question", "answer", "evidence"), "id", True),
            ("open_question", "open_questions", "question", ("topic", "question", "why_it_matters", "default_choice"), "id", True),
            ("practice", "practice_items", "question", ("kind", "question", "answer", "explanation"), "id", True),
        )
        for kind, table, title_col, cols, ref_col, has_rule_set in specs:
            sql = f"SELECT * FROM {table} WHERE 1 = 1"
            params: list[Any] = []
            if has_rule_set:
                sql += " AND rule_set_id = ?"
                params.append(rid)
            for token in tokens:
                sql += " AND (" + " OR ".join(f"{c} LIKE ?" for c in cols) + ")"
                params.extend([f"%{token}%"] * len(cols))
            sql += " ORDER BY rowid"
            for row in conn.execute(sql, params):
                item = dict(row)
                title = str(item.get(title_col) or item.get("title") or item.get("question") or "")
                ref = str(item.get(ref_col) or "")
                snippet = ""
                for col in cols[2:]:
                    value = item.get(col)
                    if value and any(tok in str(value) for tok in tokens):
                        snippet = str(value)
                        break
                if not snippet:
                    snippet = str(item.get(cols[2]) or "")
                results.append({
                    "type": kind,
                    "type_label": {
                        "rule_item": "规则条目", "fan": "番种", "variant": "差异项",
                        "scoring_model": "计分模型", "question": "核实问答",
                        "open_question": "待确认问题", "practice": "练习题",
                    }.get(kind, kind),
                    "ref": ref,
                    "title": title,
                    "snippet": snippet,
                    "status": item.get("status"),
                })

        # 来源资料（不区分规则集）
        sql = "SELECT * FROM sources WHERE 1 = 1"
        params = []
        for token in tokens:
            sql += " AND (id LIKE ? OR title LIKE ? OR publisher LIKE ? OR notes LIKE ?)"
            params.extend([f"%{token}%"] * 4)
        for row in conn.execute(sql, params):
            item = dict(row)
            results.append({
                "type": "source",
                "type_label": "来源资料",
                "ref": str(item["id"]),
                "title": str(item["title"]),
                "snippet": str(item.get("notes") or ""),
                "status": item.get("reliability"),
            })
        return results[:limit]


# ---------------------------------------------------------------------------
# 统计与上下文
# ---------------------------------------------------------------------------

def _stats_with_conn(
    conn: sqlite3.Connection,
    rule_set_id: Optional[str] = None,
) -> dict[str, Any]:
    def count(table: str, scoped: bool = True) -> int:
        if rule_set_id and scoped:
            row = conn.execute(
                f"SELECT COUNT(*) AS n FROM {table} WHERE rule_set_id = ?", (rule_set_id,)
            ).fetchone()
        else:
            row = conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
        return int(row["n"])

    def grouped(table: str, column: str) -> dict[str, int]:
        if rule_set_id:
            rows = conn.execute(
                f"SELECT {column} AS k, COUNT(*) AS n FROM {table} "
                f"WHERE rule_set_id = ? GROUP BY {column} ORDER BY {column}",
                (rule_set_id,),
            )
        else:
            rows = conn.execute(
                f"SELECT {column} AS k, COUNT(*) AS n FROM {table} "
                f"GROUP BY {column} ORDER BY {column}"
            )
        return {str(r["k"]): int(r["n"]) for r in rows}

    return {
        "rule_sets": 1 if rule_set_id else count("rule_sets", scoped=False),
        "sources": count("sources", scoped=False),
        "rule_items": count("rule_items"),
        "rule_items_by_category": grouped("rule_items", "category"),
        "rule_items_by_status": grouped("rule_items", "status"),
        "rule_variants": count("rule_variants"),
        "fan_types": count("fan_types"),
        "fans_by_scope": grouped("fan_types", "scope"),
        "scoring_models": count("scoring_models"),
        "verification_questions": count("verification_questions"),
        "questions_by_status": grouped("verification_questions", "status"),
        "open_questions": count("open_questions"),
        "practice_items": count("practice_items"),
    }


def stats(
    db_path: str | Path = DEFAULT_DB_PATH,
    rule_set_id: Optional[str] = None,
) -> dict[str, Any]:
    """返回规则库统计信息；传入 rule_set_id 时只统计该玩法（sources 仍为全库）。"""
    with closing(connect(db_path)) as conn:
        return _stats_with_conn(conn, rule_set_id)


def rule_context(
    db_path: str | Path = DEFAULT_DB_PATH,
    rule_set_id: Optional[str] = None,
) -> dict[str, Any]:
    """返回某规则集的完整结构化上下文（供 AI 推理/练习/后续规则引擎使用）。"""
    rid = rule_set_id or get_active_rule_set(db_path)
    rs = get_rule_set(rid, db_path)
    if rs is None:
        raise ValueError(f"规则集不存在：{rid}")
    items = list_rule_items(db_path=db_path, rule_set_id=rid)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        grouped.setdefault(item["category"], []).append(item)
    return {
        "rule_set": rs,
        "rule_items": grouped,
        "fan_types": list_fan_types(db_path=db_path, rule_set_id=rid),
        "scoring_models": list_scoring_models(db_path=db_path, rule_set_id=rid),
        "variants": list_variants(db_path=db_path, rule_set_id=rid),
        "verification_questions": list_verification_questions(db_path=db_path, rule_set_id=rid),
        "open_questions": list_open_questions(db_path=db_path, rule_set_id=rid),
        "sources": list_sources(db_path),
    }


# ---------------------------------------------------------------------------
# 导出为现有 RuleSet 可加载的运行配置
# ---------------------------------------------------------------------------

def _pick_variant(
    variants: Sequence[Mapping[str, Any]],
    rule_key: str,
    overrides: Mapping[str, str],
) -> Optional[Mapping[str, Any]]:
    candidates = [v for v in variants if v["rule_key"] == rule_key]
    if not candidates:
        return None
    wanted = overrides.get(rule_key)
    if wanted:
        for variant in candidates:
            if variant["code"] == wanted:
                return variant
        available = "、".join(str(v["code"]) for v in candidates)
        raise ValueError(f"规则 {rule_key} 不存在变体 {wanted}（可用：{available}）")
    for variant in candidates:
        if variant.get("is_default"):
            return variant
    return candidates[0]


def export_runtime_config(
    db_path: str | Path = DEFAULT_DB_PATH,
    rule_set_id: Optional[str] = None,
    variant_overrides: Optional[Mapping[str, str]] = None,
    scoring_model: Optional[str] = None,
) -> dict[str, Any]:
    """把规则集导出为与 ``config/hainan_rules.json`` 同结构、可被 ``RuleSet`` 加载的配置。

    导出逻辑按规则库内容数据驱动，兼容海南麻将（136/144 张）与齐齐哈尔麻将（112 张、
    听牌/宝牌规则）等玩法；玩法特有的字段只在规则库存在对应条目时写入。

    参数:
        variant_overrides: 覆盖默认变体，例如
            ``{"tile_set": "basic_136_plus_flowers_144", "chi": "chi_from_previous_only"}``。
        scoring_model: 指定计分模型 code（默认取 is_default 的模型）。
    """
    overrides = dict(variant_overrides or {})
    rid = rule_set_id or get_active_rule_set(db_path)
    rs = get_rule_set(rid, db_path)
    if rs is None:
        raise ValueError(f"规则集不存在：{rid}")

    variants = list_variants(db_path=db_path, rule_set_id=rid)
    items = {item["key"]: item for item in list_rule_items(db_path=db_path, rule_set_id=rid)}
    fans = list_fan_types(db_path=db_path, rule_set_id=rid)
    models = list_scoring_models(db_path=db_path, rule_set_id=rid)
    questions = list_verification_questions(db_path=db_path, rule_set_id=rid)
    fan_codes = {f["code"] for f in fans}

    tile_variant = _pick_variant(variants, "tile_set", overrides)
    tile_set_id = (
        tile_variant["code"]
        if tile_variant and tile_variant["code"] in TILE_SETS
        else "basic_136"
    )
    tile_spec = TILE_SETS[tile_set_id]
    flowers_enabled = bool(tile_spec.flowers)
    chi_variant = _pick_variant(variants, "chi", overrides)
    chi_allowed = bool(chi_variant and chi_variant["code"] != "no_chi")
    multi_variant = _pick_variant(variants, "multi_winner", overrides)
    multiple_winners = bool(multi_variant and multi_variant["code"] == "multiple_winners")
    jiang_variant = _pick_variant(variants, "jiang_258", overrides)
    jiang_mandatory = bool(jiang_variant and jiang_variant["code"] == "mandatory")
    jiang_rule = "mandatory" if jiang_mandatory else ("fan_condition" if jiang_variant else "none")

    model_code = scoring_model or overrides.get("scoring")
    chosen_model = None
    if model_code:
        chosen_model = next((m for m in models if m["code"] == model_code), None)
        if chosen_model is None:
            raise ValueError(f"未知计分模型：{model_code}")
    else:
        chosen_model = next((m for m in models if m["is_default"]), models[0] if models else None)

    def _item_value(key: str, fallback: Any = None) -> Any:
        item = items.get(key)
        return item["value"] if item and item.get("value") else fallback

    # 核实问答 → 现有配置的 verification 字段（按 config_field 自动归类）
    verification_keys = (
        "tile_set", "copies_per_tile", "initial_hand_size", "dealer", "turn_order",
        "chi", "peng", "gang", "flower", "win_condition", "zimo_dianpao",
        "special_rules", "scoring", "local_rules",
    )
    field_qids: dict[str, list[str]] = {}
    for q in questions:
        field = q.get("config_field") or "local_rules"
        field_qids.setdefault(field, []).append(q["id"])
    qmap = {q["id"]: q for q in questions}

    def _verification_entry(qids: Sequence[str]) -> dict[str, Any]:
        rows = [qmap[qid] for qid in qids if qid in qmap]
        statuses = [r.get("status") for r in rows]
        confirmed = bool(rows) and all(s == "answered" for s in statuses)
        sources: list[str] = []
        for r in rows:
            for sid in r.get("source_ids") or []:
                if sid not in sources:
                    sources.append(sid)
        return {
            "status": "confirmed" if confirmed else "pending",
            "source": "规则库：" + "、".join(sources) if sources else None,
            "note": "；".join(str(r.get("answer") or "") for r in rows) or "规则库未记录该字段的核实问答。",
        }

    verification: dict[str, Any] = {}
    for key in verification_keys:
        if key == "copies_per_tile":
            verification[key] = {
                "status": "confirmed",
                "source": "规则库：Q01",
                "note": "基础牌每种 4 张；花牌每种 1 张（仅含花牌模式）。",
            }
        else:
            verification[key] = _verification_entry(field_qids.get(key, []))

    pending_questions = [
        {
            "id": q["id"],
            "question": q["question"],
            "status": "confirmed" if q.get("status") == "answered" else "pending",
            "answer": q.get("answer"),
            "evidence": q.get("evidence"),
        }
        for q in questions
    ]

    fan_table = [
        {
            "code": f["code"],
            "name": f["name"],
            "aliases": f["aliases"],
            "fan_min": f["fan_min"],
            "fan_max": f["fan_max"],
            "fan_default": f["fan_default"],
            "unit": f["unit"],
            "is_win_requirement": f["is_win_requirement"],
            "scope": f["scope"],
            "status": f["status"],
        }
        for f in fans
    ]

    win_rules: dict[str, Any] = {
        "base_pattern": _item_value("hu_pattern", "4 面子 + 1 将；七对；十三幺"),
        "min_fan": 1 if "must_have_fan" in items else 0,
        "zimo_allowed": True,
        "dianpao_allowed": True,
        "multiple_winners": multiple_winners,
        "seven_pairs": bool(fan_codes & {"qi_dui", "qi_xiao_dui"}),
        "thirteen_orphans": "shi_san_yao" in fan_codes,
        "must_have_flowers": False,
        "jiang_258": jiang_rule,
        "status": "researched",
    }
    for item_key, rule_key in (
        ("must_ting", "must_ting"),
        ("must_open", "must_open"),
        ("must_yaojiu", "must_have_yaojiu"),
        ("must_ke", "must_have_ke"),
        ("no_shoubayi", "no_shoubayi"),
    ):
        if item_key in items:
            win_rules[rule_key] = True
    if "color_rule" in items:
        win_rules["color_rule"] = items["color_rule"]["value"]
    if "hongzhong" in items:
        win_rules["hongzhong_rule"] = items["hongzhong"]["value"]

    special_rules: dict[str, Any] = {
        "gang_flower": True,
        "rob_kong": True,
        "last_tile_draw": True,
        "last_tile_discard": None,
        "heavenly_hand": True,
        "earthly_hand": True,
        "status": "researched",
    }
    for key in (
        "bao_generation", "bao_view_lock", "bao_wildcard", "huan_bao", "mo_bao",
        "dui_bao", "bao_zhong_bao", "dian_hei_pao", "ting_declare", "ting_lock",
    ):
        if key in items:
            special_rules[key] = items[key]["value"]

    bao_enabled = "bao_generation" in items or "bao_wildcard" in items
    wildcards = {
        "enabled": bao_enabled,
        "tiles": ["宝牌"] if bao_enabled else [],
        "note": (
            "宝牌（牌墙最后一张）在听牌后自摸时可作万能牌，详见 special_rules。"
            if bao_enabled
            else "主流海南麻将无癞子；海南癞子麻将等衍生玩法需单独规则集。"
        ),
    }

    notes = [
        "本配置由规则数据库导出，数值与差异项以数据库为准。",
        "verification_status 仍为 pending：桌面资料已整理，但存在差异的规则仍需按用户视频确认。",
        "导出仅用于结构校验、复盘与后续规则引擎开发，不构成已核实规则。",
    ]
    if "must_ting" in items:
        notes.append(
            "本玩法要求先听牌（上听）后才能胡牌；当前事件模型尚无 ting 动作、状态机未记录听牌与宝牌状态，"
            "后续规则引擎需扩展。"
        )

    config: dict[str, Any] = {
        "schema_version": "1.1",
        "rule_id": f"{rid}_researched_v1",
        "name": f"{rs['name']}（规则库导出，待视频确认）",
        "description": (
            "由规则数据库 data/rules/mahjong_rules.db 导出的运行配置。"
            "结构已通过 validate_rules_config 校验；差异项与待确认问题见 verification / pending_questions。"
        ),
        "research_status": "researched",
        "verification_status": "pending",
        "verified_against": None,
        "source_video": {
            "url": None,
            "title": None,
            "checked_at": None,
            "evidence_notes": "待用户提供对应玩法的视频后逐项核对规则库中的 open_questions。",
        },
        "players": int(rs.get("players") or 4),
        "seats": list(PLAYERS),
        "turn_order": list(PLAYERS),
        "turn_order_note": "逆时针：我 → 下家 → 对家 → 上家。",
        "tile_set": tile_set_id,
        "copies_per_tile": 4,
        "initial_hand_size": 13,
        "dealer": {
            "rule": _item_value("dealer_rotation", "庄家胡牌或黄庄连庄；闲家胡牌下家坐庄"),
            "initial_extra_tile": True,
            "first_draw": "dealer_discards_first",
            "note": "庄家起手 14 张、闲家 13 张，庄家先打 1 张。",
        },
        "flowers": {
            "enabled": flowers_enabled,
            "tile_names": list(FLOWER_TILES),
            "copies_per_tile": 1,
            "replacement_draw": flowers_enabled,
            "count_as_exposed": True,
            "note": (
                "含花牌模式：摸到花牌亮出并从牌墙末端补 1 张；起手花牌在摸好 13 张后补。"
                if flowers_enabled
                else f"当前牌池 {tile_set_id}（{tile_spec.total} 张）不启用花牌。"
            ),
        },
        "wildcards": wildcards,
        "allowed_actions": list(ACTIONS),
        "meld_rules": {
            "chi": {"allowed": chi_allowed, "from_previous_only": chi_allowed, "status": "researched"},
            "peng": {"allowed": True, "status": "researched"},
            "ming_gang": {"allowed": True, "from_any_discard": True, "status": "researched"},
            "an_gang": {"allowed": True, "status": "researched"},
            "bu_gang": {"allowed": True, "rob_kong_allowed": True, "status": "researched"},
            "flower": {"allowed": flowers_enabled, "replacement_draw": flowers_enabled, "status": "researched"},
        },
        "win_rules": win_rules,
        "special_rules": special_rules,
        "scoring": {
            "system": chosen_model["code"] if chosen_model else None,
            "base_score": None,
            "fan_table": fan_table,
            "payment": "自摸三家付；点炮点炮者付（部分规则加点炮分）；杠钱与包牌细则见规则库。",
            "fan_cap": None,
            "status": "researched",
        },
        "verification": verification,
        "pending_questions": pending_questions,
        "notes": notes,
    }

    errors = validate_rules_config(config)
    if errors:
        raise ValueError("导出的运行配置未通过校验：" + "；".join(errors))
    return config


def _fan_cards(
    db_path: str | Path,
    rule_set_id: Optional[str],
) -> list[dict[str, Any]]:
    cards = []
    for fan in list_fan_types(db_path=db_path, rule_set_id=rule_set_id):
        aliases = "、".join(fan["aliases"])
        question = f"番种「{fan['name']}」的定义是什么？" + (f"（别名：{aliases}）" if aliases else "")
        cards.append({
            "id": None,
            "rule_set_id": fan["rule_set_id"],
            "kind": "fan_card",
            "question": question,
            "answer": fan["definition"],
            "explanation": f"判定提示：{fan.get('criteria') or '无'}；参考番数：{fan.get('fan_default') if fan.get('fan_default') is not None else '未定'} {fan.get('unit') or ''}",
            "rule_refs": [f"fan_types:{fan['code']}"],
            "difficulty": 1,
        })
    return cards


def practice_quiz(
    db_path: str | Path = DEFAULT_DB_PATH,
    n: int = 10,
    kind: Optional[str] = None,
    rule_set_id: Optional[str] = None,
    seed: Optional[int] = None,
    include_fans: bool = False,
) -> list[dict[str, Any]]:
    """生成一组练习题（随机抽题；seed 固定时可复现）。"""
    pool = list_practice_items(db_path=db_path, rule_set_id=rule_set_id, kind=kind)
    if include_fans and kind in (None, "fan", "fan_card"):
        pool = pool + _fan_cards(db_path, rule_set_id)
    if not pool:
        return []
    rng = random.Random(seed)
    if n <= 0 or n >= len(pool):
        items = list(pool)
        rng.shuffle(items)
        return items
    return rng.sample(pool, n)


# ---------------------------------------------------------------------------
# 命令行输出辅助
# ---------------------------------------------------------------------------

def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _status_label(status: Optional[str]) -> str:
    return STATUS_LABELS.get(str(status), str(status or ""))


def _format_fan_value(fan: Mapping[str, Any]) -> str:
    if fan.get("fan_min") is None and fan.get("fan_max") is None:
        return "未定"
    if fan.get("fan_min") == fan.get("fan_max"):
        return f"{fan.get('fan_min')} {fan.get('unit') or ''}".strip()
    return f"{fan.get('fan_min')}~{fan.get('fan_max')} {fan.get('unit') or ''}".strip()


# ---------------------------------------------------------------------------
# 命令行子命令
# ---------------------------------------------------------------------------

def cmd_build(args: argparse.Namespace) -> int:
    summary = build_db(seed_paths=args.seed, db_path=args.db)
    print("规则数据库已生成：")
    _print_json(summary)
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    active = get_active_rule_set(args.db)
    rows = list_rule_sets(args.db)
    if not rows:
        print("规则库为空，请先执行：python -m mahjong.rule_db build")
        return 1
    for rs in rows:
        mark = "（当前选中）" if rs["id"] == active else ""
        print(f"- {rs['id']}｜{rs['name']}{mark}")
        print(f"  地区：{rs.get('region')}｜版本：{rs.get('version')}｜状态：{_status_label(rs.get('status'))}")
        print(f"  摘要：{rs.get('summary')}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    rid = args.rule_set_id or get_active_rule_set(args.db)
    rs = get_rule_set(rid, args.db)
    if rs is None:
        print(f"规则集不存在：{rid}")
        return 1
    items = list_rule_items(db_path=args.db, rule_set_id=rid)
    variants = list_variants(db_path=args.db, rule_set_id=rid)
    fans = list_fan_types(db_path=args.db, rule_set_id=rid)
    models = list_scoring_models(db_path=args.db, rule_set_id=rid)
    questions = list_verification_questions(db_path=args.db, rule_set_id=rid)
    opens = list_open_questions(db_path=args.db, rule_set_id=rid)
    print(f"规则集：{rs['id']}｜{rs['name']}")
    print(f"地区：{rs.get('region')}｜版本：{rs.get('version')}｜状态：{_status_label(rs.get('status'))}")
    print(f"摘要：{rs.get('summary')}")
    print()
    print(f"规则条目：{len(items)} 条")
    for category, label in RULE_CATEGORY_LABELS.items():
        count = sum(1 for item in items if item["category"] == category)
        if count:
            print(f"  - {label}（{category}）：{count}")
    print("规则状态分布：" + "，".join(
        f"{_status_label(k)} {v} 条" for k, v in sorted(
            {s: sum(1 for i in items if i["status"] == s) for s in {i["status"] for i in items}}.items()
        )
    ))
    print(f"番种：{len(fans)} 个（核心 {sum(1 for f in fans if f['scope'] == 'core')}，"
          f"扩展 {sum(1 for f in fans if f['scope'] == 'extended')}，"
          f"平台 {sum(1 for f in fans if f['scope'] == 'platform')}）")
    print(f"计分模型：{len(models)} 个｜地域差异：{len(variants)} 项｜核实问答：{len(questions)} 项｜待确认问题：{len(opens)} 项")
    print("默认变体：")
    for variant in variants:
        if variant["is_default"]:
            print(f"  - {variant['rule_key']} = {variant['code']}（{variant['name']}）")
    return 0


def cmd_rules(args: argparse.Namespace) -> int:
    items = list_rule_items(
        db_path=args.db, rule_set_id=args.rule_set_id,
        category=args.category, status=args.status, search=args.search,
    )
    if args.json:
        _print_json(items)
        return 0
    if not items:
        print("没有匹配的规则条目。")
        return 0
    for item in items:
        print(f"[{RULE_CATEGORY_LABELS.get(item['category'], item['category'])}] {item['title']}（{item['key']}）")
        print(f"  取值：{item.get('value')}")
        print(f"  状态：{_status_label(item.get('status'))}｜来源：{'、'.join(item.get('source_ids') or []) or '无'}")
        if args.verbose and item.get("detail"):
            print(f"  说明：{item['detail']}")
    return 0


def cmd_fans(args: argparse.Namespace) -> int:
    fans = list_fan_types(
        db_path=args.db, rule_set_id=args.rule_set_id,
        scope=args.scope, search=args.search,
    )
    if args.json:
        _print_json(fans)
        return 0
    if not fans:
        print("没有匹配的番种。")
        return 0
    for fan in fans:
        aliases = "、".join(fan["aliases"])
        head = f"{fan['name']}" + (f"（{aliases}）" if aliases else "")
        print(f"- {head}｜{_format_fan_value(fan)}｜scope={fan['scope']}｜状态：{_status_label(fan.get('status'))}")
        print(f"  定义：{fan['definition']}")
        if args.verbose:
            for sid, note in (fan.get("value_notes") or {}).items():
                print(f"    · {sid}：{note}")
            if fan.get("notes"):
                print(f"  备注：{fan['notes']}")
    return 0


def cmd_variants(args: argparse.Namespace) -> int:
    variants = list_variants(db_path=args.db, rule_set_id=args.rule_set_id, rule_key=args.rule_key)
    if args.json:
        _print_json(variants)
        return 0
    current_key = None
    for variant in variants:
        if variant["rule_key"] != current_key:
            current_key = variant["rule_key"]
            print(f"\n[{current_key}]")
        mark = "★默认 " if variant["is_default"] else "      "
        print(f"  {mark}{variant['code']}：{variant['name']} —— {variant.get('value')}")
        if args.verbose and variant.get("detail"):
            print(f"          {variant['detail']}（来源：{'、'.join(variant.get('source_ids') or [])}）")
    return 0


def cmd_questions(args: argparse.Namespace) -> int:
    questions = list_verification_questions(db_path=args.db, rule_set_id=args.rule_set_id, status=args.status)
    if args.json:
        _print_json(questions)
        return 0
    for q in questions:
        print(f"{q['id']}｜{_status_label(q.get('status'))}｜{q['question']}")
        print(f"  答案：{q.get('answer')}")
        if args.verbose and q.get("evidence"):
            print(f"  依据：{q['evidence']}（来源：{'、'.join(q.get('source_ids') or [])}）")
    return 0


def cmd_gaps(args: argparse.Namespace) -> int:
    opens = list_open_questions(db_path=args.db, rule_set_id=args.rule_set_id)
    if args.json:
        _print_json(opens)
        return 0
    for idx, oq in enumerate(opens, start=1):
        print(f"{idx:02d}. [{oq.get('topic') or '未分类'}] {oq['question']}")
        print(f"    为什么重要：{oq.get('why_it_matters')}")
        print(f"    当前默认：{oq.get('default_choice')}")
        print(f"    来源：{'、'.join(oq.get('source_ids') or [])}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    results = search_rules(args.query, db_path=args.db, rule_set_id=args.rule_set_id, limit=args.limit)
    if args.json:
        _print_json(results)
        return 0
    if not results:
        print("没有找到相关内容。")
        return 0
    for row in results:
        print(f"[{row['type_label']}] {row['title']}（{row['ref']}）")
        print(f"  {row['snippet']}")
    return 0


def cmd_select(args: argparse.Namespace) -> int:
    try:
        rs = select_rule_set(args.rule_set_id, args.db)
    except ValueError as exc:
        print(str(exc))
        return 1
    print(f"已选择玩法规则：{rs['id']}｜{rs['name']}")
    return 0


def cmd_active(args: argparse.Namespace) -> int:
    rid = get_active_rule_set(args.db)
    if not rid:
        print("规则库为空，请先执行：python -m mahjong.rule_db build")
        return 1
    rs = get_rule_set(rid, args.db)
    print(f"当前玩法规则：{rid}｜{rs['name'] if rs else ''}")
    return 0


def cmd_export_config(args: argparse.Namespace) -> int:
    overrides: dict[str, str] = {}
    for entry in args.set or []:
        if "=" not in entry:
            print(f"--set 格式应为 key=code，收到：{entry}")
            return 1
        key, value = entry.split("=", 1)
        overrides[key.strip()] = value.strip()
    try:
        config = export_runtime_config(
            db_path=args.db, rule_set_id=args.rule_set_id,
            variant_overrides=overrides, scoring_model=args.scoring_model,
        )
    except ValueError as exc:
        print(str(exc))
        return 1
    text = json.dumps(config, ensure_ascii=False, indent=2)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"已导出运行配置：{out}")
        print(f"校验：通过（validate_rules_config 无错误）｜tile_set={config['tile_set']}｜"
              f"chi={config['meld_rules']['chi']['allowed']}｜scoring={config['scoring']['system']}")
    else:
        print(text)
    return 0


def cmd_context(args: argparse.Namespace) -> int:
    try:
        ctx = rule_context(args.db, args.rule_set_id)
    except ValueError as exc:
        print(str(exc))
        return 1
    text = json.dumps(ctx, ensure_ascii=False, indent=2)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"已导出规则上下文：{out}")
    else:
        print(text)
    return 0


def cmd_quiz(args: argparse.Namespace) -> int:
    items = practice_quiz(
        db_path=args.db, n=args.n, kind=args.kind,
        rule_set_id=args.rule_set_id, seed=args.seed, include_fans=args.fans,
    )
    if not items:
        print("没有可用的练习题。")
        return 0
    if args.show_answers:
        for idx, item in enumerate(items, start=1):
            label = PRACTICE_KIND_LABELS.get(item.get("kind"), item.get("kind") or "")
            print(f"{idx}. [{label}] {item['question']}")
            print(f"   答案：{item['answer']}")
            if item.get("explanation"):
                print(f"   解析：{item['explanation']}")
        return 0
    score = 0
    total = len(items)
    for idx, item in enumerate(items, start=1):
        label = PRACTICE_KIND_LABELS.get(item.get("kind"), item.get("kind") or "")
        print(f"\n第 {idx}/{total} 题 [{label}]：{item['question']}")
        try:
            reply = input("先在心里作答，按回车查看答案（输入 q 退出）：").strip().lower()
        except EOFError:
            print()
            print("非交互环境：自动显示全部答案。")
            for j, rest in enumerate(items[idx - 1:], start=idx):
                print(f"{j}. {rest['question']}")
                print(f"   答案：{rest['answer']}")
            return 0
        if reply == "q":
            print("已退出练习。")
            return 0
        print(f"  答案：{item['answer']}")
        if item.get("explanation"):
            print(f"  解析：{item['explanation']}")
        try:
            mark = input("  这题你会吗？输入 y 记 1 分，其他跳过：").strip().lower()
        except EOFError:
            mark = ""
        if mark == "y":
            score += 1
    print(f"\n练习结束：自评 {score} / {total}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    _print_json(stats(args.db))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mahjong.rule_db",
        description="麻将规则知识库（SQLite）：建库、查询、选择玩法、导出配置与练习",
    )
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="规则数据库路径")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="从种子 JSON 重建规则数据库（默认加载全部玩法种子）")
    p.add_argument(
        "--seed", action="append", default=None,
        help="种子 JSON 路径，可重复指定；不传时加载 config/rules/ 下全部种子",
    )
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("list", help="列出全部规则集")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("show", help="显示规则集摘要")
    p.add_argument("rule_set_id", nargs="?", default=None)
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("rules", help="列出规则条目")
    p.add_argument("--rule-set", dest="rule_set_id", default=None)
    p.add_argument("--category", default=None, help="setup/turn/action/win/scoring/special")
    p.add_argument("--status", default=None, help="confirmed/variant/pending")
    p.add_argument("--search", default=None)
    p.add_argument("--json", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_rules)

    p = sub.add_parser("fans", help="列出番种表")
    p.add_argument("--rule-set", dest="rule_set_id", default=None)
    p.add_argument("--scope", default=None, help="core/extended/platform")
    p.add_argument("--search", default=None)
    p.add_argument("--json", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_fans)

    p = sub.add_parser("variants", help="列出地域/平台差异项")
    p.add_argument("--rule-set", dest="rule_set_id", default=None)
    p.add_argument("--rule-key", default=None)
    p.add_argument("--json", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_variants)

    p = sub.add_parser("questions", help="列出 18 项规则核实问答")
    p.add_argument("--rule-set", dest="rule_set_id", default=None)
    p.add_argument("--status", default=None)
    p.add_argument("--json", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_questions)

    p = sub.add_parser("gaps", help="列出待确认的差异/遗漏问题")
    p.add_argument("--rule-set", dest="rule_set_id", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_gaps)

    p = sub.add_parser("search", help="全文检索规则库")
    p.add_argument("query")
    p.add_argument("--rule-set", dest="rule_set_id", default=None)
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("select", help="选择当前玩法规则")
    p.add_argument("rule_set_id")
    p.set_defaults(func=cmd_select)

    p = sub.add_parser("active", help="显示当前玩法规则")
    p.set_defaults(func=cmd_active)

    p = sub.add_parser("export-config", help="导出兼容现有 RuleSet 的运行配置")
    p.add_argument("--rule-set", dest="rule_set_id", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--set", action="append", default=[], metavar="KEY=CODE", help="覆盖默认变体，可重复")
    p.add_argument("--scoring-model", default=None)
    p.set_defaults(func=cmd_export_config)

    p = sub.add_parser("context", help="导出完整规则上下文 JSON")
    p.add_argument("--rule-set", dest="rule_set_id", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_context)

    p = sub.add_parser("quiz", help="练习抽题")
    p.add_argument("--rule-set", dest="rule_set_id", default=None)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--kind", default=None, help="rule/fan/scenario/scoring")
    p.add_argument("--fans", action="store_true", help="加入番种卡片题")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--show-answers", action="store_true", help="直接显示题目与答案")
    p.set_defaults(func=cmd_quiz)

    p = sub.add_parser("stats", help="显示规则库统计")
    p.set_defaults(func=cmd_stats)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
