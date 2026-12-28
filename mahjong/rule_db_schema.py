# -*- coding: utf-8 -*-
"""麻将规则知识库：常量、表结构 DDL、种子校验与建库。

本模块由 ``mahjong/rule_db.py`` 等价拆分而来，承载 schema 与建库层。
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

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
# 统计辅助（build_db 与 rule_db_query.stats 共用）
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
