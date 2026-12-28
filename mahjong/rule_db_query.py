# -*- coding: utf-8 -*-
"""麻将规则知识库：查询、检索、统计、上下文、运行配置导出与练习出题。

本模块由 ``mahjong/rule_db.py`` 等价拆分而来。
"""
from __future__ import annotations

import random
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .events import ACTIONS, PLAYERS
from .rule_db_schema import (
    DEFAULT_DB_PATH,
    FLOWER_TILES,
    PRACTICE_KIND_LABELS,
    RULE_CATEGORY_LABELS,
    STATUS_LABELS,
    _json_list,
    _stats_with_conn,
    build_db,
    connect,
)
from .rules import validate_rules_config
from .tiles import TILE_SETS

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
