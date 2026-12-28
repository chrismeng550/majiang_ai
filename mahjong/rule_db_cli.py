# -*- coding: utf-8 -*-
"""麻将规则知识库：命令行输出辅助、cmd_* 子命令与参数解析。

本模块由 ``mahjong/rule_db.py`` 等价拆分而来，保持 python -m mahjong.rule_db 行为。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .rule_db_query import (
    DEFAULT_DB_PATH,
    PRACTICE_KIND_LABELS,
    RULE_CATEGORY_LABELS,
    STATUS_LABELS,
    build_db,
    export_runtime_config,
    get_active_rule_set,
    get_rule_set,
    list_fan_types,
    list_open_questions,
    list_rule_items,
    list_rule_sets,
    list_scoring_models,
    list_variants,
    list_verification_questions,
    practice_quiz,
    rule_context,
    search_rules,
    select_rule_set,
    stats,
)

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
