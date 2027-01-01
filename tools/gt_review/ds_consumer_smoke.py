# -*- coding: utf-8 -*-
"""DS 消费端对接冒烟（新3 · 第四轮）—— 验证 gt_checked_v1 产物可被判读端直接消费。

视角：模拟 DS A/B 判读脚本读取 `gt_checked_<seg>_<version>.json`（协议 v2 §5 命名）的全部
前置检查与出数需求，DS 在消费真实校对产物前可先跑本脚本做对接自证。

检查项（全部只读，不改任何文件）
--------------------------------
C1 gt_version == "gt_checked_v1"（命名纪律）
C2 文件名匹配 gt_checked_<seg>_<version>.json
C3 seg 字段存在且非空
C4 事件字段完整性：协议 §5 必需 7 字段 + arb + owner_unverified 逐条齐备
C5 derived_from 指回预标源且带 64 位 sha256（可追溯）
C6 owner_unverified_declaration 计数与逐条标记一致（防声明与数据脱节）

判读出数（DS 直接可用的口径）
------------------------------
- 存活事件数（总/按 pass）
- owner 方位分布（我/下家/对家/上家/unknown）——本家召回/错锚率的分母来源
- 独立事件数（复用 gt_review.count_independent_events，协议 §1 口径）
- 可判读集口径演示：排除 owner_unverified；arb=disputed 条目分母含、分子不含（协议 §4 保守）

用法
----
    .venv/Scripts/python.exe -X utf8 tools/gt_review/ds_consumer_smoke.py --src <gt_checked.json> [--report out.json]
    （src 也可传 reviewer 全量 export JSON：自动定位其中的 gt_checked 文件需同名同目录，
      缺省请直接传 gt_checked 文件）
"""
from __future__ import annotations

import argparse
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gt_review import count_independent_events  # noqa: E402

REQUIRED_FIELDS = ["t", "tile", "owner", "owner_source", "conf",
                   "needs_tile", "needs_owner_check", "arb", "owner_unverified"]
OWNERS = ("我", "下家", "对家", "上家", "unknown")


def consume(src: str) -> tuple:
    """消费一个 gt_checked 产物。返回 (checks, counts, items_flat)。任何 C 项失败不抛异常，
    以 checks 里的 ok=False 如实报告（消费端自行决定放行与否）。"""
    checks = {}
    with open(src, "r", encoding="utf-8") as f:
        doc = json.load(f)

    checks["C1_gt_version"] = {"ok": doc.get("gt_version") == "gt_checked_v1",
                               "detail": f"gt_version={doc.get('gt_version')!r}"}
    # C2 精确匹配（第六轮收紧）：文件名必须恰为 gt_checked_<seg>_<version>.json（fullmatch，不得叠加前缀）
    exact_name = f"gt_checked_{doc.get('seg')}_{doc.get('checked_version', 'gt_v1')}.json"
    checks["C2_filename_pattern"] = {"ok": os.path.basename(src) == exact_name,
                                     "detail": f"{os.path.basename(src)}（精确应为 {exact_name}）"}
    checks["C3_seg_present"] = {"ok": bool(doc.get("seg")),
                                "detail": f"seg={doc.get('seg')!r}"}

    items_flat = []
    missing_fields = {}
    for pid, block in doc.get("passes", {}).items():
        for ev in block.get("events", []):
            miss = [k for k in REQUIRED_FIELDS if k not in ev]
            if miss:
                missing_fields.setdefault(pid, []).append({"t": ev.get("t"), "missing": miss})
            items_flat.append({"pass_id": pid, "seg": doc.get("seg", ""), "t_s": ev.get("t"),
                               "tile": ev.get("tile", ""), "owner": ev.get("owner", ""),
                               "arb": ev.get("arb", ""),
                               "owner_unverified": ev.get("owner_unverified", None),
                               "verdict": "keep"})  # gt_checked 事件=校对后存活事件，计数函数按全存活处理
    checks["C4_required_fields"] = {"ok": not missing_fields,
                                    "detail": missing_fields or f"全部 {len(items_flat)} 条事件 9 字段齐备"}

    df = doc.get("derived_from", {})
    checks["C5_derived_from"] = {"ok": bool(df.get("gt_version")) and len(str(df.get("src_sha256", ""))) == 64,
                                 "detail": f"derived_from.gt_version={df.get('gt_version')!r}"}

    dec = doc.get("owner_unverified_declaration", {})
    n_flag = sum(1 for it in items_flat if it["owner_unverified"] is True)
    counts_ok = dec.get("owner_unverified_count") == n_flag
    checks["C6_declaration_consistent"] = {"ok": bool(dec) and counts_ok,
                                           "detail": f"声明 owner_unverified_count={dec.get('owner_unverified_count')} vs 逐条标记 {n_flag}"}

    # 判读出数
    alive = len(items_flat)
    by_pass = {}
    for it in items_flat:
        by_pass[it["pass_id"]] = by_pass.get(it["pass_id"], 0) + 1
    owner_dist = {o: 0 for o in OWNERS}
    for it in items_flat:
        owner_dist[it["owner"] if it["owner"] in OWNERS else "other"] = \
            owner_dist.get(it["owner"] if it["owner"] in OWNERS else "other", 0) + 1
    n_disputed = sum(1 for it in items_flat if it["arb"] == "disputed")
    judged = [it for it in items_flat if not it["owner_unverified"]]
    unique = count_independent_events(items_flat)["independent_events"]
    # 判读前置门（第五轮新增）：owner 逐条核未完成前判读不放行（协议 §2 owner 逐条核）
    gate = {"owner_unverified_count": alive - len(judged),
            "owner_verified_count": len(judged),
            "status": "OPEN" if not items_flat or len(judged) == alive else "BLOCKED",
            "rule": "DS 归属/账本判读前置门：owner_unverified 条目 >0 时 BLOCKED（判读可预跑看结构，"
                    "归属指标出数必须等 OPEN）；注意可判读集是单产物口径，与双人对比的"
                    "owner 一致率分母（README 附录 A）是两个不同概念，不得混用"}
    counts = {
        "alive_events": alive,
        "by_pass": by_pass,
        "owner_distribution": owner_dist,
        "arb_disputed": n_disputed,
        "arb_disputed_note": "协议 §4 保守口径：分母含之、分子不含之",
        "judged_events_excluding_owner_unverified": len(judged),
        "judged_events_note": "单产物可判读集口径（owner_unverified 过滤）；≠ 双人 owner 一致率分母",
        "independent_events": unique,
        "independent_event_rule": "协议 §1：跨 pass（牌名,t±2s）一对一带 used 最近匹配去重",
        "gate": gate,
    }
    return checks, counts, items_flat


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="DS 消费端对接冒烟：校验 gt_checked_v1 可消费性 + 判读出数")
    ap.add_argument("--src", required=True, help="gt_checked_<seg>_<version>.json 路径")
    ap.add_argument("--report", default="", help="消费报告 JSON 落盘路径（可选）")
    args = ap.parse_args(argv)
    src = os.path.abspath(args.src)
    if not os.path.isfile(src):
        raise SystemExit(f"[FAIL] 找不到 gt_checked 产物: {src}")
    checks, counts, _items = consume(src)
    n_fail = sum(1 for c in checks.values() if not c["ok"])
    print(f"[DS 消费端对接冒烟] {os.path.basename(src)}")
    for k, c in checks.items():
        print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {k} :: {c['detail']}")
    print(f"  判读出数: 存活 {counts['alive_events']}（by_pass {counts['by_pass']}）")
    print(f"  owner 分布: {counts['owner_distribution']}")
    print(f"  arb=disputed {counts['arb_disputed']} 条（{counts['arb_disputed_note']}）")
    print(f"  可判读集（排除 owner_unverified）: {counts['judged_events_excluding_owner_unverified']}")
    print(f"  独立事件: {counts['independent_events']}")
    print(f"  判读前置门: {counts['gate']['status']}"
          f"（owner 已核 {counts['gate']['owner_verified_count']}/未核 {counts['gate']['owner_unverified_count']}）"
          f"{'——归属指标暂不放行，等校对完成' if counts['gate']['status'] == 'BLOCKED' else ''}")
    verdict = "PASS" if n_fail == 0 else f"FAIL({n_fail})"
    print(f"  结构结论: {verdict}")
    if args.report:
        with open(os.path.abspath(args.report), "w", encoding="utf-8") as f:
            json.dump({"src": src, "checks": checks, "counts": counts,
                       "verdict": verdict}, f, ensure_ascii=False, indent=1)
        print(f"  [OK] 消费报告落盘: {args.report}")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
