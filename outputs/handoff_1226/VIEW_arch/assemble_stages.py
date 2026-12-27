# -*- coding: utf-8 -*-
"""VIEW_arch V4：按 6 段渐进抽离 build_glasses_view，每段生成后独立做 10 场景输出哈希对照。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
SRC = ROOT / "mahjong/glasses.py"
DST = ROOT / "mahjong/view_assemble.py"
BAK = ROOT / "outputs/handoff_1226/VIEW_arch/glasses.py.before_viewarch5"
OUT = ROOT / "outputs/handoff_1226/VIEW_arch"

EOL = "\r\n"
# (名称, 函数名, 原文件行范围 1-based inclusive, 签名, 返回 dict 表达式, glasses.py 中的调用替换文本)
SEGMENTS = [
    (
        "S1_auto_inputs", "assemble_auto_inputs", (173, 210),
        "(auto_result: Any, owner_enabled: bool) -> dict[str, Any]",
        '{"auto": auto, "auto_available": auto_available, "auto_hand": auto_hand, "auto_hand_rows": auto_hand_rows, '
        '"auto_table_all": auto_table_all, "auto_melds": auto_melds, "auto_table": auto_table, '
        '"auto_river_src": auto_river_src, "turn": turn, "region": region, "hand_locked": hand_locked}',
        [
            "    _ai = assemble_auto_inputs(auto_result, owner_enabled)",
            *[f'    {v} = _ai["{v}"]' for v in (
                "auto", "auto_available", "auto_hand", "auto_hand_rows", "auto_table_all",
                "auto_melds", "auto_table", "auto_river_src", "turn", "region", "hand_locked")],
        ],
    ),
    (
        "S2_rivers_counter", "assemble_rivers_and_counter", (221, 350),
        "(events: Sequence[Event], auto: Mapping[str, Any], auto_river_src: Sequence[Mapping[str, Any]], "
        "auto_table_all: Sequence[Mapping[str, Any]], auto_melds: Sequence[Mapping[str, Any]], "
        "effective_own: Sequence[str], rules: Mapping[str, Any], doc: Any, owner_enabled: bool) -> dict[str, Any]",
        '{"spec": spec, "auto_unmarked": auto_unmarked, "extra_visible": extra_visible, "rivers": rivers, '
        '"pending": pending, "order_check": order_check, "auto_table_by_zone": auto_table_by_zone, '
        '"counter": counter, "river_source": river_source, "remaining": remaining, '
        '"unseen_total": unseen_total, "mark_issues": mark_issues, "marked_rivers": marked_rivers}',
        [
            "    _rc = assemble_rivers_and_counter(",
            "        events, auto, auto_river_src, auto_table_all, auto_melds,",
            "        effective_own, rules, doc, owner_enabled,",
            "    )",
            *[f'    {v} = _rc["{v}"]' for v in (
                "spec", "auto_unmarked", "extra_visible", "rivers", "pending", "order_check",
                "auto_table_by_zone", "counter", "river_source", "remaining", "unseen_total",
                "mark_issues", "marked_rivers")],
        ],
    ),
    (
        "S3_hand_state", "assemble_hand_and_state", (352, 390),
        "(analysis: Mapping[str, Any], events: Sequence[Event], auto_table: Sequence[Mapping[str, Any]], "
        "effective_own: Sequence[str], manual_hand: Sequence[str], rules: Mapping[str, Any], "
        "meta: Mapping[str, Any], mark_issues: Sequence[Mapping[str, Any]], "
        "remaining: Mapping[str, int], analyze_hand: Any) -> dict[str, Any]",
        '{"state": state, "records": records, "observer": observer, "players": players, "phase": phase, '
        '"my_melds": my_melds, "rule_meta": rule_meta, "checks": checks, '
        '"hand_analysis": hand_analysis, "hidden_inference": hidden_inference}',
        [
            "    _hs = assemble_hand_and_state(",
            "        analysis, events, auto_table, effective_own, manual_hand,",
            "        rules, meta, mark_issues, remaining, analyze_hand,",
            "    )",
            *[f'    {v} = _hs["{v}"]' for v in (
                "state", "records", "observer", "players", "phase", "my_melds",
                "rule_meta", "checks", "hand_analysis", "hidden_inference")],
        ],
    ),
    (
        "S4_notes", "assemble_notes", (392, 617),
        "(phase: str, auto: Mapping[str, Any], auto_available: bool, auto_melds: Sequence[Mapping[str, Any]], "
        "auto_table: Sequence[Mapping[str, Any]], effective_own: Sequence[str], manual_hand: Sequence[str], "
        "rivers: Mapping[str, Any], pending: Sequence[Mapping[str, Any]], order_check: Mapping[str, Any], "
        "remaining: Mapping[str, int], unseen_total: int, mark_issues: Sequence[Mapping[str, Any]], "
        "records: list[dict[str, Any]], state: Mapping[str, Any], players: Sequence[Mapping[str, Any]], "
        "observer: str, hand_locked: bool, region: Any, turn: Mapping[str, Any], "
        "events: Sequence[Event], meta: Mapping[str, Any], owner_enabled: bool, "
        "hand_analysis: Mapping[str, Any]) -> list[str]",
        "notes",
        [
            "    notes = assemble_notes(",
            "        phase, auto, auto_available, auto_melds, auto_table, effective_own,",
            "        manual_hand, rivers, pending, order_check, remaining, unseen_total,",
            "        mark_issues, records, state, players, observer, hand_locked, region,",
            "        turn, events, meta, owner_enabled, hand_analysis,",
            "    )",
        ],
    ),
    (
        "S5_opponents", "assemble_opponents", (619, 658),
        "(river_source: str, players: Sequence[Mapping[str, Any]], observer: str, "
        "rivers: Mapping[str, Any], hidden_inference: Mapping[str, Any]) -> list[dict[str, Any]]",
        "opponents",
        [
            "    opponents = assemble_opponents(river_source, players, observer, rivers, hidden_inference)",
        ],
    ),
    (
        "S6_result", "assemble_view_result", (660, 754),
        "(meta: Mapping[str, Any], t: float, phase: str, auto: Mapping[str, Any], auto_available: bool, "
        "auto_table: Sequence[Mapping[str, Any]], auto_melds: Sequence[Mapping[str, Any]], "
        "auto_hand_rows: Sequence[Mapping[str, Any]], hand_source: str, hand_locked: bool, region: Any, "
        "state: Mapping[str, Any], records: list[dict[str, Any]], river_source: str, "
        "marked_rivers: Mapping[str, Any], counter: Sequence[Mapping[str, Any]], "
        "effective_own: Sequence[str], checks: Sequence[Mapping[str, Any]], "
        "hand_analysis: Mapping[str, Any], hidden_inference: Mapping[str, Any], "
        "auto_table_by_zone: Mapping[str, Any], turn: Mapping[str, Any], "
        "order_check: Mapping[str, Any], opponents: Sequence[Mapping[str, Any]], "
        "notes: Sequence[str], analysis: Mapping[str, Any], owner_enabled: bool, "
        "rule_meta: Mapping[str, Any], mark_issues: Sequence[Mapping[str, Any]], "
        "observer: str, pending: Sequence[Mapping[str, Any]], "
        "rivers: Mapping[str, Any], unseen_total: int) -> dict[str, Any]",
        "None",
        [
            "    return assemble_view_result(",
            "        meta, t, phase, auto, auto_available, auto_table, auto_melds,",
            "        auto_hand_rows, hand_source, hand_locked, region, state, records,",
            "        river_source, marked_rivers, counter, effective_own, checks,",
            "        hand_analysis, hidden_inference, auto_table_by_zone,",
            "        turn, order_check, opponents, notes, analysis, owner_enabled, rule_meta,",
            "        mark_issues, observer, pending, rivers, unseen_total,",
            "    )",
        ],
    ),
]

HEADER = (
    "# -*- coding: utf-8 -*-" + EOL +
    '"""智能眼镜视图装配子函数（从 glasses.build_glasses_view 按职责逐段抽离）。' + EOL +
    EOL +
    "所有函数体均逐字来源于原 build_glasses_view，仅显式传参并返回中间结果；" + EOL +
    "调用顺序与中间计算顺序由 ``mahjong.glasses.build_glasses_view`` 统一编排。" + EOL +
    '"""' + EOL +
    "from __future__ import annotations" + EOL + EOL +
    "import os" + EOL +
    "from typing import Any, Mapping, Optional, Sequence" + EOL + EOL +
    "from .events import PLAYERS, Event" + EOL +
    "from .rules import get_tile_spec" + EOL +
    "from .turn_order import order_check_from_view" + EOL +
    "from .glasses import (" + EOL +
    "    FINISHED, PHASE_LABELS, PLAYING, UNKNOWN_ZONE, UNOWNED_ZONE, WAITING," + EOL +
    "    _hidden_inference_block," + EOL +
    ")" + EOL +
    "from .view_counter import (" + EOL +
    "    compute_tile_counter, find_mark_issues, group_tile_counter," + EOL +
    "    hainan_hand_facts, marks_before_deal, qiqihar_ting_checks," + EOL +
    ")" + EOL +
    "from .view_rivers import (" + EOL +
    "    _latest_event_for_view, _turn_for_view, _turn_notes, build_rivers," + EOL +
    ")" + EOL + EOL + EOL
)


def build_stage(k: int) -> None:
    with BAK.open("r", encoding="utf-8", newline="") as f:
        base_lines = f.read().splitlines(keepends=True)

    # 从后往前替换，保证原行号有效
    out_lines = list(base_lines)
    for seg in reversed(SEGMENTS[:k]):
        _, _, (lo, hi), _, _, call_lines = seg
        out_lines[lo - 1:hi] = [ln + EOL for ln in call_lines]

    # 顶部 lazy import（仅导入本阶段已生成函数）
    fn_names = [s[1] for s in SEGMENTS[:k]]
    imports = ["    from .hand_analysis import analyze_hand", "    from .view_assemble import ("]
    for i in range(0, len(fn_names), 3):
        imports.append("        " + ", ".join(fn_names[i:i + 3]) + ",")
    imports.append("    )")
    anchor = "    from .hand_analysis import analyze_hand" + EOL
    text = "".join(out_lines)
    assert anchor in text
    text = text.replace(anchor, EOL.join(imports) + EOL, 1)
    with SRC.open("w", encoding="utf-8", newline="") as f:
        f.write(text)

    # 生成 view_assemble.py（逐字搬 body，末尾追加 return）
    parts = [HEADER]
    for _, fn, (lo, hi), sig, ret, _ in SEGMENTS[:k]:
        body = "".join(base_lines[lo - 1:hi]).rstrip(EOL)
        ret_line = f"    return {ret}" if ret != "None" else ""
        parts.append(f"def {fn}{sig}:" + EOL + body + (EOL + ret_line if ret_line else "") + EOL + (EOL * 3))
    with DST.open("w", encoding="utf-8", newline="") as f:
        f.write("".join(parts))


def main() -> None:
    before = json.loads((OUT / "equiv_assemble_before.json").read_text(encoding="utf-8"))
    stages = {}
    for k, seg in enumerate(SEGMENTS, 1):
        build_stage(k)
        tag = f"stage{k}"
        subprocess.run(
            [str(ROOT / ".venv/Scripts/python.exe"), "-X", "utf8",
             str(OUT / "equiv_assemble.py"), tag],
            check=True, capture_output=True, text=True, cwd=str(ROOT),
        )
        cur = json.loads((OUT / f"equiv_assemble_{tag}.json").read_text(encoding="utf-8"))
        assert cur == before, f"stage {k} ({seg[0]}) hash mismatch!"
        stages[seg[0]] = {"function": seg[1], "lines": seg[2], "all_10_scenarios_match": True,
                          "sha256": cur}
        print(f"stage {k}/6 {seg[0]} ({seg[1]}): 10/10 hashes MATCH", flush=True)
    (OUT / "assemble_stages.json").write_text(json.dumps(stages, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
