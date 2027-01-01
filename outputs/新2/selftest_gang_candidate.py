# -*- coding: utf-8 -*-
"""新2 C 线自检：gang_candidate 纯函数 + 与 Qwen CandidateEvent 字段对齐 + F8 降权曲线。

运行：.venv/Scripts/python.exe -X utf8 outputs/新2/selftest_gang_candidate.py
退出码 0 = 全过；非 0 = 断言失败（打印失败项）。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mahjong import gang_candidate as GC  # noqa: E402

FAILED: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}{(' :: ' + detail) if detail else ''}")
    if not cond:
        FAILED.append(name)


def main() -> int:
    # ---- 1. 证据分级 ----
    g = GC.grade_gang_evidence({"hand_same_tile_drop4": True, "claimed_discard_evidence": True})
    check("tier A when >=2 strong", g["tier"] == "A", g["reason"])
    g = GC.grade_gang_evidence({"hand_same_tile_drop4": True})
    check("tier B when 1 strong", g["tier"] == "B", g["reason"])
    g = GC.grade_gang_evidence({"turn_skip": True})
    check("tier C when weak only", g["tier"] == "C", g["reason"])
    g = GC.grade_gang_evidence({"hand_same_tile_drop4": True, "claimed_discard_evidence": True,
                                "same_time_peng_duplicate": True})
    check("tier C when contradiction", g["tier"] == "C", g["reason"])
    g = GC.grade_gang_evidence({})
    check("empty evidence -> no tier", g["tier"] == "", g["reason"])

    # ---- 2. A 级精确率门槛 ----
    gate = GC.a_tier_precision_gate(0, 0)
    check("gate no samples not passed", gate["pass"] is False and gate["precision"] is None)
    gate = GC.a_tier_precision_gate(20, 19)
    check("gate 19/20=0.95 pass", gate["pass"] is True and gate["precision"] == 0.95, str(gate))
    gate = GC.a_tier_precision_gate(20, 18)
    check("gate 18/20=0.90 fail", gate["pass"] is False, str(gate))

    # ---- 3. gang_source 决策顺序 ----
    meld = {"tile": "南风", "from_track_id": None}
    s = GC.gang_source_of(meld, claimed_tiles=["南风"])
    check("claimed tile -> claimed_discard", s == "claimed_discard", s)
    s = GC.gang_source_of({"tile": "南风", "from_track_id": 83})
    check("from_track_id -> claimed_discard", s == "claimed_discard", s)
    s = GC.gang_source_of(meld, same_time_peng_duplicate=True, claimed_tiles=["南风"])
    check("duplicate overrides claimed", s == "duplicate_of_peng", s)
    s = GC.gang_source_of(meld, hand_same_tile_drop4=True)
    check("hand -4 -> hand_self_drawn", s == "hand_self_drawn", s)
    s = GC.gang_source_of(meld, has_prior_peng_same_tile=True)
    check("prior peng -> peng_upgrade", s == "peng_upgrade", s)
    s = GC.gang_source_of(meld)
    check("default -> unknown_no_discard_evidence", s == "unknown_no_discard_evidence", s)

    # ---- 4. 账本影响 ----
    e = GC.gang_ledger_effect("claimed_discard")
    check("claimed_discard -> discard_kept True/rows 1", e["discard_kept"] is True and e["rows"] == 1)
    for src in ("hand_self_drawn", "peng_upgrade", "duplicate_of_peng", "unknown_no_discard_evidence"):
        e = GC.gang_ledger_effect(src)
        check(f"{src} -> 0 rows", e["discard_kept"] is False and e["rows"] == 0
              and e["reason_code"] == f"gang_source:{src}", str(e))
    e = GC.gang_ledger_effect("bogus")
    check("invalid gang_source -> 0 rows + reason", e["rows"] == 0 and "invalid" in e["reason_code"])

    # ---- 5. 未知牌名显式建模 + Qwen 字段对齐 ----
    try:
        import dataclasses
        from mahjong.event_shadow import CandidateEvent
        qfields = tuple(f.name for f in dataclasses.fields(CandidateEvent))
        # 版本兼容：Qwen 1710 基线 CandidateEvent 15 字段；v2 在途追加 obs_frames/anchor_source 共 17 字段。
        # 对齐口径 = 我们字段表以 Qwen 字段为前缀（前 len(qfields) 个逐一同名同序），可额外向后兼容多出的 2 个。
        check("CANDIDATE_EVENT_FIELDS superset-ordered over Qwen CandidateEvent fields",
              tuple(GC.CANDIDATE_EVENT_FIELDS[:len(qfields)]) == qfields
              and len(GC.CANDIDATE_EVENT_FIELDS) >= len(qfields),
              f"qwen={len(qfields)} ours={len(GC.CANDIDATE_EVENT_FIELDS)}")
    except Exception as exc:  # pragma: no cover
        check("import event_shadow for field alignment", False, repr(exc))

    ev = GC.make_gang_candidate_event(ceid=1, t_first=10.0, t_last=10.5, gang_kind="an_gang")
    check("unknown tile -> posterior {} + tile_unknown", ev["posterior"] == {} and ev["tile_unknown"] is True)
    check("unknown tile -> confirmed_names 0", ev["confirmed_names"] == 0)
    check("all aligned fields present", all(k in ev for k in GC.CANDIDATE_EVENT_FIELDS))
    check("is_unknown_posterior({}) True", GC.is_unknown_posterior({}) is True)
    check("is_unknown_posterior({'1万':1.0}) False", GC.is_unknown_posterior({"1万": 1.0}) is False)

    # ---- 6. F8 hint 超时降权曲线 ----
    check("age 0 -> 1.0", GC.hint_timeout_weight(0.0) == 1.0)
    check("age 0.8 -> 1.0", GC.hint_timeout_weight(0.8) == 1.0)
    mid = GC.hint_timeout_weight(1.9)
    check("age 1.9 -> 0.5 linear", abs(mid - 0.5) < 1e-9, str(mid))
    check("age 3.0 -> 0.0", GC.hint_timeout_weight(3.0) == 0.0)
    check("age 9.0 -> 0.0", GC.hint_timeout_weight(9.0) == 0.0)
    check("negative age -> 0.0 (no future hint)", GC.hint_timeout_weight(-0.3) == 0.0)
    check("should_anchor age 0.5 True", GC.hint_should_anchor(0.5) is True)
    check("should_anchor age 2.8 False", GC.hint_should_anchor(2.8) is False)

    print(f"\nTOTAL FAILED: {len(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
