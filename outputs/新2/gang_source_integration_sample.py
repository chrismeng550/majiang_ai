# -*- coding: utf-8 -*-
"""新2 C 线第三轮：gang_source 与 DD 账本联调样例（只读，不改 tm_melds.py）。

做三件事：
1. 对真机 60–160s 两趟账本（ledger_pass_00/01）里每条杠类副露：
   - 复现 DD 现行调用形态 ``gang_source_of(m, same_time_peng_duplicate=_dup)``（_dup=同玩家同牌有 peng）；
   - 给出推荐调用形态 ``gang_source_for_ledger_meld(m, melds, slots=..., claimed_tiles=...)``（含 1s 同刻窗、
     先验碰、claimed、track span 弱/矛盾证据）；
   - 列出两种调用得到的 gang_source 与 gang_ledger_effect（discard_kept / rows / reason_code）。
2. 用 DD 的 ``TableMemory.meld_ledger_rows()``（只读调用，不修改）在
   MAHJONG_GANG_SOURCE_LEDGER=0 / 1 两种环境下对同一批 melds 出账，记录行差异
   （验证五值枚举接入后的真实行为：gang_skipped 替代 absorbed）。
3. 落盘 outputs/新2/gang_source_integration_sample.json。
运行：.venv/Scripts/python.exe -X utf8 outputs/新2/gang_source_integration_sample.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mahjong import gang_candidate as GC  # noqa: E402

HERE = Path(__file__).resolve().parent
LEDGERS = {
    "ledger_pass_00": ROOT / "outputs/handoff_1610/GEMMA/ledger_pass_00.json",
    "ledger_pass_01": ROOT / "outputs/handoff_1610/GEMMA/ledger_pass_01.json",
}


def _is_gang_meld(m: dict[str, Any]) -> bool:
    action = str(m.get("action") or "")
    return ("gang" in action) or len(m.get("tiles") or []) >= 4


def _dd_current_dup(m: dict[str, Any], melds: list[dict[str, Any]]) -> bool:
    """DD 1730 现行 _dup：同玩家同牌另有 peng（未加时间窗）。"""
    return any(
        str(o.get("action") or "") == "peng"
        and str(o.get("player") or "") == str(m.get("player") or "")
        and str(o.get("tile") or "") == str(m.get("tile") or "")
        and o is not m
        for o in melds
    )


def _ledger_rows_with_gate(melds: list[dict[str, Any]], gate: str) -> list[dict[str, Any]]:
    """用 DD 的 TableMemory.meld_ledger_rows() 出账（只读；只塞 melds，轨道为空）。"""
    from mahjong.table_memory import TableMemory

    saved = os.environ.get("MAHJONG_GANG_SOURCE_LEDGER")
    try:
        if gate is None:
            os.environ.pop("MAHJONG_GANG_SOURCE_LEDGER", None)
        else:
            os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = gate
        mem = TableMemory()
        mem.melds = [dict(m) for m in melds]
        rows = mem.meld_ledger_rows()
    finally:
        if saved is None:
            os.environ.pop("MAHJONG_GANG_SOURCE_LEDGER", None)
        else:
            os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = saved
    return [
        {"kind": r.get("kind"), "meld_id": r.get("meld_id"), "action": r.get("action"),
         "tile": r.get("tile"), "by_player": r.get("by_player"),
         "reason_code": r.get("reason_code"), "absorbed_track_id": r.get("absorbed_track_id")}
        for r in rows
    ]


def main() -> int:
    out: dict[str, Any] = {"passes": {}, "summary": {}}
    src_counts_dd, src_counts_full = {}, {}
    for name, path in LEDGERS.items():
        raw = json.loads(path.read_text(encoding="utf-8"))
        led = raw.get("ledger") or raw
        melds = list(led.get("melds") or [])
        claimed_tiles = [str(c.get("tile")) for c in (led.get("claimed") or []) if c.get("tile")]
        slots = led.get("slots") or {}
        gangs = [m for m in melds if _is_gang_meld(m)]
        items = []
        for m in gangs:
            dup_dd = _dd_current_dup(m, melds)
            dup_win = GC.same_time_peng_duplicate(m, melds)
            prior = GC.prior_peng_same_tile(m, melds)
            span = GC.track_first_t_span(m.get("track_ids") or (), slots)
            # DD 现行调用形态
            src_dd = GC.gang_source_of(m, same_time_peng_duplicate=dup_dd)
            eff_dd = GC.gang_ledger_effect(src_dd)
            # 推荐全证据调用
            full = GC.gang_source_for_ledger_meld(
                m, melds, slots=slots, claimed_tiles=claimed_tiles)
            src_counts_dd[src_dd] = src_counts_dd.get(src_dd, 0) + 1
            src_counts_full[full["gang_source"]] = src_counts_full.get(full["gang_source"], 0) + 1
            items.append({
                "id": m.get("id"), "t": m.get("t"), "player": m.get("player"),
                "action": m.get("action"), "tile": m.get("tile"),
                "n_tiles": len(m.get("tiles") or []),
                "from_track_id": m.get("from_track_id"),
                "track_ids": m.get("track_ids"),
                "claimed_tiles": claimed_tiles,
                "dd_current_dup": dup_dd,
                "same_time_peng_duplicate_1s": dup_win,
                "prior_peng": prior,
                "track_first_t_span_s": None if span is None else round(span, 3),
                "dd_current_call": {"gang_source": src_dd, "effect": eff_dd},
                "recommended_call": {
                    "gang_source": full["gang_source"],
                    "effect": full["gang_ledger_effect"],
                    "evidence_codes": full["evidence_codes"],
                    "tier": full["tier"],
                },
            })
        rows0 = _ledger_rows_with_gate(melds, None)
        rows1 = _ledger_rows_with_gate(melds, "1")
        diff = {
            "gate0_n_rows": len(rows0),
            "gate1_n_rows": len(rows1),
            "gate1_gang_skipped": [r for r in rows1 if r["kind"] == "gang_skipped"],
            "gate0_has_gang_skipped": any(r["kind"] == "gang_skipped" for r in rows0),
            "gate1_gang_rows": [r for r in rows1 if r["action"] in ("gang", "ming_gang")],
            "gate0_gang_rows": [r for r in rows0 if r["action"] in ("gang", "ming_gang")],
        }
        out["passes"][name] = {
            "n_melds": len(melds), "n_gang_melds": len(gangs),
            "gang_items": items, "dd_meld_ledger_rows_diff": diff,
        }
        print(f"== {name}: melds={len(melds)} gang={len(gangs)}")
        for it in items:
            print(f"  id={it['id']} t={it['t']} {it['player']} {it['action']} {it['tile']} "
                  f"dd_src={it['dd_current_call']['gang_source']} "
                  f"full_src={it['recommended_call']['gang_source']} "
                  f"ev={it['recommended_call']['evidence_codes']}")
        print(f"  DD meld_ledger_rows gate0={diff['gate0_n_rows']} gate1={diff['gate1_n_rows']} "
              f"gang_skipped(gate1)={len(diff['gate1_gang_skipped'])}")

    out["summary"] = {
        "dd_current_call_sources": src_counts_dd,
        "recommended_call_sources": src_counts_full,
        "finding_action_gang_not_in_claim_actions":
            "DD meld_ledger_rows 的 claim_actions=('chi','peng','ming_gang') 不含 'gang' → "
            "ledger_pass_00 的 action='gang' 在 gate0/gate1 都不出账（新2 的 gang_source 能判它，"
            "是否纳入账由 DD 裁决）",
        "finding_dup_window":
            "DD 现行 _dup 未加时间窗；新2 提供 same_time_peng_duplicate(meld, melds, tol_s=1.0) 可直接替换",
    }
    (HERE / "gang_source_integration_sample.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("summary:", json.dumps(out["summary"], ensure_ascii=False))
    print("saved", HERE / "gang_source_integration_sample.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
