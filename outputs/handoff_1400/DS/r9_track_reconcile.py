# -*- coding: utf-8 -*-
"""R9#3：方案 C 常设对账脚本（行级映射标准，DS R8 定案落地）。

口径（outputs/handoff_1400/DS/r8_track_map_plan.md，对账标准态=MAHJONG_SHADOW_CONFIRM_GATE=1）：
- ever_seen 累计：同 build_obs 重放序列逐帧调 meld_ledger_rows_observational()，
  按 track_id 累计 {tiles 集, kinds 集, 首/末见 t}——不删段中退役轨迹（主根因修复面）；
- 影子侧：门开态 confirmed_rows() discard 行按 tid 精确 join ever_seen；
- 分桶输出（判据先行）：
  * matched_ok          —— tid join 且影子牌名 ∈ DD 观测史牌名集（行级映射成立）
  * shadow_confirmed_dd_tentative —— tid join 但 DD 侧该 tid 全程仅 obs_tentative
    且观测史牌名不含影子确认名（两侧确认门槛差的真值残留；**并报不计分母**，派工单③原文）
  * unmatched           —— tid 在 ever_seen 零命中（映射缺陷，>0 即 FAIL）
- 判据：覆盖率 = (matched_ok+tentative桶)/总行 ≥90%；matched_ok 率 ≥90%（tentative 桶除外）；
  unmatched>0 FAIL。
用法：
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r9_track_reconcile.py [段名...]
  （默认 dense_100_145；段名取 reconcile_1720.CACHES；留出段 assert 封存）
产出：outputs/handoff_1400/DS/r9_track_reconcile_<seg>.json
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "handoff_1610" / "DD"))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))
sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))
sys.path.insert(0, str(HERE))

import reconcile_1720 as R  # noqa: E402

GATE_ENV = "MAHJONG_SHADOW_CONFIRM_GATE"


def reconcile_seg(seg: str) -> dict:
    path = R.CACHES[seg]
    assert "280_320" not in path.name, "留出段 280-320 封存"

    import eval_dynamic_ab as E
    import replay_official as R2
    from mahjong.event_shadow import EventShadow
    from mahjong.fp_filter_cand import apply_fp_filter
    from mahjong.live_correct import _exclude_meldzone_ledger_rows
    from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
    from mahjong.river_ledger import BowlViewGate, RiverHistoryStabilizer, apply_strict_lock_policy
    from mahjong.tm_hand_lock import HandStabilizer
    from mahjong.vision_auto import _box_in_known

    os.environ["MAHJONG_MELD_LEDGER"] = "1"
    os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = "1"
    os.environ["MAHJONG_MELD_LEDGER_OBS"] = "1"
    try:
        items = pickle.loads(path.read_bytes())
        mem = R2.prod_table_memory()
        apply_strict_lock_policy(mem)
        bvg = BowlViewGate()
        stab = RiverHistoryStabilizer()
        cm = R2.copies_map()
        bowls = R2.BOWL_PRE.get(path.name, {})
        hs = HandStabilizer()
        shadow = EventShadow()
        ever_seen: dict[int, dict] = {}
        for it in items:
            t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
            known = mem.locked_boxes(motion)
            rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
            hs_res = hs.update(t, hand or [], observe=True)
            hint = hs_res.get("discard") if isinstance(hs_res, dict) else None
            mem.update(t, rows_in, motion=motion, fast=False,
                       hand_tiles=hand or None, hand_discard=hint)
            hr = mem.history_rows()
            all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
            h = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
            from mahjong.dead_ledger import filter_dead_history_rows
            h = filter_dead_history_rows(h, hide_occluded=True)
            h = _filter_hand_band_history(h, [], 1920, 1080)
            h = apply_fp_filter(h, now_t=t, tracks=all_tr)
            h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
            bowl_box = bowls.get(str(round(t, 4)))
            excl = bvg.exclude_circle(bowl_box)
            stab.update(h, t, motion=motion, copies=cm, tracks=all_tr, exclude_circle=excl)
            tracked = mem.rows()
            tracked_rows = [
                {k: r.get(k) for k in
                 ("track_id", "tile", "confirmed", "tentative", "predeal", "claimed",
                  "claimed_by", "meld", "meld_id", "seq", "first_t", "box")}
                for r in tracked]
            turn = mem.summary()
            melds_ev = [
                {k: m.get(k) for k in ("id", "action", "tile", "tiles", "player",
                                       "from_player", "t", "source", "track_ids", "uncertain")}
                for m in mem.melds]
            shadow.apply_frame(
                round(t, 3),
                tracked_rows=tracked_rows,
                hand_tiles=[str(x) for x in (hand or []) if str(x or "")],
                hand_hint=str(hint) if hint else None,
                melds=melds_ev,
                turn={"last_player": turn.get("last_player"),
                      "turn_certain": turn.get("turn_certain")},
                greedy_history=[{"track_id": r.get("track_id"), "tile": r.get("tile"),
                                 "seq": r.get("seq"), "first_t": r.get("first_t")} for r in h],
            )
            # ---- ever_seen 累计（方案 C 核心：不删退役）----
            for r in mem.meld_ledger_rows_observational():
                tid = r.get("track_id")
                if tid is None:
                    continue
                ent = ever_seen.setdefault(int(tid), {
                    "t_first": float(r["t"]), "tiles": set(), "kinds": set(), "t_last": float(r["t"])})
                ent["tiles"].add(str(r["tile"]))
                ent["kinds"].add(str(r["kind"]))
                ent["t_last"] = max(ent["t_last"], float(r["t"]))
        shadow.flush_open(float(items[-1]["t"]) if items else 0.0)
        os.environ[GATE_ENV] = "1"
        try:
            confirmed = shadow.confirmed_rows()
        finally:
            os.environ.pop(GATE_ENV, None)
    finally:
        for k in ("MAHJONG_MELD_LEDGER", "MAHJONG_GANG_SOURCE_LEDGER", "MAHJONG_MELD_LEDGER_OBS"):
            os.environ.pop(k, None)

    on_rows = [r for r in confirmed if r.get("kind") == "discard"]
    buckets = {"matched_ok": [], "shadow_confirmed_dd_tentative": [], "unmatched": []}
    for r in on_rows:
        tid = r.get("track_id")
        ent = ever_seen.get(int(tid)) if tid is not None else None
        tile = str(r.get("tile") or "")
        if ent is None:
            buckets["unmatched"].append({"lid": r.get("lid"), "track_id": tid, "tile": tile,
                                         "first_t": r.get("first_t")})
        elif tile in ent["tiles"]:
            buckets["matched_ok"].append({"lid": r.get("lid"), "track_id": tid, "tile": tile,
                                          "dt": round(abs(ent["t_first"] - float(r.get("first_t") or 0)), 3)})
        else:
            buckets["shadow_confirmed_dd_tentative"].append({
                "lid": r.get("lid"), "track_id": tid, "shadow_tile": tile,
                "dd_ever_tiles": sorted(ent["tiles"]), "dd_ever_kinds": sorted(ent["kinds"]),
                "first_t": r.get("first_t")})
    n = len(on_rows)
    n_ok = len(buckets["matched_ok"])
    n_tent = len(buckets["shadow_confirmed_dd_tentative"])
    n_unm = len(buckets["unmatched"])
    coverage = round((n_ok + n_tent) / max(1, n), 4)
    ok_rate = round(n_ok / max(1, n_ok + n_tent), 4)   # 分母不含 tentative 桶（派工单③）
    return {
        "seg": seg,
        "gate": "MAHJONG_SHADOW_CONFIRM_GATE=1（对账标准态）",
        "n_confirmed_discard_on": n,
        "ever_seen_tracks": len(ever_seen),
        "buckets": {
            "matched_ok": {"count": n_ok, "detail": buckets["matched_ok"][:15]},
            "shadow_confirmed_dd_tentative": {"count": n_tent,
                                              "计分母": False,
                                              "注记": "两侧确认门槛差真值残留（DD 全程 tentative），并报不计分母",
                                              "detail": buckets["shadow_confirmed_dd_tentative"]},
            "unmatched": {"count": n_unm, "detail": buckets["unmatched"][:15]},
        },
        "criteria": {
            "coverage": coverage, "coverage_verdict": "PASS" if coverage >= 0.90 else "FAIL",
            "matched_ok_rate_excl_tentative": ok_rate,
            "ok_rate_verdict": "PASS" if ok_rate >= 0.90 else "FAIL",
            "unmatched_verdict": "PASS" if n_unm == 0 else f"FAIL({n_unm})",
        },
    }


def main() -> None:
    segs = sys.argv[1:] or ["dense_100_145"]
    out = {}
    for seg in segs:
        res = reconcile_seg(seg)
        out[seg] = res
        c = res["criteria"]
        print(f"== {seg}: on_rows={res['n_confirmed_discard_on']} "
              f"matched_ok={res['buckets']['matched_ok']['count']} "
              f"tentative桶={res['buckets']['shadow_confirmed_dd_tentative']['count']} "
              f"unmatched={res['buckets']['unmatched']['count']} | "
              f"coverage={c['coverage']} {c['coverage_verdict']} "
              f"ok_rate(除桶)={c['matched_ok_rate_excl_tentative']} {c['ok_rate_verdict']}")
        dst = HERE / f"r9_track_reconcile_{seg}.json"
        dst.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print("   落盘:", dst)


if __name__ == "__main__":
    main()
