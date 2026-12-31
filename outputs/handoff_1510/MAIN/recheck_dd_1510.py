# -*- coding: utf-8 -*-
"""MAIN r29 独立复算：DD 1510（打牌↔副露对应关系解剖）。

不誊写报告：主线自写 B 臂重放（LABEL_HINT=0、ownership 开）直读 melds/claimed/meld 轨迹，
与落盘 meld_ledger_anatomy_1510.json 逐项对照；三相位去重自实现（±1.5s）；
消费端错算风险代码亲验（view_counter/history_sync）；代码锚点核验。
红线：assert 禁读 280_320；零改动。产出 recheck_dd_1510_result.json。
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(ROOT), str(ROOT / "outputs" / "pkg_live"), str(ROOT / "outputs" / "handoff_1350" / "DD")):
    if p not in sys.path:
        sys.path.insert(0, p)

import owner_chain_eval as OCE  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402
from mahjong.tm_hand_lock import HandStabilizer  # noqa: E402

PKG = ROOT / "outputs" / "pkg_live"
PHASES = [40.0, 50.0, 60.0]


def replay(cache_name: str, start_t: float) -> dict:
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    old = os.environ.get("MAHJONG_HAND_LABEL_HINT")
    os.environ["MAHJONG_HAND_LABEL_HINT"] = "0"
    try:
        mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                            strong_refresh_conf=0.90, strong_refresh_any_conf=0.97, ownership=True)
    finally:
        if old is None:
            os.environ.pop("MAHJONG_HAND_LABEL_HINT", None)
        else:
            os.environ["MAHJONG_HAND_LABEL_HINT"] = old
    items = [it for it in pickle.loads((PKG / cache_name).read_bytes())
             if float(it["t"]) >= start_t - 1e-9]
    hs = HandStabilizer()
    n_hand = 0
    for it in items:
        t = float(it["t"])
        hand = [str(x) for x in (it.get("hand") or [])]
        eff = hs.update(t, hand, observe=True).get("discard")
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(it.get("motion"), exclude_ids=ids)
        ri = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in it["rows"]]
        mem.update(t, ri, motion=it.get("motion"), fast=False, hand_tiles=hand or None, hand_discard=eff)
        n_hand += int(bool(eff))
    river = mem.history_rows()
    claimed = {}
    meld_tracks = {}
    for tr in list(mem._tracks.values()) + list(mem._gone):
        if tr.claimed:
            claimed[tr.track_id] = {"track_id": tr.track_id, "seq": tr.seq,
                                    "tile": str(tr.label or ""), "zone_before": str(tr.zone or ""),
                                    "zone_source": str(tr.zone_source or ""),
                                    "claimed_by": str(tr.claimed_by or ""),
                                    "ev_hand": bool(tr.ev_hand), "owner_locked": bool(tr.owner_locked),
                                    "user_fixed": bool(tr.user_fixed)}
        if tr.meld_id is not None:
            meld_tracks[tr.track_id] = {"track_id": tr.track_id,
                                        "in_history_rows": any(r.get("track_id") == tr.track_id for r in river)}
    return {"n_frames": len(items), "n_hand": n_hand, "n_river": len(river),
            "melds": [dict(m) for m in mem.melds],
            "claimed": claimed, "meld_tracks": meld_tracks}


def summarize(per: dict[str, dict]) -> dict:
    all_melds = [m for r in per.values() for m in r["melds"]]
    dedup: list[dict] = []
    for m in sorted(all_melds, key=lambda x: float(x.get("t") or 0)):
        if not any(abs(float(x.get("t") or 0) - float(m.get("t") or 0)) < 1.5
                   and x.get("player") == m.get("player") and x.get("action") == m.get("action")
                   and x.get("tile") == m.get("tile") for x in dedup):
            dedup.append(m)
    n_pk = sum(1 for m in dedup if m.get("player") in OCE.ZONES)
    n_ft = sum(1 for m in dedup if m.get("from_track_id"))
    ids: dict[int, dict] = {}
    mt: dict[int, dict] = {}
    for r in per.values():
        ids.update(r["claimed"])
        mt.update(r["meld_tracks"])
    return {
        "n_hand_discards_total": sum(r["n_hand"] for r in per.values()),
        "n_river_per_phase": {k: r["n_river"] for k, r in per.items()},
        "meld_events_dedup": len(dedup),
        "meld_action_dist": dict(Counter(m.get("action") for m in dedup)),
        "meld_player_dist": dict(Counter(m.get("player") for m in dedup)),
        "meld_source_dist": dict(Counter(m.get("source") for m in dedup)),
        "meld_from_track_hit": n_ft,
        "meld_from_player_hit": sum(1 for m in dedup if m.get("from_player")),
        "meld_player_known": n_pk,
        "meld_uncertain": sum(1 for m in dedup if m.get("uncertain")),
        "traceback_rate": round(n_ft / n_pk, 4) if n_pk else None,
        "claimed_tracks_dedup": len(ids),
        "claimed_with_evidence": sum(1 for c in ids.values()
                                     if c["ev_hand"] or c["owner_locked"] or c["user_fixed"]),
        "claimed_zone_unknown": sum(1 for c in ids.values() if c["zone_before"] not in OCE.ZONES),
        "meld_tile_tracks_dedup": len(mt),
        "meld_tiles_still_in_river_rows": sum(1 for m in mt.values() if m["in_history_rows"]),
        "meld_detail": [{k: m.get(k) for k in ("id", "t", "player", "action", "tile", "from_player",
                                               "from_tile", "source", "uncertain", "from_track_id")}
                        for m in dedup],
    }


def main() -> None:
    stored = json.loads((ROOT / "outputs/handoff_1510/DD/meld_ledger_anatomy_1510.json").read_text(encoding="utf-8"))
    keys = ("n_hand_discards_total", "meld_events_dedup", "meld_action_dist", "meld_player_dist",
            "meld_source_dist", "meld_from_track_hit", "meld_from_player_hit", "meld_player_known",
            "meld_uncertain", "claimed_tracks_dedup", "claimed_with_evidence", "claimed_zone_unknown",
            "meld_tile_tracks_dedup", "meld_tiles_still_in_river_rows")
    out = {"caches": {}, "notes": {}}
    all_ok = True
    pers = {}
    for cache in (OCE.DENSE, OCE.SPARSE):
        per = {str(ph): replay(cache, ph) for ph in PHASES}
        pers[cache] = per
        mine = summarize(per)
        theirs = stored["caches"][cache]
        diffs = {k: (mine[k], theirs.get(k)) for k in keys if mine[k] != theirs.get(k)}
        tb_mine, tb_theirs = mine["traceback_rate"], theirs.get("traceback_rate_of_known_player")
        tb_match = (tb_mine == tb_theirs) or (tb_mine is not None and tb_theirs is not None
                                              and abs(tb_mine - tb_theirs) < 0.0002)
        all_ok &= (not diffs) and tb_match
        out["caches"][cache] = {"main": mine, "diffs": diffs,
                                "traceback": {"main": tb_mine, "dd": tb_theirs, "match": tb_match},
                                "n_river_per_phase_main": mine["n_river_per_phase"],
                                "n_river_per_phase_dd": theirs.get("n_river_rows_final_per_phase")}
        print(f"[{cache}] diffs={len(diffs)} traceback {tb_mine} vs DD {tb_theirs}", flush=True)
        for m in mine["meld_detail"]:
            print("   meld:", json.dumps(m, ensure_ascii=False), flush=True)
    # claimed 明细直读（含 R2 侧物理疑点核对：被吸收牌 zone_before==claimed_by 的笔）
    for cache in (OCE.DENSE, OCE.SPARSE):
        ids: dict[int, dict] = {}
        for r in pers[cache].values():
            ids.update(r["claimed"])
        out["caches"][cache]["claimed_detail_main"] = list(ids.values())
        out["caches"][cache]["claim_selfabsorb_suspect"] = [
            {"track_id": c["track_id"], "zone_before": c["zone_before"], "claimed_by": c["claimed_by"]}
            for c in ids.values() if c["zone_before"] and c["zone_before"] == c["claimed_by"]]
    out["notes"]["all_core_numbers_match"] = all_ok
    (HERE / "recheck_dd_1510_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved; all_core_numbers_match =", all_ok, flush=True)


if __name__ == "__main__":
    main()
