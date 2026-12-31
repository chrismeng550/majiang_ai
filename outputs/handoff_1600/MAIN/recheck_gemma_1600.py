# -*- coding: utf-8 -*-
"""MAIN r29 独立复算 GEMMA 1600：两缓存 B 臂重放，按 live_server 墓碑注入条件与
summary() tentative_dropped 口径自算，与 wiring_metrics.json 对照。零改动、禁读 280_320。"""
import json
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for p in (str(ROOT), str(ROOT / "outputs" / "pkg_live"), str(ROOT / "outputs" / "handoff_1350" / "DD")):
    sys.path.insert(0, p)

import eval_dynamic_ab as E  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402
from mahjong.tm_hand_lock import HandStabilizer  # noqa: E402

PKG = ROOT / "outputs" / "pkg_live"


def run(cache: str, start: float) -> dict:
    assert "280_320" not in cache, "HOLDOUT_FORBIDDEN"
    os.environ["MAHJONG_HAND_LABEL_HINT"] = "0"
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97, ownership=True)
    items = [it for it in pickle.loads((PKG / cache).read_bytes()) if float(it["t"]) >= start - 1e-9]
    hs = HandStabilizer()
    for it in items:
        t = float(it["t"])
        hand = [str(x) for x in (it.get("hand") or [])]
        eff = hs.update(t, hand, observe=True).get("discard")
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(it.get("motion"), exclude_ids=ids)
        ri = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in it["rows"]]
        mem.update(t, ri, motion=it.get("motion"), fast=False, hand_tiles=hand or None, hand_discard=eff)
    river = mem.history_rows()
    hseq = {r.get("seq") for r in river}
    alltr = list(mem._tracks.values()) + list(mem._gone)
    tent = sum(1 for tr in alltr if not tr.confirmed and not getattr(tr, "predeal", False))
    tomb = [{"seq": int(tr.seq), "tile": str(tr.label or "?"), "claimed_by": str(tr.claimed_by or "")}
            for tr in alltr
            if getattr(tr, "claimed", False) and getattr(tr, "confirmed", False)
            and tr.meld_id is None and tr.seq not in hseq
            and str(getattr(tr, "claimed_by", "") or "")]
    claimed_state = {tr.track_id: (tr.meld_id, bool(tr.confirmed), int(tr.seq), str(tr.zone or ""))
                     for tr in alltr if tr.claimed}
    n_denom = sum(1 for r in river if not r.get("meld") and not r.get("claimed") and not r.get("predeal"))
    return {"tentative_dropped": tent, "tombstones": tomb, "n_river": len(river),
            "denom_non_meld": n_denom, "claimed_state": claimed_state}


def main() -> None:
    out = {}
    for cache, ph in (("cache_dyn_40_100_s3.pkl", 40.0), ("cache_dyn_40_100.pkl", 40.0)):
        r = run(cache, ph)
        out[cache] = r
        print(cache, "tentative_dropped =", r["tentative_dropped"], "river_rows =", r["n_river"])
        print("  tombstones:", json.dumps(r["tombstones"], ensure_ascii=False))
        print("  claimed_state(track: meld_id,confirmed,seq,zone):", r["claimed_state"])
    (Path(__file__).resolve().parent / "recheck_gemma_1600_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved recheck_gemma_1600_result.json")


if __name__ == "__main__":
    main()
