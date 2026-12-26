# -*- coding: utf-8 -*-
"""MAHJONG_RECHECK_CONFLICT 关闭时的回放 + pick_recheck_ids 快照 SHA256（锁定逐字节一致）。"""
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs/pkg_live"))

import eval_dynamic_ab as E  # noqa: E402
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402


def snap_for_env(sched_val, r8_val="0"):
    if sched_val is None:
        os.environ.pop("MAHJONG_RECHECK_CONFLICT", None)
    else:
        os.environ["MAHJONG_RECHECK_CONFLICT"] = sched_val
    os.environ["MAHJONG_ML_R8_STALE_REPLACE"] = r8_val
    os.environ.pop("MAHJONG_WHITE_FIX", None)

    items = pickle.loads((ROOT / "outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl").read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    out = []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        out.append({
            "t": t, "ids": ids, "n_known_boxes": len(known),
            "recheck_last": {str(k): v for k, v in sorted(mem._recheck_last.items())},
            "history": h, "fixes": list(mem.fixes),
        })
    blob = json.dumps(out, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest(), blob.decode("utf-8")


if __name__ == "__main__":
    out_dir = ROOT / "outputs/handoff_1226/ML_r10"
    res = {}
    for name, sv, rv in [("unset", None, "0"), ("0", "0", "0"), ("0_r8on", "0", "1")]:
        h, blob = snap_for_env(sv, rv)
        res[name] = h
        (out_dir / f"sched_off_snapshot_{name}.json").write_text(blob, encoding="utf-8")
    print(json.dumps(res, indent=2))
