# -*- coding: utf-8 -*-
"""生成开关关闭（env 未设 / '0' / 'false'）时的确定性回放快照，用于验证逐字节一致。"""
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


def snap_for_env(env_val):
    if env_val is None:
        os.environ.pop("MAHJONG_ML_R8_STALE_REPLACE", None)
    else:
        os.environ["MAHJONG_ML_R8_STALE_REPLACE"] = env_val
    items = pickle.loads((ROOT / "outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl").read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    out = []
    for it in items[:120]:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        tracks = [
            {"tid": int(tr.track_id), "label": tr.label, "label_source": tr.label_source,
             "votes": {k: round(float(v), 6) for k, v in sorted(tr.votes.items())},
             "conflict": bool(tr.conflict), "box": [round(float(x), 4) for x in tr.box], "hits": tr.hits}
            for tr in sorted(all_tr, key=lambda x: int(x.track_id))
        ]
        out.append({"t": t, "history": h, "tracks": tracks, "fixes": list(mem.fixes),
                    "label_conflicts": list(mem.label_conflicts)})
    blob = json.dumps(out, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest(), blob.decode("utf-8")


if __name__ == "__main__":
    out_dir = ROOT / "outputs/handoff_1226/ML_r9"
    hashes = {}
    for name, val in [("unset", None), ("0", "0"), ("false", "false")]:
        h, blob = snap_for_env(val)
        hashes[name] = h
        (out_dir / f"off_snapshot_{name}.json").write_text(blob, encoding="utf-8")
    print(json.dumps(hashes, indent=2))
