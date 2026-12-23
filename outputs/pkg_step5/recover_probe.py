# -*- coding: utf-8 -*-
"""回放里 turn_recovered / 确定归属行的时间分布（诊断链恢复是否发生）。"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live_audit"))
sys.path.insert(0, str(HERE))

import ab_step5b as ab  # noqa: E402
from mahjong.table_memory import TableMemory  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.tiles import BASIC_TILE_NAMES  # noqa: E402

COPIES = {t: 4 for t in BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]
ZONES = {"我", "下家", "对家", "上家"}
recs = [json.loads(l) for l in (ROOT / "outputs/pkg_step4/replay_detection_cache.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
origin = ab._load_origin()
for seg in ("40-100s", "280-320s"):
    mem = TableMemory(
        COPIES, turn_order=("我", "下家", "对家", "上家"), start_player="我",
        lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
        quality_weighting=True, live_tracking=True, live_turn_recovery=True,
        turn_recover_streak=2, assoc_margin=0.20, occlude_after=4,
        live_meld_turn=True, live_ambiguity_pass=True, live_flag_release_hits=3,
        origin_weak_mode=True, meld_recall_v2=True, meld_pending_pairs=True,
        meld_zone_lookup=lambda b: meld_zone_of_box(b, 1920, 1080),
    )
    src_cnt = Counter()
    certain_times = []
    recover_times = []
    for r in recs:
        if r["seg"] != seg:
            continue
        t = float(r["t"])
        rows = ab._enrich(r.get("rows") or [], seg, t, origin)
        mem.update(t, rows, fast=False, hand_tiles=HAND)
        for x in mem.rows():
            if x.get("meld") or x.get("claimed"):
                continue
            src = str(x.get("zone_source") or "")
            certain = str(x.get("zone") or "") in ZONES and not x.get("zone_uncertain")
            if certain:
                src_cnt["certain:" + src] += 1
                if src == "turn_recovered":
                    recover_times.append(round(t, 1))
                elif src in ("turn", "origin", "hand", "claim", "meld"):
                    certain_times.append((round(t, 1), src, x.get("tile")))
            else:
                src_cnt["unc:" + src] += 1
    print(seg, json.dumps(dict(src_cnt.most_common()), ensure_ascii=False))
    print("  certain non-recovered:", certain_times[:12])
    print("  recovered at:", sorted(set(recover_times))[:20])
    print("  melds:", [(m["t"], m["player"], m["tile"], m["action"]) for m in mem.melds])
