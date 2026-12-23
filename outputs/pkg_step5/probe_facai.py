# -*- coding: utf-8 -*-
"""探针：40-100s 回放里 发财(66-70s) 轨迹状态 + 缓存手牌差分时间线。"""
import json
import sys
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_step5"))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live_audit"))
import ab_step5b as ab  # noqa: E402
from mahjong.table_memory import TableMemory  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.tiles import BASIC_TILE_NAMES  # noqa: E402

COPIES = {t: 4 for t in BASIC_TILE_NAMES}
recs = [json.loads(l) for l in (ROOT / "outputs/pkg_step4/replay_detection_cache.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
origin = ab._load_origin()
mem = TableMemory(
    COPIES, turn_order=("我", "下家", "对家", "上家"), start_player="我",
    lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
    quality_weighting=True, live_tracking=True, live_turn_recovery=True,
    turn_recover_streak=2, assoc_margin=0.20, occlude_after=4,
    live_meld_turn=True, live_ambiguity_pass=True, live_flag_release_hits=3,
    origin_weak_mode=True, meld_recall_v2=True, meld_pending_pairs=True,
    meld_zone_lookup=lambda b: meld_zone_of_box(b, 1920, 1080),
)
prev_hand = None
for r in recs:
    if r["seg"] != "40-100s":
        continue
    t = float(r["t"])
    if not (63 <= t <= 74):
        # 仍要喂前面的帧保持状态连续
        pass
    rows = ab._enrich(r.get("rows") or [], r["seg"], t, origin)
    cur_hand = r.get("hand") or None
    hd = ab._hand_diff_discard(prev_hand, cur_hand)
    mem.update(t, rows, fast=False, hand_tiles=cur_hand or ab.HAND, hand_discard=hd)
    if cur_hand:
        prev_hand = cur_hand
    if 65 <= t <= 74:
        fc = [x for x in mem.rows() if str(x.get("tile")) == "发财"]
        print(f"t={t:5.1f} hand_discard={hd} hint={mem._hand_hint} "
              f"last_player={mem._last_player} certain={mem._turn_certain} "
              f"发财rows={[(x['track_id'], x['zone'], x['zone_source'], x['zone_uncertain'],
                          bool(x.get('collision')), bool(x.get('pending_association')),
                          bool(x.get('confirmed'))) for x in fc]}")
