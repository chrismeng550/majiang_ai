# -*- coding: utf-8 -*-
"""DD R23（1510）阶段②：打牌↔副露对应关系现状定量（R2/R3 口径，只读缓存重放）。

口径（docs/目标_归属守恒原子状态_20261231.md）：
- 副露事件数：mem.melds 按 action 分（chi/peng/ming_gang；an_gang/bu_gang 当前代码不可能产出——
  _meld_from_labels 只从可见明牌凑，暗杠扣着的 4 张根本不会进检测；分不清的如实标注）；
- 回溯成功率：meld 里 from_track_id 非空（prev 命中=能回溯到哪张牌是谁打的）/ from_player 非空；
- 被吸收牌保账：prev.claimed=True 且 claimed_by 非空——但 history_rows() 排除 claimed 轨迹
  （tm_history.py:32 `not tr.claimed`）→ 牌河账上这张牌"消失"，账面归宿只活在 melds 字典里；
- 错算风险：melds 的 tiles 数（3/4 张）是否被当作打牌计数——查 view_counter/history_sync 等
  消费端是否把副露 3 张计入出牌数；实测用 live_analysis 的 river 口径对照。

红线：assert "280_320" not in cache_name；零生产改动；不造假 GT。
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(ROOT), str(ROOT / "outputs" / "pkg_live"), str(ROOT / "outputs" / "handoff_1350" / "DD")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import owner_chain_eval as OCE
import eval_dynamic_ab as E
from mahjong.vision_auto import _box_in_known
from mahjong.tm_hand_lock import HandStabilizer

PKG = ROOT / "outputs" / "pkg_live"
PHASES = [40.0, 50.0, 60.0]


def replay_phase(cache_name: str, start_t: float) -> dict:
    """B 臂口径回放（现网默认），产出副露事件与打牌账对照。"""
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    _old = os.environ.get("MAHJONG_HAND_LABEL_HINT")
    os.environ["MAHJONG_HAND_LABEL_HINT"] = "0"
    try:
        mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                            strong_refresh_conf=0.90, strong_refresh_any_conf=0.97, ownership=True)
    finally:
        if _old is None:
            os.environ.pop("MAHJONG_HAND_LABEL_HINT", None)
        else:
            os.environ["MAHJONG_HAND_LABEL_HINT"] = _old
    items = pickle.loads((PKG / cache_name).read_bytes())
    items = [it for it in items if float(it["t"]) >= start_t - 1e-9]
    hs = HandStabilizer()
    discards = []          # 常规打牌账（hand 锚 + 全部入河牌）
    n_river_rows = 0
    for it in items:
        t = float(it["t"])
        hand = [str(x) for x in (it.get("hand") or [])]
        hs_res = hs.update(t, hand, observe=True)
        eff = hs_res.get("discard")
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(it.get("motion"), exclude_ids=ids)
        ri = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in it["rows"]]
        mem.update(t, ri, motion=it.get("motion"), fast=False, hand_tiles=hand or None, hand_discard=eff)
        if eff:
            discards.append({"t": round(t, 3), "tile": eff, "src": "hand"})
    melds = [dict(m) for m in mem.melds]
    # 牌河账终局：history_rows 不含 claimed；_gone+_tracks 全链含 claimed/meld 轨迹
    river_rows = mem.history_rows()
    n_river_rows = len(river_rows)
    # 全部被吸收（claimed）的 prev 轨迹
    claimed_tracks = []
    for tr in list(mem._tracks.values()) + list(mem._gone):
        if tr.claimed:
            claimed_tracks.append({
                "track_id": tr.track_id, "seq": tr.seq, "tile": str(tr.label or ""),
                "zone_before": str(tr.zone or ""), "zone_source": str(tr.zone_source or ""),
                "claimed_by": str(tr.claimed_by or ""),
                "ev_hand": bool(tr.ev_hand), "owner_locked": bool(tr.owner_locked),
                "user_fixed": bool(tr.user_fixed),
            })
    # 被吸收进副露（meld_id 非空）的明牌轨迹
    meld_tiles_tracks = []
    for tr in list(mem._tracks.values()) + list(mem._gone):
        if tr.meld_id is not None:
            meld_tiles_tracks.append({
                "track_id": tr.track_id, "seq": tr.seq, "tile": str(tr.label or ""),
                "zone": str(tr.zone or ""), "meld_id": tr.meld_id,
                "in_history_rows": any(r.get("track_id") == tr.track_id for r in river_rows),
            })
    return {
        "n_frames": len(items), "n_hand_discards": len(discards),
        "n_river_rows_final": n_river_rows,
        "melds": melds,
        "claimed_tracks": claimed_tracks,
        "meld_tile_tracks": meld_tiles_tracks,
        "hand_discards": discards,
    }


def eval_cache(cache_name: str) -> dict:
    per = {}
    for ph in PHASES:
        per[str(ph)] = replay_phase(cache_name, ph)
    # 汇总（三相位重叠，melds 按 (player, action, tile, t) 近去重——t 差 <1.5s 视为同一事件）
    all_melds = [m for r in per.values() for m in r["melds"]]
    dedup = []
    for m in sorted(all_melds, key=lambda x: float(x.get("t") or 0)):
        dup = any(abs(float(x.get("t") or 0) - float(m.get("t") or 0)) < 1.5
                  and x.get("player") == m.get("player") and x.get("action") == m.get("action")
                  and x.get("tile") == m.get("tile") for x in dedup)
        if not dup:
            dedup.append(m)
    action_dist = Counter(m.get("action") for m in dedup)
    player_dist = Counter(m.get("player") for m in dedup)
    source_dist = Counter(m.get("source") for m in dedup)
    n_from_track = sum(1 for m in dedup if m.get("from_track_id"))
    n_from_player = sum(1 for m in dedup if m.get("from_player"))
    n_uncertain = sum(1 for m in dedup if m.get("uncertain"))
    n_player_known = sum(1 for m in dedup if m.get("player") in OCE.ZONES)
    claimed_ids = {}
    for r in per.values():
        for c in r["claimed_tracks"]:
            claimed_ids[c["track_id"]] = c
    # claimed 且原本有归属证据（ev_hand/owner_locked/user_fixed）= R2"保账"有依据的
    claimed_with_evidence = sum(1 for c in claimed_ids.values()
                                if c["ev_hand"] or c["owner_locked"] or c["user_fixed"])
    claimed_unknown_zone = sum(1 for c in claimed_ids.values() if c["zone_before"] not in OCE.ZONES)
    # 明牌轨迹是否留在 history_rows（R5：不许双账；实际是"消失"）
    meld_track_ids = {}
    for r in per.values():
        for m in r["meld_tile_tracks"]:
            meld_track_ids[m["track_id"]] = m
    meld_tiles_in_river = sum(1 for m in meld_track_ids.values() if m["in_history_rows"])
    return {
        "per_phase_frames": {k: r["n_frames"] for k, r in per.items()},
        "n_hand_discards_total": sum(r["n_hand_discards"] for r in per.values()),
        "n_river_rows_final_per_phase": {k: r["n_river_rows_final"] for k, r in per.items()},
        "meld_events_dedup": len(dedup),
        "meld_action_dist": dict(action_dist),
        "meld_player_dist": dict(player_dist),
        "meld_source_dist": dict(source_dist),
        "meld_from_track_hit": n_from_track,
        "meld_from_player_hit": n_from_player,
        "meld_player_known": n_player_known,
        "meld_uncertain": n_uncertain,
        "traceback_rate_of_known_player": round(n_from_track / n_player_known, 4) if n_player_known else None,
        "claimed_tracks_dedup": len(claimed_ids),
        "claimed_with_evidence": claimed_with_evidence,
        "claimed_zone_unknown": claimed_unknown_zone,
        "meld_tile_tracks_dedup": len(meld_track_ids),
        "meld_tiles_still_in_river_rows": meld_tiles_in_river,
        "meld_detail": [{k: m.get(k) for k in ("id", "t", "player", "action", "tile", "tiles",
                                               "from_player", "from_tile", "source", "uncertain",
                                               "from_track_id")} for m in dedup],
        "claimed_detail": list(claimed_ids.values()),
    }


def main():
    out = {"note": "B 臂口径（回填关）；三相位重叠已按 (player,action,tile,t±1.5s) 去重；"
                   "an_gang/bu_gang 不可能出现在 mem.melds（_meld_from_labels 只从可见明牌凑）",
           "caches": {}}
    for cache in (OCE.DENSE, OCE.SPARSE):
        r = eval_cache(cache)
        out["caches"][cache] = r
        print(f"[{cache}] melds={r['meld_events_dedup']} actions={r['meld_action_dist']} "
              f"players={r['meld_player_dist']} src={r['meld_source_dist']}", flush=True)
        print(f"    from_track={r['meld_from_track_hit']}/{r['meld_player_known']} "
              f"traceback_rate={r['traceback_rate_of_known_player']} uncertain={r['meld_uncertain']}", flush=True)
        print(f"    claimed_tracks={r['claimed_tracks_dedup']} with_evidence={r['claimed_with_evidence']} "
              f"zone_unknown={r['claimed_zone_unknown']} meld_tiles_in_river={r['meld_tiles_still_in_river_rows']}", flush=True)
        for m in r["meld_detail"]:
            print("    meld:", json.dumps(m, ensure_ascii=False), flush=True)
    # 消费端错算风险：静态检查 view_counter/history_sync 是否把副露 tiles 按张计出牌
    vc_src = (ROOT / "mahjong" / "view_counter.py").read_text(encoding="utf-8")
    hs_src = (ROOT / "mahjong" / "history_sync.py").read_text(encoding="utf-8")
    out["consumer_view_counter_meld_counts_tiles"] = "for t in m" in vc_src or "tiles" in vc_src and "discard" in vc_src
    out["consumer_history_sync_meld_tile_n"] = "n = " in hs_src and 'ming_gang": 4' in hs_src
    (HERE / "meld_ledger_anatomy_1510.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved meld_ledger_anatomy_1510.json", flush=True)


if __name__ == "__main__":
    main()
