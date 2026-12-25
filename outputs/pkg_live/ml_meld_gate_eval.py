# -*- coding: utf-8 -*-
"""ML 副露成员准入候选评估（只读 pkl 缓存 + 等价复刻 _detect_melds 的 monkeypatch，不改生产）。

评估维度：
  - 假副露条数（成员含非当前观测轨迹 / 2-track_ids 碰白板 / from=occluded）；
  - 副露引起的牌河条目进出（被 meld_id / claimed 划走又回流的 track_id 数）；
  - churn（L.eval_frames 的 removed/renamed/order_inv）；
  - 同口径 P/R/Top1。
调参只在稠密+稀疏，留出只在 final 终验一次。
"""
from __future__ import annotations
import collections
import contextlib
import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import a_fp_filter_eval as A  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402
from mahjong.table_memory import TableMemory, tile_distance, ZONES  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.ml_meld_member_gate_cand import meld_member_eligible  # noqa: E402

RESULTS_JSON = LIVE / "ml_meld_gate_results.json"


def make_detect_melds_gated(gate_cfg: dict[str, Any]):
    """等价复刻 TableMemory._detect_melds，仅注入 recent / prevs 两处候选门。"""
    def _detect(self: TableMemory, t: float) -> None:
        def _meld_zone(box):
            if self.meld_zone_lookup is None:
                return ""
            with contextlib.suppress(Exception):
                return str(self.meld_zone_lookup(box) or "")
            return ""

        gone_ids = {getattr(g, "track_id", None) for g in getattr(self, "_gone", ())}

        def pass_member(tr, *, visible: bool) -> bool:
            if not gate_cfg.get("enabled", True):
                return True
            if visible:
                return meld_member_eligible(
                    tr, meld_zone_of=self.meld_zone_lookup, zones=ZONES,
                    require_observed=True, max_misses=gate_cfg.get("recent_max_misses", 0),
                    require_meld_zone=False,  # 已在 recent 构造里按副露带过滤
                    in_gone=(getattr(tr, "track_id", None) in gone_ids),
                )
            # prev（补全弃牌）：默认只排除 occluded/tentative 与 _gone，允许 misses>0（刚消失的弃牌）
            if gate_cfg.get("prev_gate", False):
                if getattr(tr, "track_id", None) in gone_ids and not gate_cfg.get("prev_allow_gone", False):
                    return False
                if str(getattr(tr, "state", "")) in ("TENTATIVE", "OCCLUDED"):
                    return False
                if gate_cfg.get("prev_max_misses", 999) < int(getattr(tr, "misses", 0) or 0):
                    return False
            return True

        if self.live_tracking and self.meld_zone_lookup is not None:
            recent = [
                tr for tr in self._tracks.values()
                if tr.live and not tr.hidden and tr.meld_id is None
                and not tr.claimed and not tr.event_frozen
                and tr.misses <= 1
                and not self._is_predeal(tr) and tr.zone_source not in ("user", "mark")
                and (tr.label or self._top(tr)[0])
                and _meld_zone(tr.settled_box if (tr.settled and tr.settled_box) else tr.box) in ZONES
                and pass_member(tr, visible=True)
            ]
        else:
            recent = [
                tr for tr in self._tracks.values()
                if tr.live and tr.confirmed and not tr.hidden and tr.meld_id is None
                and not tr.claimed and not tr.event_frozen
                and tr.misses == 0
                and not self._is_predeal(tr) and tr.zone_source not in ("user", "mark")
                and (t - float(tr.first_t)) <= max(self.meld_window, 4.0)
                and (tr.label or self._top(tr)[0])
                and pass_member(tr, visible=True)
            ]
        if len(recent) < 2:
            return
        recent.sort(key=lambda tr: tr.seq)
        used: set[int] = set()
        history = self._history()
        for i, seed in enumerate(recent):
            if seed.track_id in used:
                continue
            cluster = [seed]
            cluster_ids = {seed.track_id}
            grew = True
            while grew:
                grew = False
                for other in recent:
                    if other.track_id in used or other.track_id in cluster_ids:
                        continue
                    if self.live_tracking:
                        if _meld_zone(other.box) != _meld_zone(seed.box):
                            continue
                    elif abs(float(other.first_t) - float(seed.first_t)) > self.meld_window:
                        continue
                    if any(tile_distance(other.box, m.box) <= 1.35 for m in cluster):
                        cluster.append(other)
                        cluster_ids.add(other.track_id)
                        grew = True
            if len(cluster) < 2:
                continue
            labels = [str(tr.label or self._top(tr)[0] or "") for tr in cluster]
            if (self.meld_pending_pairs and len(cluster) == 2
                    and labels[0] == labels[1] and labels[0] and self.live_tracking):
                zone = _meld_zone(cluster[0].box)
                if zone in ZONES:
                    self._register_pending_meld(zone, labels[0], [tr.track_id for tr in cluster], t)
            first_seq = min(tr.seq for tr in cluster)
            prevs = [
                tr for tr in history
                if tr.meld_id is None and not tr.claimed and tr.seq < first_seq
                and self._missing(tr) and abs(float(tr.last_t) - float(t)) <= 6.0
                and pass_member(tr, visible=False)
            ]
            prevs.sort(key=lambda tr: tr.seq, reverse=True)

            candidates = []
            visible_kind = self._meld_from_labels(labels)
            if visible_kind is not None:
                action, tile, tiles = visible_kind
                need = collections.Counter(tiles)
                chosen = []
                for tr, label in zip(cluster, labels):
                    if need.get(label, 0) > 0:
                        chosen.append(tr)
                        need[label] -= 1
                if not any(need.values()) and len(chosen) == len(tiles):
                    prev_match = None
                    for prev in prevs:
                        prev_label = str(prev.label or self._top(prev)[0] or "")
                        if prev_label in tiles:
                            prev_match = prev
                            break
                    together = self.live_tracking or (
                        max(float(tr.first_t) for tr in chosen) - min(float(tr.first_t) for tr in chosen)
                    ) <= 1.0
                    if prev_match is not None or together:
                        if prev_match is None and self.meld_zone_lookup is not None:
                            zone_hits = 0
                            for tr in chosen:
                                with contextlib.suppress(Exception):
                                    if str(self.meld_zone_lookup(tr.box) or "") in ZONES:
                                        zone_hits += 1
                            if zone_hits == 0:
                                continue
                        candidates.append((prev_match, action, tile, tiles, chosen))
            else:
                for prev in prevs:
                    prev_label = str(prev.label or self._top(prev)[0] or "")
                    if not prev_label:
                        continue
                    kind = self._meld_from_labels(labels + [prev_label])
                    if kind is None:
                        continue
                    action, tile, tiles = kind
                    need = collections.Counter(tiles)
                    if need.get(prev_label, 0) <= 0:
                        continue
                    need[prev_label] -= 1
                    chosen = []
                    for tr, label in zip(cluster, labels):
                        if need.get(label, 0) > 0:
                            chosen.append(tr)
                            need[label] -= 1
                    if any(need.values()) or len(chosen) != len(tiles) - 1:
                        continue
                    candidates.append((prev, action, tile, tiles, chosen))
            if len(candidates) != 1:
                if self.meld_recall_v2 and len(candidates) >= 2:
                    scored = sorted(
                        ((self._meld_candidate_score(c[0], c[4]), c) for c in candidates),
                        key=lambda x: -x[0])
                    if scored[0][0] - scored[1][0] >= self.meld_candidate_margin:
                        prev, action, tile, tiles, chosen = scored[0][1]
                    else:
                        continue
                else:
                    continue
            prev, action, tile, tiles, chosen = candidates[0]
            if action == "gang":
                action = "ming_gang"
            zone_votes = collections.Counter()
            if self.meld_zone_lookup is not None:
                for tr in chosen:
                    with contextlib.suppress(Exception):
                        zp = str(self.meld_zone_lookup(tr.box) or "")
                        if zp in ZONES:
                            zone_votes[zp] += 1.0
            zone_player = ""
            if zone_votes:
                zp_top, zp_n = zone_votes.most_common(1)[0]
                if zp_n >= max(2, len(chosen) - 1):
                    zone_player = zp_top
            votes = collections.Counter()
            for tr in chosen:
                if tr.origin_zone in ZONES and tr.origin_conf >= self.origin_min_conf:
                    votes[tr.origin_zone] += float(tr.origin_conf)
            if zone_player:
                player, uncertain, source = zone_player, False, "meld_zone"
            elif votes:
                player = votes.most_common(1)[0][0]
                total_votes = float(sum(votes.values())) or 1.0
                uncertain = (float(votes[player]) / total_votes) < self.origin_strong_conf
                source = "origin"
            elif prev is not None and prev.zone in ZONES:
                player = self._next_of(prev.zone) if prev.zone in ZONES else ""
                uncertain, source = True, "claim"
            else:
                zones = [tr.det_zone for tr in chosen if tr.det_zone in ZONES]
                player = zones[0] if zones and len(set(zones)) == 1 else ""
                uncertain, source = True, "meld_visual"
            dup_meld = None
            for old_m in self.melds:
                if (old_m.get("player") != player or old_m.get("action") != action
                        or old_m.get("tile") != tile):
                    continue
                old_boxes = list(old_m.get("boxes") or [])
                if not old_boxes:
                    for _tid in (old_m.get("track_ids") or []):
                        _ot = self._tracks.get(int(_tid)) if str(_tid).isdigit() else None
                        if _ot is not None:
                            old_boxes.append(list(_ot.box))
                if old_boxes and all(
                    any(tile_distance(tr.box, ob) <= 1.8 for ob in old_boxes) for tr in chosen
                ):
                    dup_meld = old_m
                    break
            if dup_meld is not None:
                for tr in chosen:
                    tr.meld_id = int(dup_meld["id"])
                    tr.zone = player
                    tr.zone_source = "meld"
                    tr.zone_uncertain = False
                    tr.owner_unknown = False
                    tr.zone_conf = 0.9
                    tr.decided = True
                    tr.confirmed = True
                    tr.conflict = False
                    used.add(tr.track_id)
                if prev is not None:
                    prev.claimed = True
                    prev.claimed_by = player
                if player in ZONES:
                    self._next_override = player
                    self._turn_certain = True
                    self._set_meld_override(player)
                break
            meld_id = self._next_meld_id
            self._next_meld_id += 1
            for tr in chosen:
                tr.meld_id = meld_id
                tr.zone = player
                tr.zone_source = "meld"
                tr.zone_uncertain = uncertain
                tr.owner_unknown = bool(uncertain) or player not in ZONES
                tr.zone_conf = 0.9 if (not uncertain and player in ZONES) else 0.5
                tr.decided = True
                tr.confirmed = True
                tr.conflict = False
                tr.claimed = False
                used.add(tr.track_id)
            from_tile = ""
            if prev is not None:
                prev.claimed = True
                prev.claimed_by = player
                from_tile = str(prev.label or self._top(prev)[0] or "")
            self.melds.append({
                "id": meld_id, "t": round(float(chosen[0].first_t), 3),
                "player": player, "action": action, "tile": tile, "tiles": list(tiles),
                "from_player": (prev.zone or "") if prev is not None else "",
                "from_tile": from_tile, "source": source, "uncertain": bool(uncertain),
                "track_ids": [tr.track_id for tr in chosen],
                "from_track_id": prev.track_id if prev is not None else None,
                "boxes": [[round(float(v), 1) for v in tr.box] for tr in chosen],
            })
            if prev is not None:
                self._add_fix(t, prev, from_tile,
                              f"Previous discard claimed as {player or '?'} {action} {tile}")
            if player in ZONES:
                self._next_override = player
                self._turn_certain = not uncertain
                self._set_meld_override(player)
            else:
                self._next_override = None
                self._turn_certain = False
            if self.meld_pending_pairs:
                for tr in chosen:
                    tr.pending_meld = False
                self.pending_melds = [pm for pm in self.pending_melds
                                      if not (pm.get("player") == player and pm.get("tile") == tile)]
            break
    return _detect


def replay_cache(cache_name: str, gate_cfg: dict[str, Any]) -> dict[str, Any]:
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    TableMemory._detect_melds = make_detect_melds_gated(gate_cfg)
    frames = []
    seen_melds = set()
    melds = []
    # 副露引起的牌河条目进出：被 meld_id 划走又回到未归属视图的 track_id
    claimed_out = set()
    reappear = 0
    prev_view_ids = set()
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        gone_ids = {getattr(g, "track_id", None) for g in getattr(mem, "_gone", [])}
        for m in mem.melds:
            if m["id"] in seen_melds:
                continue
            seen_melds.add(m["id"])
            flagged = False
            if m.get("action") in ("peng", "ming_gang") and len(m.get("track_ids") or []) < 3:
                flagged = True
            for tid in m.get("track_ids") or []:
                tr = mem._tracks.get(tid)
                if tr is None or tid in gone_ids or int(getattr(tr, "misses", 0) or 0) > 0 \
                        or str(getattr(tr, "state", "")) in ("TENTATIVE", "OCCLUDED"):
                    flagged = True
            ftid = m.get("from_track_id")
            if ftid is not None:
                ftr = mem._tracks.get(ftid) or next((g for g in mem._gone if g.track_id == ftid), None)
                if ftr is not None and (str(getattr(ftr, "state", "")) in ("OCCLUDED", "TENTATIVE")
                                         or int(getattr(ftr, "misses", 0) or 0) > 0):
                    flagged = True
            melds.append({"t": round(float(t), 3), "id": m["id"], "action": m.get("action"),
                          "tile": m.get("tile"), "n_tids": len(m.get("track_ids") or []),
                          "from_track_id": ftid, "suspect": flagged})
        hr = mem.history_rows()
        v = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
        v = filter_dead_history_rows(v, hide_occluded=True)
        v = _filter_hand_band_history(v, [], 1920, 1080)
        v = apply_fp_filter(v, now_t=float(t), tracks=all_tr)
        view = [{"tile": str(r.get("tile") or ""), "box": list(r.get("box") or []), "track_id": r.get("track_id")}
                for r in v]
        cur_ids = {r.get("track_id") for r in view}
        for tid in cur_ids - prev_view_ids:
            if tid in claimed_out:
                reappear += 1
        # 记录本帧被副露划走的 track_id
        for tr in all_tr:
            if tr.meld_id is not None or tr.claimed:
                claimed_out.add(tr.track_id)
        prev_view_ids = cur_ids
        frames.append((float(t), view))
    return {"frames": frames, "melds": melds, "n_suspect_melds": sum(1 for m in melds if m["suspect"]),
            "n_melds": len(melds), "n_meld_reappear": reappear}


def brief(replay_out, seg):
    m = A.brief_metrics(L.eval_frames(replay_out["frames"], seg))
    return {"P": m["precision"], "R": m["recall"], "top1": m["top1"],
            "churn": [m["churn"]["removed_events"], m["churn"]["renamed_at_pos_events"],
                      m["churn"]["order_inversions"]],
            "n_melds": replay_out["n_melds"], "n_suspect_melds": replay_out["n_suspect_melds"],
            "n_meld_reappear": replay_out["n_meld_reappear"],
            "melds": replay_out["melds"]}


CONFIGS = [
    ("baseline", {"enabled": False}),
    ("recent_m0", {"enabled": True, "recent_max_misses": 0, "prev_gate": False}),
    ("recent_m1", {"enabled": True, "recent_max_misses": 1, "prev_gate": False}),
    ("recent_m0_prevnoclu", {"enabled": True, "recent_max_misses": 0, "prev_gate": True, "prev_max_misses": 999}),
    ("recent_m0_prev_m10", {"enabled": True, "recent_max_misses": 0, "prev_gate": True, "prev_max_misses": 10}),
    ("recent_m0_prev_m5", {"enabled": True, "recent_max_misses": 0, "prev_gate": True, "prev_max_misses": 5}),
    ("recent_m0_prev_nogone", {"enabled": True, "recent_max_misses": 0, "prev_gate": True,
                               "prev_max_misses": 999, "prev_allow_gone": False}),
    ("recent_m1_prev_m10", {"enabled": True, "recent_max_misses": 1, "prev_gate": True, "prev_max_misses": 10}),
]


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "tune"
    caches = (A.CACHE_DENSE, A.CACHE_SPARSE) if mode == "tune" else (A.CACHE_DENSE, A.CACHE_SPARSE, A.CACHE_HOLDOUT)
    out = {}
    for cache_name, seg, tag in caches:
        out[tag] = {}
        for name, cfg in CONFIGS:
            r = brief(replay_cache(cache_name, cfg), seg)
            out[tag][name] = r
            print(f"{tag:8s} {name:22s} P={r['P']:.4f} R={r['R']:.4f} top1={r['top1']:.4f} "
                  f"churn={r['churn']} melds={r['n_melds']} suspect={r['n_suspect_melds']} reappear={r['n_meld_reappear']}", flush=True)
    RESULTS_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
