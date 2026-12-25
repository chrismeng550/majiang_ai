# -*- coding: utf-8 -*-
"""RT-R6 两个窄化候选的运行时 monkeypatch 实现（不改生产代码）。

候选 A（缩短/改造副露候补窗口）：
  - `pending_window_s`：把 _decide/_chain 的 6.0s 候补窗口缩短为 W（秒）；
  - `keep_pending_visible`：候补期间不隐藏（保留在 _chain / 视图里，只标 zone_source='meld_zone'、不进事件）。
候选 B（碰/杠成组至少 1 张已确认成员）：
  - `min_confirmed_members`：chosen 可见成员中 `confirmed and label is not None and state!='tentative'` 的下限；
  - `max_tentative_frames`：可见成员 tentative 连续帧数上限（0=不限）。
  - 注意：只对可见 members 施加，不对 `prev`（刚打出被碰拿走的真弃牌，天生 misses>0/occluded）施加——
    遵守 ML 已证伪的 misses==0 硬门教训。
"""
from __future__ import annotations
import collections
import contextlib
from typing import Any

from mahjong.table_memory import TableMemory, tile_distance, ZONES

# 生产 _decide(2028) 与 _chain(1344) 的候补窗口常量
DEFAULT_PENDING_WINDOW_S = 6.0


def make_chain_patch(orig_chain, pending_window_s: float, keep_pending_visible: bool):
    """包装 TableMemory._chain：候补窗口 W<6 时把 age>W 的 meld_zone 候补放回链；keep_visible 时全部放回。"""
    def _patched(self: TableMemory):
        out = list(orig_chain(self))
        if not keep_pending_visible and pending_window_s >= DEFAULT_PENDING_WINDOW_S:
            return out
        now = float(self._last_t if self._last_t is not None else 0.0)
        in_ids = {tr.track_id for tr in out}
        for tr in self._history():
            if tr.track_id in in_ids:
                continue
            if tr.meld_id is not None or tr.pending_association:
                continue
            if str(getattr(tr, "zone_source", "")) != "meld_zone":
                continue
            age = now - float(tr.first_t)
            if keep_pending_visible or age > pending_window_s:
                out.append(tr)
                in_ids.add(tr.track_id)
        out.sort(key=lambda tr: tr.seq)
        return out
    return _patched


def make_decide_patch(orig_decide, pending_window_s: float):
    """包装 _decide：候补窗口 W<6 时，age>W 的牌不再被标 meld_zone 隐藏，而是继续走正常归属判定。"""
    def _patched(self, tr, prev, t, *, replay):
        # 仅在“即将命中 6s 候补分支且 age>W”时跳过：调用原 _decide 会把 age<=6 的牌标 meld_zone；
        # 为不改变其它逻辑，我们在调用前临时把 self._last_t 视为触发年龄 >6 的值不现实，
        # 因此改为：调用原 _decide 后，若该牌被标 meld_zone 且 age>W，清除候补标记并重新判定归属。
        orig_decide(self, tr, prev, t, replay=replay)
        now = float(self._last_t if self._last_t is not None else t)
        if (str(getattr(tr, "zone_source", "")) == "meld_zone" and tr.meld_id is None
                and (now - float(tr.first_t)) > pending_window_s):
            tr.zone_source = "det"
            tr.zone_uncertain = True
            tr.owner_unknown = True
            tr.decided = False
            tr.conflict = False
            tr.zone_conf = 0.0
            orig_decide(self, tr, prev, t, replay=replay)
    return _patched


def make_detect_melds_patch(min_confirmed_members: int, max_tentative_frames: int, tent_frames: dict):
    """等价复刻 _detect_melds，只在 chosen 可见成员上注入候选 B 的确认门槛。"""
    def _detect(self: TableMemory, t: float) -> None:
        def _meld_zone(box):
            if self.meld_zone_lookup is None:
                return ""
            with contextlib.suppress(Exception):
                return str(self.meld_zone_lookup(box) or "")
            return ""

        def chosen_ok(chosen):
            if min_confirmed_members <= 0 and max_tentative_frames <= 0:
                return True
            n_conf = sum(1 for tr in chosen
                         if tr.confirmed and tr.label is not None and str(getattr(tr, "state", "")) != "tentative")
            if n_conf < min_confirmed_members:
                return False
            if max_tentative_frames > 0:
                for tr in chosen:
                    if tent_frames.get(tr.track_id, 0) > max_tentative_frames:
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
                if not any(need.values()) and len(chosen) == len(tiles) and chosen_ok(chosen):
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
                    if any(need.values()) or len(chosen) != len(tiles) - 1 or not chosen_ok(chosen):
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


def install_candidates(cfg: dict[str, Any], tent_frames: dict):
    """返回 (restore_fn)，把 cfg 对应的 monkeypatch 装上 TableMemory。"""
    orig_chain = TableMemory._chain
    orig_decide = TableMemory._decide
    orig_detect = TableMemory._detect_melds
    orig_update = TableMemory.update

    pw = float(cfg.get("pending_window_s", DEFAULT_PENDING_WINDOW_S))
    keep = bool(cfg.get("keep_pending_visible", False))
    mcm = int(cfg.get("min_confirmed_members", 0))
    mtf = int(cfg.get("max_tentative_frames", 0))

    def wrapped_update(self, *a, **kw):
        for tid, tr in self._tracks.items():
            if str(getattr(tr, "state", "")) == "tentative":
                tent_frames[tid] = tent_frames.get(tid, 0) + 1
            else:
                tent_frames[tid] = 0
        return orig_update(self, *a, **kw)

    if pw < DEFAULT_PENDING_WINDOW_S or keep:
        TableMemory._chain = make_chain_patch(orig_chain, pw, keep)
        if pw < DEFAULT_PENDING_WINDOW_S:
            TableMemory._decide = make_decide_patch(orig_decide, pw)
    if mcm > 0 or mtf > 0:
        TableMemory._detect_melds = make_detect_melds_patch(mcm, mtf, tent_frames)
    TableMemory.update = wrapped_update

    def restore():
        TableMemory._chain = orig_chain
        TableMemory._decide = orig_decide
        TableMemory._detect_melds = orig_detect
        TableMemory.update = orig_update
    return restore
