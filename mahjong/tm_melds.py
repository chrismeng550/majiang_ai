# -*- coding: utf-8 -*-
"""TableMemory 的"发牌标记 / 副露识别 / 同牌4张规则"职责（Mixin）。

单一职责：判断哪些是"开局就在桌上的东西"（非出牌）、从牌桌布局推断吃/碰/杠副露、
以及"同一种牌不超过 4 张"的规则改判。不改判定语义；方法体逐字来自 table_memory.py。
  · _is_predeal / _mark_deal：发牌前后"开局旧物"固定与庄家锚点；
  · _meld_zone_of / _in_live_meld_band：副露带几何；
  · _meld_from_labels / _meld_candidate_score / _register_pending_meld / _detect_melds / _set_meld_override：副露识别与接棒锚点；
  · _apply_copies_rule：同牌超 4 张时按次选改判/标矛盾。
共享 `self` 状态仍由宿主 `TableMemory` 提供。
"""
from __future__ import annotations

import contextlib
import os
from collections import Counter
from typing import Any, Mapping, Optional, Sequence

from .tm_geometry import tile_distance
from .tm_models import TENTATIVE, ZONES, TileTrack


class TableMemoryMeldsMixin:
    """发牌标记、副露识别与同牌4张规则；被 `TableMemory` 继承。"""

    def _is_predeal(self, track: TileTrack) -> bool:
        """这条轨迹是不是“开局就在桌上的东西”（筹码堆、骰子盘）：不是出牌，不计数、不问用户。

        没发牌就不可能有人出牌，所以识别到本家手牌（= 发牌）之前上桌的检测一律先不当牌。
        发牌那一刻已经在桌上待了 ``predeal_sticky`` 秒以上的东西就此固定为“开局就有”：筹码整局都
        在桌上，不会因为多待了几秒就变成牌；发牌前最后几秒才出现的检测不固定（跳转过来的牌河、
        手牌被挡住的那几帧），之后照常按牌处理。用户亲自确认过、或绑定了出牌标记的除外。
        """
        if track.user_fixed or track.mark_key is not None or track.hidden:
            return False
        if self._deal_t is None:
            return True
        return bool(track.predeal)

    def _mark_deal(self, t: float, sticky: bool = True) -> None:
        """发牌了：之后上桌的牌照常算出牌。``sticky`` 时，之前就在桌上的东西固定为“开局就有”。

        用户记出牌触发的（手牌一直识别不到）不固定：这时桌上的东西可能是一整条已有的牌河，
        悄悄把它们全丢掉比多问几句更糟——留给“待确认”让用户点一下是谁打的。
        """
        if self._deal_t is not None:
            return
        self._deal_t = float(t)
        self._hand_seen = True
        if sticky:
            for tr in self._live():
                if tr.user_fixed or tr.mark_key is not None:
                    continue
                if float(t) - float(tr.first_t) < self.predeal_sticky:
                    continue
                tr.predeal = True
                # 它不是出牌：之前顺着它推出来的归属作废
                tr.decided = False
                tr.zone, tr.zone_source = "", "det"
                tr.zone_uncertain = False
                tr.conflict = False
        if self.live_rotation_counting and self.dealer_anchor and self._next_turn is None and self._dealer_anchor is None:
            # Step5B-R5：从“待开局”进入发牌且桌面没有既有牌河 → 庄家就是第一个出牌人，
            # 这是免费的强锚点（HUD 的庄标记/start_player 配置），整局轮转相位从此刻起不再漂。
            # 只挡“发牌前就在桌上的旧牌”（中途接入），同一帧刚出现的牌可能就是庄家首打，不挡。
            with contextlib.suppress(Exception):
                old_river = [x for x in self._live()
                             if float(x.first_t) < t - 0.05 and not x.predeal and x.meld_id is None]
                if not old_river and self.start_player in ZONES:
                    self._dealer_anchor = self.start_player
                    self._next_turn = self.start_player
                    self._anchored = True
                    self._turn_certain = True
        self._need_reattribute = True

    def _meld_zone_of(self, box: Optional[Sequence[float]]) -> str:
        if self.meld_zone_lookup is None or not box or len(box) < 4:
            return ""
        with contextlib.suppress(Exception):
            return str(self.meld_zone_lookup(box) or "")
        return ""

    def _in_live_meld_band(self, tr: "TileTrack") -> bool:
        """live_tracking：这张牌当前是否落在某家副露带（碰/吃/杠明牌位置）里、且还没归入副露。"""
        if not self.live_tracking or tr.meld_id is not None:
            return False
        if tr.box is None or len(tr.box) < 4:
            return False
        # 用落定位置判断更稳（被推牌时 box 抖动；副露一般摆好后不动）
        ref = tr.settled_box if (tr.settled and tr.settled_box) else tr.box
        return self._meld_zone_of(ref) in ZONES

    def _apply_copies_rule(self, t: float, hand_tiles: Sequence[str]) -> None:
        """同一种牌不可能超过 4 张：超出时把证据最弱的那张改判为还有余量的次选牌名。

        R8-P7：计数与可改判池包含 ``_gone`` 里仍在弃牌历史里的轨迹（``history_rows()`` 会显示它们）。
        旧实现只数 ``_live()``：一张牌离开画面进 ``_gone`` 后就不再计数 → 历史里出现 5 张同牌
        （用户实拍 1:35 未归属栏 5 张西风；离线 40–100s 稠密 93–96.7s 5 张发财）。
        """
        tracks = [tr for tr in self._live() if tr.state != TENTATIVE and not self._is_predeal(tr)]
        gone_hist = [
            tr for tr in self._gone
            if tr.confirmed and not tr.hidden and not tr.claimed and tr.meld_id is None
            and not tr.pending_association and not self._is_predeal(tr)
        ]
        pool = tracks + gone_hist
        seen: Counter[str] = Counter(str(x) for x in (hand_tiles or ()))

        def current_label(tr: TileTrack) -> Optional[str]:
            return tr.label or self._top(tr)[0]

        for tr in pool:
            label = current_label(tr)
            if label:
                seen[label] += 1
        for label, count in list(seen.items()):
            limit = self.copies_of(label)
            while count > limit:
                offenders = sorted(
                    (
                        tr for tr in pool
                        if current_label(tr) == label and not tr.user_fixed and tr.mark_key is None
                        and not tr.event_frozen
                        # R8-P5：副露牌 / 已被吃碰拿走的弃牌不参与改判——它们的牌名已被副露组
                        # （memory.melds 的 tiles / 历史条目）引用，被改判会让副露组和历史对不上。
                        and tr.meld_id is None and not tr.claimed
                    ),
                    key=lambda tr: self._top(tr)[1],
                )
                moved = False
                for tr in offenders:
                    ranked = sorted(tr.votes.items(), key=lambda kv: -kv[1])
                    for alt, _ in ranked:
                        if alt == label or seen[alt] >= self.copies_of(alt):
                            continue
                        tr.label, tr.label_source, tr.conflict = alt, "rule", False
                        self._add_fix(t, tr, label, f"{label} 已出现 {count} 张（最多 {limit} 张），按次选牌名改判")
                        seen[label] -= 1
                        seen[alt] += 1
                        moved = True
                        break
                    if moved:
                        break
                if moved:
                    count -= 1
                    continue
                # 没有可改判的牌：把证据最弱、未由用户确认的那张标成矛盾，等用户处理
                for tr in offenders:
                    tr.conflict = True
                break

    @staticmethod
    def _meld_from_labels(labels: Sequence[str]) -> Optional[tuple[str, str, list[str]]]:
        """一组牌名能否组成碰/杠/吃：返回 ``(action, tile, tiles)``；不能返回 None。"""
        from .tiles import normalize_tile_name, tile_rank, tile_suit

        # 占位牌名（'?'）等非标准牌名不参与副露判断：白板防护会把疑似幽灵白板的行改成 '?' 保位置，
        # 若不过滤会让 tile_suit 抛 ValueError。
        counts: Counter[str] = Counter()
        for x in labels:
            if not x:
                continue
            try:
                normalize_tile_name(str(x))
            except ValueError:
                continue
            counts[str(x)] += 1
        for tile, n in counts.items():
            if n >= 4:
                return "gang", tile, [tile] * 4
            if n >= 3:
                return "peng", tile, [tile] * 3
        # 吃：同花色连续三张
        by_suit: dict[str, list[str]] = {}
        for tile in counts:
            suit = tile_suit(tile)
            if suit in ("万", "筒", "条"):
                by_suit.setdefault(suit, []).append(tile)
        for _suit, tiles in by_suit.items():
            ranked = sorted(set(tiles), key=tile_rank)
            if len(ranked) < 3:
                continue
            ranks = {tile_rank(t): t for t in ranked}
            for start in range(1, 8):
                if all(r in ranks for r in (start, start + 1, start + 2)):
                    seq = [ranks[start], ranks[start + 1], ranks[start + 2]]
                    return "chi", seq[0], seq
        return None

    def _set_meld_override(self, player: str) -> None:
        """Step5B：确认副露后记下“下一张由副露者打”的独立锚点（仅 live_meld_turn 开启时）。"""
        if not self.live_meld_turn or player not in ZONES:
            return
        self._meld_override = player
        self._meld_override_t = float(self._last_t if self._last_t is not None else 0.0)
        self._next_override = player
        self._turn_certain = True
        self._anchored = True   # Step5B-R4：副露接棒是强锚点，允许下游链转确定
        if self.live_rotation_counting:
            self._next_turn = player   # Step5B-R5：副露者打下一张，轮转计数器同步重锚

    def _register_pending_meld(self, zone: str, tile: str, track_ids: list[int], t: float) -> None:
        """Step5B-R2：副露带两张同牌 → pending 锚点（不确认、不进牌河），第三张出现转正。"""
        for pm in self.pending_melds:
            if pm.get("player") == zone and pm.get("tile") == tile:
                pm["track_ids"] = list(dict.fromkeys(pm.get("track_ids", []) + track_ids))
                pm["t"] = round(float(t), 3)
                for tid in track_ids:
                    tr = self._tracks.get(tid)
                    if tr is not None:
                        tr.pending_meld = True
                return
        self.pending_melds.append({
            "player": zone, "tile": tile, "t": round(float(t), 3),
            "track_ids": list(track_ids), "source": "meld_zone_pending",
        })
        for tid in track_ids:
            tr = self._tracks.get(tid)
            if tr is not None:
                tr.pending_meld = True

    def _meld_candidate_score(self, prev: Optional[TileTrack], chosen: Sequence[TileTrack]) -> float:
        """Step5B-R2：副露候选评分（越高越可信）——消失弃牌补全 +1.0、同副露带比例 +1.0×比例、
        origin 票一致 +0.5×占比。多候选时取最高分且分差 >= meld_candidate_margin。"""
        score = 1.0 if prev is not None else 0.0
        if self.meld_zone_lookup is not None and chosen:
            zones = []
            for tr in chosen:
                with contextlib.suppress(Exception):
                    zones.append(str(self.meld_zone_lookup(tr.box) or ""))
            if zones and any(z in ZONES for z in zones):
                top_z, top_n = Counter(zones).most_common(1)[0]
                if top_z in ZONES:
                    score += 1.0 * (top_n / len(zones))
        votes: Counter[str] = Counter()
        for tr in chosen:
            if tr.origin_zone in ZONES and tr.origin_conf >= self.origin_min_conf:
                votes[tr.origin_zone] += float(tr.origin_conf)
        if votes:
            top_v = votes.most_common(1)[0][1]
            score += 0.5 * (top_v / float(sum(votes.values())))
        return score

    def _detect_melds(self, t: float) -> None:
        """Infer a claimed meld from the visible tiles plus the missing discard.

        A pong is often only two *newly visible* matching tiles: the third tile is
        the discard that just disappeared from the river. Include that discard as
        the third rule witness instead of requiring three fresh tracks in the same
        frame. A missing discard must match the inferred meld, and ambiguous
        candidates remain pending rather than being forced into a claim.
        """
        def _meld_zone(box: Sequence[float]) -> str:
            if self.meld_zone_lookup is None:
                return ""
            with contextlib.suppress(Exception):
                return str(self.meld_zone_lookup(box) or "")
            return ""

        if self.live_tracking and self.meld_zone_lookup is not None:
            # 动态模式：副露一排常常比 4 秒久得多（一局里一直摆在牌墙前），旧逻辑只看“刚出现 4 秒内”
            # 会永远漏掉已经放了很久的碰/吃/杠。这里改为扫描所有仍在桌上、尚未归入副露的已确认牌，
            # 只取落在各家副露带里的牌（geometry 限定，避免把中央牌河的同名牌误判成副露）。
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
                # 副露牌常常挤在一起、刚放下时还会被判成“碰撞/移动/身份待确认”：
                # 这些只影响归属，不应阻止“三张一样的牌/三张连续的牌摆在一起”被认成副露；
                # 没有手来向证据时归属仍标“待确认”，不会硬指定玩家。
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
            # R8-P5：副露簇按“同一副露带 + 相邻（≤1.35 张牌）”做连通分量扩张（迭代到不再增长）。
            # 旧实现单趟只拿后面的轨迹和“当时已有成员”比：三张牌的副露里，若第 1、2 张在序号上
            # 相邻但位置相隔 >1.35 张牌（实拍 2万碰：974 / 1090 / 1186 px，87↔82 相距 1.38），
            # 第 2 张被判“不相邻”后不会再回头看，等第 3 张把 1、2 串起来时它已经出局 →
            # 簇只有 2 张 → 凑不成碰 → 碰的 3 张 2万 全部漏成弃牌进历史（未归属里 2万×3~4 的根因）。
            cluster = [seed]
            cluster_ids = {seed.track_id}
            grew = True
            while grew:
                grew = False
                for other in recent:
                    if other.track_id in used or other.track_id in cluster_ids:
                        continue
                    if self.live_tracking:
                        # 长期扫描：同一副露带 + 空间上紧挨着即可，不要求首次看到都在同一瞬间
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
            # Step5B-R2：副露带两张同牌 → pending 锚点（不确认、不进牌河），第三张出现转正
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

            # 候选：优先“完整可见的 3~4 张副露”（不强制要求刚好有一张消失的弃牌——
            # 吃碰的弃牌可能本来就没被跟踪到/已被拿走，只要三张牌同时出现且紧挨着就够了）；
            # 其次“两张可见 + 一张刚消失的弃牌正好补全”。
            # 完整可见但没有对应弃牌时，要求三张牌是同一时刻一起出现的（<=1.0s），
            # 避免把三家先后打出的 3万/4万/5万 这种相邻弃牌误认成吃。
            candidates: list[tuple[Optional[TileTrack], str, str, list[str], list[TileTrack]]] = []
            visible_kind = self._meld_from_labels(labels)
            if visible_kind is not None:
                action, tile, tiles = visible_kind
                need = Counter(tiles)
                chosen: list[TileTrack] = []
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
                        # 有副露带配置时，完整可见但一张都不在副露带里的牌组不按副露处理：
                        # 中央牌河的三张牌可能被模型都认成同一个牌名（如 3 张都读成北风），
                        # 以前会被误判成“碰”并从 HUD 隐藏，用户看到的就是“牌框没了”。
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
                # A two-tile pair/sequence plus the matching missing discard is
                # enough evidence. Do not force a claim if multiple old discards
                # could explain the same visible cluster.
                for prev in prevs:
                    prev_label = str(prev.label or self._top(prev)[0] or "")
                    if not prev_label:
                        continue
                    kind = self._meld_from_labels(labels + [prev_label])
                    if kind is None:
                        continue
                    action, tile, tiles = kind
                    need = Counter(tiles)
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
                # Step5B-R2：多候选不再整组跳过——取最高分候选且分差 >= meld_candidate_margin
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
            gang_source_mark = ""   # DD 1610：杠来源诚实标注（默认空=不标，行为与现状一致）
            if action == "gang":
                # The missing discard is one of the four tiles, so this is a
                # claimed (exposed) kong, not an unrelated concealed/add-on kong.
                action = "ming_gang"
                # DD 1610 轮（守恒 R3 杠来源诚实标注，MAHJONG_MELD_GANG_SOURCE_MARK 默认 0）：
                # prev=None 的 4 张明牌 gang 没有任何"第四张来自别人弃牌"的证据——可能是暗杠
                # （自己摸齐，0 张打牌）也可能是有弃牌但没被跟踪到。硬标 ming_gang 会让守恒账
                # 把它当 1 笔打牌（1510 实测稀疏 93.1s 南风杠就是这种）。开关 1 时只加字段
                # gang_source="unknown"（action 消费链零碰——view_counter/history_sync 按
                # tiles 展开不受影响，账本层 meld_ledger_rows 按 discard_kept=False 记 0 张）。
                if prev is None and str(os.environ.get("MAHJONG_MELD_GANG_SOURCE_MARK", "0")).strip().lower() not in (
                        "0", "false", "off", "no", ""):
                    gang_source_mark = "unknown"
            # 副露带优先：三张（或吃/杠）明牌都落在某一家牌墙前的副露带里 → 就是该家的副露。
            # 手来向证据在副露时经常把三张牌判给三家（本视频 79.7~82.9s 白板碰被判成 我/下家/对家），
            # 因此副露带命中时直接采用区域归属，不再让手来向票覆盖。
            zone_votes: Counter[str] = Counter()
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
            votes: Counter[str] = Counter()
            for tr in chosen:
                if tr.origin_zone in ZONES and tr.origin_conf >= self.origin_min_conf:
                    votes[tr.origin_zone] += float(tr.origin_conf)
            if zone_player:
                player = zone_player
                uncertain = False
                source = "meld_zone"
            elif votes:
                player = votes.most_common(1)[0][0]
                total_votes = float(sum(votes.values())) or 1.0
                uncertain = (float(votes[player]) / total_votes) < self.origin_strong_conf
                source = "origin"
            elif prev is not None and prev.zone in ZONES:
                player = self._next_of(prev.zone) if prev.zone in ZONES else ""
                uncertain = True
                source = "claim"
            else:
                # 没有手来向/弃牌证据：看这组牌是否都落在同一画面区域（只是猜测，标待确认）
                zones = [tr.det_zone for tr in chosen if tr.det_zone in ZONES]
                player = zones[0] if zones and len(set(zones)) == 1 else ""
                uncertain = True
                source = "meld_visual"
            # 同一组副露的明牌被重新检测成新轨迹后，可能再次凑成一组：按同玩家+同动作+同牌名+位置重合去重，
            # 不重复记两条副露（否则 HUD 会出现两个“下家 碰 南风”）。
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
            # DD 1610 轮（守恒账本，MAHJONG_MELD_LEDGER 默认 0）：吸收记账字段——R2"被拿走的牌
            # 保留打牌记账"+主线 r29 from_player 打架裁定"账行必须带证据字段，没证据显式标 unknown"。
            # absorbed_evidence 取 prev 被吸收前的归属证据强度（hand 锚最强，纯轮转最弱）：
            # from_player 的对错由该证据决定（hand 在→对，纯轮转→错），账本消费方按此权重采信。
            #
            # 主线 r30 纪律修复（判据①，2026-12-31）：吸收字段只许在 MAHJONG_MELD_LEDGER=1 时
            # 写入 mem.melds——默认关时条目与基线 ef71950 逐字节等价（res["melds"] API 面形状不变）。
            # 记账口径改由 meld_ledger_rows() 在读取时从 track_ids/from_track_id 反推（纯读方法，
            # 不依赖存量字段），账本能力不因门控丢失。
            if str(os.environ.get("MAHJONG_MELD_LEDGER", "0")).strip().lower() not in (
                    "0", "false", "off", "no", ""):
                absorbed_evidence = "unknown"
                if prev is not None:
                    if prev.ev_hand or prev.zone_source == "hand":
                        absorbed_evidence = "hand"
                    elif prev.user_fixed or prev.mark_key is not None or prev.event_frozen:
                        absorbed_evidence = "user"
                    elif prev.owner_locked:
                        absorbed_evidence = "locked"
                    elif prev.ev_origin or prev.zone_source == "origin":
                        absorbed_evidence = "origin"
                    elif prev.zone_source == "claim":
                        absorbed_evidence = "claim"
                    elif prev.zone in ZONES and not prev.zone_uncertain:
                        absorbed_evidence = "turn"
                    elif prev.zone_source == "collision" or prev.collision:
                        absorbed_evidence = "collision"
                self.melds.append({
                    "id": meld_id,
                    "t": round(float(chosen[0].first_t), 3),
                    "player": player,
                    "action": action,
                    "tile": tile,
                    "tiles": list(tiles),
                    "from_player": (prev.zone or "") if prev is not None else "",
                    "from_tile": from_tile,
                    "source": source,
                    "uncertain": bool(uncertain),
                    "track_ids": [tr.track_id for tr in chosen],
                    "from_track_id": prev.track_id if prev is not None else None,
                    "boxes": [[round(float(v), 1) for v in tr.box] for tr in chosen],
                    # ---- 守恒账本字段（DD 1610，MAHJONG_MELD_LEDGER=1 专属）----
                    # discard_kept：本副露是否吸收了 1 笔打牌（chi/peng/ming_gang 有弃牌证据）。
                    "discard_kept": prev is not None,
                    "gang_source": gang_source_mark,
                    "absorbed_track_id": prev.track_id if prev is not None else None,
                    "absorbed_tile": from_tile,
                    "absorbed_from_player": (prev.zone or "") if prev is not None else "",
                    "absorbed_evidence": absorbed_evidence,
                })
            else:
                # 默认关：条目形状与基线 ef71950 逐字节等价（无任何账本键）。
                self.melds.append({
                    "id": meld_id,
                    "t": round(float(chosen[0].first_t), 3),
                    "player": player,
                    "action": action,
                    "tile": tile,
                    "tiles": list(tiles),
                    "from_player": (prev.zone or "") if prev is not None else "",
                    "from_tile": from_tile,
                    "source": source,
                    "uncertain": bool(uncertain),
                    "track_ids": [tr.track_id for tr in chosen],
                    "from_track_id": prev.track_id if prev is not None else None,
                    "boxes": [[round(float(v), 1) for v in tr.box] for tr in chosen],
                })
            if prev is not None:
                self._add_fix(t, prev, from_tile,
                              f"Previous discard claimed as {player or '?'} {action} {tile}")
            # After a claim the claimant takes the next turn; uncertainty is kept.
            if player in ZONES:
                self._next_override = player
                self._turn_certain = not uncertain
                self._set_meld_override(player)
            else:
                self._next_override = None
                self._turn_certain = False
            # Step5B-R2：pending 锚点转正时清理
            if self.meld_pending_pairs:
                for tr in chosen:
                    tr.pending_meld = False
                self.pending_melds = [pm for pm in self.pending_melds
                                      if not (pm.get("player") == player and pm.get("tile") == tile)]
            break

    def meld_ledger_rows(self) -> list[dict[str, Any]]:
        """DD 1610 轮（守恒账本，MAHJONG_MELD_LEDGER 默认 0=生产不挂调用点）：可审计的打牌账。

        纯读方法，不改任何状态、不进任何判定/热路径——调用方（诊断导出/对账工具/测试）显式
        调用时才产账。账行口径（docs/目标_归属守恒原子状态_20261231.md R1/R2/R3/R5）：

        - 吸收行（每个 claim 型副露 chi/peng/ming_gang 恰 1 行，R3"碰只算打出的 1 张"）：
          account="被 {player} 的 {action} 吸收"；owner=被吸收弃牌当时的归属（from_player，
          查不到→None 显式 unknown）；evidence=absorbed_evidence（hand/user/locked/origin/
          claim/turn/collision/unknown——主线 r29 裁定：from_player 对错由证据决定，账行必须
          带证据，没证据显式 unknown）。
          主线 r30 纪律修复（判据②，2026-12-31）：claim 型副露**没有 prev 证据也记 1 行
          owner=None 的显式 unknown 行（reason_code="no_prev_evidence"），不再缺行**——
          吃/碰/明杠必然吸收 1 张别人弃牌，弃牌没被跟踪到只是"归属未知"，不是"没打牌"；
          旧口径 discard_kept=False 丢行制造 R1 静默丢失。账本字段在 MAHJONG_MELD_LEDGER=0
          时不写入条目（判据①门控），本方法改从基线字段 from_track_id/from_player/from_tile
          反推，开关 0 下账本能力不丢。
        - 入河弃牌行（每张已确认入河且未被吸收的轨迹 1 行；claimed=True 的被吸收弃牌只记
          absorbed 行，不重复记 river 行——R5 一牌一账，旧口径双重记账已修）：
          account="已识别归属"（zone 在 ZONES 且不确定=False）或 "未识别归属(显式)"
          （R1：不许静默消失——owner 为空也是一行账）。

        守恒公式（消费方核算）：打牌总数 = 入河行数 + 吸收行数；静默丢失 = 0 当且仅当
        每张打出的牌恰好落进两类之一。明牌 meld_id 轨迹不是打牌（副露成员），不产账行（R5 一牌一账）。
        DD 1730 轮：gang 类 4 张组在 MAHJONG_GANG_SOURCE_LEDGER=1 时按 gang_source 五值枚举
        （新2 方案）分账——仅 claimed_discard 记吸收行；其余四值产 kind="gang_skipped" 审计行
        （0 笔打牌，显式登记不静默），真暗杠误标 ming_gang 的"多记 1 行 unknown"归零。
        """
        def _evidence_tier(tr: Any) -> str:
            """从轨迹现值重建吸收证据层级（与 _detect_melds 转正块写入 absorbed_evidence 同一判定序）。"""
            if tr is None:
                return "unknown"
            if getattr(tr, "ev_hand", False) or getattr(tr, "zone_source", "") == "hand":
                return "hand"
            if getattr(tr, "user_fixed", False) or getattr(tr, "mark_key", None) is not None \
                    or getattr(tr, "event_frozen", False):
                return "user"
            if getattr(tr, "owner_locked", False):
                return "locked"
            if getattr(tr, "ev_origin", False) or getattr(tr, "zone_source", "") == "origin":
                return "origin"
            if getattr(tr, "zone_source", "") == "claim":
                return "claim"
            if getattr(tr, "zone", "") in ZONES and not getattr(tr, "zone_uncertain", False):
                return "turn"
            if getattr(tr, "zone_source", "") == "collision" or getattr(tr, "collision", False):
                return "collision"
            return "unknown"

        with self._lock:
            rows: list[dict[str, Any]] = []
            # gang_source 五值枚举（新2 方案，DD 1730 轮采纳，MAHJONG_GANG_SOURCE_LEDGER 门控）：
            # 4 张杠类（gang/ming_gang）不再一律记 1 笔吸收行——gang_source_of 分类后仅
            # claimed_discard（有被拿走弃牌证据）记 1 笔；hand_self_drawn（真暗杠）/peng_upgrade
            # （碰加杠）/duplicate_of_peng（重复副露）/unknown_no_discard_evidence 全部 0 笔，
            # 改产 kind="gang_skipped" 审计行（显式登记不静默，不进打牌账，对账单独计数）。
            # 这把「真暗杠被误标 ming_gang 多记 1 行 unknown」收归零（dense_100_145 原 5 行）。
            # 开关 0（默认）：无 from_track_id 的杠类维持 1730 前口径（no_prev_evidence 记 1 行），
            # 与冻结基线 4a0dea1 逐字节等价。
            gang_source_ledger_on = str(os.environ.get("MAHJONG_GANG_SOURCE_LEDGER", "0")).strip().lower() not in (
                "0", "false", "off", "no", "")
            # DD 1740 轮任务2：claimed_tiles = 曾被吃/碰/杠拿走的弃牌牌名表（claimed=True 轨迹）。
            # gang_source_of 用它做 claimed_discard 判定的第二证据（from_track_id 之外）：
            # 杠的第四张牌名若出现在被拿走弃牌里 → 有被拿走弃牌证据 → 真明杠记 1 笔。
            claimed_tiles = sorted({str(tr.label or "") for tr in list(self._tracks.values()) + list(self._gone)
                                    if getattr(tr, "claimed", False) and tr.label})
            # 吸收行：claim 型副露（chi/peng/gang/ming_gang）每个恰 1 行（gang 类受 gang_source 门控）
            # DD 1740 轮任务1：action="gang"（4 张组识别的原生 action，_detect_melds 里只在有
            # prev 时才改标 ming_gang——见 410 区块注释）纳入 claim_actions，与 ming_gang 同处置：
            # 默认关=gang 无 prev 也记 1 行 no_prev_evidence 显式 unknown（与 chi/peng 同口径）；
            # 开关开=gang_source 五值分账。
            claim_actions = ("chi", "peng", "gang", "ming_gang")
            for m in self.melds:
                action = str(m.get("action") or "")
                if action not in claim_actions:
                    continue
                from_track_id = m.get("from_track_id")
                from_player = str(m.get("from_player") or "")
                from_tile = str(m.get("from_tile") or "")
                if gang_source_ledger_on and action in ("gang", "ming_gang") and from_track_id is None:
                    from mahjong.gang_candidate import gang_ledger_effect, gang_source_of, same_time_peng_duplicate
                    # DD 1740 轮任务2：_dup 改用 gang_candidate.same_time_peng_duplicate——
                    # 同刻从"精确同 t"放宽为 |Δt| ≤ 1.0s（LEDGER_PENG_TOL_S，与生成器容差一致）；
                    # 同帧副露识别的 t 抖动（同一动作两帧识别）不再漏判重复副露。
                    _dup = same_time_peng_duplicate(m, self.melds)
                    src = gang_source_of(m, claimed_tiles=claimed_tiles, same_time_peng_duplicate=_dup)
                    effect = gang_ledger_effect(src)
                    if not effect["discard_kept"]:
                        rows.append({
                            "kind": "gang_skipped",
                            "meld_id": m.get("id"),
                            "t": m.get("t"),
                            "action": action,
                            "tile": str(m.get("tile") or "?"),
                            "owner": None,
                            "evidence": "unknown",
                            "reason_code": effect["reason_code"],
                            "account": f"{m.get('player') or '?'} 的 {action} 不记打牌（{src}）",
                            "absorbed_track_id": None,
                            "by_player": m.get("player"),
                        })
                        continue
                reason_code: Optional[str] = None
                if from_track_id is not None:
                    # 有被吸收弃牌：owner 从 from_player 取（基线字段，开关 0 也在）；
                    # evidence 优先存量 absorbed_evidence（开关 1），缺则从轨迹现值重建（同判定序）。
                    owner = from_player if from_player in ZONES else None
                    ev = str(m.get("absorbed_evidence") or "")
                    if not ev:
                        tr = self._tracks.get(int(from_track_id)) if str(from_track_id).isdigit() else None
                        if tr is None:
                            tr = next((x for x in self._gone
                                       if int(getattr(x, "track_id", -1)) == int(from_track_id)), None)
                        ev = _evidence_tier(tr)
                    reason_code = None if owner is not None else "from_player_unknown"
                else:
                    # claim 型但没跟踪到弃牌（3 张可见 meld_visual / 杠类开关 0）：显式 unknown 行
                    owner = None
                    ev = "unknown"
                    if gang_source_ledger_on and action in ("gang", "ming_gang"):
                        # DD 1740 任务2：gang_source 判定为 claimed_discard（claimed_tiles 命中，
                        # from_track_id 关联丢失形态）→ 分账通过记吸收行，reason_code 用
                        # from_player_unknown（有弃牌证据但归属查不到），不盖回 no_prev_evidence。
                        reason_code = "from_player_unknown"
                    else:
                        reason_code = "no_prev_evidence"
                rows.append({
                    "kind": "absorbed",
                    "meld_id": m.get("id"),
                    "t": m.get("t"),
                    "action": action,
                    "tile": from_tile or str(m.get("tile") or "?"),
                    "owner": owner,
                    "evidence": ev,
                    "reason_code": reason_code,
                    "account": f"被 {m.get('player') or '?'} 的 {action} 吸收",
                    "absorbed_track_id": from_track_id,
                    "by_player": m.get("player"),
                })
            # 入河弃牌行：确认过、进了牌河链、未被吸收的轨迹（claimed=True 已记 absorbed 行）
            for tr in self._chain():
                if tr.claimed:
                    continue
                owner = str(tr.zone or "")
                known = owner in ZONES and not tr.zone_uncertain and not tr.owner_unknown
                rows.append({
                    "kind": "river",
                    "meld_id": None,
                    "t": round(float(tr.first_t), 3),
                    "action": "discard",
                    "tile": str(tr.label or self._top(tr)[0] or "?"),
                    "owner": owner if known else None,
                    "evidence": (str(tr.zone_source or "") if known else "unknown"),
                    "reason_code": None if known else "owner_unresolved",
                    "account": "已识别归属" if known else "未识别归属(显式)",
                    "absorbed_track_id": None,
                    "by_player": None,
                })
            return rows

    def meld_ledger_rows_observational(self) -> list[dict[str, Any]]:
        """DD 1740 轮任务3：观测口径只读视图（对账专用，**禁止守恒账/生产消费**）。

        MAHJONG_MELD_LEDGER_OBS 默认 "0"：关闭时抛 RuntimeError（防误用）；
        开启时也只允许诊断/对账脚本调用——**不进热路径、不进任何判定、API 面零透出**。

        与守恒账 meld_ledger_rows()（confirmed 入河口径）的差别：
        - `_history()` 全集落行（confirmed 即可，不看 ghost_stale/predeal/meld_id/pending），
          tentative 未确认轨迹也落行（kind="obs_tentative" 显式区分，不算打牌）；
        - 观测口径对齐 Qwen 影子（曾上桌候选全落行），供入河层对账判据 1–4 复算；
        - 行多算暴涨是**预期行为**（tentative 碎片轨/重复检测框都是感知噪声），
          消费方只许做行数/口径对比，不许当打牌账用。
        """
        if str(os.environ.get("MAHJONG_MELD_LEDGER_OBS", "0")).strip().lower() in (
                "0", "false", "off", "no", ""):
            raise RuntimeError(
                "meld_ledger_rows_observational 是对账专用观测口径视图（MAHJONG_MELD_LEDGER_OBS"
                " 默认 0）——禁止当守恒账用；确需对账时显式开开关。")
        with self._lock:
            rows: list[dict[str, Any]] = []
            # 观测口径：全部曾确认轨迹（_history 全集，含 ghost_stale/predeal/meld 成员）+ tentative 活体
            hist = self._history()
            live_all = [tr for tr in self._tracks.values() if tr not in hist]
            claimed_tids = {id(tr) for tr in hist + live_all if getattr(tr, "claimed", False)}
            for tr in hist + live_all:
                tentative = tr not in hist
                owner = str(tr.zone or "")
                known = owner in ZONES and not tr.zone_uncertain and not tr.owner_unknown
                if getattr(tr, "claimed", False):
                    kind = "obs_claimed"          # 被吃/碰/杠拿走（守恒账记 absorbed 的对应物）
                elif getattr(tr, "meld_id", None) is not None:
                    kind = "obs_meld_member"      # 副露成员（守恒账不产行）
                elif getattr(tr, "predeal", False):
                    kind = "obs_predeal"          # 开局旧物（守恒账不产行）
                elif tentative:
                    kind = "obs_tentative"        # 未确认轨迹（影子观测口径的核心增量）
                else:
                    kind = "obs_river"            # 观测口径的入河行
                rows.append({
                    "kind": kind,
                    "meld_id": getattr(tr, "meld_id", None),
                    "t": round(float(tr.first_t), 3),
                    "action": "meld_member" if kind == "obs_meld_member" else "discard",
                    "tile": str(tr.label or getattr(tr, "det_tile", "") or "?"),
                    "owner": owner if known else None,
                    "evidence": (str(tr.zone_source or "") if known else "unknown"),
                    "reason_code": None if known else ("tentative_unconfirmed" if tentative else "owner_unresolved"),
                    "account": ("观测-" + {"obs_claimed": "已被拿走弃牌", "obs_meld_member": "副露成员",
                                           "obs_predeal": "开局旧物", "obs_tentative": "未确认轨迹",
                                           "obs_river": "入河弃牌"}[kind]),
                    "absorbed_track_id": None,
                    "by_player": getattr(tr, "claimed_by", "") or None,
                    "track_id": getattr(tr, "track_id", None),
                })
            return rows
