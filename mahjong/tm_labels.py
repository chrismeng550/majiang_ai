# -*- coding: utf-8 -*-
"""TableMemory 标签匹配 / 重对齐 / 刷新 Mixin。

从 table_memory.py 逐字抽出：匹配打分、标签冻结保护、平移重对齐、re-id、
质量/证据加权、标签刷新、结算与解锁。所有 self.* 经 MRO 解析（账本、跟踪主链、
turn/state 等在其它 Mixin 或主类）。
"""
from __future__ import annotations

import math

import numpy as np
from typing import Any, Mapping, Optional, Sequence

from .tm_models import TileTrack
from .tm_geometry import _center, tile_distance, warp_box


class TableMemoryLabelsMixin:
    """牌面标签的匹配打分、冻结保护、平移重对齐、re-id、刷新与结算。"""

    def _match_score(self, box: Sequence[float], ref: Sequence[float],
                     tr: Optional[TileTrack] = None) -> Optional[float]:
        """``box`` 能不能算是位于 ``ref`` 的那张牌；能则给出匹配分（越高越好）。

        性能等价重写：与 ``_area`` / ``tile_distance`` / ``box_iou`` 数学上完全一致，
        只是把每次调用的几何中间量内联并在 ``gate`` 处提前退出（主关联是每帧最热路径）。
        """
        ax1, ay1, ax2, ay2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        bx1, by1, bx2, by2 = float(ref[0]), float(ref[1]), float(ref[2]), float(ref[3])
        aw = max(1.0, ax2 - ax1)
        ah = max(1.0, ay2 - ay1)
        bw = max(1.0, bx2 - bx1)
        bh = max(1.0, by2 - by1)
        ratio = (aw * ah) / (bw * bh)
        if ratio > self.size_ratio or ratio < 1.0 / self.size_ratio:
            return None
        # 只看中心距离，不用重叠度放宽：摞在一起的两张牌（上一张压住下一张）重叠度能到 0.4，
        # 按重叠度匹配会把新落的牌算到被压住的那张头上
        dx = abs((ax1 + ax2) * 0.5 - (bx1 + bx2) * 0.5)
        dy = abs((ay1 + ay2) * 0.5 - (by1 + by2) * 0.5)
        mw = aw if aw >= bw else bw
        mh = ah if ah >= bh else bh
        if dx > self.gate * mw or dy > self.gate * mh:
            return None
        dist = dx / mw
        dyn = dy / mh
        if dyn > dist:
            dist = dyn
        # 内联 box_iou（保持原实现对退化框 max(0.0, w) 的定义）
        ix1 = ax1 if ax1 > bx1 else bx1
        iy1 = ay1 if ay1 > by1 else by1
        ix2 = ax2 if ax2 < bx2 else bx2
        iy2 = ay2 if ay2 < by2 else by2
        iw, ih = ix2 - ix1, iy2 - iy1
        if iw > 0.0 and ih > 0.0:
            inter = iw * ih
            area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            union = area_a + area_b - inter
            iou = inter / union if union > 0.0 else 0.0
        else:
            iou = 0.0
        score = iou - dist
        if self.live_tracking:
            # 动态链路：密集牌堆里纯中心距离分不开相邻牌（0.35 张牌位移就断轨/换身份）。
            # 加入框尺寸连续性：同一张牌的框宽高跨帧稳定，相邻牌常因朝向/远近尺寸不同。
            bw0, bh0 = ax2 - ax1, ay2 - ay1
            rw, rh = bx2 - bx1, by2 - by1
            if min(bw0, bh0, rw, rh) > 0.0:
                score += 0.30 * (min(bw0, rw) / max(bw0, rw)) * (min(bh0, rh) / max(bh0, rh))
            # 运动方向连续性：位移明显时，位移方向与轨迹最近速度一致加分。
            # 只加分不否决：陈旧速度不应把真实回位的牌拒之门外。
            if tr is not None and dist > self.settle_tol:
                vx, vy = tr.vel
                speed = math.hypot(vx, vy)
                if speed >= self.assoc_min_vel:
                    ref_w = max(1.0, rw)
                    ddx = ((ax1 + ax2) * 0.5 - (bx1 + bx2) * 0.5) / ref_w
                    ddy = ((ay1 + ay2) * 0.5 - (by1 + by2) * 0.5) / ref_w
                    norm = math.hypot(ddx, ddy)
                    if norm > 1e-6:
                        cos = (ddx * vx + ddy * vy) / (norm * speed)
                        score += 0.25 * max(0.0, cos)
        return score

    def _freeze_ledger_labels(self) -> None:
        """记下离开前账本条目的牌名，供回来后的保护窗口恢复（防标签刷新把旧条目改成别的牌）。"""
        labels: dict[int, str] = {}
        for tr in self._chain():
            if tr.label and tr.confirmed and not tr.user_fixed:
                labels[tr.track_id] = tr.label
        # 用户手动确认过的也一并保护
        for tr in self._chain():
            if tr.label and tr.user_fixed:
                labels[tr.track_id] = tr.label
        self._freeze_labels = labels

    def _restore_protected_labels(self) -> None:
        if not self._freeze_labels or self.view_state == "away":
            return
        now = self._last_t
        if self._protect_until and now is not None and float(now) > self._protect_until:
            self._freeze_labels = {}
            self._protect_until = 0.0
            return
        for tr in self._tracks.values():
            lb = self._freeze_labels.get(tr.track_id)
            if lb and tr.label != lb and tr.live and not tr.retracted:
                tr.label = lb
                tr.confirmed = True

    def _translation_fallback(self, old: list[list[float]], new: list[list[float]]):
        """一致性纯平移估计（只用框中心，不看牌名）。位移直方图投票 + 一对一内点校验，
        内点数/空间覆盖/残差都达标才返回 3x3 平移矩阵，否则 None。用于相似变换门控过严时的回退。"""
        if len(old) < 2 or len(new) < 2:
            return None
        import numpy as np
        oc = np.array([_center(b) for b in old], dtype=float)
        nc = np.array([_center(b) for b in new], dtype=float)
        ws = sorted(float(b[2]) - float(b[0]) for b in old)
        tw = max(20.0, ws[len(ws) // 2])
        # 候选位移：小规模全枚举 (old_i, new_j) 对位移（确定性排序）；过大时用位移直方图桶中心
        cands: set[tuple[float, float]] = set()
        if len(oc) * len(nc) <= 2500:
            for i in range(len(oc)):
                for j in range(len(nc)):
                    tx, ty = float(nc[j][0] - oc[i][0]), float(nc[j][1] - oc[i][1])
                    if math.hypot(tx, ty) >= 0.5 * tw:
                        cands.add((round(tx, 1), round(ty, 1)))
        else:
            cell = 0.5 * tw
            buckets: dict[tuple[int, int], int] = {}
            for i in range(len(oc)):
                for j in range(len(nc)):
                    k = (int(math.floor((nc[j][0] - oc[i][0]) / cell)),
                         int(math.floor((nc[j][1] - oc[i][1]) / cell)))
                    buckets[k] = buckets.get(k, 0) + 1
            for k in sorted(buckets, key=lambda k: (-buckets[k], k[0], k[1]))[:12]:
                cands.add(((k[0] + 0.5) * cell, (k[1] + 0.5) * cell))
        need = max(int(self.realign_min_inliers), int(math.ceil(0.5 * min(len(oc), len(nc)))))
        best = None
        for tx, ty in sorted(cands):
            shift = np.array([tx, ty])
            pairs: list[tuple[int, int, float]] = []
            for it in range(2):   # 两轮：先按候选位移粗配，再按内点位移中位数精修
                pred = oc + shift
                dist = np.hypot(pred[:, None, 0] - nc[None, :, 0], pred[:, None, 1] - nc[None, :, 1])
                flat = sorted(((float(dist[a, b]), int(a), int(b))
                               for a in range(len(oc)) for b in range(len(nc))), key=lambda x: x[0])
                used_o, used_n, pairs = set(), set(), []
                for d, a, b in flat:
                    if d > 0.5 * tw:
                        break
                    if a in used_o or b in used_n:
                        continue
                    used_o.add(a); used_n.add(b)
                    pairs.append((a, b, d))
                if it == 0 and pairs:
                    shift = np.array([
                        float(np.median([nc[b][0] - oc[a][0] for a, b, _ in pairs])),
                        float(np.median([nc[b][1] - oc[a][1] for a, b, _ in pairs])),
                    ])
            if len(pairs) < need:
                continue
            oin = np.array([oc[a] for a, _, _ in pairs])
            ow, oh = float(np.ptp(oc[:, 0])), float(np.ptp(oc[:, 1]))
            if ow > 1e-6 and float(np.ptp(oin[:, 0])) < 0.3 * ow:
                continue
            if oh > 1e-6 and float(np.ptp(oin[:, 1])) < 0.3 * oh:
                continue
            mres = sum(d for _, _, d in pairs) / len(pairs) / tw
            if mres > 0.2:
                continue
            score = (len(pairs), -mres)
            if best is None or score > (best[0], -best[1]):
                best = (len(pairs), mres, float(shift[0]), float(shift[1]))
        if best is None:
            return None
        _, _, tx, ty = best
        return [[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]]

    def _try_realign(self, t: float, dets: Sequence[Mapping[str, Any]]) -> bool:
        """R8-P15：视野刚回来那一帧，给冻结轨迹做一次“预对齐”（只用框中心，不看牌名）。
        配准（相似变换，失败再用一致性纯平移回退）成功 → 把冻结轨迹框投到当前坐标系，随后立即走
        常规关联；**无论成功与否都立刻恢复 normal，绝不挂起新轨迹**——S4 实测回来后的牌桌本身
        已经变了（可重绑上限只有 ~3 条），挂起只会白白吞掉真新出牌、拉低召回。"""
        old = [b for b in (self._pre_away_boxes or {}).values() if b and len(b) >= 4]
        new = [d["box"] for d in dets if d.get("box") and len(d["box"]) >= 4]
        tried = len(old) >= self.realign_min_inliers and len(new) >= self.realign_min_inliers
        matrix = None
        fit: dict[str, Any] = {}
        if tried:
            try:
                from .realign_matrix import estimate_realign_matrix
                res = estimate_realign_matrix(old, new, min_inliers=self.realign_min_inliers)
                fit = {"n_inliers": res.get("n_inliers"), "inlier_ratio": res.get("inlier_ratio"),
                       "mean_resid_tiles": res.get("mean_resid_tiles")}
                matrix = res.get("matrix") if res.get("ok") else None
            except Exception as exc:   # 配准模块缺失/数值异常：当成“没配上”，走平移回退/常规关联
                fit = {"error": str(exc)}
        if matrix is None and self.realign_shift_fallback and len(old) >= 2 and len(new) >= 2:
            matrix = self._translation_fallback(old, new)
            if matrix is not None:
                fit["via"] = "translation_fallback"
                fit["n_inliers"] = self._count_shift_inliers(old, new, matrix)
        self.realign_info = {
            "t": round(float(t), 3), "ok": matrix is not None,
            "reason": ("ok" if matrix is not None else ("fit_failed" if tried else "too_few_boxes")),
            "n_old": len(old), "n_new": len(new), **fit,
        }
        n_warped = 0
        if matrix is not None:
            byid = self._pre_away_boxes or {}
            for tr in self._tracks.values():
                ref = byid.get(tr.track_id)
                if not ref or len(ref) < 4:
                    continue
                wb = warp_box(ref, matrix)
                if wb and len(wb) >= 4:
                    tr.box = [float(v) for v in wb]
                    tr.settled = False
                    tr.settled_box = None
                    n_warped += 1
        self.realign_info["n_warped"] = n_warped
        self.view_state = "normal"
        self._pre_away_boxes = {}
        self._realign_left = 0
        self._away_since = None
        return matrix is not None

    def _count_shift_inliers(self, old: list[list[float]], new: list[list[float]], matrix) -> int:
        try:
            tx, ty = float(matrix[0][2]), float(matrix[1][2])
        except Exception:
            return 0
        used = set()
        n = 0
        ws = sorted(float(b[2]) - float(b[0]) for b in old)
        tw = max(20.0, ws[len(ws) // 2])
        for b in old:
            cx, cy = (b[0] + b[2]) / 2 + tx, (b[1] + b[3]) / 2 + ty
            best = None
            for j, nb in enumerate(new):
                if j in used:
                    continue
                d = ((nb[0] + nb[2]) / 2 - cx) ** 2 + ((nb[1] + nb[3]) / 2 - cy) ** 2
                if best is None or d < best[0]:
                    best = (d, j)
            if best and best[0] <= (0.5 * tw) ** 2:
                used.add(best[1])
                n += 1
        return n

    def _add_fix(self, t: float, track: TileTrack, old: Optional[str], reason: str) -> None:
        self.fixes.append({
            "t": round(float(t), 3), "track_id": track.track_id, "zone": track.zone,
            "from": old or "", "to": track.label or "", "reason": reason,
        })
        self.fixes = self.fixes[-20:]

    def _note_label_conflict(self, track: TileTrack, t: float, tile: str, conf: float, source: str) -> None:
        """R8-P11（阶段A）：已确认牌名被强单帧证据顶撞——只记冲突，不改写牌名（供排查/后续人工确认）。"""
        rec = {
            "t": round(float(t), 3), "track_id": track.track_id, "zone": track.zone,
            "label": track.label or "", "conflict": str(tile or ""),
            "conf": round(float(conf or 0.0), 3), "source": source,
        }
        track.label_conflict = rec
        self.label_conflicts.append(rec)
        self.label_conflicts = self.label_conflicts[-100:]

    def _maybe_reid(self, track: TileTrack, t: float) -> None:
        """移动/碰撞后的多帧牌名复核：证据一致且足够才改判；冲突时保留原牌名与多个候选。"""
        track.reid_stable = 0
        if track.user_fixed or track.event_frozen:
            track.reid_active = False
            track.reid_votes = {}
            track.reid_hits = 0
            return
        total = float(sum(track.reid_votes.values()))
        if total <= 0.0:
            track.reid_active = False
            return
        label, share, _total = self._top_of(track.reid_votes)
        if label and total >= self.lock_votes and share >= self.lock_share and track.reid_hits >= 2:
            if track.label is not None and label != track.label:
                old = track.label
                track.label = label
                track.label_source = "reid"
                track.votes = dict(track.reid_votes)
                self._add_fix(t, track, old, "位置大幅移动后多帧一致改判")
            track.reid_active = False
            track.reid_votes = {}
            track.reid_hits = 0

    def _quality_factor(self, d: Mapping[str, Any]) -> float:
        """画面质量权重：低质量帧（模糊/欠曝/过曝）返回 0，只用于位置追踪、不作牌名证据；
        正常帧按清晰度在 0.5~1.0 之间加权（拉普拉斯方差 40→0.5，≥120→1.0）。"""
        sharp = d.get("sharpness")
        if sharp is None:
            return 1.0
        try:
            sharp = float(sharp)
        except (TypeError, ValueError):
            return 1.0
        if sharp < self.min_sharpness:
            return 0.0
        bright = d.get("brightness")
        if bright is not None:
            try:
                bright = float(bright)
            except (TypeError, ValueError):
                bright = 127.0
            if bright < self.min_brightness or bright > self.max_brightness:
                return 0.0
        return max(0.5, min(1.0, sharp / max(1.0, 3.0 * self.min_sharpness)))

    def _evidence_weight(self, tr: TileTrack, d: Mapping[str, Any], t: float, weight: float) -> float:
        """质量加权 + 连续帧去相关：相邻帧高度相关，不把连续重复帧当独立证据。"""
        q = self._quality_factor(d)
        if q <= 0.0:
            return 0.0
        weight *= q
        tile = str(d.get("tile") or "")
        if (
            tile and tile == tr.last_ev_tile
            and (float(t) - float(tr.last_ev_t)) < self.decorrelate_window
        ):
            weight *= self.decorrelate_discount
        tr.last_ev_tile = tile
        tr.last_ev_t = float(t)
        return weight

    def _maybe_refresh_label(
        self, tr: TileTrack, d: Mapping[str, Any], t: float, delta: float
    ) -> None:
        """稳定错名刷新：修「第一帧锁错、之后每帧都认对却被票池挡住」的锁死问题。

        与 ``_maybe_reid`` 互斥：reid 处理“大幅移动/碰撞后”的改判；这里只处理
        “位置一直没动、非移动非复核”的轨迹。要求连续 ``refresh_frames`` 帧给出同一个
        不同于 ``tr.label`` 的高置信牌名，且累计证据达到 ``refresh_votes`` 才改判——
        动态下 fast 帧权重低（0.25），单靠 fast 帧攒不够票数，天然要求分类复核参与的
        稳定证据；静态抖动/单帧误检不会触发。用户确认过 / 绑定事件 / 用户标记的牌绝不改。
        """
        if not self.allow_stable_refresh:
            tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = "", 0, 0.0
            return
        if self.quality_weighting and self._quality_factor(d) <= 0.0:
            tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = "", 0, 0.0
            return
        # 动态链路只认分类复核证据（cls_tile/cls_conf）：fast 帧/未复核行只有检测标签（实测 Top1 约 38%），
        # 不能让它们和复核帧拼成“连续两帧”把锁定牌名改错。
        if self.live_tracking and not d.get("cls_tile"):
            if tr.refresh_tile and (float(t) - float(tr.refresh_t)) > self.refresh_window:
                tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = "", 0, 0.0
            return
        # 刷新证据优先用分类复核结果（cls_tile/cls_conf）；检测标签未复核或低置信不能改锁定牌名
        tile = str(d.get("cls_tile") or d.get("tile") or "")
        conf = float(d.get("cls_conf") if d.get("cls_conf") is not None else (d.get("conf") or 0.0))
        # R8-P1b 单帧强刷新：分类强置信且检测标签同向（或分类置信接近 1）时不再等第二帧——
        # 动态链路每 ~1s 才出一帧结果，等两帧 = 错名多挂 1~2 秒（R8-P1 离线 42 条“单帧对、记忆错”的主因）。
        # 仅在动态链路（live_tracking）且显式开启 strong_refresh 时生效；用户确认/事件冻结/已认领的牌不动。
        # R8-P11（阶段A）：牌名锁定——已确认且看够 label_lock_hits 帧的牌，牌名已是“牌局事实”：
        #   ① 单帧强证据（strong_refresh）对已确认牌名只在「高质量帧 + 检测分类同向」时才可用；
        #      仅凭单帧 conf>=0.97 或低质量帧（quality_factor<1）一律只记 label_conflict，不改写历史牌名；
        #   ② moved（被推/被撞过的旧牌）不再进 refresh 候选——旧牌换个位置后画面更差，不能拿它覆盖原牌名；
        #   ③ user_fixed / event_frozen 仍最高优先：任何路径都不动。
        locked = bool(self.label_lock and tr.confirmed and tr.hits >= self.label_lock_hits)
        if (
            self.strong_refresh and self.live_tracking
            and tr.label is not None and tile and tile != tr.label
            and conf >= self.strong_refresh_conf
            and not tr.user_fixed and not tr.event_frozen and tr.mark_key is None
            and not tr.claimed and tr.meld_id is None
            and (str(d.get("det_tile") or "") == tile or conf >= self.strong_refresh_any_conf)
        ):
            _strong_ok = True
            if locked:
                _q = self._quality_factor(d) if self.quality_weighting else 1.0
                _det_agree = str(d.get("det_tile") or "") == tile
                if not (_det_agree and _q >= 1.0):
                    self._note_label_conflict(tr, t, tile, conf, "strong_refresh")
                    _strong_ok = False
            if _strong_ok:
                old = tr.label
                tr.label = tile
                tr.label_source = "strong_refresh"
                tr.votes = {tile: max(conf, self.strong_refresh_conf)}
                tr.conflict = False
                self._add_fix(t, tr, old, "强分类证据单帧刷新锁错牌名")
                tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = "", 0, 0.0
                return
        eligible = (
            tr.label is not None and tile and tile != tr.label
            and not tr.user_fixed and not tr.event_frozen and tr.mark_key is None
            and not tr.claimed and tr.meld_id is None
            and not tr.moving and not tr.reid_active and (self.refresh_moved or not tr.moved)
            and delta <= self.moving_tol
            and conf >= self.refresh_min_conf
        )
        if not eligible:
            tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = "", 0, 0.0
            return
        if tile == tr.refresh_tile and (float(t) - float(tr.refresh_t)) <= self.refresh_window:
            tr.refresh_streak += 1
        else:
            tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = tile, 1, 0.0
        tr.refresh_t = float(t)
        tr.refresh_weight += conf * self._weight * (self._quality_factor(d) if self.quality_weighting else 1.0)
        if tr.refresh_streak >= self.refresh_frames and tr.refresh_weight >= self.refresh_votes:
            old = tr.label
            tr.label = tile
            tr.label_source = "refresh"
            tr.votes = {tile: tr.refresh_weight}
            tr.conflict = False
            self._add_fix(t, tr, old, "稳定画面连续多帧一致刷新锁错牌名")
            tr.refresh_tile, tr.refresh_streak, tr.refresh_weight = "", 0, 0.0

    def _update_settle(
        self, track: TileTrack, prev_box: Sequence[float], box: Sequence[float], t: float
    ) -> None:
        """落定即锁定：连续稳定 ``settle_frames`` 帧后冻结位置，检测抖动不再改写。
        被推走（连续 ``unlock_frames`` 帧位移超过 ``unlock_move`` 张牌）不再立即清空牌名，
        而是进入“移动/复核”状态，等重新稳定后由多帧证据决定是否改判。
        用户确认过 / 已绑定牌局事件的轨迹只更新位置，牌名与归属不变。
        """
        if track.user_fixed or track.event_frozen:
            return
        if track.moving:
            track.settled = False
            track.settled_box = None
            track.stable_streak = 0
            track.move_streak = 0
            return
        if track.label is None:
            return
        if track.settled:
            ref = track.settled_box if track.settled_box else prev_box
            if tile_distance(box, ref) > self.unlock_move:
                track.move_streak += 1
                track.reid_active = True
                if track.move_streak >= self.unlock_frames:
                    # 连续几帧都在别处：认定被推动（不改牌名，进入移动/复核）
                    track.moving = True
                    track.moving_streak = 0
                    track.move_streak = 0
                    track.settled = False
                    track.settled_box = None
                    track.stable_streak = 0
                    track.moved = True
                    track.moved_t = float(t)
                    track.shift_t = float(t)
                    self.last_change = True
                    # 已经在新位置稳定下来（当前帧位移很小）且证据足够 → 允许立即按多帧证据改判
                    if tile_distance(box, prev_box) <= self.settle_tol:
                        self._maybe_reid(track, t)
            else:
                track.move_streak = 0
            return
        if tile_distance(box, prev_box) <= self.settle_tol:
            track.stable_streak += 1
            if track.stable_streak >= self.settle_frames:
                track.settled = True
                track.settled_box = [round(float(v), 1) for v in box]
                track.move_streak = 0
                track.reappeared = False
        else:
            track.stable_streak = 0

    def _unlock(self, track: TileTrack, t: float, reason: str) -> None:
        if track.user_fixed or track.mark_key is not None or track.event_frozen:
            # 保身份优先：用户确认过 / 绑定了标记 / 已写入牌局事件的牌，位置可以更新，牌名与归属绝不被自动改写
            track.moved = True
            track.moved_t = float(t)
            return
        old = track.label
        track.settled = False
        track.settled_box = None
        track.move_streak = 0
        track.stable_streak = 0
        track.label = None
        track.label_source = ""
        track.votes = {}
        track.hits = 1
        self._add_fix(t, track, old, reason)
