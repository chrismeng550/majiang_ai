# -*- coding: utf-8 -*-
"""副露（碰/吃/杠）识别守卫：把摆在玩家面前的副露牌从“打出的牌”里剔除。

背景（2026-12-28 用户反馈 + 1x 实测）
------------------------------------
用户规则：副露很好认——**3 张一样的牌 = 碰，4 张一样 = 杠，3 张同花色连续 = 吃**；吃别家的牌
通常把被吃的那张摆中间（如 1万 3万 2万），但**不固定**（有人不按顺序、不放中间），所以判断
只能看牌名多重集，不能依赖摆放顺序或位置。

旧实现只靠固定副露带多边形 `table_regions.MELD_ZONES`（按 1920×1080 早期机位标定）：
- 镜头转动/玩家手位变化后，副露排会落到多边形外（1x 实测 156–166s 的 `1万`、196–206s 的
  `7筒/1筒/1万/5万` 都被当成“打出的牌”进了未归属/记牌）；
- 副露排常常一部分在多边形内、一部分在外，只看在外的零散牌凑不成一组。

本模块只做几何 + 牌名多重集判断（纯函数，不写死时间/坐标→牌名）
----------------------------------------------------------------
1. **候选区域**：原副露带多边形内，或屏幕四周的“外围副露带”（右侧 x≥0.655、左侧 x≤0.37、
   底部 y≥0.52、顶部 y≤0.22，均避开中央牌河）。中央牌河里的三连/三同不参与，避免误吞真弃牌。
2. **去重**：同一张牌被检出多个重叠框时按中心距 ≤0.45 张牌合并为一个牌位。
3. **连线**：把中心距 ≤1.25 张牌、近似共线（垂距 ≤0.30 张牌）的候选串成线（副露排就是一条线）。
4. **成组**：线上连续 3 张满足 碰（三同）/ 吃（同花色连续，任意顺序）；连续 4 张同牌 = 杠。
   一条线里只要有**至少一组成立**（含已被 `TableMemory` 标成副露的锚点牌），整条线（≤12 张）
   都视为副露排——线上的牌不算打出的牌；其中满足牌型的组登记为副露（`memory.melds`），
   其余同排但牌名残缺/识别噪声的尾牌只从牌河剔除、不编造副露动作。
5. **多帧确认**：同一组（牌型+牌名+位置）连续 `min_hits` 帧出现才生效（默认 2 帧），
   单帧误检不会把真弃牌吞掉。

所有判定只用当前帧/当前轨迹（无未来信息），开关 `MAHJONG_MELD_GUARD` 默认开（=0 回退旧行为）。
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Mapping, Optional, Sequence

from .table_regions import meld_zone_at, meld_zone_of_box
from .tiles import normalize_tile_name, tile_rank, tile_suit

# 外围副露带（归一化坐标，避开中央牌河；基于 60–240s 实测，随镜头移动仍覆盖各家副露排）
MELD_BANDS: dict[str, tuple[float, float, float, float]] = {
    # 玩家: (x_min, y_min, x_max, y_max)
    # 注意与中央牌河留出边界：右侧/左侧边界比原副露带更靠外（0.70 / 0.32），
    # 避免把牌河右缘/左缘的牌（x≈0.65–0.67 / 0.36–0.37）卷进外围副露带。
    "下家": (0.70, 0.10, 1.00, 0.62),
    "上家": (0.00, 0.10, 0.32, 0.58),
    "我": (0.22, 0.52, 0.86, 0.67),
    "对家": (0.28, 0.02, 0.72, 0.22),
}

# 几何阈值（单位：牌宽/牌高，取两框中较大边）
DEDUPE_IOU = 0.55         # 同一张牌的重叠框：IoU ≥ 此值视为重复
DEDUPE_DIST = 0.12        # 或中心距 ≤ 此值（近重合框；副露相邻牌重叠时中心距可达 0.2–0.45，不能误并）
LINE_GAP = 1.25           # 线上相邻两张牌的最大中心距
LINE_PERP = 0.30          # 共线判定：到直线的最大垂距
LINE_MIN_GAP = 0.10       # 过近（几乎同位置）不连成线
MAX_LINE_TILES = 12       # 一条副露排最多 12 张（4 组副露）


def _center(box: Sequence[float]) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5)


def _box_size(box: Sequence[float]) -> float:
    return max(1.0, float(box[2]) - float(box[0]), float(box[3]) - float(box[1]))


def _center_dist_units(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay = _center(a)
    bx, by = _center(b)
    return math.hypot(ax - bx, ay - by) / max(_box_size(a), _box_size(b))


def meld_band_of_box(box: Sequence[float], frame_w: int = 1920, frame_h: int = 1080) -> str:
    """框中心落在哪家“外围副露带”里；不在任何带返回 ""。"""
    if not box or len(box) < 4 or frame_w <= 0 or frame_h <= 0:
        return ""
    cx, cy = _center(box)
    nx, ny = cx / float(frame_w), cy / float(frame_h)
    for player, (x0, y0, x1, y1) in MELD_BANDS.items():
        if x0 <= nx <= x1 and y0 <= ny <= y1:
            return player
    return ""


def meld_region_of_box(box: Sequence[float], frame_w: int = 1920, frame_h: int = 1080) -> str:
    """副露候选区域：原副露带多边形优先，其次外围副露带；都不是返回 ""。"""
    z = meld_zone_of_box(box, frame_w, frame_h)
    if z:
        return z
    return meld_band_of_box(box, frame_w, frame_h)


def _valid_tile(name: Any) -> str:
    text = str(name or "").strip()
    if not text or text == "?":
        return ""
    try:
        return normalize_tile_name(text)
    except ValueError:
        return ""


def _meld_kind3(labels: Sequence[str]) -> Optional[tuple[str, str, list[str]]]:
    """3 张牌是否成 碰（三同）或 吃（同花色连续，顺序无关）。"""
    if len(labels) != 3:
        return None
    c = Counter(labels)
    for tile, n in c.items():
        if n >= 3:
            return ("peng", tile, [tile, tile, tile])
    by_suit: dict[str, set[int]] = {}
    for tile in c:
        try:
            suit = tile_suit(tile)
        except ValueError:
            continue
        if suit in ("万", "筒", "条"):
            r = tile_rank(tile)
            if r is not None:
                by_suit.setdefault(suit, set()).add(int(r))
    for suit, ranks in by_suit.items():
        rs = sorted(ranks)
        for i in range(len(rs) - 2):
            if rs[i + 1] == rs[i] + 1 and rs[i + 2] == rs[i] + 2:
                tiles = [f"{rs[i]}{suit}", f"{rs[i + 1]}{suit}", f"{rs[i + 2]}{suit}"]
                return ("chi", tiles[0], tiles)
    return None


def _meld_kind(labels: Sequence[str]) -> Optional[tuple[str, str, list[str]]]:
    if len(labels) == 3:
        return _meld_kind3(labels)
    if len(labels) == 4 and len(set(labels)) == 1:
        t = labels[0]
        return ("gang", t, [t, t, t, t])
    return None


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = (float(a[0]), float(a[1]), float(a[2]), float(a[3]))
    bx1, by1, bx2, by2 = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    bb = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (aa + bb - inter)


def dedupe_tiles(items: Sequence[Mapping[str, Any]], dist_units: float = DEDUPE_DIST,
                 iou_thr: float = DEDUPE_IOU) -> list[dict[str, Any]]:
    """合并同一张牌的重复检测框（近重合框），保留优先级高（副露/已确认/置信度高/早出现）的。

    注意不能用“中心距 ≤0.45 张牌”合并：副露排里相邻两张牌框会互相重叠（中心距 0.3–0.45 张牌），
    那样会把相邻的两张真牌并成一张、拆散副露排。重复框的 IoU 通常 ≥0.55 或中心距 ≤0.25 张牌。
    """
    ranked = sorted(
        items,
        key=lambda r: (
            1 if r.get("meld_id") is not None else 0,
            1 if r.get("confirmed", True) else 0,
            round(float(r.get("conf") or 0.0), 3),
            -float(r.get("first_t") or 0.0),
            int(r.get("track_id") or 0),
        ),
        reverse=True,
    )
    kept: list[dict[str, Any]] = []
    for r in ranked:
        box = r.get("box")
        if not box or len(box) < 4:
            continue
        dup = False
        for k in kept:
            if _center_dist_units(box, k["box"]) <= dist_units or _box_iou(box, k["box"]) >= iou_thr:
                dup = True
                break
        if dup:
            continue
        kept.append(r)
    return kept


def find_lines(tiles: Sequence[Mapping[str, Any]], *, gap: float = LINE_GAP, perp: float = LINE_PERP) -> list[list[int]]:
    """把近似共线、间距 ≤gap 张牌的牌串成线；返回按线上顺序排列的索引列表（长度 ≥3）。"""
    n = len(tiles)
    if n < 3:
        return []
    centers = [_center(r["box"]) for r in tiles]
    sizes = [_box_size(r["box"]) for r in tiles]
    found: dict[tuple[int, ...], list[int]] = {}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ca, cb = centers[i], centers[j]
            dx, dy = cb[0] - ca[0], cb[1] - ca[1]
            dist = math.hypot(dx, dy)
            s = max(sizes[i], sizes[j])
            if dist > gap * s or dist < LINE_MIN_GAP * s:
                continue
            ux, uy = dx / dist, dy / dist
            cand: list[tuple[float, int]] = []
            for k in range(n):
                ck = centers[k]
                proj = (ck[0] - ca[0]) * ux + (ck[1] - ca[1]) * uy
                per = abs(-(ck[0] - ca[0]) * uy + (ck[1] - ca[1]) * ux)
                if per <= perp * max(s, sizes[k]) and -0.6 * s <= proj <= dist + 3.0 * s:
                    cand.append((proj, k))
            cand.sort()
            seg = [cand[0][1]]
            segs: list[list[int]] = []
            for idx in range(1, len(cand)):
                pk = cand[idx - 1][1]
                k = cand[idx][1]
                if math.hypot(centers[k][0] - centers[pk][0], centers[k][1] - centers[pk][1]) <= gap * max(sizes[k], sizes[pk]):
                    seg.append(k)
                else:
                    segs.append(seg)
                    seg = [k]
            segs.append(seg)
            for sg in segs:
                if len(sg) >= 3:
                    key = tuple(sorted(sg))
                    if key not in found:
                        found[key] = sg
    # 去掉被更长线包含的子集，按线长降序
    lines = sorted(found.values(), key=lambda x: -len(x))
    out: list[list[int]] = []
    seen: set[frozenset[int]] = set()
    for ln in lines:
        fs = frozenset(ln)
        if any(fs <= s for s in seen):
            continue
        seen.add(fs)
        out.append(ln[:MAX_LINE_TILES])
    return out


def _segment_line(line: Sequence[int], labels: Sequence[str]) -> list[tuple[str, str, list[str], list[int]]]:
    """把一条线按原顺序切分成互不重叠的副露组（3 张碰/吃，4 张杠）；不成立的牌跳过。

    ``labels`` 与 ``line`` 一一对应（第 i 项是 line[i] 的牌名）。
    用 DP 最大化覆盖张数（并列时优先覆盖靠前的牌、组数更多），可处理 6/9/12 张连续副露排。
    """
    n = len(line)
    best: list[tuple[int, int, list[tuple[str, str, list[str], list[int]]]]] = [(0, 0, [])] * (n + 1)
    for i in range(n - 1, -1, -1):
        # 选项 1：跳过第 i 张
        cov, grp, segs = best[i + 1]
        best[i] = (cov, grp, list(segs))
        for length in (4, 3):
            if i + length > n:
                continue
            sub = list(line[i:i + length])
            kind = _meld_kind([labels[j] for j in range(i, i + length)])
            if kind is None:
                continue
            action, tile, tiles = kind
            c2, g2, s2 = best[i + length]
            cand_cov = c2 + length
            cand_grp = g2 + 1
            if cand_cov > best[i][0] or (cand_cov == best[i][0] and cand_grp > best[i][1]):
                best[i] = (cand_cov, cand_grp, [(action, tile, tiles, list(sub))] + list(s2))
    return best[0][2]


def _player_for_box(box: Sequence[float], frame_w: int, frame_h: int) -> str:
    z = meld_zone_of_box(box, frame_w, frame_h)
    if z:
        return z
    cx, cy = _center(box)
    nx, ny = cx / float(frame_w), cy / float(frame_h)
    # 取面积最小/最贴近的带（带之间不重叠，按 MELD_BANDS 顺序即可）
    return meld_band_of_box(box, frame_w, frame_h) or meld_zone_at(nx, ny)


def _group_key(action: str, tile: str, boxes: Sequence[Sequence[float]]) -> tuple:
    cs = sorted((int(round(_center(b)[0] / 16.0)), int(round(_center(b)[1] / 16.0))) for b in boxes)
    return (str(action), str(tile), tuple(cs))


class MeldGuardState:
    """会话内多帧确认状态（只用当前帧/当前时刻，无未来信息）。"""

    def __init__(self, min_hits: int = 2, forget_s: float = 4.0) -> None:
        self.min_hits = max(1, int(min_hits))
        self.forget_s = float(forget_s)
        self.hits: dict[tuple, tuple[int, float]] = {}
        self.last_t: Optional[float] = None
        self.reset_count = 0

    def reset(self) -> None:
        self.hits.clear()
        self.reset_count += 1

    def _maybe_reset(self, t: float) -> None:
        if self.last_t is not None and (t < self.last_t - 0.5 or t - self.last_t > 8.0):
            self.hits.clear()
        self.last_t = float(t)

    def accept(self, key: tuple, t: float) -> bool:
        """记一次出现；连续/累计达到 min_hits 返回 True。"""
        self._maybe_reset(t)
        n, _ = self.hits.get(key, (0, t))
        n += 1
        self.hits[key] = (n, float(t))
        return n >= self.min_hits

    def prune(self, t: float) -> None:
        cut = float(t) - self.forget_s
        for k in [k for k, (_, ts) in self.hits.items() if ts < cut]:
            self.hits.pop(k, None)


def _track_to_item(tr: Any) -> Optional[dict[str, Any]]:
    """把 TileTrack 转成候选 dict（只读属性，不改轨迹）。"""
    tile = _valid_tile(getattr(tr, "label", None))
    if not tile:
        return None
    box = getattr(tr, "box", None)
    if not box or len(box) < 4:
        return None
    if getattr(tr, "hidden", False) or getattr(tr, "predeal", False):
        return None
    if getattr(tr, "claimed", False) or getattr(tr, "user_fixed", False):
        return None
    if getattr(tr, "mark_key", None) is not None:
        return None
    if str(getattr(tr, "zone_source", "") or "") in ("user", "mark"):
        return None
    if not bool(getattr(tr, "confirmed", False)):
        return None
    if int(getattr(tr, "misses", 0) or 0) > 2:
        return None
    return {
        "tile": tile,
        "box": [float(v) for v in box[:4]],
        "track_id": getattr(tr, "track_id", None),
        "meld_id": getattr(tr, "meld_id", None),
        "confirmed": bool(getattr(tr, "confirmed", False)),
        "conf": float(getattr(tr, "cls_conf", 0.0) or getattr(tr, "det_conf", 0.0) or 0.0),
        "first_t": float(getattr(tr, "first_t", 0.0) or 0.0),
    }


def _row_to_item(r: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    tile = _valid_tile(r.get("tile"))
    box = r.get("box")
    if not tile or not box or len(box) < 4:
        return None
    if r.get("meld") or r.get("claimed") or r.get("predeal") or r.get("hidden"):
        return None
    if r.get("user") or r.get("marked") or str(r.get("zone_source") or "") in ("user", "mark"):
        return None
    return {
        "tile": tile,
        "box": [float(v) for v in box[:4]],
        "track_id": r.get("track_id"),
        "meld_id": r.get("meld_id") or (1 if r.get("meld") else None),
        "confirmed": bool(r.get("confirmed", True)),
        "conf": float(r.get("cls_conf") or r.get("conf") or 0.0),
        "first_t": float(r.get("first_t") or r.get("t") or 0.0),
    }


def _is_hand_sliver(box: Sequence[float], frame_w: int, frame_h: int) -> bool:
    """屏幕下部极扁横条（立着手牌顶边被误检）：不作为副露候选。"""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return False
    cy = (y1 + y2) * 0.5
    return cy >= 0.58 * float(frame_h) and bh <= 0.055 * float(frame_h) and bw >= 1.4 * bh


def _chain_ok(tiles: Sequence[Mapping[str, Any]], line: Sequence[int], frame_w: int, frame_h: int) -> bool:
    """无牌型连线的兜底条件：外围副露带内、≥3 张、间距紧（≤1.05 张牌）、共线、框大小一致。"""
    if len(line) < 4:   # 无牌型兜底要求至少 4 张紧贴共线（避免把牌河边缘 3 张凑成排）
        return False
    centers = [_center(tiles[k]["box"]) for k in line]
    sizes = [_box_size(tiles[k]["box"]) for k in line]
    if max(sizes) / max(1e-6, min(sizes)) > 2.0:
        return False
    # 必须全在外围副露带（原多边形内也允许：同属副露区域）
    if any(not meld_region_of_box(tiles[k]["box"], frame_w, frame_h) for k in line):
        return False
    # 拟合首尾方向，检查共线与相邻间距
    c0, c1 = centers[0], centers[-1]
    dx, dy = c1[0] - c0[0], c1[1] - c0[1]
    dist = math.hypot(dx, dy)
    if dist <= 1e-6:
        return False
    ux, uy = dx / dist, dy / dist
    for i in range(len(line) - 1):
        ca, cb = centers[i], centers[i + 1]
        d = math.hypot(cb[0] - ca[0], cb[1] - ca[1])
        s = max(sizes[i], sizes[i + 1])
        if d > 1.05 * s or d < LINE_MIN_GAP * s:
            return False
    for k, c in zip(line, centers):
        per = abs((c[0] - c0[0]) * uy - (c[1] - c0[1]) * ux)
        if per > 0.25 * max(sizes):
            return False
    return True


def detect_meld_lines(
    candidates: Sequence[Mapping[str, Any]],
    *,
    frame_w: int = 1920,
    frame_h: int = 1080,
    allow_chain: bool = True,
) -> list[dict[str, Any]]:
    """从候选牌里检测副露排（纯几何+牌型，按玩家区域分组）。

    返回列表（每项一条副露排）：
      {
        "player": 区域归属,
        "line_track_ids": [...], "line_boxes": [...], "tiles": [...],
        "groups": [{"action","tile","tiles","track_ids","boxes","player","all_existing","key"}...],
        "extra_track_ids": [...], "extra_boxes": [...],   # 同排未成组的尾牌（牌名残缺/噪声）：只从牌河剔除
      }
    """
    items_by_player: dict[str, list[dict[str, Any]]] = {}
    for c in candidates or ():
        if isinstance(c, Mapping):
            c_tile, c_box = c.get("tile"), c.get("box")
        else:
            c_tile, c_box = getattr(c, "tile", None) or getattr(c, "label", None), getattr(c, "box", None)
        tile = _valid_tile(c_tile)
        box = c_box
        if not tile or not box or len(box) < 4:
            continue
        box = [float(v) for v in box[:4]]
        if _is_hand_sliver(box, frame_w, frame_h):
            continue
        player = meld_region_of_box(box, frame_w, frame_h)
        if not player:
            continue
        d = dict(c) if isinstance(c, Mapping) else {
            "tile": tile, "box": box, "track_id": getattr(c, "track_id", None),
            "meld_id": getattr(c, "meld_id", None), "confirmed": bool(getattr(c, "confirmed", True)),
            "conf": float(getattr(c, "cls_conf", 0.0) or getattr(c, "det_conf", 0.0) or 0.0),
            "first_t": float(getattr(c, "first_t", 0.0) or 0.0),
        }
        d["tile"] = tile
        d["box"] = box
        items_by_player.setdefault(player, []).append(d)

    out: list[dict[str, Any]] = []
    for player, items in items_by_player.items():
        if len(items) < 3:
            continue
        tiles = dedupe_tiles(items)
        if len(tiles) < 3:
            continue
        lines = find_lines(tiles)
        # 逐条线算有效牌型组；按“成组覆盖张数 → 成组数 → 线长”优先挑选，避免同一批牌被多条线重复吞
        ranked: list[tuple[tuple[int, int, int], list[int], list[tuple[str, str, list[str], list[int]]]]] = []
        chain_only: list[list[int]] = []
        for line in lines:
            labels = [tiles[k]["tile"] for k in line]
            segs = _segment_line(line, labels)
            if not segs:
                if allow_chain and _chain_ok(tiles, line, frame_w, frame_h):
                    chain_only.append(line)
                continue
            cov = sum(len(x[3]) for x in segs)
            ranked.append(((cov, len(segs), len(line)), line, segs))
        ranked.sort(key=lambda x: -x[0][0] * 10000 - x[0][1] * 100 - x[0][2])
        used_idx: set[int] = set()
        for _score, line, segs in ranked:
            # 只取还没被别的线用过的成组牌；若整条线的成组牌都已用过则跳过
            fresh = [sg for sg in segs if not all(k in used_idx for k in sg[3])]
            if not fresh:
                continue
            groups: list[dict[str, Any]] = []
            used_line_idx: set[int] = set()
            for action, tile, glabels, idxs in fresh:
                boxes = [tiles[k]["box"] for k in idxs]
                tids = [tiles[k].get("track_id") for k in idxs]
                used_line_idx.update(idxs)
                used_idx.update(idxs)
                all_existing = all(tiles[k].get("meld_id") is not None for k in idxs)
                groups.append({
                    "action": action,
                    "tile": tile,
                    "tiles": list(glabels),
                    "track_ids": [tid for tid in tids if tid is not None],
                    "boxes": boxes,
                    "player": player,
                    "all_existing": bool(all_existing),
                    "key": _group_key(action, tile, boxes),
                })
            if not groups:
                continue
            # 同排尾牌：整条线里还没被任何成组用掉、且未标副露的牌（只从牌河剔除，不编造副露动作）
            extra_idx = [k for k in line if k not in used_idx and tiles[k].get("meld_id") is None]
            extra_tids = [tiles[k].get("track_id") for k in extra_idx if tiles[k].get("track_id") is not None]
            extra_boxes = [tiles[k]["box"] for k in extra_idx]
            out.append({
                "player": player,
                "line_track_ids": [tiles[k].get("track_id") for k in line if tiles[k].get("track_id") is not None],
                "line_boxes": [tiles[k]["box"] for k in line],
                "tiles": [tiles[k]["tile"] for k in line],
                "groups": groups,
                "extra_track_ids": extra_tids,
                "extra_boxes": extra_boxes,
                "chain_only": False,
            })
        # 没有牌型、但几何上是一条紧贴共线的副露排（牌名被识别噪声打乱）：兜底候选
        for line in chain_only:
            if any(k in used_idx for k in line):
                continue
            cs = sorted((int(round(_center(tiles[k]["box"])[0] / 16.0)),
                         int(round(_center(tiles[k]["box"])[1] / 16.0))) for k in line)
            out.append({
                "player": player,
                "line_track_ids": [tiles[k].get("track_id") for k in line if tiles[k].get("track_id") is not None],
                "line_boxes": [tiles[k]["box"] for k in line],
                "tiles": [tiles[k]["tile"] for k in line],
                "groups": [],
                "extra_track_ids": [tiles[k].get("track_id") for k in line if tiles[k].get("track_id") is not None],
                "extra_boxes": [tiles[k]["box"] for k in line],
                "chain_only": True,
                "chain_key": ("chain", tuple(cs)),
            })
    return out


def _box_near_any(box: Sequence[float], boxes: Sequence[Sequence[float]], dist_units: float = 0.45) -> bool:
    if not box or len(box) < 4:
        return False
    for b in boxes or ():
        if not b or len(b) < 4:
            continue
        if _center_dist_units(box, b) <= dist_units:
            return True
    return False


def _meld_exists(existing: Sequence[Mapping[str, Any]], action: str, tile: str, boxes: Sequence[Sequence[float]],
                 track_ids: Sequence[Any]) -> Optional[Mapping[str, Any]]:
    """是否已有同一条副露（同动作+同牌名+共享轨迹或位置重合）。"""
    tid_set = {t for t in track_ids if t is not None}
    for m in existing or ():
        if not isinstance(m, Mapping):
            continue
        if str(m.get("action") or "") != action or str(m.get("tile") or "") != tile:
            continue
        mt = {t for t in (m.get("track_ids") or []) if t is not None}
        if tid_set and mt and (tid_set & mt):
            return m
        mboxes = list(m.get("boxes") or [])
        if mboxes and all(_box_near_any(b, mboxes, 1.5) for b in boxes):
            return m
    return None


def _mark_track_meld(tr: Any, meld_id: int, player: str) -> None:
    """把轨迹标成副露（与 tm_melds._detect_melds 的字段语义一致；只改当前会话内轨迹）。"""
    tr.meld_id = meld_id
    tr.zone = player
    tr.zone_source = "meld"
    tr.zone_uncertain = True
    tr.owner_unknown = True
    tr.zone_conf = 0.5
    tr.decided = True
    tr.confirmed = True
    tr.conflict = False
    tr.claimed = False


def apply_meld_guard(
    hist_rows: Sequence[Mapping[str, Any]],
    tracks: Sequence[Any],
    *,
    t: float,
    frame_w: int = 1920,
    frame_h: int = 1080,
    memory: Any = None,
    state: Optional[MeldGuardState] = None,
    min_hits: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """把副露排上的牌从 `table_history` 里剔除，并把新成组的副露登记进 `memory.melds`。

    返回 ``(过滤后的 hist_rows, 本次新登记副露列表)``。``memory`` 为 None 时只过滤不登记。
    不改用户标记/手动确认行；不改中央牌河里的牌（只处理副露候选区域内的连线）。
    """
    st = state if state is not None else MeldGuardState(min_hits=min_hits)
    candidates: list[dict[str, Any]] = []
    for tr in tracks or ():
        it = _track_to_item(tr)
        if it is not None:
            candidates.append(it)
    for r in hist_rows or ():
        it = _row_to_item(r)
        if it is not None:
            candidates.append(it)
    lines = detect_meld_lines(candidates, frame_w=frame_w, frame_h=frame_h)
    exclude_tids: set[Any] = set()
    exclude_boxes: list[list[float]] = []
    new_melds: list[dict[str, Any]] = []
    track_by_id = {}
    for tr in tracks or ():
        tid = getattr(tr, "track_id", None)
        if tid is not None:
            track_by_id[tid] = tr
    existing_melds = list(getattr(memory, "melds", None) or ()) if memory is not None else []

    for line in lines:
        if line.get("chain_only"):
            if st.accept(line.get("chain_key") or ("chain", tuple(line.get("line_boxes") or [])), float(t)):
                exclude_tids.update(line.get("line_track_ids") or [])
                exclude_boxes.extend(line.get("line_boxes") or [])
            continue
        accepted_any = False
        line_has_existing = any(g.get("all_existing") for g in line["groups"])
        for g in line["groups"]:
            key = g["key"]
            hit_ok = st.accept(key, float(t))
            if g.get("all_existing") or hit_ok or line_has_existing:
                accepted_any = True
                if not g.get("all_existing"):
                    prev = _meld_exists(existing_melds, g["action"], g["tile"], g["boxes"], g["track_ids"])
                    if prev is None and memory is not None:
                        try:
                            mid = int(getattr(memory, "_next_meld_id", 0) or 0)
                            if mid <= 0:
                                mid = max([int(m.get("id") or 0) for m in existing_melds] + [0]) + 1
                            setattr(memory, "_next_meld_id", mid + 1)
                            fts = [float(getattr(track_by_id.get(tid), "first_t", 0.0) or 0.0)
                                   for tid in g["track_ids"] if track_by_id.get(tid) is not None]
                            fts = [x for x in fts if x > 0.0]
                            ft = min(fts) if fts else float(t)
                            meld = {
                                "id": mid,
                                "t": round(float(ft or t), 3),
                                "player": g["player"],
                                "action": g["action"],
                                "tile": g["tile"],
                                "tiles": list(g["tiles"]),
                                "from_player": "",
                                "from_tile": "",
                                "source": "meld_guard",
                                "uncertain": True,
                                "track_ids": list(g["track_ids"]),
                                "from_track_id": None,
                                "boxes": [[round(float(v), 1) for v in b] for b in g["boxes"]],
                            }
                            lock = getattr(memory, "_lock", None)
                            if lock is not None:
                                with lock:
                                    memory.melds.append(meld)
                            else:
                                memory.melds.append(meld)
                            existing_melds.append(meld)
                            new_melds.append(meld)
                            g["_meld_id"] = mid
                            for tid in g["track_ids"]:
                                tr = track_by_id.get(tid)
                                if tr is not None:
                                    _mark_track_meld(tr, mid, g["player"])
                        except Exception:
                            pass
                    else:
                        mid_prev = int(prev.get("id") or 1) if prev is not None else 1
                        g["_meld_id"] = mid_prev
                        for tid in g["track_ids"]:
                            tr = track_by_id.get(tid)
                            if tr is not None and getattr(tr, "meld_id", None) is None:
                                _mark_track_meld(tr, mid_prev, g["player"])
        if accepted_any:
            exclude_tids.update(line.get("line_track_ids") or [])
            exclude_tids.update(line.get("extra_track_ids") or [])
            exclude_boxes.extend(line.get("extra_boxes") or [])
            anchor_id = next((g.get("_meld_id") for g in line["groups"] if g.get("_meld_id")), None)
            if memory is not None and anchor_id is not None:
                for tid in line.get("extra_track_ids") or []:
                    tr = track_by_id.get(tid)
                    if tr is not None and getattr(tr, "meld_id", None) is None:
                        _mark_track_meld(tr, int(anchor_id), str(line.get("player") or ""))
    st.prune(float(t))

    if not exclude_tids and not exclude_boxes:
        return [dict(r) for r in (hist_rows or ())], new_melds

    out: list[dict[str, Any]] = []
    for r in hist_rows or ():
        if r.get("user") or r.get("marked") or str(r.get("zone_source") or "") in ("user", "mark"):
            out.append(dict(r))
            continue
        tid = r.get("track_id")
        if tid is not None and tid in exclude_tids:
            continue
        if _box_near_any(r.get("box"), exclude_boxes, 0.45):
            continue
        out.append(dict(r))
    return out, new_melds


def filter_hand_edge_slivers(
    rows: Sequence[Mapping[str, Any]],
    frame_w: int = 1920,
    frame_h: int = 1080,
) -> list[dict[str, Any]]:
    """剔除“立着的手牌顶边”被误检成桌面牌后的细横条行。

    1x 实测 133s：`9万 [1348,668,1467,686]`（高 18px、宽 119px，中心 y=0.627H）等细条落在手牌
    顶边上沿，因中心 y 略小于手牌带阈值 0.64H 且手牌框在锁定期被清空（res["hand"]=[]）而漏过
    `_filter_hand_band_history`，以“打出的牌”进入未归属。真实牌河/副露牌不会在屏幕下部出现
    这种极扁横条（高 ≤ 5.5% 画面高、宽 ≥ 1.4×高、中心 y ≥ 58% 画面高）。
    """
    out: list[dict[str, Any]] = []
    w = float(frame_w or 1920)
    h = float(frame_h or 1080)
    for r in rows or ():
        if r.get("user") or r.get("marked") or str(r.get("zone_source") or "") in ("user", "mark"):
            out.append(dict(r))
            continue
        box = r.get("box")
        if not box or len(box) < 4:
            out.append(dict(r))
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in box[:4])
        except (TypeError, ValueError):
            out.append(dict(r))
            continue
        bw, bh = x2 - x1, y2 - y1
        cy = (y1 + y2) * 0.5
        if bw > 0 and bh > 0 and cy >= 0.58 * h and bh <= 0.055 * h and bw >= 1.4 * bh:
            continue
        out.append(dict(r))
    return out
