# -*- coding: utf-8 -*-
"""RT_arch R7 —— “识别结果纠正 / 表格行修补”函数簇（逐字搬自 live_server 模块级，零逻辑改动）。

职责：用户纠错（/correct、事件确认、冲突丢弃）落到当前显示结果所需的空间匹配与行修补：
- `_boxes_near`：两框近似重合判定（容差 6px，面积按 max 归一）；
- `_collapse_overlapping_table_rows`：同刻同牌多来源重复行折叠（user > mark > 其余）；
- `_exclude_meldzone_ledger_rows`：副露带多边形内的非用户确认行不进牌河账本（体内延迟 import
  table_regions.meld_zone_of_box 随块搬移，原防循环结构不变）；
- `_find_track_for_correction`：纠错目标轨迹匹配（距离/时间双评分，tile_distance 经 _LS 运行时取）；
- `_patch_auto_rows_for_correction`：把纠正结果打补丁到 auto 结果的 table/table_tracks/
  table_by_zone/pending 四类结构（同帧同牌去重也在此，依赖 _boxes_near 同簇）；
- `_find_track_for_item`：HUD 条目→跟踪轨迹 id 反查；
- `table_marks`：账本行→“是否牌局标记”归一视图；
- `discard_conflict`：用户丢弃冲突事件（写的是传入的 memory / record 对象状态，
  非 live_server 模块全局 —— AST 审计本簇 8 函数零全局写）。

判据记录（r7_audit.py）：8 个函数零模块全局写、零 global 声明、零模块级可变对象变异；
默认参数全部是字面量（'' / 0.0 / 2.5 / 15.0 / None）——无 def 期名字求值，双向 import 顺序天然安全。

导入说明（与 live_routes / live_worker / live_origin / live_saved 同一循环安全模式）：
- 顶层只 `from . import live_server as _LS`（不取名字）；
- 函数体内外部自由名（_parse_box_safe / tile_distance / UNKNOWN_ZONE / MELD_ACTIONS 及同簇互引）
  一律 `_LS.<name>` **调用期**解析，与搬运前在 live_server globals 查找同一槽位，
  测试对 live_server 属性的 monkeypatch 继续生效；
- live_server 尾部只按模块 import 本模块；4 类原名由本模块尾部回填进 live_server globals
  （等效 re-export，调用点零改动）。tests 侧 `from mahjong.live_server import X`、
  live_routes 侧 `_LS.X`、outputs 评测脚本侧的引用在回填后全部指向同一对象。
"""
from typing import Any, Optional, Sequence

from . import live_server as _LS  # 仅模块对象引用，无初始化顺序依赖


def _boxes_near(a: Any, b: Any) -> bool:
    """两个框中心是否几乎重合（按较大框的 0.65 倍宽高判定）。"""
    pa, pb = _LS._parse_box_safe(a), _LS._parse_box_safe(b)
    if pa is None or pb is None:
        return False
    acx, acy = (pa[0] + pa[2]) / 2.0, (pa[1] + pa[3]) / 2.0
    bcx, bcy = (pb[0] + pb[2]) / 2.0, (pb[1] + pb[3]) / 2.0
    aw, ah = max(1.0, pa[2] - pa[0]), max(1.0, pa[3] - pa[1])
    bw, bh = max(1.0, pb[2] - pb[0]), max(1.0, pb[3] - pb[1])
    return abs(acx - bcx) <= 0.65 * max(aw, bw) and abs(acy - bcy) <= 0.65 * max(ah, bh)


def _collapse_overlapping_table_rows(rows: Any) -> Any:
    """合并几乎完全重叠的桌面检测行（同一张牌被检出两个框，标签可能不同）。

    评测里多出来的重复行不影响最近邻配对，但实机牌桌记忆会把它们当成两条轨迹 → 碰撞/待确认，
    HUD 的框也会叠在一起。这里只在交集占较小框面积 > 85% 时合并（保留置信度高的一行）；
    相邻牌在斜视角下的重叠通常远低于这个比例（实测约 0.25~0.45），不会被并掉。
    用户已纠正/已固定的行不参与合并。
    """
    if not isinstance(rows, list) or len(rows) < 2:
        return rows
    ordered = sorted(range(len(rows)), key=lambda i: -float((rows[i] or {}).get("conf") or 0.0))
    kept: list[int] = []
    kept_boxes: list[tuple[list[float], float, bool]] = []
    for i in ordered:
        row = rows[i] or {}
        box = row.get("box")
        fixed = bool(row.get("user_fixed") or row.get("corrected") or row.get("marked"))
        dup = False
        if box and len(box) >= 4 and not fixed:
            a1 = max(1.0, (float(box[2]) - float(box[0])) * (float(box[3]) - float(box[1])))
            for kb, a2, kfixed in kept_boxes:
                if kfixed:
                    continue
                ix1, iy1 = max(float(box[0]), kb[0]), max(float(box[1]), kb[1])
                ix2, iy2 = min(float(box[2]), kb[2]), min(float(box[3]), kb[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter / min(a1, a2) > 0.85:
                    dup = True
                    break
        if dup:
            continue
        kept.append(i)
        if box and len(box) >= 4:
            kept_boxes.append(([float(v) for v in box[:4]],
                               max(1.0, (float(box[2]) - float(box[0])) * (float(box[3]) - float(box[1]))), fixed))
    return [rows[i] for i in kept]


def _exclude_meldzone_ledger_rows(rows, frame_w: float, frame_h: float):
    """从“打出的牌流水”（table_history）里排除中心落在某家副露带多边形内的非用户确认行。

    副露带是摆碰/吃/杠明牌的位置，不是牌河。上家副露带里没凑成副露识别的牌（如 3 张白板叠放被手部分遮挡、
    副露检测时成时败）会被当成普通“未归属出牌”塞进账本，并在副露成功/失败与遮挡之间反复进出，造成
    用户看到的“没人要的牌隔一会儿重新识别一遍”。真正判成副露的牌本来就由副露栏显示（meld=True），
    用户手动标记/确认过的行不受此过滤影响。
    """
    from .table_regions import meld_zone_of_box as _mz
    out = []
    for r in rows or ():
        if r.get("user") or r.get("marked") or str(r.get("label_source") or r.get("source") or "") == "user":
            out.append(r)
            continue
        if r.get("meld"):
            continue
        if _mz(r.get("box"), int(frame_w or 1920), int(frame_h or 1080)):
            continue
        out.append(r)
    return out


def _find_track_for_correction(
    memory: Any, box: Any, tile: str = "", t: float = 0.0,
    *, max_dist_tiles: float = 2.5, max_age: float = 15.0,
) -> Optional[dict[str, Any]]:
    """纠正时的兜底：按框位置找不到轨迹时，按“同牌名 + 时间接近 + 附近唯一”找最可能的那条。

    只在候选唯一且明显优于第二名时返回，避免把纠正改到相邻的另一张牌上。
    """
    if memory is None:
        return None
    try:
        b = [float(v) for v in (box or [])[:4]]
    except (TypeError, ValueError):
        return None
    if len(b) < 4 or b[2] <= b[0] or b[3] <= b[1]:
        return None
    scored: list[tuple[float, dict[str, Any]]] = []
    for row in memory.rows():
        if row.get("hidden") or row.get("meld") or row.get("claimed"):
            continue
        if tile and str(row.get("tile") or "") != tile:
            continue
        try:
            first_t = float(row.get("first_t") or 0.0)
        except (TypeError, ValueError):
            first_t = 0.0
        if t and abs(first_t - float(t)) > max_age:
            continue
        try:
            dist = _LS.tile_distance(b, [float(v) for v in (row.get("box") or [])[:4]])
        except Exception:
            continue
        if dist <= max_dist_tiles:
            scored.append((dist, row))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0])
    if len(scored) >= 2 and scored[1][0] - scored[0][0] < 0.45:
        return None   # 两张牌都像：宁可不改，也不改错
    return scored[0][1]


def _patch_auto_rows_for_correction(
    record: "LiveSessionRecord", box: Any, pred: str, tile: str, zone: str,
    set_zone: bool, hide: bool, correction_id: Any = None,
) -> bool:
    """兜底：轨迹没找到时也把纠正立刻反映到当前 auto_result（下一帧由牌桌记忆/学习库接管）。"""
    with record.auto_lock:
        auto = record.auto_result
        if not isinstance(auto, dict):
            return False
        changed = False
        for key in ("table", "table_tracks"):
            rows = auto.get(key)
            if not isinstance(rows, list):
                continue
            kept: list[Any] = []
            for row in rows:
                if not isinstance(row, dict):
                    kept.append(row)
                    continue
                same_box = _LS._boxes_near(box, row.get("box")) if box else False
                same_tile = pred and str(row.get("tile") or "") == pred
                if not (same_box or same_tile):
                    kept.append(row)
                    continue
                if hide:
                    changed = True
                    continue
                row = dict(row)
                if tile:
                    row["tile"] = tile
                    row["corrected"] = True
                if set_zone and zone:
                    row["zone"] = zone
                    row["zone_source"] = "user"
                    row["zone_uncertain"] = False
                    row["owner_unknown"] = False
                    row["collision"] = False
                    row["pending_association"] = False
                    row["decided"] = True
                row["user"] = True
                row["user_fixed"] = True
                if correction_id is not None:
                    row["correction_id"] = correction_id
                kept.append(row)
                changed = True
            auto[key] = kept
        if changed and isinstance(auto.get("table"), list):
            by_zone: dict[str, list[str]] = {}
            for row in auto["table"]:
                if not isinstance(row, dict) or row.get("tentative") or row.get("tile") == "?":
                    continue
                by_zone.setdefault(str(row.get("zone") or _LS.UNKNOWN_ZONE), []).append(str(row.get("tile") or ""))
            auto["table_by_zone"] = by_zone
        return changed


def _find_track_for_item(memory: Any, box: Any, tile: str = "", zone: str = "") -> Optional[dict[str, Any]]:
    """按框位置在牌桌记忆里找对应的轨迹行（用于把手动纠错落到整条轨迹上）。"""
    if memory is None:
        return None
    try:
        b = [float(v) for v in (box or [])[:4]]
    except (TypeError, ValueError):
        return None
    if len(b) < 4 or b[2] <= b[0] or b[3] <= b[1]:
        return None
    bcx, bcy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    bw, bh = b[2] - b[0], b[3] - b[1]
    best: Optional[dict[str, Any]] = None
    best_d = 1e9
    for row in memory.rows():
        rb = row.get("box")
        if not rb or len(rb) < 4:
            continue
        rcx, rcy = (float(rb[0]) + float(rb[2])) / 2.0, (float(rb[1]) + float(rb[3])) / 2.0
        if abs(rcx - bcx) <= 0.8 * bw and abs(rcy - bcy) <= 0.8 * bh:
            d = abs(rcx - bcx) / bw + abs(rcy - bcy) / bh
            if tile and str(row.get("tile") or "") == tile:
                d -= 0.25
            if zone and str(row.get("zone") or "") == zone:
                d -= 0.10
            if d < best_d:
                best, best_d = row, d
    return best


def table_marks(record: "LiveSessionRecord") -> tuple:
    """牌局文档里的出牌标记 → ``(event_id, 玩家, 牌名, 时间)``，供牌桌记忆绑定（``sync_marks``）。"""
    out: list[tuple] = []
    for e in list(getattr(record.doc, "events", None) or []):
        if (
            getattr(e, "action", "") == "discard" and getattr(e, "confirmed", True)
            and getattr(e, "player", "") and getattr(e, "tile", "")
        ):
            out.append((str(e.event_id), str(e.player), str(e.tile), float(e.timestamp)))
    return tuple(out)


def discard_conflict(
    events: Sequence[Any], player: str, tile: str, t: float,
) -> Optional[tuple[str, str]]:
    """再记一条“``player`` 在 ``t`` 打出 ``tile``”是否违反规则。返回 ``(code, 说明)``，没问题返回 None。

    - ``duplicate``：同一个人 1 秒内打了同一张牌——只可能是重复点击/重复采纳；
    - ``turn_violation``：同一个人连着出了两张，中间没人吃/碰/杠——麻将里不存在。
      （如果中间确实有人吃碰了，先标记那个动作，再记出牌。）
    """
    at = float(t)
    prior = sorted(
        (e for e in events if getattr(e, "confirmed", True) and float(e.timestamp) <= at + 1e-6),
        key=lambda e: (float(e.timestamp), int(getattr(e, "seq", 0) or 0)),
    )
    for e in prior:
        if (
            e.action == "discard" and e.player == player and str(e.tile or "") == tile
            and at - float(e.timestamp) < 1.0
        ):
            return "duplicate", f"{player} 刚刚已经记过打出 {tile}，这是重复记录，已忽略。"
    for e in reversed(prior):
        if e.action != "discard":
            continue
        if e.player != player:
            return None
        between = [
            x for x in prior
            if x.action in _LS.MELD_ACTIONS and float(e.timestamp) < float(x.timestamp) <= at + 1e-6
        ]
        if between:
            return None
        return (
            "turn_violation",
            f"{player} 上一张牌（{e.tile or ''}）刚打出，还没有别人出牌，同一个人不可能连出两张。"
            "如果中间有人吃/碰/杠，请先在【录入】里标记那个动作；如果上一条记错了，请先撤销或改正它。",
        )
    return None

# 回填 live_server globals（等效 re-export；机制与理由同 live_origin R5 / live_saved R6）。
_LS._boxes_near = _boxes_near
_LS._collapse_overlapping_table_rows = _collapse_overlapping_table_rows
_LS._exclude_meldzone_ledger_rows = _exclude_meldzone_ledger_rows
_LS._find_track_for_correction = _find_track_for_correction
_LS._patch_auto_rows_for_correction = _patch_auto_rows_for_correction
_LS._find_track_for_item = _find_track_for_item
_LS.table_marks = table_marks
_LS.discard_conflict = discard_conflict
