# -*- coding: utf-8 -*-
"""Step 5B-R2：扩建归属事件真值 owner_events_gt.jsonl（只读 DB/标注/回放缓存，零 ONNX）。

构成：
  1) 人工事件（learning DB）：recognition_events / marks / 桌面牌纠正，带 bbox；
  2) 标注聚类事件：labels_v3 的 中间出牌区/区域外 行，按“同牌名 + 45px 位置”聚成物理牌事件；
  3) 副露事件：labels_v3 副露带按 (玩家, 同帧牌组) 聚成 7 条副露事件（碰/吃/杠）。
绑定：用 replay_detection_cache.jsonl 回放 TableMemory 得到逐帧 (track_id, box, tile)，
      按时间最近 + 45px 位置把事件绑到 track_id/box；100–280s 无缓存帧只绑标注中心 cx/cy。
玩家：仅人工事件/副露带给出；其余标 unknown（不猜）。
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from mahjong.table_memory import TableMemory  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.tiles import BASIC_TILE_NAMES  # noqa: E402

DB = ROOT / "data" / "learning" / "corrections.db"
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
CACHE = ROOT / "outputs" / "pkg_step4" / "replay_detection_cache.jsonl"
OUT = HERE / "owner_events_gt.jsonl"
BACKUP = HERE / "owner_events_gt_r1.jsonl"
ZONES = ("我", "下家", "对家", "上家")
COPIES = {t: 4 for t in BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]


def _seg(t: float) -> str:
    if 40.0 <= t <= 100.0:
        return "40-100s"
    if 100.0 < t < 280.0:
        return "100-280s"
    if 280.0 <= t <= 320.0:
        return "280-320s"
    return "other"


def _parse_box(v):
    if isinstance(v, (list, tuple)) and len(v) >= 4:
        return [round(float(x), 1) for x in v[:4]]
    if isinstance(v, str) and v.strip().startswith("["):
        try:
            arr = json.loads(v)
            if isinstance(arr, list) and len(arr) >= 4:
                return [round(float(x), 1) for x in arr[:4]]
        except Exception:
            pass
    return None


def _center_of(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def replay_snapshots() -> dict[tuple[str, float], list[dict]]:
    """回放检测缓存，返回 {(seg, t): [{track_id, tile, box, cx, cy, zone, unc}, ...]}。"""
    recs = [json.loads(l) for l in CACHE.read_text(encoding="utf-8").splitlines() if l.strip()]
    snaps: dict[tuple[str, float], list[dict]] = {}
    for seg in ("40-100s", "280-320s"):
        mem = TableMemory(
            COPIES, turn_order=("我", "下家", "对家", "上家"), start_player="我",
            lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
            quality_weighting=True, live_tracking=True, live_turn_recovery=True,
            turn_recover_streak=2, assoc_margin=0.20, occlude_after=4,
            live_meld_turn=True, live_ambiguity_pass=True,
            meld_zone_lookup=lambda b: meld_zone_of_box(b, 1920, 1080),
        )
        for r in recs:
            if r["seg"] != seg:
                continue
            t = round(float(r["t"]), 2)
            mem.update(t, r.get("rows") or [], fast=False, hand_tiles=HAND)
            rows = []
            for x in mem.rows():
                box = [round(float(v), 1) for v in x["box"]]
                cx, cy = _center_of(box)
                rows.append({
                    "track_id": int(x["track_id"]), "tile": str(x["tile"]),
                    "box": box, "cx": round(cx, 1), "cy": round(cy, 1),
                    "zone": str(x.get("zone") or ""), "unc": bool(x.get("zone_uncertain")),
                })
            snaps[(seg, t)] = rows
    return snaps


def bind_snapshot(snaps: dict, seg: str, t: float, tile: str, cx: float, cy: float,
                  tol_s: float = 0.8) -> tuple[int | None, list[float] | None]:
    """在回放快照里找时间最近、位置 <=45px 的行，返回 (track_id, box)。"""
    cands = [(abs(k[1] - t), k) for k in snaps if k[0] == seg and abs(k[1] - t) <= tol_s]
    if not cands:
        return None, None
    cands.sort(key=lambda x: x[0])
    for _dt, key in cands:
        best, bd = None, 45.0
        for row in snaps[key]:
            if row["tile"] != tile:
                continue
            d = math.hypot(row["cx"] - cx, row["cy"] - cy)
            if d <= bd:
                best, bd = row, d
        if best is not None:
            return best["track_id"], best["box"]
    return None, None


def db_events() -> list[dict]:
    events: list[dict] = []
    con = sqlite3.connect(str(DB))
    con.row_factory = sqlite3.Row
    for r in con.execute("select t,player,tile,action,source,box from recognition_events order by t"):
        if str(r["player"] or "") in ZONES:
            box = _parse_box(r["box"])
            events.append({
                "t": round(float(r["t"]), 3), "tile": str(r["tile"] or "unknown"),
                "player": str(r["player"]), "action": "discard", "meld": False,
                "source": f"learning_db/recognition_events/{r['source']}", "confidence": "high",
                "box": box, "note": "用户人工确认的出牌事件",
            })
    for r in con.execute("select t,player,action,tile,note from marks order by t"):
        if str(r["player"] or "") in ZONES:
            events.append({
                "t": round(float(r["t"]), 3), "tile": str(r["tile"] or "unknown"),
                "player": str(r["player"]), "action": "discard", "meld": False,
                "source": "learning_db/marks", "confidence": "high", "box": None,
                "note": "HUD 人工录入",
            })
    for r in con.execute("select t,zone,prev_zone,predicted,corrected,bbox from corrections "
                         "where note='桌面牌纠正' order by t"):
        zone, tile = str(r["zone"] or ""), str(r["corrected"] or "")
        if zone not in ZONES or not tile:
            continue
        events.append({
            "t": round(float(r["t"]), 3), "tile": tile, "player": zone,
            "action": "discard", "meld": False, "source": "learning_db/corrections/桌面牌纠正",
            "confidence": "high", "box": _parse_box(r["bbox"]),
            "note": f"用户把 {r['prev_zone'] or '空'}→{zone}、{r['predicted']}→{tile}",
        })
    con.close()
    return events


def cluster_center_events(labels: list[dict], snaps: dict) -> list[dict]:
    rows = [r for r in labels if r["zone"] in ("中间出牌区", "区域外")]
    clusters: list[dict] = []
    for r in sorted(rows, key=lambda x: int(x["t_ms"])):
        t = int(r["t_ms"]) / 1000.0
        placed = False
        for c in clusters:
            if c["tile"] != str(r["tile"]):
                continue
            if math.hypot(c["cx"] - float(r["cx"]), c["cy"] - float(r["cy"])) <= 45.0:
                c["members"].append(r)
                c["cx"] = sum(float(m["cx"]) for m in c["members"]) / len(c["members"])
                c["cy"] = sum(float(m["cy"]) for m in c["members"]) / len(c["members"])
                placed = True
                break
        if not placed:
            clusters.append({"tile": str(r["tile"]), "cx": float(r["cx"]), "cy": float(r["cy"]),
                             "members": [r]})
    out = []
    for c in clusters:
        first = min(c["members"], key=lambda m: int(m["t_ms"]))
        t = int(first["t_ms"]) / 1000.0
        seg = _seg(t)
        tid, box = bind_snapshot(snaps, seg, t, c["tile"], c["cx"], c["cy"])
        out.append({
            "t": round(t, 3), "tile": c["tile"], "player": "unknown", "action": "discard",
            "meld": False, "source": "labels_v3/中间出牌区聚类", "confidence": "medium",
            "box": box, "cx": round(c["cx"], 1), "cy": round(c["cy"], 1),
            "track_id": tid, "note": f"标注 {len(c['members'])} 行聚为一张牌",
        })
    return out


def cluster_meld_events(labels: list[dict], snaps: dict) -> list[dict]:
    """副露带标注聚成副露事件：同帧先按 碰/杠/吃 拆组，再跨帧按同牌组并成一条。"""
    from mahjong.tiles import tile_rank, tile_suit

    zone_player = {"上家副露带": "上家", "我副露带": "我", "下家副露带": "下家"}
    by_frame: dict[tuple[str, str], list[tuple[str, float, float]]] = defaultdict(list)
    for r in labels:
        z = str(r.get("zone") or "")
        if z in zone_player:
            by_frame[(str(r["frame"]), zone_player[z])].append(
                (str(r["tile"]), float(r["cx"]), float(r["cy"])))
    raw: list[dict] = []
    for (frame, player), items in by_frame.items():
        t = int(frame.split("_")[1].replace("ms", "")) / 1000.0
        counts = Counter(x[0] for x in items)
        used: Counter[str] = Counter()
        pos: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for tile, cx, cy in items:
            pos[tile].append((cx, cy))
        # 1) 碰/杠：同牌 >=3
        for tile, n in counts.items():
            if n >= 3:
                take = 4 if n >= 4 else 3
                used[tile] += take
                pts = pos[tile][:take]
                raw.append({"t": t, "player": player, "tiles": [tile] * take,
                            "action": "gang" if take == 4 else "peng",
                            "cx": sum(p[0] for p in pts) / len(pts),
                            "cy": sum(p[1] for p in pts) / len(pts)})
        # 2) 吃：剩余牌里找同花色连续三张
        remain = []
        for tile, n in counts.items():
            remain.extend([tile] * (n - used[tile]))
        by_suit: dict[str, list[str]] = defaultdict(list)
        for tile in remain:
            suit = tile_suit(tile)
            if suit in ("万", "筒", "条"):
                by_suit[suit].append(tile)
        for _suit, tiles in by_suit.items():
            uniq = sorted(set(tiles), key=tile_rank)
            ranks = {tile_rank(x): x for x in uniq}
            for start in range(1, 8):
                if all(r in ranks for r in (start, start + 1, start + 2)):
                    seq = [ranks[start], ranks[start + 1], ranks[start + 2]]
                    pts = [pos[x][0] for x in seq]
                    raw.append({"t": t, "player": player, "tiles": seq, "action": "chi",
                                "cx": sum(p[0] for p in pts) / len(pts),
                                "cy": sum(p[1] for p in pts) / len(pts)})
                    for x in seq:
                        remain.remove(x)
                    break
        # 3) 剩下的单牌/两牌（无法成组）：保留单牌作为弱副露事件
        for tile in sorted(set(remain)):
            pts = pos[tile][:1]
            raw.append({"t": t, "player": player, "tiles": [tile], "action": "meld_unknown",
                        "cx": pts[0][0], "cy": pts[0][1]})
    # 跨帧合并：同玩家 + 牌组相同（排序后）取最早时间；单牌被同玩家更大牌组包含时丢弃
    merged: dict[tuple[str, tuple[str, ...]], dict] = {}
    for g in sorted(raw, key=lambda x: x["t"]):
        key = (g["player"], tuple(sorted(g["tiles"])))
        if key in merged:
            if g["t"] < merged[key]["t"]:
                merged[key].update({"t": g["t"], "cx": g["cx"], "cy": g["cy"]})
            continue
        merged[key] = dict(g)
    # 我 7-8-9万：300s 只标了 7万、308s 标全 7/8/9万 → 合并为一条（以全牌组为准，t 取最早）
    items = list(merged.values())
    drop = set()
    for i, a in enumerate(items):
        if len(a["tiles"]) != 1:
            continue
        for j, b in enumerate(items):
            if i == j or len(b["tiles"]) <= len(a["tiles"]):
                continue
            if a["player"] == b["player"] and a["tiles"][0] in b["tiles"]:
                b["t"] = min(b["t"], a["t"])
                drop.add(i)
                break
    items = [x for i, x in enumerate(items) if i not in drop]
    out = []
    for g in sorted(items, key=lambda x: x["t"]):
        tiles = list(g["tiles"])
        action = g["action"]
        tile = tiles[0]
        t = g["t"]
        seg = _seg(t)
        tid, box = bind_snapshot(snaps, seg, t, tile, g["cx"], g["cy"])
        out.append({
            "t": round(t, 3), "tile": tile, "tiles": tiles, "player": g["player"],
            "action": f"meld_{action}" if not action.startswith("meld") else action,
            "meld": True, "source": "labels_v3/副露带",
            "confidence": "high" if action != "meld_unknown" else "medium",
            "box": box, "cx": round(g["cx"], 1), "cy": round(g["cy"], 1), "track_id": tid,
            "note": f"标注 {g['player']}副露带 {tiles}（{action}）",
        })
    return out


def main() -> None:
    labels = [json.loads(l) for l in LABELS.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    snaps = replay_snapshots()
    known = db_events()
    # 绑人工事件到回放快照
    for e in known:
        seg = _seg(e["t"])
        if e.get("box"):
            cx, cy = _center_of(e["box"])
        else:
            cx = cy = None
        if e["tile"] == "unknown":
            continue
        if cx is None:
            # 无 bbox（marks）：用快照里时间最近且同牌名的行
            cands = [(abs(k[1] - e["t"]), k) for k in snaps if k[0] == seg and abs(k[1] - e["t"]) <= 1.0]
            cands.sort(key=lambda x: x[0])
            tid = box = None
            for _dt, key in cands:
                row = next((r for r in snaps[key] if r["tile"] == e["tile"]), None)
                if row is not None:
                    tid, box = row["track_id"], row["box"]
                    cx, cy = row["cx"], row["cy"]
                    break
        else:
            tid, box = bind_snapshot(snaps, seg, e["t"], e["tile"], cx, cy)
        e["track_id"] = tid
        if box is not None:
            e["box"] = box
        e["cx"] = round(cx, 1) if cx is not None else None
        e["cy"] = round(cy, 1) if cy is not None else None
        e["segment"] = seg

    center = cluster_center_events(labels, snaps)
    melds = cluster_meld_events(labels, snaps)

    # 合并：known 覆盖 center 聚类（同牌名、时间差<=2s、位置<=60px 或同 track_id）
    used_center = set()
    merged_known = []
    for e in known:
        hit = None
        for i, c in enumerate(center):
            if i in used_center or c["tile"] != e["tile"]:
                continue
            if abs(c["t"] - e["t"]) <= 2.0:
                if e.get("cx") is not None and math.hypot(c["cx"] - e["cx"], c["cy"] - e["cy"]) <= 60.0:
                    hit = i
                    break
                if e.get("track_id") is not None and c.get("track_id") == e["track_id"]:
                    hit = i
                    break
        if hit is not None:
            used_center.add(hit)
            c = center[hit]
            e["box"] = e.get("box") or c.get("box")
            e["track_id"] = e.get("track_id") if e.get("track_id") is not None else c.get("track_id")
            if e.get("cx") is None:
                e["cx"], e["cy"] = c["cx"], c["cy"]
            e["merged_from_label_cluster"] = True
        merged_known.append(e)

    rest = [c for i, c in enumerate(center) if i not in used_center]

    # 人工/副露事件补充 segment 字段；去掉 3 条 visual_review unknown（保留信息但不计入 owner 评估）
    all_events = merged_known + melds + rest
    for e in all_events:
        e.setdefault("segment", _seg(float(e["t"])))
    # 去重（同 t/player/tile/source）
    seen, uniq = set(), []
    for e in sorted(all_events, key=lambda x: (float(x["t"]), str(x.get("source")))):
        k = (round(float(e["t"]), 2), e.get("player"), e.get("tile"), e.get("source"))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(e)

    if OUT.exists() and not BACKUP.exists():
        BACKUP.write_text(OUT.read_text(encoding="utf-8"), encoding="utf-8")
    with OUT.open("w", encoding="utf-8") as f:
        for e in uniq:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    known_owner = sum(1 for e in uniq if e.get("player") in ZONES and e.get("tile") != "unknown")
    print("wrote", OUT, "events", len(uniq), "known_owner", known_owner,
          "meld", sum(1 for e in uniq if e.get("meld")),
          "track_id_bound", sum(1 for e in uniq if e.get("track_id") is not None),
          "box_bound", sum(1 for e in uniq if e.get("box")))
    print("segments", Counter(e["segment"] for e in uniq))


if __name__ == "__main__":
    main()
