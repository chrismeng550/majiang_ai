# -*- coding: utf-8 -*-
"""R7：回收 batch4 玩家归属标注 → 合并进 owner_events_gt.jsonl。

规则（与用户确认一致）：牌河牌归属=把牌放进牌河的人；被碰/吃/杠不改归属。
- player 列（我/下家/对家/上家/unknown）→ 按 t_ms±1.5s + 牌名/45px 匹配既有 GT 事件：
  unknown→真人确认升级；无对应事件则新增。与既有四家标签冲突时以本次为准并记录冲突。
- tile_fix 列：能提取出合法牌名且与预填不同 → 记牌名纠正；整段描述存 note。
用法：.venv/Scripts/python.exe -X utf8 merge_batch4_player.py [filled_csv]
"""
import csv
import json
import re
import sys
from pathlib import Path

BASE = Path(r"D:\ai\majiang_ai\outputs\pkg_step5")
GT = BASE / "owner_events_gt.jsonl"
sys.path.insert(0, r"D:\ai\majiang_ai")
from mahjong.tiles import BASIC_TILE_NAMES  # noqa: E402

PLAYERS = ("我", "下家", "对家", "上家", "unknown")


def main():
    filled = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads" / "batch4_player_filled.csv"
    if not filled.exists():
        print("找不到", filled)
        return
    rows = list(csv.DictReader(filled.open(encoding="utf-8-sig")))
    gt = [json.loads(l) for l in GT.read_text(encoding="utf-8").splitlines() if l.strip()]

    def find_ev(t, tile, cx, cy):
        for x in gt:
            if x.get("action") != "discard":
                continue
            if abs(float(x.get("t", 0)) - t) > 1.5:
                continue
            same_tile = str(x.get("tile")) == tile
            if cx is not None and x.get("cx") is not None:
                near = ((float(x["cx"]) - cx) ** 2 + (float(x["cy"]) - cy) ** 2) ** 0.5 <= 60
                if same_tile and near:
                    return x
            if same_tile:
                return x
        return None

    upgraded = added = conflicts = tile_fixed = noted = 0
    conflict_list = []
    for r in rows:
        player = (r.get("player") or "").strip()
        fix_raw = (r.get("tile_fix") or "").strip()
        if not player and not fix_raw:
            continue
        t = int(r["t_ms"]) / 1000.0
        tile = str(r.get("tile") or "")
        m = re.search(r"crops/river_\d+_(\d+)ms", r.get("file", ""))
        # 从描述里提取合法牌名纠正
        tiles_in_note = [tn for tn in BASIC_TILE_NAMES if tn in fix_raw]
        new_tile = None
        if fix_raw:
            if fix_raw in BASIC_TILE_NAMES and fix_raw != tile:
                new_tile = fix_raw
            elif len(tiles_in_note) == 1 and tiles_in_note[0] != tile:
                new_tile = tiles_in_note[0]
        ev = find_ev(t, (new_tile or tile), None, None)
        if ev is None and player in PLAYERS:
            ev = {"t": round(t, 3), "tile": new_tile or tile, "player": player, "action": "discard",
                  "meld": False, "source": "batch4_player_r7", "confidence": "high",
                  "cx": None, "cy": None, "box": None, "track_id": None, "segment": None,
                  "note": fix_raw or ""}
            gt.append(ev)
            added += 1
            continue
        if ev is None:
            continue
        changed = False
        if player in PLAYERS:
            old = str(ev.get("player") or "")
            if old in ("我", "下家", "对家", "上家") and old != player:
                conflicts += 1
                conflict_list.append({"t": round(t, 2), "tile": ev.get("tile"), "old": old, "new": player})
            ev["player"] = player
            ev["confidence"] = "high"
            ev["source2"] = "batch4_player_r7"
            changed = True
            upgraded += 1 if old == "unknown" else 0
        if new_tile:
            ev["tile_note"] = f"batch4纠正:{ev.get('tile')}→{new_tile}"
            ev["tile"] = new_tile
            tile_fixed += 1
            changed = True
        if fix_raw and len(fix_raw) > 4:
            ev["note"] = (str(ev.get("note") or "") + " | " + fix_raw).strip(" |")
            noted += 1
            changed = True
        if changed:
            pass
    gt.sort(key=lambda x: float(x.get("t") or 0))
    GT.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in gt), encoding="utf-8")
    known = sum(1 for x in gt if x.get("action") == "discard"
                and str(x.get("player")) in ("我", "下家", "对家", "上家"))
    out = {"upgraded_to_known": upgraded, "added": added, "conflicts": conflicts,
           "conflict_list": conflict_list, "tile_fixed": tile_fixed, "notes_saved": noted,
           "known_discards_now": known, "total_gt": len(gt)}
    (BASE / "batch4_player_merge.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2)[:1200])


if __name__ == "__main__":
    main()
