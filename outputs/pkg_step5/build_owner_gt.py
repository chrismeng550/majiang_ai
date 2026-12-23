# -*- coding: utf-8 -*-
"""构建 Step 5B 归属事件真值（只读视频/标注/学习库，写 outputs/pkg_step5/owner_events_gt.jsonl）。

证据来源（均非猜测）：
  1. data/learning/corrections.db：用户人工“桌面牌纠正”的 zone=纠正后归属、corrected=纠正后牌名；
     recognition_events / marks：用户人工录入的出牌事件（player/tile/action）。
  2. outputs/pkg_annot/labels_v3.jsonl：zone in {上家副露带,我副露带,下家副露带} 的标注，
     直接给出“哪家副露”与牌名；同一(player,tile)只取首次出现时刻作为一次副露事件。
  3. 人工多模态核对（ViewImage）：无法可靠辨认出牌人的帧标 unknown，不猜。

输出每行：{"t":秒, "tile":牌名或"unknown", "player":四家或"unknown", "action":
"discard"/"meld_peng"/"meld_chi"/"meld_gang"/"unknown", "meld":bool, "source":证据来源,
 "confidence": "high"/"medium"/"low", "note":说明}
"""
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DB = ROOT / "data" / "learning" / "corrections.db"
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
OUT = HERE / "owner_events_gt.jsonl"


def main() -> None:
    events: list[dict] = []

    # 1) 用户人工录入的出牌事件
    con = sqlite3.connect(str(DB))
    con.row_factory = sqlite3.Row
    for r in con.execute("select t,player,tile,action,source from recognition_events order by t"):
        if str(r["player"] or "") in ("我", "下家", "对家", "上家"):
            events.append({
                "t": round(float(r["t"]), 3), "tile": str(r["tile"] or "unknown"),
                "player": str(r["player"]), "action": "discard", "meld": False,
                "source": f"learning_db/recognition_events/{r['source']}", "confidence": "high",
                "note": "用户人工确认的出牌事件",
            })
    for r in con.execute("select t,player,action,tile,note from marks order by t"):
        if str(r["player"] or "") in ("我", "下家", "对家", "上家"):
            events.append({
                "t": round(float(r["t"]), 3), "tile": str(r["tile"] or "unknown"),
                "player": str(r["player"]), "action": "discard", "meld": False,
                "source": "learning_db/marks", "confidence": "high",
                "note": "HUD 人工录入",
            })
    # 2) 用户人工“桌面牌纠正”：zone 即纠正后归属
    for r in con.execute("select t,zone,prev_zone,predicted,corrected,bbox from corrections "
                         "where note='桌面牌纠正' order by t"):
        zone = str(r["zone"] or "")
        tile = str(r["corrected"] or "")
        if zone not in ("我", "下家", "对家", "上家") or not tile:
            continue
        events.append({
            "t": round(float(r["t"]), 3), "tile": tile, "player": zone,
            "action": "discard", "meld": False,
            "source": "learning_db/corrections/桌面牌纠正", "confidence": "high",
            "note": f"用户把 {r['prev_zone'] or '空'}→{zone}、{r['predicted']}→{tile}",
        })
    con.close()

    # 3) 标注副露带：zone 直接给出哪家副露；同一 player+tile 只取首次出现
    rows = [json.loads(l) for l in LABELS.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    zone_player = {"上家副露带": "上家", "我副露带": "我", "下家副露带": "下家"}
    # 按 (帧, 玩家, 牌) 统计同帧张数：累计行数不等于一次副露的张数
    per_frame: dict[tuple[str, int, str, str], int] = defaultdict(int)
    for r in rows:
        z = str(r.get("zone") or "")
        if z not in zone_player:
            continue
        per_frame[(r["frame"], zone_player[z], str(r["tile"]), z)] += 1
    # 同一 (玩家, 牌) 取首次出现的一帧；同帧 >=3 张判碰、>=4 张判杠
    first: dict[tuple[str, str], dict] = {}
    for (frame, player, tile, z), n in per_frame.items():
        t = int(frame.split("_")[1].replace("ms", "")) / 1000.0
        if not ((40.0 <= t <= 100.0) or (280.0 <= t <= 320.0)):
            continue
        key = (player, tile)
        if key in first and first[key]["t"] <= t:
            continue
        action = "meld_gang" if n >= 4 else ("meld_peng" if n >= 3 else "meld_unknown")
        first[key] = {"t": round(t, 3), "tile": tile, "player": player,
                      "action": action, "meld": True, "source": "labels_v3/副露带",
                      "confidence": "high" if n >= 3 else "medium",
                      "note": f"标注 {z} 同帧 {tile}×{n}；取首次出现时刻"}
    events.extend(first.values())

    # 4) 人工多模态核对：280-320s 密集段画面可见手在桌面中央，但单帧无法可靠辨认牌名/出牌人
    for t in (285.0, 300.0, 310.0):
        events.append({
            "t": t, "tile": "unknown", "player": "unknown", "action": "unknown",
            "meld": False, "source": "visual_review", "confidence": "low",
            "note": "抽帧人工核对：可见桌面牌与手部动作，但无法可靠确定出牌人与牌名，标 unknown，不猜",
        })

    # 去重（同一证据源同 t/player/tile）
    seen = set()
    uniq = []
    for e in sorted(events, key=lambda x: (x["t"], x["source"], x["player"])):
        k = (e["t"], e["t"], e["player"], e["tile"], e["source"])
        k = (e["t"], e["player"], e["tile"], e["source"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(e)
    with OUT.open("w", encoding="utf-8") as f:
        for e in uniq:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print("wrote", OUT, len(uniq), "events")
    print("known owner", sum(1 for e in uniq if e["player"] != "unknown"),
          "meld", sum(1 for e in uniq if e["meld"]))


if __name__ == "__main__":
    main()
