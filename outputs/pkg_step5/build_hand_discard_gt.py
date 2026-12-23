# -*- coding: utf-8 -*-
"""Step 5A-R3：构建“我打出的牌”真值 outputs/pkg_step5/hand_discard_gt.jsonl。

来源（只读，不猜）：
  1. data/learning/corrections.db
     - corrections：note='桌面牌纠正'、kind='table'、zone='我'（用户人工纠正归属/牌名）；
     - recognition_events：player='我' 且 source!='hand'（用户人工录入；source='hand' 是系统手牌
       证据自动写入的事件，用作真值会循环论证，排除并单独标注）；
     - marks：player='我'（HUD 人工录入）。
  2. outputs/pkg_step5/origin_gt.jsonl：true_player='我' 的人工多模态核对事件（单牌事件
     scoring='include'；同一帧手覆盖多张牌的事件 scoring='ambiguous'，仅作参考不计入严格口径）。

每条记录字段：
  gid           同一时刻簇的分组号（|Δt|<=1.0s 归为一簇）
  t, tile       时间（秒）与牌名
  seg           片段（40-100s / 280-320s）
  source        证据来源
  evidence      user_correction / user_event / mark / origin_gt
  tile_verified 牌名是否经过人工确认（纠正时改过牌名或用户录入=True；仅改归属=False）
  confidence    high / medium / low
  scoring       include（计入严格评估）/ ambiguous（同帧多牌，不计入）/ duplicate（同时刻重复记录）
  note          说明（冲突等）
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "learning" / "corrections.db"
OUT = ROOT / "outputs" / "pkg_step5" / "hand_discard_gt.jsonl"
ORIGIN_GT = ROOT / "outputs" / "pkg_step5" / "origin_gt.jsonl"


def _seg(t: float) -> str:
    if 40.0 <= t <= 100.0:
        return "40-100s"
    if 280.0 <= t <= 320.0:
        return "280-320s"
    return "other"


def main() -> None:
    con = sqlite3.connect(str(DB))
    con.row_factory = sqlite3.Row
    rows: list[dict] = []

    for r in con.execute(
        "select t,zone,prev_zone,predicted,corrected,bbox from corrections "
        "where note='桌面牌纠正' and kind='table' and zone='我' order by t"
    ):
        tile = str(r["corrected"] or "").strip()
        if not tile:
            continue
        changed_tile = str(r["corrected"] or "") != str(r["predicted"] or "")
        rows.append({
            "t": round(float(r["t"]), 3), "tile": tile,
            "source": "learning_db/corrections/桌面牌纠正",
            "evidence": "user_correction",
            "tile_verified": bool(changed_tile),
            "confidence": "high" if changed_tile else "medium",
            "note": f"用户纠正 {r['prev_zone'] or '空'}→我，{r['predicted']}→{r['corrected']}",
        })

    for r in con.execute(
        "select t,player,tile,source,confidence from recognition_events "
        "where player='我' and source!='hand' order by t"
    ):
        tile = str(r["tile"] or "").strip()
        if not tile:
            continue
        rows.append({
            "t": round(float(r["t"]), 3), "tile": tile,
            "source": f"learning_db/recognition_events/{r['source']}",
            "evidence": "user_event",
            "tile_verified": True,
            "confidence": "high",
            "note": "用户人工录入的出牌事件",
        })

    for r in con.execute("select t,tile from marks where player='我' order by t"):
        tile = str(r["tile"] or "").strip()
        if not tile:
            continue
        rows.append({
            "t": round(float(r["t"]), 3), "tile": tile,
            "source": "learning_db/marks",
            "evidence": "mark",
            "tile_verified": True,
            "confidence": "high",
            "note": "HUD 人工录入",
        })
    con.close()

    # origin_gt 人工多模态核对：同一时刻多条 = 手覆盖多张牌，tile 不确定 → ambiguous
    if ORIGIN_GT.exists():
        og = [json.loads(l) for l in ORIGIN_GT.read_text(encoding="utf-8").splitlines() if l.strip()]
        by_t: dict[float, list[dict]] = {}
        for r in og:
            if r.get("true_player") != "我":
                continue
            by_t.setdefault(round(float(r["t"]), 1), []).append(r)
        for t, group in sorted(by_t.items()):
            multi = len(group) > 1
            for r in group:
                rows.append({
                    "t": round(float(r["t"]), 3), "tile": str(r["tile"]),
                    "source": f"origin_gt/{r['eid']}",
                    "evidence": "origin_gt",
                    "tile_verified": bool(r.get("quality") == "good"),
                    "confidence": "high" if r.get("quality") == "good" else "medium",
                    "note": ("同帧手覆盖多张牌（与 " + ",".join(x["eid"] for x in group if x is not r)
                             + " 同帧），单张牌名不确定") if multi else str(r.get("note", ""))[:80],
                    "multi_tile_frame": multi,
                })

    rows.sort(key=lambda x: (x["t"], x["source"]))
    # 分组：|Δt|<=1.0s 归为一簇；簇内首条 include，其余 duplicate（不同牌名保留但标 conflict）
    gid = 0
    cluster_tiles: dict[int, set[str]] = {}
    prev_t = None
    for r in rows:
        if prev_t is None or (r["t"] - prev_t) > 1.0:
            gid += 1
            cluster_tiles[gid] = set()
        r["gid"] = gid
        cluster_tiles[gid].add(r["tile"])
        prev_t = r["t"]
    seen_first: set[int] = set()
    for r in rows:
        g = r["gid"]
        conflict = len(cluster_tiles[g]) > 1
        if r.get("multi_tile_frame"):
            r["scoring"] = "ambiguous"
        elif g in seen_first:
            r["scoring"] = "duplicate"
        else:
            seen_first.add(g)
            r["scoring"] = "include"
        if conflict:
            r["note"] = (r.get("note", "") + "；同时刻存在不同牌名记录（冲突）").strip("；")
        r["seg"] = _seg(r["t"])
        r["tile_verified"] = bool(r.get("tile_verified"))
        r.pop("multi_tile_frame", None)

    with OUT.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    inc = [r for r in rows if r["scoring"] == "include"]
    print("wrote", OUT, len(rows), "rows;", len(inc), "include;",
          len({r["gid"] for r in inc}), "clusters;",
          "by evidence", {k: sum(1 for r in inc if r["evidence"] == k)
                          for k in ("user_correction", "user_event", "mark", "origin_gt")})


if __name__ == "__main__":
    main()
