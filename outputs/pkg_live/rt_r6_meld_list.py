# -*- coding: utf-8 -*-
"""RT-R6 人工可核对副露清单 + 分档汇总（只读 rt_r6_raw/*.json，不跑推理）。"""
from __future__ import annotations
import collections
import json
import statistics
from pathlib import Path

LIVE = Path(r"D:\ai\majiang_ai\outputs\pkg_live")
RAW = LIVE / "rt_r6_raw"


def main():
    files = sorted(RAW.glob("rt6_*.json"))
    rows = []
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        cfg = d.get("cfg")
        for m in d.get("meld_dumps") or []:
            rows.append({
                "tag": d.get("tag"), "cfg": cfg, "t": m["t"], "id": m["id"],
                "player": m.get("player"), "action": m.get("action"), "tile": m.get("tile"),
                "source": m.get("source"), "n_tids": m["n_track_ids"],
                "from_track_id": m.get("from_track_id"),
                "members": [{
                    "track_id": x.get("track_id"), "tile": x.get("tile"), "cx": x.get("cx"), "cy": x.get("cy"),
                    "tentative": x.get("tentative"), "confirmed": x.get("confirmed"),
                    "misses": x.get("misses"), "state": x.get("track_state"),
                    "tent_frames": x.get("tentative_frames"), "meld_zone": x.get("meld_zone"),
                } for x in m["members"]],
                "from_track": m.get("from_track"),
            })
    out = {"n_files": len(files), "n_meld_rows": len(rows), "rows": rows}
    (LIVE / "rt_r6_meld_list.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    # BASE 组 88-106s 人工核对清单（按 t 排序去重）
    base = [r for r in rows if r["cfg"] == "BASE" and 88.0 <= r["t"] <= 106.0]
    seen = set()
    uniq = []
    for r in sorted(base, key=lambda x: x["t"]):
        key = (r["t"], r["action"], r["tile"], tuple(x["track_id"] for x in r["members"]))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    print("n_files", len(files), "n_meld_rows", len(rows), "BASE_88_106_unique", len(uniq))
    for r in uniq:
        ms = [(x["track_id"], x["tile"], x["cx"], x["cy"], "T" if x["tentative"] else "C", x["state"]) for x in r["members"]]
        print(f"  t={r['t']} {r['player']} {r['action']} {r['tile']} n={r['n_tids']} from={r['from_track_id']} members={ms}")


if __name__ == "__main__":
    main()
