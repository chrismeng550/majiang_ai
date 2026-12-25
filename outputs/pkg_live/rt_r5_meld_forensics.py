# -*- coding: utf-8 -*-
"""RT-R5 95.7s 假碰/假杠现场取证：汇总 1x 各轮 rt_r5_raw/rt5_*.json 的 meld_dumps。

只读 JSON，不加载 ONNX、不跑推理。回答：
  ① 判碰/杠是否用到 _gone / 外推残留 / occluded / tentative / misses>0 的轨迹凑数？
  ② 是否出现「副露候补 6 秒未凑成退回牌河」（条目先消失又冒出来）？
  ③ 可复现最小证据（帧时间 + track_id + 字段值）。
"""
from __future__ import annotations
import collections
import json
import sys
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
RAW = LIVE / "rt_r5_raw"
OUT = LIVE / "rt_r5_meld_forensics.json"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))


def main():
    files = sorted(RAW.glob("rt5_*.json"))
    # 去重：按 (detected_t, action, tile, tuple(track_ids)) 折叠多轮重复
    seen = {}
    n_runs = 0
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        if not d.get("meld_dumps"):
            continue
        n_runs += 1
        for m in d["meld_dumps"]:
            key = (round(float(m["t"]), 2), m.get("action"), m.get("tile"),
                   tuple(m.get("track_ids") or []), m.get("from_track_id"))
            if key not in seen:
                seen[key] = dict(m, src_runs=[p.name])
            elif p.name not in seen[key]["src_runs"]:
                seen[key]["src_runs"].append(p.name)
    melds = sorted(seen.values(), key=lambda x: float(x["t"]))

    # 逐条标注可疑成员
    flags = collections.Counter()
    for m in melds:
        bad = []
        for x in m.get("members") or []:
            if x.get("in_gone"):
                bad.append("member_in_gone")
            if int(x.get("misses") or 0) > 0:
                bad.append("member_misses>0")
            if x.get("occluded"):
                bad.append("member_occluded")
            if x.get("tentative"):
                bad.append("member_tentative")
            if x.get("box_vs_settled_px") and x["box_vs_settled_px"] > 30:
                bad.append("member_box_drift>30px")
            if m.get("action") in ("peng", "ming_gang", "gang") and not x.get("meld_zone"):
                bad.append("member_outside_meld_zone")
        ft = m.get("from_track")
        if ft:
            if ft.get("in_gone"):
                bad.append("from_in_gone")
            if int(ft.get("misses") or 0) > 0:
                bad.append("from_misses>0")
            if ft.get("occluded"):
                bad.append("from_occluded")
            if ft.get("tentative"):
                bad.append("from_tentative")
        if m.get("action") in ("peng", "gang", "ming_gang") and len(m.get("track_ids") or []) < 3:
            bad.append("peng_gang_lt3_track_ids")
        m["flags"] = sorted(set(bad))
        for b in set(bad):
            flags[b] += 1

    # 聚焦 88-106s（含 95.7s 截图时刻）
    window = [m for m in melds if 88.0 - 0.5 <= float(m["t"]) <= 106.0 + 0.5]
    out = {
        "n_files": len(files), "n_runs_with_melds": n_runs,
        "n_distinct_melds": len(melds), "n_in_88_106": len(window),
        "flags_all": dict(flags),
        "melds_all": melds,
        "window_88_106": window,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("n_distinct_melds", len(melds), "n_in_88_106", len(window), "flags", dict(flags))
    for m in melds:
        print(f"  t={m['t']} {m.get('player')} {m.get('action')} {m.get('tile')} "
              f"n_tids={len(m.get('track_ids') or [])} from={m.get('from_track_id')} flags={m['flags']}")


if __name__ == "__main__":
    main()
