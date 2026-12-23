# -*- coding: utf-8 -*-
"""Step 5B-R3：从"我手牌"逐帧标注挖归属=我 的出牌真值（非循环、独立于被评测系统）。

R3 修正：labels_v3 与 batch3 有重复帧、且部分帧手牌标注不完整（8/13 张或 0 张）。
按 frame 名去重取并集；只比较"完整手牌帧"（>=12 张）之间的差；某牌从完整帧 A 的手牌
消失、在 A→B+2.5s 内同名牌新出现在中间出牌区（此前该位置附近没有这张牌）→ 判定为"我"出牌。
输出 owner_events_me_gt.jsonl。
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
BATCH3 = ROOT / "outputs" / "pkg_annot" / "review" / "batch3_labels.jsonl"
OUT = HERE / "owner_events_me_gt.jsonl"
EXIST = HERE / "owner_events_gt.jsonl"
ME_WINDOW_S = 2.5
FULL_HAND_MIN = 12


def load(path):
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def frame_t(name: str, fallback: float) -> float:
    m = re.search(r"_(\d+)ms", str(name))
    return int(m.group(1)) / 1000.0 if m else fallback


def main():
    rows = load(LABELS) + load(BATCH3)
    by_frame: dict[str, list] = defaultdict(list)
    for r in rows:
        by_frame[str(r.get("frame") or f"t{r['t_ms']}")].append(r)
    frames = []
    for name, items in by_frame.items():
        t = frame_t(name, int(items[0]["t_ms"]) / 1000.0)
        hand = Counter(str(x["tile"]) for x in items if x.get("zone") == "我手牌")
        river = [(str(x["tile"]), float(x["cx"]), float(x["cy"]))
                 for x in items if x.get("zone") == "中间出牌区"]
        frames.append({"name": name, "t": t, "hand": hand, "river": river, "n_hand": sum(hand.values())})
    frames.sort(key=lambda f: f["t"])
    full = [f for f in frames if f["n_hand"] >= FULL_HAND_MIN]
    print("frames", len(frames), "full-hand frames", len(full),
          "times", [round(f["t"], 1) for f in full])

    events = []
    for a, b in zip(full, full[1:]):
        if b["t"] - a["t"] > 8.0:      # 跨度过大，中间过程不可考
            continue
        lost = a["hand"] - b["hand"]
        gained = b["hand"] - a["hand"]
        for tile, n in lost.items():
            if n != 1 or tile in gained:
                continue
            # 河流新现：在 a.t-0.2 ~ b.t+2.5 的任意帧里出现，且更早帧里同位置附近没有该牌
            hit = None
            hit_t = None
            for f in frames:
                if not (a["t"] - 0.2 <= f["t"] <= b["t"] + ME_WINDOW_S):
                    continue
                for (tt, cx, cy) in f["river"]:
                    if tt == tile:
                        hit, hit_t = (tt, cx, cy), f["t"]
                        break
                if hit:
                    break
            if not hit:
                continue
            _tt, cx, cy = hit
            earlier = False
            for f in frames:
                if f["t"] >= hit_t - 0.01:
                    break
                for (tt2, cx2, cy2) in f["river"]:
                    if tt2 == tile and abs(cx2 - cx) <= 60 and abs(cy2 - cy) <= 60:
                        earlier = True
                        break
                if earlier:
                    break
            if earlier:
                continue
            events.append({
                "t": round(hit_t, 3), "tile": tile, "player": "我", "action": "discard",
                "meld": False, "source": "labels_v3/我手牌完整帧差分", "confidence": "high",
                "cx": round(cx, 1), "cy": round(cy, 1), "box": None, "track_id": None,
                "note": f"手牌{a['t']:.1f}s在、{b['t']:.1f}s无，牌河{hit_t:.1f}s新现",
            })

    exist = load(EXIST)
    upgrades = 0
    added = 0
    conflicts = []
    def match_existing(e):
        for x in exist:
            if str(x.get("tile")) == e["tile"] and x.get("action") == "discard" \
                    and abs(float(x.get("t", 0)) - e["t"]) <= 3.5:
                return x
        return None
    final = []
    for e in sorted(events, key=lambda x: x["t"]):
        if any(f["tile"] == e["tile"] and abs(f["t"] - e["t"]) <= 3.0 for f in final):
            continue
        x = match_existing(e)
        if x is not None:
            p = str(x.get("player") or "")
            if p == "我":
                continue          # 已是我，无需重复
            if p in ("下家", "对家", "上家"):
                conflicts.append({"t": e["t"], "tile": e["tile"], "db_player": p,
                                  "hand_diff_player": "我"})
                continue          # 用户纠正优先，不覆盖，只记冲突
            # unknown → 升级为“我”（手牌完整帧差分是独立强证据）
            x["player"] = "我"
            x["confidence"] = "high"
            x["source2"] = "labels_v3/我手牌完整帧差分"
            if x.get("cx") is None:
                x["cx"], x["cy"] = e["cx"], e["cy"]
            upgrades += 1
            continue
        final.append(e)
        added += 1

    OUT.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in final), encoding="utf-8")
    if upgrades or final:
        exist.extend(final)
        EXIST.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in exist),
                         encoding="utf-8")
    known = sum(1 for x in exist if x.get("player") in ("我", "下家", "对家", "上家")
                and x.get("action") == "discard")
    seg = Counter("40-100s" if 40 <= e["t"] <= 100 else ("280-320s" if 280 <= e["t"] <= 320 else "100-280s")
                  for e in final)
    print("upgraded", upgrades, "added", added, dict(seg), "conflicts", len(conflicts),
          "known_discards_now", known, "total_gt", len(exist))
    for c in conflicts:
        print("  CONFLICT", c)


if __name__ == "__main__":
    main()
