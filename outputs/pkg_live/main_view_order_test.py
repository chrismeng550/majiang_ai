# -*- coding: utf-8 -*-
"""纯展示顺序稳定器（绝不删行/改框/改名，只做当前帧列表的排列 + 可选隐藏 occluded 幽灵行）：
排序键继承上一帧已匹配行的稳定键，新出现的行通过空间最近邻插值或追加获得键，避免逆序重排。
"""
from __future__ import annotations
import json, math, pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))
import dead_ledger_eval_lib as L
from mahjong.table_memory import warp_box

DATA = pickle.loads((LIVE / "main_view_cands.pkl").read_bytes())


def stabilize_order(frames, *, hide_occluded=False, match_px=35.0, hide_states=()):
    # key_slots: 当前活跃/最近出现过的槽位锚点 [(key, cx, cy, last_t)]
    anchors = []
    next_key = 1.0
    prev_centers = []  # 上一帧输出的 (key, cx, cy) 按输出顺序排列
    out = []
    for f in frames:
        t = f["t"]
        motion = f.get("motion")
        cands = []
        for r in f["prod"]:
            if r.get("meld") or r.get("claimed") or r.get("predeal"):
                continue
            ts = str(r.get("track_state") or "")
            if (hide_occluded and ts == "occluded") or ts in hide_states:
                continue
            tile = str(r.get("tile") or "")
            b = r.get("box") or []
            if tile in ("", "?") or len(b) < 4:
                continue
            cands.append({"tile": tile, "box": [float(v) for v in b],
                          "cx": (b[0] + b[2]) / 2.0, "cy": (b[1] + b[3]) / 2.0,
                          "track_id": r.get("track_id")})
        # 1:1 match candidates to recent anchors by distance (pure position matching, no motion warp needed for keys)
        pairs = []
        for ai, (key, ax, ay, lt) in enumerate(anchors):
            if t - lt > 8.0:
                continue
            for ci, c in enumerate(cands):
                d = math.hypot(ax - c["cx"], ay - c["cy"])
                if d <= match_px:
                    pairs.append((d, ai, ci))
        pairs.sort(key=lambda x: x[0])
        used_a, used_c = set(), set()
        cand_key = {}
        for d, ai, ci in pairs:
            if ai in used_a or ci in used_c:
                continue
            used_a.add(ai); used_c.add(ci)
            key, _, _, _ = anchors[ai]
            cand_key[ci] = key
            anchors[ai] = (key, cands[ci]["cx"], cands[ci]["cy"], t)
        # expire old anchors
        anchors = [a for a in anchors if t - a[3] <= 8.0]
        # new keys for unmatched candidates: interpolate between nearest matched neighbors on this frame's candidate order?
        # Simplest & inversion-free vs prev: if placed between two prev-ordered anchors, key between them.
        # To do that cleanly without breaking relative order, compute desired rank via anchor position in prev_centers:
        prev_order_by_key = {k: idx for idx, (k, _, _) in enumerate(prev_centers)}
        for ci, c in enumerate(cands):
            if ci not in cand_key:
                # find nearest anchor (already updated to current positions) to interpolate
                best_a, bd = None, 1e9
                for key, ax, ay, lt in anchors:
                    if lt != t:
                        continue
                    d = math.hypot(ax - c["cx"], ay - c["cy"])
                    if d < bd:
                        bd, best_a = d, key
                cand_key[ci] = -1  # mark new
        # Assign sort rank: matched rows keep their prev relative order (rank = prev_order_by_key[key]);
        # new rows get fractional ranks between neighboring matched rows by position in prev or at end.
        # Simplest robust approach: order matched rows by prev_order, insert new rows adjacent to their nearest matched neighbor.
        ordered = sorted([ci for ci in cand_key if cand_key[ci] >= 0], key=lambda ci: prev_order_by_key.get(cand_key[ci], 1e9))
        new_indices = [ci for ci in range(len(cands)) if cand_key[ci] < 0]
        result = [{"tile": cands[ci]["tile"], "box": list(cands[ci]["box"]), "track_id": cands[ci]["track_id"]} for ci in ordered]
        ordered_ci = list(ordered)
        # insert new candidates near spatial neighbors in current output order, else append
        for ci in new_indices:
            c = cands[ci]
            best_pos, best_d = len(result), 1e9
            for pos, oc in enumerate(result):
                ocx = (oc["box"][0] + oc["box"][2]) / 2.0
                ocy = (oc["box"][1] + oc["box"][3]) / 2.0
                d = math.hypot(ocx - c["cx"], ocy - c["cy"])
                if d < best_d:
                    best_d, best_pos = d, pos
            insert_at = best_pos if best_d < 80.0 and best_pos < len(result) else len(result)
            result.insert(insert_at, {"tile": c["tile"], "box": list(c["box"]), "track_id": c["track_id"]})
        prev_centers = [((i), (r["box"][0] + r["box"][2]) / 2.0, (r["box"][1] + r["box"][3]) / 2.0) for i, r in enumerate(result)]
        out.append((t, result))
    return out


def main():
    for label, kw in [
        ("order_only_mp35", dict(hide_occluded=False, match_px=35.0)),
        ("order_only_mp50", dict(hide_occluded=False, match_px=50.0)),
        ("hide_occ_order_mp35", dict(hide_occluded=True, match_px=35.0)),
        ("hide_occ_order_mp50", dict(hide_occluded=True, match_px=50.0)),
        ("hide_occ_unk_order_mp50", dict(hide_occluded=True, hide_states=("unknown",), match_px=50.0)),
    ]:
        res = {cn: stabilize_order(DATA[cn], **kw) for cn, _, _ in L.CACHE_SPECS}
        print(label, flush=True)
        for cn, seg, tag in L.CACHE_SPECS:
            r = L.eval_frames(res[cn], seg)
            ch = r["churn"]
            print(f"  {tag:18s} P={r['precision']:.4f} R={r['recall']:.4f} top1={r['top1']:.4f} correct={r['correct']} pred={r['pred_rows']} "
                  f"rm={ch['removed_events']} rn={ch['renamed_at_pos_events']} inv={ch['order_inversions']}", flush=True)


if __name__ == "__main__":
    main()
