# -*- coding: utf-8 -*-
"""ML 假副露取证：逐帧回放稠密缓存，记录每条副露判定的成员轨迹物理字段与 6s 候补退回事件。

只读 pkl 缓存，不加载 ONNX、不跑真实推理、不改任何生产文件。
"""
from __future__ import annotations
import collections
import json
import math
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402

CACHE = LIVE / "cache_dyn_40_100_s3.pkl"
OUT = LIVE / "ml_meld_forensics.json"


def _dist_px(a, b):
    return math.hypot((a[0] + a[2] - b[0] - b[2]) / 2.0, (a[1] + a[3] - b[1] - b[3]) / 2.0)


def _snapshot_tr(tr, mem, t):
    return {
        "track_id": tr.track_id,
        "tile": tr.label or (mem._top(tr)[0] if hasattr(mem, "_top") else ""),
        "misses": int(getattr(tr, "misses", 0) or 0),
        "track_state": mem._track_state(tr),
        "state": str(tr.state),
        "occluded": bool(getattr(tr, "occluded", False)) or str(tr.state) == "occluded",
        "tentative": bool(getattr(tr, "tentative", False)) or str(tr.state) == "tentative",
        "in_gone": False,
        "removed": bool(getattr(tr, "removed", False)),
        "confirmed": bool(getattr(tr, "confirmed", False)),
        "hits": int(getattr(tr, "hits", 0) or 0),
        "settled": bool(getattr(tr, "settled", False)),
        "collision": bool(getattr(tr, "collision", False)),
        "moving": bool(getattr(tr, "moving", False)),
        "reappeared": bool(getattr(tr, "reappeared", False)),
        "pending_association": bool(getattr(tr, "pending_association", False)),
        "pending_meld": bool(getattr(tr, "pending_meld", False)),
        "zone_source": str(getattr(tr, "zone_source", "") or ""),
        "first_t": round(float(tr.first_t), 3),
        "last_t": round(float(tr.last_t), 3),
        "box": [round(float(v), 1) for v in tr.box],
        "settled_box": [round(float(v), 1) for v in tr.settled_box] if tr.settled_box else None,
        "box_vs_settled_px": round(_dist_px(tr.box, tr.settled_box), 1) if tr.settled_box else None,
        "meld_zone_box": str(meld_zone_of_box(tr.box, 1920, 1080) or ""),
        "meld_zone_settled": str(meld_zone_of_box(tr.settled_box, 1920, 1080) or "") if tr.settled_box else "",
    }


def main():
    items = pickle.loads(CACHE.read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    seen_meld_ids = set()
    meld_events = []
    chain_flips = []  # 记录同一 track_id 在 _chain 进出（副露候补 6s 退回牌河的迹象）
    prev_chain_ids = set()
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)

        # 副露候补退回牌河：_chain() 里出现但 zone_source=='meld_zone' 的轨迹（6s 后回链）
        cur_chain = {tr.track_id for tr in mem._chain()}
        for tid in sorted(cur_chain - prev_chain_ids):
            tr = mem._tracks.get(tid) or next((g for g in mem._gone if g.track_id == tid), None)
            if tr is not None and str(getattr(tr, "zone_source", "")) == "meld_zone":
                chain_flips.append({"t": round(float(t), 3), "event": "chain_reenter_meld_zone_pending",
                                    "track_id": tid, "first_t": round(float(tr.first_t), 3),
                                    "age_s": round(float(t) - float(tr.first_t), 3),
                                    "tile": tr.label or "", "zone_source": tr.zone_source})
        prev_chain_ids = cur_chain

        # 新出现的副露
        for m in mem.melds:
            mid = int(m["id"])
            if mid in seen_meld_ids:
                continue
            seen_meld_ids.add(mid)
            tids = [int(x) for x in (m.get("track_ids") or [])]
            from_tid = m.get("from_track_id")
            members = []
            for tid in tids:
                tr = mem._tracks.get(tid)
                in_gone = False
                if tr is None:
                    tr = next((g for g in mem._gone if g.track_id == tid), None)
                    in_gone = tr is not None
                if tr is not None:
                    d = _snapshot_tr(tr, mem, t)
                    d["in_gone"] = in_gone
                    members.append(d)
                else:
                    members.append({"track_id": tid, "missing": True})
            from_tr = None
            if from_tid is not None:
                ftr = mem._tracks.get(int(from_tid))
                in_gone = False
                if ftr is None:
                    ftr = next((g for g in mem._gone if g.track_id == int(from_tid)), None)
                    in_gone = ftr is not None
                if ftr is not None:
                    from_tr = _snapshot_tr(ftr, mem, t)
                    from_tr["in_gone"] = in_gone
            meld_events.append({
                "detected_t": round(float(t), 3),
                "id": mid, "player": m.get("player"), "action": m.get("action"),
                "tile": m.get("tile"), "tiles": m.get("tiles"), "source": m.get("source"),
                "uncertain": m.get("uncertain"), "from_track_id": from_tid,
                "from_track": from_tr,
                "members": members,
                "n_track_ids": len(tids),
                "boxes": m.get("boxes"),
            })

    out = {
        "cache": CACHE.name,
        "n_frames": len(items),
        "n_meld_events": len(meld_events),
        "n_chain_reenter": len(chain_flips),
        "meld_events": meld_events,
        "chain_reenter": chain_flips,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("n_meld_events", len(meld_events), "n_chain_reenter", len(chain_flips))
    for m in meld_events:
        if 93.0 <= m["detected_t"] <= 98.0:
            print("  NEAR 95.7:", json.dumps(m, ensure_ascii=False)[:600])
    # 汇总成员字段
    cnt = collections.Counter()
    from_cnt = collections.Counter()
    for m in meld_events:
        for mem_ in m["members"]:
            if mem_.get("missing"):
                cnt["missing"] += 1
                continue
            for k in ("in_gone", "occluded", "tentative", "removed"):
                if mem_.get(k):
                    cnt[f"member_{k}"] += 1
            if mem_.get("misses", 0) > 0:
                cnt["member_misses>0"] += 1
            if mem_.get("collision"):
                cnt["member_collision"] += 1
            if mem_.get("moving"):
                cnt["member_moving"] += 1
            if not mem_.get("meld_zone_box") and not mem_.get("meld_zone_settled"):
                cnt["member_no_meld_zone"] += 1
            if mem_.get("box_vs_settled_px") and mem_["box_vs_settled_px"] > 30:
                cnt["member_box_drift>30px"] += 1
        ft = m.get("from_track")
        if ft:
            for k in ("in_gone", "occluded", "tentative", "removed"):
                if ft.get(k):
                    from_cnt[f"from_{k}"] += 1
            if ft.get("misses", 0) > 0:
                from_cnt["from_misses>0"] += 1
    print("MEMBER STATS:", dict(cnt))
    print("FROM STATS:", dict(from_cnt))


if __name__ == "__main__":
    main()
