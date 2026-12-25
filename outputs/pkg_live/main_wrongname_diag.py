# -*- coding: utf-8 -*-
"""主线 P1.2：把"位置对但牌名错"拆桶——标签滞后 vs 跟错检测框 vs 分类器本身错。

只读 pkl 缓存回放（生产链路同参），在每个 GT 快照上对"45px 内有视图行但牌名不符"的行，
取该轨迹本帧实际匹配到的检测（_observe 只读包装）以及 GT 位置附近的其它检测，判定：
  label_lag            轨迹自己匹配到的检测已经给出 GT 牌名，只是 label 没跟上（改判太慢/被票池挡住）
  wrong_det_gt_nearby  轨迹匹配到的检测说 pred，且 GT 位置附近另有一个说 GT 牌名的检测（跟错框，可修）
  classifier_wrong     轨迹匹配到的检测说 pred，GT 位置附近也没有说 GT 的检测（分类/几何问题）
  no_det               本帧轨迹没有匹配到检测（外推/陈旧框）
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import a_fp_filter_eval as A  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402

MATCH_PX = 45.0
OUT_JSON = LIVE / "main_wrongname_diag.json"


def _c(b):
    return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)


def replay(cache_name: str) -> dict[str, Any]:
    items = pickle.loads((LIVE / cache_name).read_bytes())
    snaps = L.gt_snapshots()
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    obs_log: list[tuple[int, Any]] = []
    orig_observe = mem._observe

    def _observe(tr, d, t):
        obs_log.append((int(tr.track_id), d))
        return orig_observe(tr, d, t)

    mem._observe = _observe

    per_frame: list[dict[str, Any]] = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        obs_log.clear()
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        hr = mem.history_rows()
        v = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
        v = filter_dead_history_rows(v, hide_occluded=True)
        v = _filter_hand_band_history(v, [], 1920, 1080)
        v = apply_fp_filter(v, now_t=float(t), tracks=all_tr)
        view = [{"tile": str(r.get("tile") or ""), "box": list(r.get("box") or []),
                 "track_id": r.get("track_id")} for r in v]
        per_frame.append({
            "t": float(t), "view": view,
            "obs": [(tid, d) for tid, d in obs_log],
            "dets": [{"box": list(d["box"]), "tile": str(d.get("tile") or ""),
                      "conf": float(d.get("conf") or 0.0),
                      "cls_tile": str(d.get("cls_tile") or ""),
                      "cls_conf": float(d.get("cls_conf") or 0.0),
                      "obj": d} for d in rows_in],
            "tracks": {int(getattr(tr, "track_id", -1)): tr for tr in all_tr},
        })

    cases: list[dict[str, Any]] = []
    for tg, glist in sorted(snaps.items()):
        if not per_frame:
            break
        fr = min(per_frame, key=lambda x: abs(x["t"] - tg))
        if abs(fr["t"] - tg) > L.TOL_S:
            continue
        obs_by_tid = {}
        for tid, d in fr["obs"]:
            obs_by_tid[tid] = d
        det_owner = {id(d): tid for tid, d in fr["obs"]}
        used = set()
        for g in glist:
            gx, gy = float(g["cx"]), float(g["cy"])
            best, bd = None, MATCH_PX
            for k, p in enumerate(fr["view"]):
                if k in used:
                    continue
                px, py = _c(p["box"])
                d = math.hypot(px - gx, py - gy)
                if d <= bd:
                    bd, best = d, k
            if best is None:
                continue
            used.add(best)
            p = fr["view"][best]
            gt_tile = str(g["tile"])
            if p["tile"] == gt_tile:
                continue
            tid = p.get("track_id")
            det = obs_by_tid.get(int(tid)) if tid is not None else None
            det_tile = str(det.get("tile") or "") if det else ""
            cls_tile = str(det.get("cls_tile") or "") if det else ""
            near_gt = []
            for dd in fr["dets"]:
                dx, dy = _c(dd["box"])
                if math.hypot(dx - gx, dy - gy) <= MATCH_PX:
                    near_gt.append({"tile": dd["tile"], "conf": round(dd["conf"], 3),
                                    "cls_tile": dd["cls_tile"], "cls_conf": round(dd["cls_conf"], 3),
                                    "owner": det_owner.get(id(dd["obj"]))})
            gt_named_near = any(n["tile"] == gt_tile or n["cls_tile"] == gt_tile for n in near_gt)
            if det is None:
                bucket = "no_det"
            elif det_tile == gt_tile or cls_tile == gt_tile:
                bucket = "label_lag"
            elif gt_named_near:
                bucket = "wrong_det_gt_nearby"
            else:
                bucket = "classifier_wrong"
            tr = fr["tracks"].get(int(tid)) if tid is not None else None
            flags = {}
            if tr is not None:
                q = 0.0
                if det is not None:
                    with __import__("contextlib").suppress(Exception):
                        q = float(mem._quality_factor(det))
                flags = {
                    "confirmed": bool(getattr(tr, "confirmed", False)),
                    "hits": int(getattr(tr, "hits", 0) or 0),
                    "locked": bool(mem.label_lock and getattr(tr, "confirmed", False)
                                   and int(getattr(tr, "hits", 0) or 0) >= mem.label_lock_hits),
                    "q": round(q, 3),
                    "sharp": (float(det.get("sharpness")) if det and det.get("sharpness") is not None else None),
                    "moving": bool(getattr(tr, "moving", False)),
                    "reid_active": bool(getattr(tr, "reid_active", False)),
                    "moved": bool(getattr(tr, "moved", False)),
                    "claimed": bool(getattr(tr, "claimed", False)),
                    "meld_id": getattr(tr, "meld_id", None),
                    "user_fixed": bool(getattr(tr, "user_fixed", False)),
                    "event_frozen": bool(getattr(tr, "event_frozen", False)),
                    "mark_key": getattr(tr, "mark_key", None),
                    "refresh_tile": str(getattr(tr, "refresh_tile", "") or ""),
                    "refresh_streak": int(getattr(tr, "refresh_streak", 0) or 0),
                    "refresh_weight": round(float(getattr(tr, "refresh_weight", 0.0) or 0.0), 3),
                    "refresh_t": round(float(getattr(tr, "refresh_t", 0.0) or 0.0), 3),
                    "conflict": bool(getattr(tr, "conflict", False)),
                }
            cases.append({
                "t": round(float(tg), 3), "gt": gt_tile, "pred": p["tile"], "track_id": tid,
                "bucket": bucket, "flags": flags,
                "det_tile": det_tile, "det_conf": round(float(det.get("conf") or 0.0), 3) if det else None,
                "cls_tile": cls_tile,
                "cls_conf": round(float(det.get("cls_conf") or 0.0), 3) if det else None,
                "label_source": str(getattr(tr, "label_source", "") or "") if tr else "",
                "settled": bool(getattr(tr, "settled", False)) if tr else None,
                "moved": bool(getattr(tr, "moved", False)) if tr else None,
                "near_gt": near_gt[:4],
            })
    return {"cases": cases, "frames": [(f["t"], f["view"]) for f in per_frame]}


def main() -> None:
    res: dict[str, Any] = {}
    for cache_name, seg, tag in (A.CACHE_DENSE, A.CACHE_SPARSE):
        out = replay(cache_name)
        m = A.brief_metrics(L.eval_frames(out["frames"], seg))
        buckets: dict[str, int] = {}
        for c in out["cases"]:
            buckets[c["bucket"]] = buckets.get(c["bucket"], 0) + 1
        res[tag] = {"P": m["precision"], "R": m["recall"], "top1": m["top1"],
                    "churn": [m["churn"]["removed_events"], m["churn"]["renamed_at_pos_events"],
                              m["churn"]["order_inversions"]],
                    "n_wrong_name": len(out["cases"]), "buckets": buckets, "cases": out["cases"]}
        print(f"[{tag}] P={m['precision']:.4f} R={m['recall']:.4f} top1={m['top1']:.4f} "
              f"churn={[m['churn']['removed_events'], m['churn']['renamed_at_pos_events'], m['churn']['order_inversions']]}")
        print(f"    wrong_name={len(out['cases'])} buckets={buckets}", flush=True)
        for c in out["cases"]:
            print(f"      t={c['t']:>7} gt={c['gt']:<4} pred={c['pred']:<4} tid={c['track_id']:<4} "
                  f"{c['bucket']:<20} det={c['det_tile']}/{c['det_conf']} cls={c['cls_tile']}/{c['cls_conf']} "
                  f"src={c['label_source']} near={[(n['tile'], n['owner']) for n in c['near_gt']]}")
            if c["bucket"] == "label_lag":
                f = c["flags"]
                print(f"          flags: locked={int(f['locked'])} hits={f['hits']} q={f['q']} sharp={f['sharp']} "
                      f"moving={int(f['moving'])} reid={int(f['reid_active'])} moved={int(f['moved'])} "
                      f"claimed={int(f['claimed'])} meld={f['meld_id']} "
                      f"ref={f['refresh_tile']}/{f['refresh_streak']}/{f['refresh_weight']}@{f['refresh_t']}")
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
