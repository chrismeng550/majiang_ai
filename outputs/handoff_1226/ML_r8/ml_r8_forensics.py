# -*- coding: utf-8 -*-
"""ML R8 取证：40-100s 稠密+稀疏缓存里「陈旧错名行」逐条取证。

只读缓存 + 生产同参回放，输出 JSON 到 outputs/handoff_1226/ML_r8/。
不修改任何生产文件，不跑 1x，不碰 280-320 留出。
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
HERE = ROOT / "outputs/handoff_1226/ML_r8"
LIVE = ROOT / "outputs/pkg_live"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402

MATCH_PX = 45.0
SEG = (40.0, 100.0)
CACHES = {"dense": "cache_dyn_40_100_s3_v5.pkl", "sparse": "cache_dyn_40_100_v5.pkl"}


def cc(b):
    return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)


def dist(a, b):
    return math.hypot(cc(a)[0] - cc(b)[0], cc(a)[1] - cc(b)[1])


def track_snapshot(tr):
    return {
        "track_id": int(tr.track_id), "seq": int(tr.seq),
        "tile": str(tr.label or ""), "label_source": str(tr.label_source or ""),
        "box": [round(float(v), 1) for v in tr.box],
        "settled": bool(tr.settled), "settled_box": ([round(float(v), 1) for v in tr.settled_box] if tr.settled_box else None),
        "hits": int(tr.hits), "misses": int(tr.misses), "confirmed": bool(tr.confirmed),
        "moved": bool(tr.moved), "moving": bool(tr.moving), "reid_active": bool(tr.reid_active),
        "collision": bool(tr.collision), "pending_association": bool(tr.pending_association),
        "user_fixed": bool(tr.user_fixed), "event_frozen": bool(tr.event_frozen),
        "det_tile": str(tr.det_tile or ""), "det_conf": round(float(tr.det_conf or 0.0), 3),
        "cls_tile": str(getattr(tr, "cls_tile", "") or ""),
        "cls_conf": round(float(getattr(tr, "cls_conf", 0.0) or 0.0), 3),
        "cls_top3": [dict(x) for x in (getattr(tr, "cls_top3", None) or [])][:3],
        "votes": {str(k): round(float(v), 3) for k, v in (tr.votes or {}).items()},
        "label_conflict": dict(tr.label_conflict) if tr.label_conflict else None,
        "refresh_tile": str(getattr(tr, "refresh_tile", "") or ""),
        "refresh_streak": int(getattr(tr, "refresh_streak", 0) or 0),
        "refresh_weight": round(float(getattr(tr, "refresh_weight", 0.0) or 0.0), 3),
        "first_t": round(float(tr.first_t), 3), "last_t": round(float(tr.last_t), 3),
        "zone": str(tr.zone or ""), "state": str(tr.state or ""),
    }


def replay(cache_name, on_observe=None):
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    orig_observe = mem._observe
    if on_observe is not None:
        def _wrapped_observe(tr, d, t):
            orig_observe(tr, d, t)
            on_observe(mem, tr, d, t, mem._r8_raw_rows)
        mem._observe = _wrapped_observe
    frames = []
    n_fix = n_conf = 0
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem._r8_raw_rows = rows
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        h = mem.history_rows()
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        view = [
            {"tile": str(r.get("tile") or ""), "box": list(r["box"]), "track_id": r.get("track_id")}
            for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")
        ]
        view = L.filter_output_rows(view)
        fixes = [dict(x) for x in mem.fixes[n_fix:]]
        confs = [dict(x) for x in mem.label_conflicts[n_conf:]]
        n_fix, n_conf = len(mem.fixes), len(mem.label_conflicts)
        frames.append({
            "t": t, "view": view,
            "tracks": {int(tr.track_id): track_snapshot(tr) for tr in all_tr},
            "raw_dets": [{"box": list(d.get("box") or []), "tile": str(d.get("tile") or ""),
                          "conf": round(float(d.get("conf") or 0.0), 3),
                          "cls_tile": str(d.get("cls_tile") or ""),
                          "cls_conf": round(float(d.get("cls_conf") or 0.0), 3),
                          "det_tile": str(d.get("det_tile") or ""),
                          "det_conf": round(float(d.get("det_conf") or 0.0), 3),
                          "cls_source": str(d.get("cls_source") or "")} for d in rows],
            "dets": [{"box": list(d["box"]), "tile": str(d.get("tile") or ""),
                      "conf": round(float(d.get("conf") or 0.0), 3),
                      "cls_tile": str(d.get("cls_tile") or ""),
                      "cls_conf": round(float(d.get("cls_conf") or 0.0), 3),
                      "det_tile": str(d.get("det_tile") or ""),
                      "det_conf": round(float(d.get("det_conf") or 0.0), 3),
                      "cls_source": str(d.get("cls_source") or "")} for d in rows_in],
            "fixes": fixes, "conflicts": confs,
        })
    return frames


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    out = {}
    snaps = L.gt_snapshots()
    for name, cache in CACHES.items():
        frames = replay(cache)
        step = statistics_median_step(frames)
        cases = []
        for tg, glist in sorted(snaps.items()):
            if not (SEG[0] - 0.45 <= tg <= SEG[1] + 0.45):
                continue
            fr = min(frames, key=lambda f: abs(f["t"] - tg))
            if abs(fr["t"] - tg) > 0.45:
                continue
            used = set()
            for g in glist:
                gc = (float(g["cx"]), float(g["cy"]))
                gt_tile = str(g["tile"])
                # GT 位置上的 45px 最近 view 行
                bj, bd = None, MATCH_PX
                for j, r in enumerate(fr["view"]):
                    if j in used:
                        continue
                    d = math.hypot(cc(r["box"])[0] - gc[0], cc(r["box"])[1] - gc[1])
                    if d <= bd:
                        bj, bd = j, d
                if bj is None:
                    continue
                used.add(bj)
                vr = fr["view"][bj]
                if vr["tile"] == gt_tile or not vr["tile"] or gt_tile == "未知":
                    continue
                tid = vr.get("track_id")
                st = fr["tracks"].get(int(tid)) if tid is not None else None
                # 轨迹自身框对应的原始检测（同一物理位置的证据，避免 45px 圈把相邻牌算进来）
                tc = cc(vr["box"])
                own_dets = [d for d in fr["raw_dets"]
                            if math.hypot(cc(d["box"])[0] - tc[0], cc(d["box"])[1] - tc[1]) <= 25.0]
                own_det = max(own_dets, key=lambda d: max(d["cls_conf"], d["conf"])) if own_dets else None
                # GT 位置上的正确检测（用于区分「轨迹错名」与「GT 检测被别的轨迹认领/另建」）
                gt_dets = [d for d in fr["raw_dets"]
                           if math.hypot(cc(d["box"])[0] - gc[0], cc(d["box"])[1] - gc[1]) <= MATCH_PX
                           and (d["tile"] == gt_tile or d["cls_tile"] == gt_tile)]
                gt_det = max(gt_dets, key=lambda d: max(d["cls_conf"], d["conf"])) if gt_dets else None
                near_dets = own_dets
                # 该 tid 已经错名多久（按 frames 回溯连续同 tid 错名）
                wrong_since = fr["t"]
                for pf in reversed(frames):
                    if pf["t"] >= fr["t"]:
                        continue
                    if fr["t"] - pf["t"] > 12.0:
                        break
                    ps = pf["tracks"].get(int(tid)) if tid is not None else None
                    if ps is None or ps["tile"] != vr["tile"]:
                        break
                    wrong_since = pf["t"]
                # 该 tid 在后续多久被改对（或一直没改）
                fixed_at = None
                for nf in frames:
                    if nf["t"] <= fr["t"] or nf["t"] - fr["t"] > 12.0:
                        continue
                    ns = nf["tracks"].get(int(tid)) if tid is not None else None
                    if ns is not None and ns["tile"] == gt_tile:
                        fixed_at = round(nf["t"], 3)
                        break
                bucket = classify(st, own_det, gt_det, gt_tile)
                cases.append({
                    "t": round(tg, 3), "frame_t": round(fr["t"], 3), "tid": tid,
                    "gt": gt_tile, "label": vr["tile"],
                    "dist_to_gt_px": round(bd, 1),
                    "wrong_duration_s": round(fr["t"] - wrong_since, 3),
                    "fixed_at": fixed_at,
                    "det_evidence": own_det,
                    "gt_det": gt_det,
                    "n_near_dets": len(near_dets),
                    "track": st,
                    "bucket": bucket,
                    "recent_fixes": [f for f in fr["fixes"] if f.get("track_id") == tid][:3],
                    "recent_conflicts": [c for c in fr["conflicts"] if c.get("track_id") == tid][:3],
                })
        out[name] = {
            "cache": cache, "step_s": step, "n_frames": len(frames),
            "n_cases": len(cases), "buckets": dict(Counter(c["bucket"] for c in cases)),
            "confusion_pairs": {f"{k[0]}→{k[1]}": v for k, v in Counter((c["gt"], c["label"]) for c in cases).most_common(12)},
            "cases": cases,
        }
        print(f"[{name}] frames={len(frames)} step={step} stale_wrongname_cases={len(cases)} "
              f"buckets={out[name]['buckets']}", flush=True)
        print("  top pairs:", out[name]["confusion_pairs"], flush=True)
        for c in cases[:12]:
            print(f"   t={c['t']:>7} tid={str(c['tid']):>4} GT={c['gt']:<3} label={c['label']:<3} "
                  f"dur={c['wrong_duration_s']:>5.2f}s fixed={c['fixed_at']} bucket={c['bucket']:<28} "
                  f"src={c['track']['label_source'] if c['track'] else '-'} "
                  f"det={c['det_evidence']['tile'] if c['det_evidence'] else '-'}/{c['det_evidence']['conf'] if c['det_evidence'] else '-'} "
                  f"cls={c['det_evidence']['cls_tile'] if c['det_evidence'] else '-'}/{c['det_evidence']['cls_conf'] if c['det_evidence'] else '-'}",
                  flush=True)
    # 专查 59-60.5s 西风/北风
    for name, cache in CACHES.items():
        print(f"=== {name} 58.5-61.5s detail ===", flush=True)
        frames = replay(cache)
        for fr in frames:
            if 58.5 <= fr["t"] <= 61.5:
                rows = [(tid, st["tile"], st["label_source"], st["box"], st["det_tile"], st["det_conf"],
                         st["cls_tile"], st["cls_conf"], st["moved"], st["misses"],
                         bool(st["label_conflict"]))
                        for tid, st in fr["tracks"].items()
                        if st["tile"] in ("西风", "北风") and 850 <= cc(st["box"])[0] <= 1100]
                if rows:
                    print(f"  t={fr['t']:.3f} view={[(r['tile'],r['track_id']) for r in fr['view']]} tracks={rows}", flush=True)
    (HERE / "ml_r8_forensics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", HERE / "ml_r8_forensics.json", flush=True)


def statistics_median_step(frames):
    ds = [b["t"] - a["t"] for a, b in zip(frames, frames[1:]) if b["t"] > a["t"]]
    ds.sort()
    return round(ds[len(ds) // 2], 3) if ds else 0.0


def classify(st, own_det, gt_det, gt_tile):
    """归因桶：用轨迹自身检测证据，而非 45px 圈里的相邻牌检测。"""
    if st is None:
        return "无对应轨迹(视图行)"
    if st["user_fixed"] or st["event_frozen"]:
        return "用户确认/事件冻结保护"
    if "copies" in str(st["label_source"]):
        return "副本规则改错"
    # 轨迹自身框没有给出 GT 牌名证据，而 GT 位置另有正确检测 → 属于错位/双身份，不是陈旧错名
    own_right = bool(own_det and (own_det["tile"] == gt_tile or own_det["cls_tile"] == gt_tile))
    if not own_right:
        if gt_det is not None:
            return "GT位置有正确检测但旧行错位(非陈旧错名)"
        return "GT位置与轨迹自身均无正确证据"
    d_tile, d_conf = (own_det["tile"], own_det["conf"]) if own_det else ("", 0.0)
    c_tile, c_conf = (own_det["cls_tile"], own_det["cls_conf"]) if own_det else ("", 0.0)
    if st["label_conflict"]:
        return "冲突记录挡住强刷新(label_lock)"
    if st["reid_active"] or st["moving"]:
        return "移动/复核态挡住刷新"
    if st["moved"] and st["label_source"] not in ("strong_refresh", "refresh"):
        return "moved旧牌锁名难刷新"
    if c_tile == gt_tile and c_conf >= 0.90 and d_tile != c_tile and c_conf < 0.97:
        return "det与cls不一致且cls<0.97被门槛挡住"
    if d_tile == gt_tile and c_tile == gt_tile and c_conf >= 0.90:
        return "强证据本应刷新但未触发(cls_skipped/质量/锁定)"
    if c_tile == gt_tile and c_conf >= 0.70:
        return "cls正确但置信不足0.90/多帧门槛"
    if d_tile == gt_tile:
        return "det正确但被锁名/票池压制"
    return "其它/证据不足"


if __name__ == "__main__":
    main()
