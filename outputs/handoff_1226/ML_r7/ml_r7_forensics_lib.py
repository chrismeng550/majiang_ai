# -*- coding: utf-8 -*-
"""ML R5：陈旧框（no_det）与同位置多框（wrong_det_gt_nearby）取证 + 候选离线 A/B。

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/ml_r5_forensics_eval.py --stage A
  ... --stage B
  ... --stage final            # 两个候选的参数定稿后，各跑一次留出终验（唯一一次）

只读 pkl 缓存回放（生产同参同链路），不加载 ONNX、不跑 1x。
拆桶判定与主线 `main_wrongname_diag.py` 完全一致（same rules），另加「检测去向」追踪。
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
LIVE = ROOT / "outputs" / "pkg_live"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
from mahjong.ml_r5_dupbox_pick_cand import cluster_stats, iou, pick_representative_dets  # noqa: E402
from mahjong.ml_r5_stale_row_cand import adjust_stale_history_rows, track_view_info  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402

MATCH_PX = 45.0
SEG_D = (40, 100)
SEG_H = (280, 320)
CACHES = {"dense": ("cache_dyn_40_100_s3_v5.pkl", SEG_D), "sparse": ("cache_dyn_40_100_v5.pkl", SEG_D),
          "holdout": ("cache_dyn_280_320.pkl", SEG_H)}
BASELINE = {"dense": {"P": 0.8645, "R": 0.8196, "Top1": 0.9640},
            "sparse": {"P": 0.7717, "R": 0.6514, "Top1": 0.8950},
            "holdout": {"P": 0.9231, "R": 0.8372, "Top1": 1.0000}}
RESULT = LIVE / "ml_r7_results.json"


def cc(b):
    return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)


def dist(a, b):
    return math.hypot(cc(a)[0] - cc(b)[0], cc(a)[1] - cc(b)[1])


def tile_width_of(items) -> float:
    ws = []
    for it in items:
        for r in it["rows"]:
            b = r.get("box") or []
            if len(b) >= 4 and b[2] > b[0]:
                ws.append(float(b[2]) - float(b[0]))
    ws.sort()
    return ws[len(ws) // 2] if ws else 88.0


def replay(cache_name: str, det_pick=None, hook_before=None, hook_after=None):
    """生产链路回放；返回逐帧 view/内部轨迹/检测/认领信息。det_pick 非 None 时在进关联前重写输入行。"""
    items = pickle.loads((LIVE / cache_name).read_bytes())
    tw = tile_width_of(items)
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    obs_log: list[tuple[int, dict]] = []
    orig_observe = mem._observe

    def _observe(tr, d, t):
        obs_log.append((int(tr.track_id), d))
        return orig_observe(tr, d, t)

    mem._observe = _observe
    frames = []
    for it in items:
        t = float(it["t"])
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(it["motion"], exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in it["rows"]]
        n_merged = 0
        if det_pick is not None:
            rows_in, away = det_pick(rows_in, tw)
            n_merged = len(away)
        obs_log.clear()
        if hook_before is not None:
            hook_before(mem, t, rows_in, tw)
        mem.update(t, rows_in, motion=it["motion"], fast=False, hand_tiles=it["hand"] or None, hand_discard=None)
        if hook_after is not None:
            hook_after(mem, t, rows_in, tw)
        all_tr = list(mem._tracks.values()) + list(mem._gone)
        hr = mem.history_rows()
        v = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
        v = filter_dead_history_rows(v, hide_occluded=True)
        v = _filter_hand_band_history(v, [], 1920, 1080)
        v = apply_fp_filter(v, now_t=t, tracks=all_tr)
        view = [{"tile": str(r.get("tile") or ""), "box": list(r.get("box") or []), "track_id": r.get("track_id")}
                for r in v]
        infos = {int(getattr(tr, "track_id", -1)): track_view_info(tr) for tr in all_tr}
        frames.append({
            "t": t, "view": view, "infos": infos,
            "obs": list(obs_log),
            "dets": [{"box": list(d["box"]), "tile": str(d.get("tile") or ""), "conf": float(d.get("conf") or 0.0),
                      "cls_tile": str(d.get("cls_tile") or ""), "cls_conf": float(d.get("cls_conf") or 0.0)}
                     for d in rows_in],
            "n_merged": n_merged,
            "new_tids": sorted({int(tr.track_id) for tr in mem._tracks.values() if abs(float(tr.first_t) - t) < 1e-6}),
        })
    return frames, tw


def metrics(frames, seg):
    res = L.eval_frames([(f["t"], f["view"]) for f in frames], seg)
    ch = res["churn"]
    return {"P": res["precision"], "R": res["recall"], "Top1": res["top1"],
            "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]],
            "correct": res["correct"], "pred_rows": res["pred_rows"], "gt_rows": res["gt_rows"]}


def wrongname_cases(frames):
    """按主线 R4 的同一规则产出拆桶案例（label_lag / wrong_det_gt_nearby / no_det / classifier_wrong）。"""
    snaps = L.gt_snapshots()
    out = []
    for tg, glist in sorted(snaps.items()):
        fr = min(frames, key=lambda x: abs(x["t"] - tg))
        if abs(fr["t"] - tg) > L.TOL_S:
            continue
        obs_by_tid = {tid: d for tid, d in fr["obs"]}
        owner = {tuple(round(v, 1) for v in d["box"]): tid for tid, d in fr["obs"]}
        used = set()
        for g in glist:
            gx, gy = float(g["cx"]), float(g["cy"])
            best, bd = None, MATCH_PX
            for k, p in enumerate(fr["view"]):
                if k in used:
                    continue
                d = math.hypot(cc(p["box"])[0] - gx, cc(p["box"])[1] - gy)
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
            near = []
            for dd in fr["dets"]:
                if math.hypot(cc(dd["box"])[0] - gx, cc(dd["box"])[1] - gy) <= MATCH_PX:
                    near.append({**dd, "owner": owner.get(tuple(round(v, 1) for v in dd["box"]))})
            gt_named_near = any(n["tile"] == gt_tile or n["cls_tile"] == gt_tile for n in near)
            if det is None:
                bucket = "no_det"
            elif det_tile == gt_tile or cls_tile == gt_tile:
                bucket = "label_lag"
            elif gt_named_near:
                bucket = "wrong_det_gt_nearby"
            else:
                bucket = "classifier_wrong"
            out.append({"t": round(float(tg), 3), "frame_t": round(fr["t"], 3), "gt": gt_tile, "pred": p["tile"],
                        "track_id": tid, "bucket": bucket, "near": near[:6],
                        "det_tile": det_tile or None, "cls_tile": cls_tile or None,
                        "row_box": list(p["box"])})
    return out


def stale_forensics(frames, tw):
    """no_det 案例的三类归因（检测去向）+ 位置证据。"""
    cases = [c for c in wrongname_cases(frames) if c["bucket"] == "no_det"]
    rows = []
    for c in cases:
        fr = min(frames, key=lambda x: abs(x["t"] - c["frame_t"]))
        info = fr["infos"].get(int(c["track_id"])) if c["track_id"] is not None else None
        # GT 位置上的检测：谁有？有没有被别的轨迹认领？有没有因此新建轨迹？
        gt_det = None
        for dd in fr["dets"]:
            if math.hypot(cc(dd["box"])[0] - cc(c["row_box"])[0], cc(dd["box"])[1] - cc(c["row_box"])[1]) <= MATCH_PX:
                if dd["tile"] == c["gt"] or dd["cls_tile"] == c["gt"]:
                    gt_det = dd
                    break
        owner = None
        for tid, d in fr["obs"]:
            if gt_det is not None and d.get("box") and list(map(float, d["box"])) == gt_det["box"]:
                owner = tid
                break
        if owner is not None and owner != c["track_id"]:
            kind = "taken_by_other_track"
        elif owner is None and gt_det is not None and any(nt != c["track_id"] for nt in fr["new_tids"]):
            kind = "spawned_new_track"
        elif gt_det is None:
            kind = "no_det_at_position"
        else:
            kind = "det_unclaimed_ignored"
        sb = info.get("settled_box") if info else None
        rows.append({
            "t": c["t"], "gt": c["gt"], "pred": c["pred"], "track_id": c["track_id"], "kind": kind,
            "misses": (info or {}).get("misses"), "state": (info or {}).get("state"),
            "hits": (info or {}).get("hits"), "settled": bool((info or {}).get("settled")),
            "row_vs_settled_tiles": (round(dist(c["row_box"], sb) / tw, 3) if sb else None),
            "unseen_s": (round(c["frame_t"] - float((info or {}).get("last_t") or c["frame_t"]), 3)),
            "gt_det": ({"tile": gt_det["tile"], "cls_tile": gt_det["cls_tile"], "cls_conf": round(gt_det["cls_conf"], 3)}
                       if gt_det else None),
            "det_owner": owner, "new_tids": fr["new_tids"][:6],
        })
    return {"n_cases": len(rows), "kinds": dict(Counter(r["kind"] for r in rows)), "cases": rows}


def dupbox_forensics(frames, tw):
    """wrong_det_gt_nearby 案例的多框取证：IoU / 中心距(牌宽) / 认领者。"""
    cases = [c for c in wrongname_cases(frames) if c["bucket"] == "wrong_det_gt_nearby"]
    rows = []
    for c in cases:
        near = c["near"]
        pairs = []
        dup = adj = 0
        for i in range(len(near)):
            for j in range(i + 1, len(near)):
                ov = iou(near[i]["box"], near[j]["box"])
                dt = dist(near[i]["box"], near[j]["box"]) / tw
                same = (ov >= 0.45 or dt < 0.5)
                if same:
                    dup += 1
                elif dt >= 0.6:
                    adj += 1
                pairs.append({"iou": round(ov, 3), "dist_tiles": round(dt, 3),
                              "a": f"{near[i]['tile']}/{near[i]['cls_tile']}@{near[i]['owner']}",
                              "b": f"{near[j]['tile']}/{near[j]['cls_tile']}@{near[j]['owner']}",
                              "same_physical_tile": same})
        st = cluster_stats(near, tile_w=tw)
        rows.append({"t": c["t"], "gt": c["gt"], "pred": c["pred"], "track_id": c["track_id"],
                     "n_near_dets": len(near), "dup_pairs": dup, "adjacent_pairs": adj,
                     "all_unowned": all(n.get("owner") is None for n in near),
                     "names": [f"{n['tile']}|{n['cls_tile']}|conf={round(n['conf'],2)}|cls={round(n['cls_conf'],2)}|owner={n['owner']}" for n in near],
                     "pairs": pairs})
    kinds = Counter()
    for r in rows:
        kinds["有重复/碎片框" if r["dup_pairs"] else "纯相邻牌"] += 1
        if r["all_unowned"]:
            kinds["GT附近检测全都没被认领"] += 1
    return {"n_cases": len(rows), "kinds": dict(kinds), "cases": rows}


def stage_a(data):
    print("=== 任务 A：no_det 取证 + 候选 A/B（稠密+稀疏） ===", flush=True)
    out = {}
    store = {}
    for name in ("dense", "sparse"):
        cache, seg = CACHES[name]
        frames, tw = replay(cache)
        m0 = metrics(frames, seg)
        b = BASELINE[name]
        ok = abs(m0["P"] - b["P"]) < 0.002 and abs(m0["R"] - b["R"]) < 0.002
        print(f"  [{name}] 基线 P={m0['P']} R={m0['R']} Top1={m0['Top1']} churn={m0['churn']} "
              f"{'OK' if ok else 'MISMATCH ' + str(b)}  tile_w={tw:.1f}", flush=True)
        f = stale_forensics(frames, tw)
        out[name] = {"baseline": m0, "stale": f}
        print(f"    no_det 案例={f['n_cases']} 归因={json.dumps(f['kinds'], ensure_ascii=False)}", flush=True)
        for r in f["cases"][:12]:
            print(f"      t={r['t']:>7} gt={r['gt']:<4} pred={r['pred']:<4} tid={r['track_id']} "
                  f"misses={r['misses']} state={r['state']} row↔settled={r['row_vs_settled_tiles']}张牌 "
                  f"未观测={r['unseen_s']}s kind={r['kind']}", flush=True)
        store[name] = (frames, tw, seg)
    # 候选 A/B（视图层后处理，同一批 frames 复用）
    combos = [
        {"name": "直通(enabled=False)", "kw": {"enabled": False}},
        {"name": "回退settled 0.25张牌", "kw": {"fallback_settled": True, "settled_min_shift_tiles": 0.25}},
        {"name": "回退settled 0.35", "kw": {"fallback_settled": True, "settled_min_shift_tiles": 0.35}},
        {"name": "回退settled 0.5", "kw": {"fallback_settled": True, "settled_min_shift_tiles": 0.5}},
        {"name": "隐藏 misses>=3", "kw": {"fallback_settled": False, "hide_after_misses": 3}},
        {"name": "隐藏 misses>=4", "kw": {"fallback_settled": False, "hide_after_misses": 4}},
        {"name": "隐藏 misses>=6", "kw": {"fallback_settled": False, "hide_after_misses": 6}},
        {"name": "未观测>2s隐藏", "kw": {"fallback_settled": False, "max_unseen_s": 2.0}},
        {"name": "未观测>3s隐藏", "kw": {"fallback_settled": False, "max_unseen_s": 3.0}},
        {"name": "回退0.35+隐藏m>=6", "kw": {"fallback_settled": True, "settled_min_shift_tiles": 0.35, "hide_after_misses": 6}},
        {"name": "回退0.35+未观测>3s", "kw": {"fallback_settled": True, "settled_min_shift_tiles": 0.35, "max_unseen_s": 3.0}},
    ]
    grid = []
    for cb in combos:
        line = {"name": cb["name"], "caches": {}}
        for name, (frames, tw, seg) in store.items():
            newf = []
            n_fb = n_drop = 0
            for f in frames:
                rows = adjust_stale_history_rows(f["view"], f["infos"], now_t=f["t"], **cb["kw"])
                n_fb += sum(1 for r in rows if r.get("box_source") == "settled_fallback")
                n_drop += len(f["view"]) - len(rows)
                newf.append((f["t"], rows))
            m = L.eval_frames(newf, seg)
            ch = m["churn"]
            line["caches"][name] = {"P": m["precision"], "R": m["recall"], "Top1": m["top1"],
                                    "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]],
                                    "fallback_rows": n_fb, "dropped_rows": n_drop,
                                    "dP": round(m["precision"] - BASELINE[name]["P"], 4),
                                    "dR": round(m["recall"] - BASELINE[name]["R"], 4)}
        grid.append(line)
        ds, ss = line["caches"]["dense"], line["caches"]["sparse"]
        print(f"  A/B {line['name']:22s} | dense P={ds['P']}({ds['dP']:+}) R={ds['R']}({ds['dR']:+}) churn={ds['churn']} 回退{ds['fallback_rows']}/隐藏{ds['dropped_rows']}"
              f" | sparse P={ss['P']}({ss['dP']:+}) R={ss['R']}({ss['dR']:+}) churn={ss['churn']}", flush=True)
    out["ab_grid"] = grid
    data["taskA"] = out
    return data


def stage_b(data):
    print("\n=== 任务 B：同位置多框取证 + 候选 A/B（进关联前择一） ===", flush=True)
    out = {}
    for name in ("dense", "sparse"):
        cache, seg = CACHES[name]
        frames, tw = replay(cache)
        m0 = metrics(frames, seg)
        f = dupbox_forensics(frames, tw)
        out[name] = {"baseline": m0, "dupbox": f, "tile_w": tw}
        print(f"  [{name}] 基线 P={m0['P']} R={m0['R']} churn={m0['churn']}  tile_w={tw:.1f}", flush=True)
        print(f"    wrong_det_gt_nearby 案例={f['n_cases']} 统计={json.dumps(f['kinds'], ensure_ascii=False)}", flush=True)
        for r in f["cases"][:12]:
            print(f"      t={r['t']:>7} gt={r['gt']:<4} pred={r['pred']:<4} tid={r['track_id']} 近邻框={r['n_near_dets']} "
                  f"重复对={r['dup_pairs']} 相邻对={r['adjacent_pairs']} 全未认领={r['all_unowned']}", flush=True)
            print(f"          {r['names']}", flush=True)
    combos = [
        {"name": "不择一(基线)", "kw": {"enabled": False}},
        {"name": "IoU0.45/距0.5牌", "kw": {"iou_thresh": 0.45, "merge_max_center_tiles": 0.5}},
        {"name": "IoU0.35/距0.6牌", "kw": {"iou_thresh": 0.35, "merge_max_center_tiles": 0.6}},
        {"name": "IoU0.55/距0.45牌", "kw": {"iou_thresh": 0.55, "merge_max_center_tiles": 0.45}},
        {"name": "同名才并+IoU0.45", "kw": {"iou_thresh": 0.45, "merge_max_center_tiles": 0.5, "same_tile_only": True}},
        {"name": "IoU0.30/距0.7牌", "kw": {"iou_thresh": 0.30, "merge_max_center_tiles": 0.7}},
    ]
    grid = []
    for cb in combos:
        line = {"name": cb["name"], "caches": {}}
        for name in ("dense", "sparse"):
            cache, seg = CACHES[name]
            def pick(rows, tw, kw=cb["kw"]):
                return pick_representative_dets(rows, tile_w=tw, **kw)
            frames, tw = replay(cache, det_pick=pick)
            m = metrics(frames, seg)
            merged = sum(f["n_merged"] for f in frames)
            line["caches"][name] = {"P": m["P"], "R": m["R"], "Top1": m["Top1"], "churn": m["churn"],
                                    "merged_boxes": merged,
                                    "dP": round(m["P"] - BASELINE[name]["P"], 4),
                                    "dR": round(m["R"] - BASELINE[name]["R"], 4)}
        grid.append(line)
        ds, ss = line["caches"]["dense"], line["caches"]["sparse"]
        print(f"  A/B {line['name']:20s} | dense P={ds['P']}({ds['dP']:+}) R={ds['R']}({ds['dR']:+}) Top1={ds['Top1']} churn={ds['churn']} 并框{ds['merged_boxes']}"
              f" | sparse P={ss['P']}({ss['dP']:+}) R={ss['R']}({ss['dR']:+})", flush=True)
    out["ab_grid"] = grid
    data["taskB"] = out
    return data


def stage_final(data):
    print("\n=== 终验：两个候选各跑留出一次（参数已定稿） ===", flush=True)
    fin = {}
    a_best = data.get("taskA", {}).get("chosen") or {"fallback_settled": True, "settled_min_shift_tiles": 0.35}
    b_best = data.get("taskB", {}).get("chosen") or {"iou_thresh": 0.45, "merge_max_center_tiles": 0.5}
    cache, seg = CACHES["holdout"]
    frames, tw = replay(cache)
    b0 = metrics(frames, seg)
    newf = [(f["t"], adjust_stale_history_rows(f["view"], f["infos"], now_t=f["t"], **a_best)) for f in frames]
    ma = L.eval_frames(newf, seg)
    ch = ma["churn"]
    fin["A"] = {"cfg": a_best, "baseline": b0, "P": ma["precision"], "R": ma["recall"], "Top1": ma["top1"],
                "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]],
                "dP": round(ma["precision"] - b0["P"], 4), "dR": round(ma["recall"] - b0["R"], 4)}
    def pick(rows, twidth):
        return pick_representative_dets(rows, tile_w=twidth, **b_best)
    frames_b, tw2 = replay(cache, det_pick=pick)
    mb = metrics(frames_b, seg)
    fin["B"] = {"cfg": b_best, "P": mb["P"], "R": mb["R"], "Top1": mb["Top1"], "churn": mb["churn"],
                "dP": round(mb["P"] - b0["P"], 4), "dR": round(mb["R"] - b0["R"], 4),
                "merged_boxes": sum(f["n_merged"] for f in frames_b)}
    for k, v in fin.items():
        print(f"  留出 候选{k} {json.dumps(v.get('cfg'), ensure_ascii=False)}: P={v['P']}({v['dP']:+}) R={v['R']}({v['dR']:+}) "
              f"Top1={v['Top1']} churn={v['churn']}", flush=True)
    data["final_holdout"] = fin
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="A")
    args = ap.parse_args()
    data = {}
    if RESULT.exists():
        try:
            data = json.loads(RESULT.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    if args.stage == "A":
        data = stage_a(data)
    elif args.stage == "B":
        data = stage_b(data)
    elif args.stage == "final":
        data = stage_final(data)
    RESULT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", RESULT, flush=True)


if __name__ == "__main__":
    main()
