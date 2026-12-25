# -*- coding: utf-8 -*-
"""主线 R5：双身份抑制候选的离线 A/B（只读 pkl 缓存 + 视图层 monkeypatch，不改生产）。

链路与生产一致（stale → dead_ledger → hand_band → fp_filter），候选接在视图链末尾。
额外输出「GT 行状态迁移」：基线 vs 候选，逐 GT 行统计
  fixed   ：错名/漏 → 对
  broken  ：对 → 错名/漏
  same    ：不变
用于判断是"修好错名"还是"吃掉真牌"。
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
from main_dual_identity_cand import suppress_dual_identity_rows  # noqa: E402

OUT_JSON = LIVE / "main_dual_identity_results.json"
MATCH_PX = 45.0


def replay(cache_name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    frames = []
    n_suppressed = 0
    n_ghost = 0
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        tinfo = {
            getattr(tr, "track_id", None): {
                "misses": int(getattr(tr, "misses", 0) or 0),
                "protected": bool(getattr(tr, "user_fixed", False) or getattr(tr, "mark_key", None) is not None
                                  or getattr(tr, "event_frozen", False)),
            }
            for tr in all_tr
        }
        hr = mem.history_rows()
        v = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
        v = filter_dead_history_rows(v, hide_occluded=True)
        v = _filter_hand_band_history(v, [], 1920, 1080)
        v = apply_fp_filter(v, now_t=float(t), tracks=all_tr)
        view = [{"tile": str(r.get("tile") or ""), "box": list(r.get("box") or []),
                 "track_id": r.get("track_id")} for r in v]
        kept, st = suppress_dual_identity_rows(
            view, tinfo,
            enabled=bool(cfg.get("enabled", False)),
            max_center_tiles=float(cfg.get("max_center_tiles", 0.35)),
            min_misses=int(cfg.get("min_misses", 1)),
        )
        n_suppressed += st["n_suppressed"]
        n_ghost += st["n_ghost"]
        frames.append((float(t), kept))
    return {"frames": frames, "n_suppressed": n_suppressed, "n_ghost": n_ghost}


def gt_status(frames, seg) -> dict[tuple, str]:
    """逐 GT 行给状态：correct / wrong / missing（GT 侧贪心，45px 一对一）。"""
    snaps = L.gt_snapshots()
    cleaned = [(float(t), L.filter_output_rows(rows)) for t, rows in frames]
    out: dict[tuple, str] = {}
    for tg, glist in sorted(snaps.items()):
        if not (seg[0] - L.TOL_S <= tg <= seg[1] + L.TOL_S) or not cleaned:
            continue
        ft, rr = min(cleaned, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > L.TOL_S:
            continue
        used: set[int] = set()
        for j, g in enumerate(glist):
            gx, gy = float(g["cx"]), float(g["cy"])
            best, bd = None, MATCH_PX
            for i, p in enumerate(rr):
                if i in used:
                    continue
                px = (p["box"][0] + p["box"][2]) / 2.0
                py = (p["box"][1] + p["box"][3]) / 2.0
                d = math.hypot(px - gx, py - gy)
                if d <= bd:
                    bd, best = d, i
            if best is None:
                out[(round(tg, 3), j)] = "missing"
            else:
                used.add(best)
                out[(round(tg, 3), j)] = "correct" if rr[best]["tile"] == str(g["tile"]) else "wrong"
    return out


def transitions(base: dict[tuple, str], cand: dict[tuple, str]) -> dict[str, int]:
    cnt = {"fixed": 0, "broken": 0, "same": 0,
           "wrong_to_missing": 0, "missing_to_wrong": 0}
    for k, b in base.items():
        c = cand.get(k, "missing")
        if b == c:
            cnt["same"] += 1
        elif c == "correct":
            cnt["fixed"] += 1
        elif b == "correct":
            cnt["broken"] += 1
        elif b == "wrong" and c == "missing":
            cnt["wrong_to_missing"] += 1
        elif b == "missing" and c == "wrong":
            cnt["missing_to_wrong"] += 1
    return cnt


CONFIGS: list[tuple[str, dict[str, Any]]] = [
    ("baseline", {"enabled": False}),
    ("d025_m1", {"enabled": True, "max_center_tiles": 0.25, "min_misses": 1}),
    ("d035_m1", {"enabled": True, "max_center_tiles": 0.35, "min_misses": 1}),
    ("d045_m1", {"enabled": True, "max_center_tiles": 0.45, "min_misses": 1}),
    ("d025_m2", {"enabled": True, "max_center_tiles": 0.25, "min_misses": 2}),
    ("d035_m2", {"enabled": True, "max_center_tiles": 0.35, "min_misses": 2}),
    ("d045_m2", {"enabled": True, "max_center_tiles": 0.45, "min_misses": 2}),
]


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "tune"
    caches = (A.CACHE_DENSE, A.CACHE_SPARSE) if mode == "tune" else \
        (A.CACHE_DENSE, A.CACHE_SPARSE, A.CACHE_HOLDOUT)
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    res: dict[str, Any] = {}
    for cache_name, seg, tag in caches:
        res[tag] = {}
        base_out = replay(cache_name, CONFIGS[0][1])
        base_status = gt_status(base_out["frames"], seg)
        base_m = A.brief_metrics(L.eval_frames(base_out["frames"], seg))
        res[tag]["baseline"] = {"P": base_m["precision"], "R": base_m["recall"],
                                "top1": base_m["top1"], "correct": base_m["correct"],
                                "pred_rows": base_m["pred_rows"], "gt_rows": base_m["gt_rows"],
                                "churn": [base_m["churn"]["removed_events"],
                                          base_m["churn"]["renamed_at_pos_events"],
                                          base_m["churn"]["order_inversions"]],
                                "n_suppressed": 0}
        print(f"{tag:8s} {'baseline':10s} P={base_m['precision']:.4f} R={base_m['recall']:.4f} "
              f"top1={base_m['top1']:.4f} correct={base_m['correct']}/{base_m['pred_rows']} "
              f"gt={base_m['gt_rows']} churn={[base_m['churn']['removed_events'], base_m['churn']['renamed_at_pos_events'], base_m['churn']['order_inversions']]}",
              flush=True)
        for name, cfg in CONFIGS[1:]:
            if only and name not in only:
                continue
            out = replay(cache_name, cfg)
            m = A.brief_metrics(L.eval_frames(out["frames"], seg))
            tr = transitions(base_status, gt_status(out["frames"], seg))
            res[tag][name] = {"P": m["precision"], "R": m["recall"], "top1": m["top1"],
                              "correct": m["correct"], "pred_rows": m["pred_rows"],
                              "gt_rows": m["gt_rows"],
                              "churn": [m["churn"]["removed_events"],
                                        m["churn"]["renamed_at_pos_events"],
                                        m["churn"]["order_inversions"]],
                              "n_suppressed": out["n_suppressed"], "n_ghost": out["n_ghost"],
                              "gt_transitions": tr}
            print(f"{tag:8s} {name:10s} P={m['precision']:.4f} R={m['recall']:.4f} "
                  f"top1={m['top1']:.4f} correct={m['correct']}/{m['pred_rows']} "
                  f"churn={[m['churn']['removed_events'], m['churn']['renamed_at_pos_events'], m['churn']['order_inversions']]} "
                  f"supp={out['n_suppressed']}/{out['n_ghost']} gt={tr}", flush=True)
    if mode == "final":
        OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
