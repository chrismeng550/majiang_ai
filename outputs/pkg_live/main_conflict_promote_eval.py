# -*- coding: utf-8 -*-
"""主线 P1.2：conflict promote 候选的离线 A/B（只读 pkl 缓存 + monkeypatch，不改生产）。

在 ``TableMemory._maybe_refresh_label`` 外包一层只读包装：原函数照常执行（不改行为），
仅当原函数没改牌名、且本帧分类证据满足候选条件时，按候选纯函数累积证据并改判。
enabled=False 时必须与基线逐位一致（Δ=0）。
"""
from __future__ import annotations

import json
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
from main_conflict_promote_cand import conflict_promote_decision  # noqa: E402

OUT_JSON = LIVE / "main_conflict_promote_results.json"


def replay(cache_name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    hist: dict[int, list] = {}
    promotions: list[dict[str, Any]] = []
    orig = mem._maybe_refresh_label

    def _wrapped(tr, d, t, delta):
        before = tr.label
        orig(tr, d, t, delta)
        if not cfg.get("enabled", False):
            return
        if tr.label != before:
            hist.pop(int(tr.track_id), None)
            return
        if (tr.user_fixed or tr.event_frozen or tr.mark_key is not None
                or tr.claimed or tr.meld_id is not None or not tr.confirmed):
            return
        cls_tile = str(d.get("cls_tile") or "")
        cls_conf = float(d.get("cls_conf") or 0.0)
        det_tile = str(d.get("det_tile") or "")
        q = float(mem._quality_factor(d)) if mem.quality_weighting else 1.0
        ok, new_hist = conflict_promote_decision(
            label=str(tr.label or ""), cls_tile=cls_tile, cls_conf=cls_conf,
            det_tile=det_tile, quality=q, history=hist.get(int(tr.track_id), ()),
            now_t=float(t),
            min_conf=float(cfg.get("min_conf", 0.95)),
            min_frames=int(cfg.get("min_frames", 3)),
            window_s=float(cfg.get("window_s", 6.0)),
            require_det_agree=bool(cfg.get("require_det_agree", True)),
            min_quality=float(cfg.get("min_quality", 1.0)),
        )
        if ok:
            old = tr.label
            tr.label = cls_tile
            tr.label_source = "conflict_promote"
            tr.votes = {cls_tile: cls_conf}
            tr.conflict = False
            mem._add_fix(t, tr, old, "多帧强证据一致改判(原被牌名锁/移动态/无分类挡住)")
            hist.pop(int(tr.track_id), None)
            promotions.append({"t": round(float(t), 3), "track_id": int(tr.track_id),
                               "old": old or "", "new": cls_tile, "conf": round(cls_conf, 3),
                               "det_agree": det_tile == cls_tile})
        else:
            hist[int(tr.track_id)] = new_hist

    mem._maybe_refresh_label = _wrapped

    frames = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        hr = mem.history_rows()
        v = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
        v = filter_dead_history_rows(v, hide_occluded=True)
        v = _filter_hand_band_history(v, [], 1920, 1080)
        v = apply_fp_filter(v, now_t=float(t), tracks=all_tr)
        frames.append((float(t), [{"tile": str(r.get("tile") or ""),
                                   "box": list(r.get("box") or []),
                                   "track_id": r.get("track_id")} for r in v]))
    return {"frames": frames, "promotions": promotions}


def brief(out: dict[str, Any], seg) -> dict[str, Any]:
    m = A.brief_metrics(L.eval_frames(out["frames"], seg))
    return {"P": m["precision"], "R": m["recall"], "top1": m["top1"],
            "correct": m["correct"], "pred_rows": m["pred_rows"], "gt_rows": m["gt_rows"],
            "churn": [m["churn"]["removed_events"], m["churn"]["renamed_at_pos_events"],
                      m["churn"]["order_inversions"]],
            "n_promotions": len(out["promotions"]), "promotions": out["promotions"][:60]}


CONFIGS: list[tuple[str, dict[str, Any]]] = [
    ("baseline", {"enabled": False}),
    ("f2_c95", {"enabled": True, "min_frames": 2, "min_conf": 0.95}),
    ("f3_c95", {"enabled": True, "min_frames": 3, "min_conf": 0.95}),
    ("f4_c95", {"enabled": True, "min_frames": 4, "min_conf": 0.95}),
    ("f2_c98", {"enabled": True, "min_frames": 2, "min_conf": 0.98}),
    ("f3_c98", {"enabled": True, "min_frames": 3, "min_conf": 0.98}),
    ("f3_c95_nodet", {"enabled": True, "min_frames": 3, "min_conf": 0.95,
                      "require_det_agree": False}),
    ("f3_c90", {"enabled": True, "min_frames": 3, "min_conf": 0.90}),
]


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "tune"
    caches = (A.CACHE_DENSE, A.CACHE_SPARSE) if mode == "tune" else \
        (A.CACHE_DENSE, A.CACHE_SPARSE, A.CACHE_HOLDOUT)
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    res: dict[str, Any] = {}
    for cache_name, seg, tag in caches:
        res[tag] = {}
        for name, cfg in CONFIGS:
            if only and name not in only:
                continue
            r = brief(replay(cache_name, cfg), seg)
            res[tag][name] = r
            print(f"{tag:8s} {name:16s} P={r['P']:.4f} R={r['R']:.4f} top1={r['top1']:.4f} "
                  f"correct={r['correct']}/{r['pred_rows']} gt={r['gt_rows']} churn={r['churn']} "
                  f"promo={r['n_promotions']}", flush=True)
    if mode == "final":
        OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
