# -*- coding: utf-8 -*-
"""主线 P1.2 候选 #2：关联层牌名感知（label-aware association）离线 A/B。

现状：``TableMemory._match_score`` 纯几何（IoU - 归一化距离 + 尺寸/方向加分），
已确认轨迹可以毫无阻力地匹配到旁边"牌名不同"的框，随后被 refresh/strong_refresh/reid
改成对方牌名——同一条 track_id 在相邻框之间来回摆、牌名反复横跳（"记录变来变去"）。

本脚本用只读包装把牌名证据送进关联打分（不改生产文件）：
  - 包 ``update``：把本帧输入行按 box 建索引；
  - 包 ``_match_score``：已确认且有牌名的轨迹，同名加分 / 高置信异名扣分。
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

OUT_JSON = LIVE / "main_label_assoc_results.json"


def _key(box) -> tuple:
    return (round(float(box[0]), 3), round(float(box[1]), 3),
            round(float(box[2]), 3), round(float(box[3]), 3))


def replay(cache_name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    enabled = bool(cfg.get("enabled", False))
    bonus = float(cfg.get("bonus", 0.0))
    penalty = float(cfg.get("penalty", 0.0))
    min_conf = float(cfg.get("disagree_min_conf", 0.90))
    use_det = bool(cfg.get("use_det_evidence", False))
    det_min_conf = float(cfg.get("det_min_conf", 0.90))
    only_locked = bool(cfg.get("only_locked", True))
    stats = {"same": 0, "disagree": 0, "skipped": 0}
    cur: dict[tuple, dict] = {}

    orig_update = mem.update
    orig_score = mem._match_score

    def _update(t, rows, **kw):
        cur.clear()
        for r in rows or ():
            b = r.get("box")
            if b is None or len(b) < 4:
                continue
            cur[_key(b)] = r
        return orig_update(t, rows, **kw)

    def _score(box, ref, tr=None):
        s = orig_score(box, ref, tr)
        if not enabled or s is None or tr is None:
            return s
        if not tr.confirmed or not tr.label:
            return s
        if only_locked and int(getattr(tr, "hits", 0) or 0) < mem.label_lock_hits:
            return s
        r = cur.get(_key(box))
        if r is None:
            return s
        tile = str(r.get("cls_tile") or "")
        conf = float(r.get("cls_conf") or 0.0)
        if not tile or conf <= 0.0:
            if not use_det:
                stats["skipped"] += 1
                return s
            tile = str(r.get("tile") or "")
            conf = float(r.get("conf") or 0.0)
            if not tile or conf < det_min_conf:
                stats["skipped"] += 1
                return s
        if tile == str(tr.label):
            stats["same"] += 1
            return s + bonus * conf
        if conf >= min_conf:
            stats["disagree"] += 1
            return s - penalty * conf
        return s

    mem.update = _update
    mem._match_score = _score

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
    return {"frames": frames, "stats": stats, "fixes": list(mem.fixes)}


def brief(out: dict[str, Any], seg) -> dict[str, Any]:
    m = A.brief_metrics(L.eval_frames(out["frames"], seg))
    return {"P": m["precision"], "R": m["recall"], "top1": m["top1"],
            "correct": m["correct"], "pred_rows": m["pred_rows"], "gt_rows": m["gt_rows"],
            "churn": [m["churn"]["removed_events"], m["churn"]["renamed_at_pos_events"],
                      m["churn"]["order_inversions"]],
            "stats": out["stats"]}


CONFIGS: list[tuple[str, dict[str, Any]]] = [
    ("baseline", {"enabled": False}),
    ("b02_p00", {"enabled": True, "bonus": 0.2, "penalty": 0.0}),
    ("b04_p00", {"enabled": True, "bonus": 0.4, "penalty": 0.0}),
    ("b00_p02", {"enabled": True, "bonus": 0.0, "penalty": 0.2}),
    ("b00_p04", {"enabled": True, "bonus": 0.0, "penalty": 0.4}),
    ("b02_p02", {"enabled": True, "bonus": 0.2, "penalty": 0.2}),
    ("b04_p04", {"enabled": True, "bonus": 0.4, "penalty": 0.4}),
    ("b02_p02_c70", {"enabled": True, "bonus": 0.2, "penalty": 0.2, "disagree_min_conf": 0.70}),
    ("b02_p02_det", {"enabled": True, "bonus": 0.2, "penalty": 0.2, "use_det_evidence": True}),
    ("b02_p02_all", {"enabled": True, "bonus": 0.2, "penalty": 0.2, "only_locked": False}),
    # 局部细网格（只在稠密+稀疏上选参）
    ("b015_p015", {"enabled": True, "bonus": 0.15, "penalty": 0.15}),
    ("b015_p02", {"enabled": True, "bonus": 0.15, "penalty": 0.2}),
    ("b02_p015", {"enabled": True, "bonus": 0.2, "penalty": 0.15}),
    ("b025_p02", {"enabled": True, "bonus": 0.25, "penalty": 0.2}),
    ("b02_p025", {"enabled": True, "bonus": 0.2, "penalty": 0.25}),
    ("b03_p02", {"enabled": True, "bonus": 0.3, "penalty": 0.2}),
    ("b02_p03", {"enabled": True, "bonus": 0.2, "penalty": 0.3}),
    ("b025_p025", {"enabled": True, "bonus": 0.25, "penalty": 0.25}),
    ("b02_p02_c95", {"enabled": True, "bonus": 0.2, "penalty": 0.2, "disagree_min_conf": 0.95}),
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
            print(f"{tag:8s} {name:14s} P={r['P']:.4f} R={r['R']:.4f} top1={r['top1']:.4f} "
                  f"correct={r['correct']}/{r['pred_rows']} gt={r['gt_rows']} churn={r['churn']} "
                  f"assoc={r['stats']}", flush=True)
    if mode == "final":
        OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
