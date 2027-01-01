# -*- coding: utf-8 -*-
"""事件层影子离线确定性重放（Qwen 1710）。

同一段证据日志（缓存帧）→ 影子四表 + 贪心链同段结果。重放两遍哈希必须相等。
用法:
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1710/QWEN/replay_shadow.py [缓存名...]
缓存口径（主线既有）：
  稠密40-100 = outputs/pkg_live/cache_dyn_40_100_s3.pkl
  稀疏40-100 = outputs/pkg_live/cache_dyn_40_100.pkl
  稠密100-145 = outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl
红线：280_320 留出段 assert 禁入；影子只读、独立 TableMemory 实例、不写学习库。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))

HERE = Path(__file__).resolve().parent

CACHES = {
    "dense_40_100": ROOT / "outputs/pkg_live/cache_dyn_40_100_s3.pkl",
    "sparse_40_100": ROOT / "outputs/pkg_live/cache_dyn_40_100.pkl",
    "dense_100_145": ROOT / "outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl",
}


def replay_one(name: str, path: Path, *, passes: int = 2) -> dict:
    assert "280_320" not in path.name, "留出段禁入"
    import pickle

    import eval_dynamic_ab as E
    import replay_official as R
    from mahjong.dead_ledger import filter_dead_history_rows
    from mahjong.event_shadow import EventShadow
    from mahjong.fp_filter_cand import apply_fp_filter
    from mahjong.live_correct import _exclude_meldzone_ledger_rows
    from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
    from mahjong.river_ledger import BowlViewGate, RiverHistoryStabilizer, apply_strict_lock_policy
    from mahjong.tm_hand_lock import HandStabilizer
    from mahjong.vision_auto import _box_in_known

    items = pickle.loads(path.read_bytes())
    hashes = []
    summary = None
    shadow_dump = None
    greedy_last = []
    for k in range(passes):
        mem = R.prod_table_memory()
        apply_strict_lock_policy(mem)
        bvg = BowlViewGate()
        stab = RiverHistoryStabilizer()
        cm = R.copies_map()
        bowls = R.BOWL_PRE.get(path.name, {})
        hs = HandStabilizer()
        shadow = EventShadow()
        n_hints = 0
        for it in items:
            t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
            known = mem.locked_boxes(motion)
            rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
            hs_res = hs.update(t, hand or [], observe=True)
            hint = hs_res.get("discard") if isinstance(hs_res, dict) else None
            if hint:
                n_hints += 1
            mem.update(t, rows_in, motion=motion, fast=False,
                       hand_tiles=hand or None, hand_discard=hint)
            # 贪心链（与 run_replay prod_v1 完全一致的过滤顺序）
            hr = mem.history_rows()
            all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
            h = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
            h = filter_dead_history_rows(h, hide_occluded=True)
            h = _filter_hand_band_history(h, [], 1920, 1080)
            h = apply_fp_filter(h, now_t=t, tracks=all_tr)
            h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
            bowl_box = bowls.get(str(round(t, 4)))
            excl = None
            h = bvg.filter_rows(h, bowl_box)
            excl = bvg.exclude_circle(bowl_box)
            h = stab.update(h, t, motion=motion, copies=cm, tracks=all_tr, exclude_circle=excl)
            # 影子钩子（只读，接线位置=生产钩子：账本过滤链之后）
            shadow.apply_frame(
                t,
                tracked_rows=mem.rows(),
                hand_tiles=[str(x) for x in (hand or []) if str(x or "")],
                hand_hint=str(hint) if hint else None,
                melds=[dict(m) for m in (getattr(mem, "melds", None) or ())],
                turn=mem.summary(),
                greedy_history=h,
            )
            greedy_last = [(t, [(str(r.get("tile")), r.get("track_id"),
                                 round(float(r.get("first_t") or 0), 3)) for r in h])]
        shadow.flush_open(float(items[-1]["t"]))
        dump = shadow.dump_tables()
        hashes.append(EventShadow.dump_hash(dump))
        if k == 0:
            summary = shadow.summary()
            summary["hints_detected"] = n_hints
            shadow_dump = dump
    return {
        "cache": name,
        "n_frames": len(items),
        "shadow_hashes": hashes,
        "deterministic": len(set(hashes)) == 1,
        "shadow_summary": summary,
        "shadow_tables": shadow_dump,
        "greedy_final": greedy_last[0] if greedy_last else [],
    }


def main() -> None:
    names = sys.argv[1:] or list(CACHES)
    out = {}
    for name in names:
        path = CACHES.get(name) or (ROOT / name)
        res = replay_one(name, Path(path))
        out[name] = {k: v for k, v in res.items() if k != "shadow_tables"}
        (HERE / f"shadow_tables_{name}.json").write_text(
            json.dumps(res["shadow_tables"], ensure_ascii=False, indent=1), encoding="utf-8")
        (HERE / f"greedy_rows_{name}.json").write_text(
            json.dumps(res["greedy_final"], ensure_ascii=False), encoding="utf-8")
        s = res["shadow_summary"] or {}
        print(name, "frames=", res["n_frames"], "deterministic=", res["deterministic"],
              "hash=", res["shadow_hashes"][0][:16],
              "| rows d/u/m=", s.get("rows_discard"), s.get("rows_unknown"), s.get("rows_meld"),
              "| anchors=", s.get("anchor_rows"), "hints_det=", s.get("hints_detected"),
              "consumed=", s.get("hints_consumed"), "expired=", s.get("hints_expired"),
              "| greedy_final_n=", len(res["greedy_final"][1]) if res["greedy_final"] else 0)
    (HERE / "replay_meta.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
