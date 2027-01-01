# -*- coding: utf-8 -*-
"""DD 1720 判据B：meld_ledger_rows × Qwen 影子 LedgerRow 同段对账。

段口径（派工单允许"或现有账本段，标注口径"）：
- 主判据段 dense_100_145 = outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl
  （真机素材 100–145s，落在 60–160s 判据段内；151 帧）。
- 回归段（禁用于归属/账本判据，仅回归）：dense_40_100 / sparse_40_100（40–100s 离线好段）。
对账规则（reason_codes_v1.md §4-3，待 Qwen 确认）：
  ① DD absorbed 行数 == 影子 meld 行数（每 claim 型副露恰 1 行）
  ② DD river+absorbed == 影子 discard+unknown+meld（打牌总数守恒）
  ③ DD owner_unresolved ≥ 影子 unknown 四档之和（粒度差→归一残差，不判 FAIL）
  ④ 暗杠误标多记行单独计数（裁决执行项）
from_player 填写率新口径：分母=GT 有证据的副露吸收事件——GT 未校对，本报告标注"不可判定"，
只给分子（from_player 非空的 absorbed 行数）与旧口径（分母=全部 absorbed 行）对照。

运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1610/DD/reconcile_1720.py [段名...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "handoff_1710" / "Qwen"))
sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))

HERE = Path(__file__).resolve().parent

CACHES = {
    "dense_100_145": ROOT / "outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl",
    "dense_40_100": ROOT / "outputs/pkg_live/cache_dyn_40_100_s3.pkl",
    "sparse_40_100": ROOT / "outputs/pkg_live/cache_dyn_40_100.pkl",
}


def dd_ledger_rows(cache_path: Path) -> dict:
    """重放缓存 → 生产 TableMemory → meld_ledger_rows()（开关 1 全量快照口径）。"""
    assert "280_320" not in cache_path.name, "留出段禁入"
    import os
    os.environ["MAHJONG_MELD_LEDGER"] = "1"
    try:
        import pickle

        import eval_dynamic_ab as E
        import replay_official as R
        from mahjong.event_shadow import EventShadow  # noqa: F401 (对齐 Qwen 管线导入面)
        from mahjong.fp_filter_cand import apply_fp_filter
        from mahjong.live_correct import _exclude_meldzone_ledger_rows
        from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
        from mahjong.river_ledger import BowlViewGate, RiverHistoryStabilizer, apply_strict_lock_policy
        from mahjong.tm_hand_lock import HandStabilizer
        from mahjong.vision_auto import _box_in_known

        items = pickle.loads(cache_path.read_bytes())
        mem = R.prod_table_memory()
        apply_strict_lock_policy(mem)
        bvg = BowlViewGate()
        stab = RiverHistoryStabilizer()
        cm = R.copies_map()
        bowls = R.BOWL_PRE.get(cache_path.name, {})
        hs = HandStabilizer()
        for it in items:
            t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
            known = mem.locked_boxes(motion)
            rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
            hs_res = hs.update(t, hand or [], observe=True)
            hint = hs_res.get("discard") if isinstance(hs_res, dict) else None
            mem.update(t, rows_in, motion=motion, fast=False,
                       hand_tiles=hand or None, hand_discard=hint)
            hr = mem.history_rows()
            all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
            h = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
            from mahjong.dead_ledger import filter_dead_history_rows
            h = filter_dead_history_rows(h, hide_occluded=True)
            h = _filter_hand_band_history(h, [], 1920, 1080)
            h = apply_fp_filter(h, now_t=t, tracks=all_tr)
            h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
            bowl_box = bowls.get(str(round(t, 4)))
            excl = bvg.exclude_circle(bowl_box)
            h = stab.update(h, t, motion=motion, copies=cm, tracks=all_tr, exclude_circle=excl)
        rows_out = mem.meld_ledger_rows()
        melds_snapshot = [dict(m) for m in mem.melds]
    finally:
        os.environ.pop("MAHJONG_MELD_LEDGER", None)
    return {"rows": rows_out, "melds": melds_snapshot, "n_frames": len(items)}


def load_shadow_tables(seg: str) -> dict:
    p = ROOT / "outputs/handoff_1710/Qwen" / f"shadow_tables_{seg}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def reconcile(seg: str, cache_path: Path, shadow: dict) -> dict:
    dd = dd_ledger_rows(cache_path)
    dd_rows = dd["rows"]
    dd_absorbed = [r for r in dd_rows if r["kind"] == "absorbed"]
    dd_river = [r for r in dd_rows if r["kind"] == "river"]
    dd_unknown_river = [r for r in dd_river if r["owner"] is None]
    # 暗杠误标多记行：claim 型无 prev 证据的 absorbed 行（4 张明牌杠被标 ming_gang 的形态）
    dd_no_prev = [r for r in dd_absorbed if r.get("reason_code") == "no_prev_evidence"]

    sh_rows = shadow.get("ledger_rows") or []
    sh_discard = [r for r in sh_rows if r.get("kind") == "discard"]
    sh_unknown = [r for r in sh_rows if r.get("kind") == "unknown"]
    sh_meld = [r for r in sh_rows if r.get("kind") == "meld"]

    # from_player 填写率：分子 = absorbed 行 owner 非空；分母口径两版
    fp_filled = sum(1 for r in dd_absorbed if r.get("owner"))
    n_melds = len(dd["melds"])
    gt_denom = None   # GT 有证据的副露吸收事件——GT 未校对，不可判定
    out = {
        "seg": seg,
        "seg_note": "100-145s 真机素材（60-160s 判据段内）" if "100_145" in seg else "40-100s 离线好段（仅回归口径，不作判据）",
        "n_frames": dd["n_frames"],
        "dd": {
            "absorbed_rows": len(dd_absorbed),
            "river_rows": len(dd_river),
            "river_unknown_rows": len(dd_unknown_river),
            "owner_unresolved_rows": len(dd_unknown_river),
            "no_prev_evidence_rows": len(dd_no_prev),
            "unknown_rate_absorbed": round(1 - fp_filled / len(dd_absorbed), 4) if dd_absorbed else None,
            "from_player_filled_numerator": fp_filled,
            "from_player_filled_old_denom_rate": round(fp_filled / len(dd_absorbed), 4) if dd_absorbed else None,
            "from_player_gt_rate": "不可判定（GT 未校对，分母=GT 有证据的副露吸收事件缺失）" if gt_denom is None else round(fp_filled / gt_denom, 4),
            "melds_total": n_melds,
        },
        "qwen_shadow": {
            "discard_rows": len(sh_discard),
            "unknown_rows": len(sh_unknown),
            "meld_rows": len(sh_meld),
            "unknown_rate_all": round(len(sh_unknown) / max(1, len(sh_discard) + len(sh_unknown)), 4),
            "reason_dist": {k: sum(1 for r in sh_unknown if r.get("reason_code") == k)
                            for k in ("expired_unsettled", "no_tile_evidence", "multi_change_ambiguous",
                                      "hand_inferred_no_track")},
        },
        "checks": {
            "absorbed_vs_meld": {"dd": len(dd_absorbed), "shadow": len(sh_meld),
                                  "equal": len(dd_absorbed) == len(sh_meld)},
            "total_conservation": {"dd": len(dd_absorbed) + len(dd_river),
                                   "shadow": len(sh_discard) + len(sh_unknown) + len(sh_meld)},
            "granularity_residual": {"dd_owner_unresolved": len(dd_unknown_river),
                                     "shadow_unknown_sum": len(sh_unknown)},
            "an_gang_extra_rows_single_counted": len(dd_no_prev),
        },
    }
    return out


def main() -> None:
    names = sys.argv[1:] or ["dense_100_145", "dense_40_100", "sparse_40_100"]
    out = {}
    for name in names:
        path = CACHES[name]
        shadow = load_shadow_tables(name)
        out[name] = reconcile(name, path, shadow)
        r = out[name]
        print(f"== {name} ({r['seg_note']}) frames={r['n_frames']}")
        print(f"   DD  absorbed={r['dd']['absorbed_rows']} river={r['dd']['river_rows']} "
              f"river_unknown={r['dd']['river_unknown_rows']} no_prev={r['dd']['no_prev_evidence_rows']} "
              f"fp_rate(old)={r['dd']['from_player_filled_old_denom_rate']}")
        print(f"   SH  discard={r['qwen_shadow']['discard_rows']} unknown={r['qwen_shadow']['unknown_rows']} "
              f"meld={r['qwen_shadow']['meld_rows']}")
        c = r["checks"]
        print(f"   ①absorbed==meld: {c['absorbed_vs_meld']['dd']} vs {c['absorbed_vs_meld']['shadow']} "
              f"→ {'PASS' if c['absorbed_vs_meld']['equal'] else 'DIFF'}")
        print(f"   ②守恒 DD {c['total_conservation']['dd']} vs SH {c['total_conservation']['shadow']} "
              f"→ Δ={c['total_conservation']['dd'] - c['total_conservation']['shadow']}")
        print(f"   ③粒度残差 DD {c['granularity_residual']['dd_owner_unresolved']} ≥ SH "
              f"{c['granularity_residual']['shadow_unknown_sum']} "
              f"→ {'PASS' if c['granularity_residual']['dd_owner_unresolved'] >= c['granularity_residual']['shadow_unknown_sum'] else 'VIOLATION'}")
        print(f"   ④暗杠误标多记(单独计数): {c['an_gang_extra_rows_single_counted']}")
    dst = HERE / "reconcile_1720.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("落盘:", dst)


if __name__ == "__main__":
    main()
