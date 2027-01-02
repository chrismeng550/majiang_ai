# -*- coding: utf-8 -*-
"""RT 第十五轮：死牌冻结显示表——离线量化跳动对照（缓存段重放，离线预案冻结不启动上屏）。

口径（接口文档 §4 预声明）：
- 跳动 = dead_ledger_eval_lib.eval_frames 的 churn 三分项之和
  （removed_events + renamed_at_pos_events + order_inversions）；
- off = baseline_frames("cache_dyn_40_100_s3.pkl")（生产完整链输出）原样；
- on  = 同 frames 逐帧过 DeadFreezeView.update（1.0x 重放）；
- 判读线：removed 降幅 ≥50% 且 renamed=0 且 order_inversions=0 → 冻结生效方向确认；
- P/R/Top1 仅参考；GT 快照源 labels_v4.jsonl（pkg_annot，与麻将 GT 校对链不同源），
  快照分母小（denom 小样本声明）——数字为离线预案。
- 段：cache_dyn_40_100_s3.pkl（dense 判据段 40–100s）；280–320 留出段封存不碰；
  60–160 整段缓存不存在（DS r15_build_cache_60_100 在途属 DS 线，不混用）。

argparse 防呆：无 --run 只打印判据与配置，不实跑。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))

CACHE = "cache_dyn_40_100_s3.pkl"
SEG = (40.0, 100.0)

CRITERIA = {
    "跳动定义": "eval_frames.churn 三分项和（removed_events + renamed_at_pos_events + order_inversions）",
    "判读线": "on 相对 off: removed 降幅>=50% 且 renamed=0 且 order_inversions=0 → 冻结生效方向确认",
    "参考项": "P/R/Top1 仅参考（真机门禁以跳动对照为准）；快照分母小=denom 小样本，数字为离线预案",
    "段": "cache_dyn_40_100_s3.pkl (40-100s dense 判据段)；280-320 留出段封存不碰；60-160 整段缓存不存在",
}


def run_quant() -> dict:
    import dead_ledger_eval_lib as L
    from mahjong.dead_freeze_view import DeadFreezeView

    # off = baseline_frames（生产完整链输出，行仅 tile/box/track_id 三键）
    frames_off = L.baseline_frames(CACHE)
    frames_off = [(t, rows) for (t, rows) in frames_off if SEG[0] <= t <= SEG[1]]
    off_eval = L.eval_frames(frames_off, SEG)

    # on：重放需带确认标记字段（confirmed/first_t 等），baseline_frames 裁剪成三键会丢——
    # 按其内部同构重放（eval_dynamic_ab.make_memory 同参 + 同过滤链），但保留完整行字段。
    # 尾部再以 baseline 的三键行对齐输出口径（eval_frames 只吃 tile/box）。
    import pickle
    import eval_dynamic_ab as E
    from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
    from mahjong.table_regions import meld_zone_of_box

    items = pickle.loads((Path(ROOT / "outputs" / "pkg_live" / CACHE)).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    dfv = DeadFreezeView(freeze_delay_s=2.0)
    on_frames: list[tuple[float, list[dict]]] = []
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        if not (SEG[0] <= float(t) <= SEG[1]):
            continue
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if L._box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        h = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        h = [r for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
        out = dfv.update(h, float(t))          # 冻结显示表（完整字段行喂入）
        on_frames.append((float(t), out))
    on_eval = L.eval_frames(on_frames, SEG)

    def _churn_sum(ev: dict) -> int:
        ch = ev["churn"]
        return int(ch["removed_events"] + ch["renamed_at_pos_events"] + ch["order_inversions"])

    off_sum, on_sum = _churn_sum(off_eval), _churn_sum(on_eval)
    removed_drop = (1.0 - on_eval["churn"]["removed_events"] / max(1, off_eval["churn"]["removed_events"])) \
        if off_eval["churn"]["removed_events"] else None
    passed = (
        (removed_drop is not None and removed_drop >= 0.5)
        and on_eval["churn"]["renamed_at_pos_events"] == 0
        and on_eval["churn"]["order_inversions"] == 0
    )
    return {
        "cache": CACHE, "seg": SEG, "frames_n": len(on_frames),
        "stats": {"added_n": dfv.added_n, "removed_n": dfv.removed_n,
                  "rejected_n": dfv.rejected_n, "tables_out_n": dfv.tables_out_n},
        "off": {"churn": off_eval["churn"], "churn_sum": off_sum,
                "precision": off_eval["precision"], "recall": off_eval["recall"],
                "top1": off_eval["top1"], "snap_times": off_eval["snap_times"],
                "gt_rows": off_eval["gt_rows"]},
        "on": {"churn": on_eval["churn"], "churn_sum": on_sum,
               "precision": on_eval["precision"], "recall": on_eval["recall"],
               "top1": on_eval["top1"], "snap_times": on_eval["snap_times"],
               "gt_rows": on_eval["gt_rows"]},
        "removed_drop": round(removed_drop, 4) if removed_drop is not None else None,
        "criteria_pass": passed,
        "denom_note": "denom 小样本声明：eval_frames GT 快照分母小（snap_times/gt_rows 见上），"
                      "数字为离线预案非真机首个数；GT 源 labels_v4.jsonl（pkg_annot）"
                      "与麻将 GT 校对链（gt_checked_60-160_gt_v1.json sha16=7e876951792313d2）不同源",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="死牌冻结显示表离线量化（无 --run 只打印判据不实跑）")
    ap.add_argument("--run", action="store_true", help="实际重放缓存段并出数")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "handoff_1710" / "RT" / "r15_dead_freeze_quant.json"))
    args = ap.parse_args()
    print("[r15-freeze] 判据（预声明）：")
    for k, v in CRITERIA.items():
        print(f"  {k}: {v}")
    if not args.run:
        print("[r15-freeze] dry-run（无 --run，不实跑）。实跑加 --run")
        return
    res = run_quant()
    out_p = Path(args.out)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[r15-freeze] 结果落盘 {out_p}")
    print(json.dumps({k: res[k] for k in ("off", "on", "removed_drop", "criteria_pass")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
