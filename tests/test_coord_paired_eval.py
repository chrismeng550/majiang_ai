# -*- coding: utf-8 -*-
"""COORD_paired_eval 纯合成单测（不读 pkl / 不读 GT 文件 / 不跑模型）。"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))

import COORD_paired_eval as CE  # noqa: E402


def _box(cx, cy, w=60, h=30):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def _gt(tg, pts):
    # 放在牌河区域（非副露带）：中部 x 700~1200, y 300~450
    return {float(tg): [{"tile": t, "cx": x, "cy": y} for (t, x, y) in pts]}


def test_filter_rows_preserve_fields_keeps_extra_fields_and_filters_official():
    rows = [
        {"tile": "北风", "box": _box(800, 350), "cls_tile": "北风", "table_track_id": 7},
        {"tile": "?", "box": _box(850, 350), "cls_tile": "发财"},
        {"tile": "", "box": _box(860, 350)},
        {"tile": "发财", "box": [10, 10, 40, 40]},  # 非标准框但仍需看副露带测试
    ]
    out = CE.filter_rows_preserve_fields(rows)
    assert len(out) == 2 or all(r["tile"] not in ("", "?") for r in out)
    assert out[0]["cls_tile"] == "北风" and out[0]["table_track_id"] == 7

    # 与官方 L.filter_output_rows 同谓词对照（数量与 tile/box 一致）
    import dead_ledger_eval_lib as L
    ref = L.filter_output_rows(rows)
    assert [(r["tile"], r["box"]) for r in out] == [(r["tile"], r["box"]) for r in ref]


def test_exact_equivalence_with_official_eval_frames(monkeypatch):
    import dead_ledger_eval_lib as L

    # 合成 3 个 GT 快照，构造连续帧序列（含正确、错名、多余 FP、漏检）
    gt_map = {}
    for k, tg in enumerate((65.0, 66.0, 67.0)):
        gt_map[tg] = [
            {"tile": "北风", "cx": 800.0 + 5 * k, "cy": 350.0},
            {"tile": "发财", "cx": 880.0, "cy": 360.0},
            {"tile": "3筒", "cx": 960.0, "cy": 370.0},
        ]
    monkeypatch.setattr(L, "gt_snapshots", lambda: gt_map)
    # L.eval_frames 内部 TOL_S/MATCH_PX 常量
    frames = [
        (64.8, [{"tile": "北风", "box": _box(802, 350)}, {"tile": "西风", "box": _box(880, 360)}, {"tile": "红中", "box": _box(1100, 350)}]),
        (65.6, [{"tile": "北风", "box": _box(803, 350)}, {"tile": "发财", "box": _box(881, 360)}, {"tile": "3筒", "box": _box(960, 370)}]),
        (67.1, [{"tile": "北风", "box": _box(805, 350)}, {"tile": "3筒", "box": _box(960, 370)}]),
    ]
    ref = L.eval_frames(frames, (60.0, 100.0))
    ours = CE.eval_on_gt_subset(frames, gt_map, None, seg=(60.0, 100.0), tol_s=L.TOL_S, match_px=L.MATCH_PX)
    for k in ("snap_times", "gt_rows", "pred_rows", "pos_matched", "correct", "precision", "recall", "pos_recall", "top1"):
        assert ours[k] == ref[k], f"{k}: {ours[k]} != {ref[k]}"
    for k in ("removed_events", "renamed_at_pos_events", "order_inversions", "transitions"):
        assert ours["churn"][k] == ref["churn"][k]


def test_common_gt_times_and_compare_arms_prevent_snapshot_denominator_bias():
    # 构造 5 个 GT 快照：前 2 个容易全对，后 3 个难全错（输出错误牌名）
    gt_map = {}
    for tg in (65.0, 66.0, 67.0, 68.0, 69.0):
        gt_map[tg] = [{"tile": "北风", "cx": 800.0, "cy": 350.0}]
    # baseline 在全部 5 个快照附近都有帧：2 对 3 错 -> R=0.4
    base_frames = [
        (tg, [{"tile": ("北风" if tg < 67 else "西风"), "box": _box(800, 350)}])
        for tg in (65.0, 66.0, 67.0, 68.0, 69.0)
    ]
    # candidate 只在容易的前 2 个快照附近出结果 -> 非配对口径 R=1.0 是假高分
    cand_frames = [
        (65.0, [{"tile": "北风", "box": _box(800, 350)}]),
        (66.0, [{"tile": "北风", "box": _box(800, 350)}]),
    ]
    comp = CE.compare_arms(base_frames, cand_frames, gt_map=gt_map, seg=(60, 100), tol_s=0.45)
    assert comp["n_common_snaps"] == 2
    assert comp["unpaired_reference_only"]["candidate"]["m45"]["R"] == 1.0  # 非配对参考看着 100%
    assert comp["paired"]["raw_gt"]["m45"]["baseline"]["R"] == 1.0  # 配对后同分母两者都是 2/2
    assert comp["paired"]["raw_gt"]["m45"]["delta"]["dR_pp"] == 0.0

    # 再测：候选在共同快照上真的多答对
    cand2 = [
        (65.0, [{"tile": "西风", "box": _box(800, 350)}]),
        (66.0, [{"tile": "北风", "box": _box(800, 350)}]),
        (67.0, [{"tile": "北风", "box": _box(800, 350)}]),
        (68.0, [{"tile": "北风", "box": _box(800, 350)}]),
        (69.0, [{"tile": "北风", "box": _box(800, 350)}]),
    ]
    comp2 = CE.compare_arms(base_frames, cand2, gt_map=gt_map, seg=(60, 100), tol_s=0.45)
    assert comp2["n_common_snaps"] == 5
    assert comp2["paired"]["raw_gt"]["m45"]["delta"]["dR_pp"] == pytest.approx(40.0)


def test_dedup_gt_map_merges_same_tile_only_and_never_mixes_different_tiles():
    gm = {
        65.0: [
            {"tile": "北风", "cx": 800.0, "cy": 350.0},
            {"tile": "北风", "cx": 805.0, "cy": 353.0},   # 距 ~5.8px 同牌重标 -> 合并
            {"tile": "发财", "cx": 840.0, "cy": 350.0},   # 距 ~35px 不同牌 -> 不合并
        ]
    }
    dm, info = CE.dedup_gt_map(gm, cluster_px=25.0)
    assert len(dm[65.0]) == 2
    assert info["gt_points_before"] == 3 and info["gt_points_after"] == 2
    assert info["mixed_tile_clusters_kept_separate"] == 0
    assert {x["tile"] for x in dm[65.0]} == {"北风", "发财"}
