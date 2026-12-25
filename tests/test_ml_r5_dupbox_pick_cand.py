# -*- coding: utf-8 -*-
"""ML R5 任务 B 单测：同位置多框/碎片框「进关联前择一」候选。纯 dict，不加载 ONNX。"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.ml_r5_dupbox_pick_cand import cluster_stats, iou, pick_representative_dets  # noqa: E402


def d(tile, cls_tile, cls_conf, box, conf=0.9):
    return {"tile": tile, "cls_tile": cls_tile, "cls_conf": cls_conf, "conf": conf, "box": list(box)}


SAME = [400, 380, 488, 436]              # 中心 (444, 408)
SAME_OVERLAP = [410, 385, 498, 441]      # 与上框 IoU 很高、中心距 ~8px（碎片框）
ADJACENT = [496, 380, 584, 436]          # 中心 (540,408)，距第一框 96px ≈ 1.09 张牌（相邻真牌）
FAR = [900, 380, 988, 436]


def test_enabled_false_returns_copy_and_no_merge():
    rows = [d("西风", "3筒", 0.99, SAME), d("西风", "西风", 0.98, SAME_OVERLAP)]
    kept, away = pick_representative_dets(rows, enabled=False)
    assert len(kept) == 2 and away == []
    assert kept[0] is not rows[0]


def test_overlapping_duplicate_boxes_are_merged_keeping_strong_cls():
    rows = [d("西风", "西风", 0.60, SAME), d("西风", "3筒", 0.99, SAME_OVERLAP)]
    kept, away = pick_representative_dets(rows, tile_w=88.0)
    assert len(kept) == 1 and len(away) == 1
    assert kept[0]["cls_tile"] == "3筒" and kept[0]["cls_conf"] == 0.99   # 取更强分类证据
    assert kept[0]["merged_n"] == 2


def test_adjacent_real_tiles_are_not_merged():
    rows = [d("3筒", "3筒", 0.99, SAME), d("西风", "西风", 0.98, ADJACENT)]
    kept, away = pick_representative_dets(rows, tile_w=88.0, merge_max_center_tiles=0.5)
    assert len(kept) == 2 and away == []          # 中心距 1.09 张牌 → 两张牌，绝不合并


def test_too_loose_center_threshold_would_merge_adjacent_safety_check():
    rows = [d("3筒", "3筒", 0.99, SAME), d("西风", "西风", 0.98, ADJACENT)]
    kept, away = pick_representative_dets(rows, tile_w=88.0, merge_max_center_tiles=1.2, iou_thresh=0.99)
    assert len(kept) == 2                          # IoU 门槛极高时也不该被距离误并（IoU<0.35*阈值）


def test_same_tile_only_avoids_cross_name_merge():
    rows = [d("西风", "西风", 0.60, SAME), d("3筒", "3筒", 0.99, SAME_OVERLAP)]
    kept, away = pick_representative_dets(rows, same_tile_only=True)
    assert len(kept) == 2 and away == []
    kept2, away2 = pick_representative_dets(rows, same_tile_only=False)
    assert len(kept2) == 1 and len(away2) == 1


def test_representative_geometry_uses_highest_cls_confidence_row():
    rows = [d("A", "A", 0.40, SAME), d("B", "B", 0.99, SAME_OVERLAP)]
    kept, _ = pick_representative_dets(rows)
    assert kept[0]["box"] == SAME_OVERLAP          # 代表框 = 证据最强的那个框


def test_relative_order_preserved_after_merge():
    rows = [d("A", "A", 0.4, SAME), d("A", "A", 0.4, SAME_OVERLAP), d("Z", "Z", 0.9, FAR)]
    kept, away = pick_representative_dets(rows)
    assert [r["box"] for r in kept] == [SAME, FAR]     # 合并项留在原簇首位，不相干项顺序不变


def test_single_row_and_empty_input_are_safe():
    assert pick_representative_dets([]) == ([], [])
    one = [d("A", "A", 0.5, SAME)]
    kept, away = pick_representative_dets(one)
    assert len(kept) == 1 and away == []


def test_cluster_stats_reports_multi_clusters_and_distances():
    rows = [d("西风", "西风", 0.6, SAME), d("西风", "3筒", 0.99, SAME_OVERLAP), d("红中", "红中", 0.9, FAR)]
    st = cluster_stats(rows, tile_w=88.0)
    assert st["n_rows"] == 3 and st["n_multi_clusters"] == 1 and st["n_merged_away"] == 1
    assert st["cluster_dist_tiles"] and st["cluster_dist_tiles"][0] < 0.5


def test_iou_math_sanity():
    assert abs(iou([0, 0, 10, 10], [0, 0, 10, 10]) - 1.0) < 1e-9
    assert iou([0, 0, 10, 10], [20, 0, 30, 10]) == 0.0
    assert 0.4 < iou([0, 0, 10, 10], [2, 0, 12, 10]) < 0.7


def test_inputs_not_mutated():
    rows = [d("西风", "西风", 0.6, SAME), d("西风", "3筒", 0.99, SAME_OVERLAP)]
    snap = [dict(r) for r in rows]
    pick_representative_dets(rows)
    assert rows == snap and "merged_tiles" not in rows[0] and "merged_tiles" not in rows[1]
