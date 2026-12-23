# -*- coding: utf-8 -*-
"""eval_generalization 泛化 harness 单元测试（只新增）。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))
_spec = importlib.util.spec_from_file_location(
    "eval_generalization", ROOT / "outputs" / "pkg_live" / "eval_generalization.py")
eg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eg)


def _row(tile, cx, cy, conf=0.9, det_tile=None):
    return {"tile": tile, "conf": conf, "det_tile": det_tile or tile, "det_conf": conf,
            "box": [cx - 45, cy - 35, cx + 45, cy + 35], "cls_conf": conf,
            "class_top3": [{"tile": tile, "p": conf}], "quality": 1.0}


def _item(t, rows=None, hand=None):
    return {"t": t, "rows": rows or [], "hand": hand or [], "motion": None}


def test_empty_and_missing_fields_safe():
    assert eg.check_hard_constraints([])["status"] == "PASS"
    assert eg.subset_cache([], 0.5) == []
    r = eg.decompose_errors([], {}, (0.0, 10.0))
    assert r["gt_total"] == 0 and r["all_correct_rate"] == 0.0
    assert eg.check_hard_constraints([{"tile": "北风"}])["status"] == "PASS"


def test_hard_constraint_catches_five_same_tile():
    hist = [{"seq": i, "first_t": float(i), "tile": "北风",
             "box": [i * 100, 0, i * 100 + 90, 100]} for i in range(1, 6)]
    r = eg.check_hard_constraints(hist, ["5筒"], [])
    assert r["over4_tiles"] == {"北风": 5}
    assert r["over4_rows"] == 1
    assert r["status"] == "FAIL"


def test_same_cache_twice_identical():
    items = [_item(1.0, [_row("北风", 500, 400)]),
             _item(1.3, [_row("北风", 500, 400)]),
             _item(1.6, [_row("北风", 500, 400)])]
    gt = {1000: [{"t_ms": 1000, "zone": "中间出牌区", "tile": "北风", "cx": 500, "cy": 400}]}
    a = eg.run_eval(items, gt, (0.0, 10.0))
    b = eg.run_eval(items, gt, (0.0, 10.0))
    assert a == b
    assert a["gt_total"] == 1 and a["correct"] == 1


def test_segment_cropping():
    items = [_item(10.0, [_row("北风", 500, 400)]), _item(100.0, [_row("西风", 500, 400)])]
    gt = {10000: [{"t_ms": 10000, "zone": "中间出牌区", "tile": "北风", "cx": 500, "cy": 400}],
          100000: [{"t_ms": 100000, "zone": "中间出牌区", "tile": "西风", "cx": 500, "cy": 400}]}
    a = eg.run_eval(items, gt, (0.0, 20.0))
    b = eg.run_eval(items, gt, (90.0, 110.0))
    assert a["gt_total"] == 1 and b["gt_total"] == 1
    assert a["correct"] == 1 and b["correct"] == 1


def test_no_labels_only_hard_constraints():
    legal_hand = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]
    items = [_item(1.0, [], legal_hand)]
    r = eg.run_eval(items, {}, (0.0, 10.0))
    assert r["gt_total"] == 0 and r["hard_constraints"]["status"] == "PASS"
    items_bad = [_item(1.0, [], ["1筒"] * 13)]
    assert eg.run_eval(items_bad, {}, (0.0, 10.0))["hard_constraints"]["status"] == "FAIL"


def test_subset_cache_steps():
    items = [_item(round(40.0 + 0.3 * i, 3)) for i in range(10)]
    assert len(eg.subset_cache(items, 0.3)) == 10
    assert len(eg.subset_cache(items, 0.6)) == 5
    assert len(eg.subset_cache(items, 0.9)) == 4
