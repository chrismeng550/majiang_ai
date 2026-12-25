# -*- coding: utf-8 -*-
"""模型 B：plan_known_boxes 纯函数计划生成器单测（不加载模型、不读缓存）。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_MOD_PATH = ROOT / "outputs" / "pkg_live" / "b_known_boxes_eval.py"
_spec = importlib.util.spec_from_file_location("b_known_boxes_eval", _MOD_PATH)
bkb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bkb)


def _row(tid=1, label="东风", box=(100, 100, 180, 150), **kw):
    d = {
        "track_id": tid, "label": label, "box": list(box),
        "hits": 8, "confirmed": True, "state": "active", "misses": 0,
        "moving": False, "det_tile": "东风", "refresh_tile": "", "conflict": False,
        "agree_streak": 5,
    }
    d.update(kw)
    return d


def test_baseline_unchanged_when_extra_stable_false():
    base = [[100, 100, 180, 150]]
    out = bkb.plan_known_boxes([_row(tid=2, box=(300, 100, 380, 150))], base, extra_stable=False)
    assert out == base and out is not base


def test_extra_stable_appends_only_eligible_tracks():
    base = [[100, 100, 180, 150]]
    rows = [
        _row(tid=1),  # 已在 base 中，不重复追加
        _row(tid=2, box=(300, 100, 380, 150)),  # 合格新增
        _row(tid=3, label=None, box=(400, 100, 480, 150)),  # 未锁名
        _row(tid=4, hits=3, box=(500, 100, 580, 150)),  # hits 不足
        _row(tid=5, confirmed=False, box=(600, 100, 680, 150)),  # 未确认
        _row(tid=6, state="occluded", misses=1, box=(700, 100, 780, 150)),  # 非 active
        _row(tid=7, moving=True, box=(800, 100, 880, 150)),  # moving
        _row(tid=8, det_tile="南风", box=(900, 100, 980, 150)),  # det 与锁定 label 冲突
        _row(tid=9, refresh_tile="西风", box=(1000, 100, 1080, 150)),  # 正在刷新证据累积
        _row(tid=10, agree_streak=2, box=(1100, 100, 1180, 150)),  # agree_streak 不足 3
        _row(tid=11, box=(1200, 100, 1280, 150)),  # 合格新增
        _row(tid=12, state="active", misses=0, claimed=True, box=(1300, 100, 1380, 150)),  # claimed 排除
    ]
    # 修正 tid=1 框与 base 一致
    boxes, det = bkb.plan_known_boxes(rows, base, extra_stable=True, return_details=True)
    assert det["extra_track_ids"] == [2, 11]
    assert len(boxes) == 1 + 2


def test_recheck_exclusion_respected():
    recheck = [2]
    rows = [_row(tid=1), _row(tid=2, box=(300, 100, 380, 150))]
    base = [[100, 100, 180, 150]]
    out_rg = bkb.plan_known_boxes(
        rows, base, extra_stable=True, exclude_ids=recheck, respect_recheck=True
    )
    assert len(out_rg) == 1
    out_norg = bkb.plan_known_boxes(
        rows, base, extra_stable=True, exclude_ids=recheck, respect_recheck=False
    )
    assert len(out_norg) == 2


def test_motion_warp_applied_and_none_safe():
    # 平移 +10 x 的仿射矩阵
    m = [[1.0, 0.0, 10.0], [0.0, 1.0, 0.0]]
    out = bkb.plan_known_boxes(
        [_row(tid=2, box=(300, 100, 380, 150))], [], extra_stable=True, motion=m
    )
    assert out == [[310.0, 100.0, 390.0, 150.0]]
    # motion=None 直接用原框
    out2 = bkb.plan_known_boxes([_row(tid=2, box=(300, 100, 380, 150))], [], extra_stable=True)
    assert out2 == [[300.0, 100.0, 380.0, 150.0]]


def test_max_extra_deterministic_order():
    rows = [
        _row(tid=3, agree_streak=4, box=(300, 0, 380, 50)),
        _row(tid=1, agree_streak=6, box=(500, 0, 580, 50)),
        _row(tid=2, agree_streak=6, box=(700, 0, 780, 50)),
    ]
    _, det = bkb.plan_known_boxes(
        rows, [], extra_stable=True, max_extra=2, return_details=True
    )
    assert det["extra_track_ids"] == [1, 2]


def test_update_agree_streaks_pure():
    prev = {1: 2}
    tracks = [
        {"track_id": 1, "label": "东风", "det_tile": "东风", "misses": 0},
        {"track_id": 2, "label": "南风", "det_tile": "西风", "misses": 0},
    ]
    nxt = bkb.update_agree_streaks(prev, tracks)
    assert nxt == {1: 3, 2: 0}
    assert prev == {1: 2}  # 不修改入参


def test_skipped_row_replaces_label_and_strips_cls():
    src = {
        "tile": "发财", "conf": 0.91, "det_tile": "西风", "det_conf": 0.6,
        "cls_tile": "发财", "cls_conf": 0.91, "class_top3": [{"tile": "发财"}], "cls_source": "cls_vote",
    }
    out = bkb.skipped_row_with_label(src, "红中")
    assert out["tile"] == "红中" and out["cls_skipped"] is True
    assert "cls_tile" not in out and "cls_conf" not in out and "class_top3" not in out
    # 不传 locked_label 时回退 det_tile
    out2 = bkb.skipped_row_with_label(src, None)
    assert out2["tile"] == "西风"
    assert src["tile"] == "发财" and src.get("cls_tile") == "发财"  # 原字典不被改动


def test_count_cluster_cls_matches_production_rule():
    # 两个重叠且同 det_tile 的重复框只算 1 个代表框；第三个远的是独立框
    rows = [
        {"box": [100, 100, 200, 160], "det_tile": "东风", "tile": "东风", "conf": 0.6, "det_conf": 0.9},
        {"box": [104, 102, 204, 162], "det_tile": "东风", "tile": "东风", "conf": 0.95, "det_conf": 0.4},
        {"box": [500, 500, 600, 560], "det_tile": "南风", "tile": "南风", "conf": 0.8, "det_conf": 0.8},
    ]
    # 按 det_conf 排序代表框是第一个（det_conf=0.9）；若按 post-cls conf 排会选第二个，数量仍都是 2
    assert bkb.count_cluster_cls(rows) == 2
    assert bkb.count_cluster_cls([]) == 0


def test_pure_box_in_known_matches_production_helper():
    from mahjong.vision_auto import _box_in_known
    known = [[100, 100, 200, 200]]
    for b in ([102, 101, 202, 201], [130, 130, 180, 180], [500, 500, 560, 560], [145, 145, 255, 255]):
        assert bkb._box_in_known_pure(b, known) == _box_in_known(b, known)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
