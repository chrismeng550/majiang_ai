# -*- coding: utf-8 -*-
"""mahjong.fp_filter_cand.apply_fp_filter 单元测试（纯函数，不加载模型）。"""
from __future__ import annotations

import copy

from mahjong.fp_filter_cand import apply_fp_filter


def _row(tid, tile="5筒", box=None, **kw):
    if box is None:
        box = (100 + (int(tid) - 1) * 200, 100, 160 + (int(tid) - 1) * 200, 180)
    r = {
        "track_id": tid,
        "tile": tile,
        "box": list(box),
        "track_state": "stable",
        "confirmed": True,
        "settled": True,
        "share": 0.9,
        "conf": 0.9,
        "det_conf": 0.92,
        "class_conf": 0.9,
        "det_tile": tile,
        "hits": 8,
        "first_t": 10.0,
        "misses": 0,
        "source": "auto",
        "seq": tid,
    }
    r.update(kw)
    return r


class _Tr:
    def __init__(self, track_id, misses, last_t):
        self.track_id = track_id
        self.misses = misses
        self.last_t = last_t


def test_pure_function_no_input_mutation_and_copies():
    rows = [_row(1), _row(2, tile="3万", misses=5)]
    snap = copy.deepcopy(rows)
    out = apply_fp_filter(rows, max_misses_visible=1)
    assert rows == snap
    assert len(out) == 1
    assert out[0] is not rows[0]


def test_master_switch_off_returns_everything():
    rows = [
        _row(1, track_state="unknown", misses=20, low_conf_pair=None),
        _row(2, share=0.1, det_conf=0.1, class_conf=0.1),
        _row(3, box=(105, 100, 165, 180)),
    ]
    snap = copy.deepcopy(rows)
    out = apply_fp_filter(rows, hide_unstable=False)
    assert out == snap
    assert rows == snap
    assert all(out[i] is not rows[i] for i in range(len(rows)))


def test_default_recommended_rules_active():
    rows = [
        _row(1, track_state="confirmed", settled=False, det_conf=0.5, class_conf=0.5),
        _row(2, conflict=True, det_tile="9筒", tile="5筒"),
        _row(3, tile="7万"),
    ]
    out = apply_fp_filter(rows)
    assert [r["track_id"] for r in out] == [3]
    # 回退后三条全部保留
    assert len(apply_fp_filter(rows, hide_unstable=False)) == 3


def test_max_misses_via_tracks_objects_and_mapping():
    trs = [_Tr(1, 0, 99.0), _Tr(2, 2, 99.0), _Tr(3, 4, 99.0)]
    rows_in = [{k: v for k, v in _row(i).items() if k != "misses"} for i in (1, 2, 3)]
    out = apply_fp_filter(rows_in, max_misses_visible=2, tracks=trs)
    assert [r["track_id"] for r in out] == [1, 2]
    out2 = apply_fp_filter(rows_in, max_misses_visible=2, tracks={t.track_id: t for t in trs})
    assert [r["track_id"] for r in out2] == [1, 2]


def test_max_unseen_s_and_min_age_s():
    rows = [_row(1, first_t=98.0), _row(2, first_t=99.8)]
    rows = [{k: v for k, v in r.items() if k != "misses"} for r in rows]
    trs = [_Tr(1, 0, 99.7), _Tr(2, 0, 99.95)]
    out = apply_fp_filter(rows, max_unseen_s=0.5, min_age_s=1.0, now_t=100.0, tracks=trs)
    assert [r["track_id"] for r in out] == [1]
    assert len(apply_fp_filter(rows, max_unseen_s=0.5, min_age_s=1.0, tracks=trs)) == 2


def test_low_conf_pair_scopes_and_user_exempt():
    rows = [
        _row(1, det_conf=0.5, class_conf=0.5, settled=False, track_state="confirmed"),
        _row(2, det_conf=0.5, class_conf=0.5, settled=True, track_state="stable"),
        _row(3, det_conf=0.5, class_conf=0.5, settled=True, track_state="confirmed"),
        _row(4, det_conf=0.5, class_conf=0.5, settled=False, user=True),
        _row(5, det_conf=0.9, class_conf=0.9),
    ]
    out_uns = apply_fp_filter(rows, low_conf_pair=(0.8, 0.7), low_conf_scope="unsettled")
    assert [r["track_id"] for r in out_uns] == [2, 3, 4, 5]
    out_ns = apply_fp_filter(rows, low_conf_pair=(0.8, 0.7), low_conf_scope="not_stable")
    assert [r["track_id"] for r in out_ns] == [2, 4, 5]
    out_all = apply_fp_filter(rows, low_conf_pair=(0.8, 0.7), low_conf_scope="always")
    assert [r["track_id"] for r in out_all] == [4, 5]


def test_conflict_mismatch_and_source_max_misses():
    rows = [
        _row(1, conflict=True, det_tile="3万", tile="5筒"),
        _row(2, conflict=True, det_tile="5筒", tile="5筒"),
        _row(3, source="refresh", misses=1),
        _row(4, source="refresh", misses=0),
    ]
    out = apply_fp_filter(rows, hide_conflict_mismatch=True, source_max_misses={"refresh": 0})
    assert [r["track_id"] for r in out] == [2, 4]


def test_share_conf_hits_states_unsettled_and_user_exempt():
    rows = [
        _row(1, share=0.3),
        _row(2, conf=0.4),
        _row(3, hits=1),
        _row(4, track_state="collision"),
        _row(5, track_state="confirmed", settled=False),
        _row(6, share=0.2, user=True),
        _row(7, track_state="stable"),
        _row(8, source="refresh", tile="9万"),
    ]
    out = apply_fp_filter(
        rows, low_conf_pair=None, dedup_px=0.0,
        min_share=0.5, min_conf=0.5, min_hits=3,
        hide_states=("collision",), hide_sources=("refresh",), hide_unsettled=True, now_t=100.0,
    )
    assert [r["track_id"] for r in out] == [6, 7]


def test_dedup_priorities_and_relative_order():
    rows = [
        _row(1, tile="1筒", box=(100, 100, 160, 180), share=0.6, seq=1),
        _row(2, tile="2筒", box=(105, 102, 165, 182), share=0.9, seq=2),
        _row(3, tile="5万", box=(400, 100, 460, 180), seq=3),
        _row(4, tile="1筒", box=(300, 100, 360, 180), seq=4),
        _row(5, tile="1筒", box=(305, 102, 365, 182), seq=5),
    ]
    # default 优先级：share 高者留 -> 留 2 与 4（4 share 同但 seq 小）
    out_def = apply_fp_filter(rows, low_conf_pair=None, dedup_px=30.0, dedup_priority="default")
    assert [r["track_id"] for r in out_def] == [2, 3, 4]
    # stable_old：二者均 stable 时 seq 小者留 -> 留 1 与 4
    out_old = apply_fp_filter(rows, low_conf_pair=None, dedup_px=30.0, dedup_priority="stable_old")
    assert [r["track_id"] for r in out_old] == [1, 3, 4]
    out_same = apply_fp_filter(rows, low_conf_pair=None, same_tile_dedup_px=30.0, dedup_px=0.0, dedup_priority="default")
    assert [r["track_id"] for r in out_same] == [1, 2, 3, 4]
    out_iou = apply_fp_filter(rows, low_conf_pair=None, dedup_iou=0.7, dedup_px=0.0, dedup_priority="default")
    assert [r["track_id"] for r in out_iou] == [2, 3, 4]
