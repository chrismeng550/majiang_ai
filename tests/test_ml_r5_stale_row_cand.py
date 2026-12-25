# -*- coding: utf-8 -*-
"""ML R5 任务 A 单测：陈旧框（漏检期）视图修正候选。全部纯 dict，不加载 ONNX、不碰 memory。"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.ml_r5_stale_row_cand import adjust_stale_history_rows, track_view_info  # noqa: E402


def trk(tid, misses=0, settled=None, box=None, last_t=1.0, first_t=0.5, hits=3, **kw):
    d = {"track_id": tid, "misses": misses, "hits": hits, "settled_box": settled,
         "settled": bool(settled), "box": box or [760, 372, 848, 428], "last_t": last_t,
         "first_t": first_t, "state": "active", "user_fixed": False, "claimed": False,
         "hidden": False, "moved": False}
    d.update(kw)
    return d


def vrow(tile, box, tid):
    return {"tile": tile, "box": list(box), "track_id": tid}


def test_enabled_false_is_shallow_passthrough():
    rows = [vrow("西风", [760, 372, 848, 428], 5)]
    out = adjust_stale_history_rows(rows, [trk(5, misses=9, settled=[100, 100, 188, 156])], enabled=False)
    assert out == rows and out[0] is not rows[0]


def test_observed_row_is_not_touched():
    rows = [vrow("西风", [760, 372, 848, 428], 5)]
    out = adjust_stale_history_rows(rows, [trk(5, misses=0, settled=[100, 100, 188, 156])])
    assert out[0]["box"] == [760, 372, 848, 428] and "box_source" not in out[0]


def test_stale_row_falls_back_to_settled_box():
    rows = [vrow("西风", [760, 372, 848, 428], 5)]
    out = adjust_stale_history_rows(rows, [trk(5, misses=2, settled=[700, 300, 788, 356])])
    assert out[0]["box"] == [700.0, 300.0, 788.0, 356.0]
    assert out[0]["box_source"] == "settled_fallback"
    assert out[0]["tile"] == "西风"            # 只改位置，绝不改牌名


def test_small_shift_is_not_rewritten():
    rows = [vrow("西风", [760, 372, 848, 428], 5)]
    near = [762, 374, 850, 430]                 # 中心只挪 2px，远小于 0.35 张牌
    out = adjust_stale_history_rows(rows, [trk(5, misses=2, settled=near)])
    assert out[0]["box"] == [760, 372, 848, 428] and "box_source" not in out[0]


def test_fallback_can_be_disabled():
    rows = [vrow("西风", [760, 372, 848, 428], 5)]
    out = adjust_stale_history_rows(rows, [trk(5, misses=2, settled=[700, 300, 788, 356])],
                                    fallback_settled=False)
    assert out[0]["box"] == [760, 372, 848, 428]


def test_hide_after_misses_drops_stale_row():
    rows = [vrow("西风", [760, 372, 848, 428], 5), vrow("红中", [300, 300, 388, 356], 6)]
    infos = [trk(5, misses=4, settled=[700, 300, 788, 356]), trk(6, misses=1)]
    out = adjust_stale_history_rows(rows, infos, hide_after_misses=3)
    assert [r["track_id"] for r in out] == [6]           # 漏检 4 帧的被隐藏


def test_max_unseen_s_drops_long_unseen_row():
    rows = [vrow("西风", [760, 372, 848, 428], 5)]
    out = adjust_stale_history_rows(rows, [trk(5, misses=2, last_t=1.0, settled=[700, 300, 788, 356])],
                                    now_t=4.0, max_unseen_s=2.0)
    assert out == []
    out2 = adjust_stale_history_rows(rows, [trk(5, misses=2, last_t=3.5, settled=[700, 300, 788, 356])],
                                     now_t=4.0, max_unseen_s=2.0)
    assert len(out2) == 1                                 # 刚漏检仍保留（只回退位置）


def test_user_rows_are_never_moved_or_hidden():
    rows = [vrow("西风", [760, 372, 848, 428], 5) | {"user": True}]
    out = adjust_stale_history_rows(rows, [trk(5, misses=9, user_fixed=True, settled=[700, 300, 788, 356])],
                                    hide_after_misses=3)
    assert len(out) == 1 and out[0]["box"] == [760, 372, 848, 428]


def test_missing_track_info_keeps_row_as_is():
    rows = [vrow("西风", [760, 372, 848, 428], 77)]
    out = adjust_stale_history_rows(rows, [trk(5, misses=9)], hide_after_misses=3)
    assert len(out) == 1 and out[0]["box"] == [760, 372, 848, 428]


def test_map_form_of_track_info_is_supported():
    rows = [vrow("西风", [760, 372, 848, 428], 5)]
    out = adjust_stale_history_rows(rows, {5: trk(5, misses=2, settled=[700, 300, 788, 356])})
    assert out[0]["box_source"] == "settled_fallback"


def test_track_view_info_extracts_fields_from_object():
    class Fake:
        track_id, misses, hits = 9, 3, 7
        settled_box, settled, box = [1, 2, 3, 4], True, [5, 6, 7, 8]
        last_t, first_t, state = 12.5, 3.0, "active"
        user_fixed, claimed, hidden, moved = False, False, False, True

    info = track_view_info(Fake())
    assert info["track_id"] == 9 and info["misses"] == 3 and info["settled_box"] == [1, 2, 3, 4]
    assert info["last_t"] == 12.5 and info["moved"] is True


def test_inputs_are_not_mutated():
    rows = [vrow("西风", [760, 372, 848, 428], 5)]
    snap = dict(rows[0])
    adjust_stale_history_rows(rows, [trk(5, misses=3, settled=[700, 300, 788, 356])], hide_after_misses=2)
    assert rows[0] == snap
