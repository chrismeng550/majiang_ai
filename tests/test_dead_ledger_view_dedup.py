# -*- coding: utf-8 -*-
"""视图层极近位置去重（MAHJONG_DEDUP_POSITION_PX / dedup_near_history_rows）单测。"""
from __future__ import annotations

from mahjong.dead_ledger import dedup_near_history_rows


def _row(tid, tile, x, y, share=0.9, hits=5, user=False):
    return {"track_id": tid, "tile": tile, "box": [x - 45, y - 30, x + 45, y + 30],
            "share": share, "hits": hits, "user": user, "user_fixed": user,
            "track_state": "stable", "seq": tid}


def test_dedup_merges_only_ultra_close_boxes_and_keeps_stronger():
    rows = [
        _row(1, "西风", 900, 400, share=0.5, hits=2),
        _row(2, "西风", 912, 408, share=0.95, hits=8),
        _row(3, "北风", 1010, 400, share=0.9, hits=6),
    ]
    out = dedup_near_history_rows(rows, dedup_px=25.0)
    assert [r["track_id"] for r in out] == [2, 3]
    assert len(rows) == 3 and rows[0]["track_id"] == 1


def test_dedup_preserves_relative_order_and_disabled_at_zero():
    rows = [_row(1, "西风", 900, 400), _row(2, "发财", 912, 408), _row(3, "北风", 1200, 400)]
    out = dedup_near_history_rows(rows, dedup_px=25.0)
    assert len(out) == 2 and out[0]["track_id"] == 1 and out[1]["track_id"] == 3
    off = dedup_near_history_rows(rows, dedup_px=0.0)
    assert len(off) == 3


def test_user_row_kept_and_misses_demoted():
    rows = [_row(1, "西风", 900, 400, user=True), _row(2, "发财", 905, 405)]
    out = dedup_near_history_rows(rows, dedup_px=25.0)
    assert len(out) == 1 and out[0]["track_id"] == 1

    r_miss = _row(1, "西风", 900, 400, share=0.99)
    r_miss["misses"] = 3
    r_cur = _row(2, "发财", 910, 405, share=0.6)
    out2 = dedup_near_history_rows([r_miss, r_cur], dedup_px=25.0)
    assert [r["track_id"] for r in out2] == [2]
