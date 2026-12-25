# -*- coding: utf-8 -*-
"""FilteredHistoryLedgerAdapter 死牌视图增量差集与端边 noop 单测。"""
from __future__ import annotations

from mahjong.edge_link.server import BoxWorker, FilteredHistoryLedgerAdapter


class _Mem:
    def __init__(self, rows):
        self.rows = rows
        self.update_calls = 0

    def update(self, *a, **kw):
        self.update_calls += 1

    def history_rows(self):
        return list(self.rows)


def _r(tid, seq, tile, x, y=380, **kw):
    d = {"track_id": tid, "seq": seq, "tile": tile, "box": [x, y, x + 90, y + 60],
         "first_t": float(seq), "t": float(seq), "track_state": "stable", "settled": True,
         "det_conf": 0.95, "class_conf": 0.95, "confirmed": True}
    d.update(kw)
    return d


def test_unchanged_rows_produce_empty_delta():
    m = _Mem([_r(11, 1, "西风", 900)])
    ad = FilteredHistoryLedgerAdapter(m, use_fp_filter=False)
    r1 = ad.update(1.0, [])
    r2 = ad.update(1.3, [])
    assert len(r1["added"]) == 1 and r1["added"][0]["ledger_id"] == 11
    assert r2["added"] == [] and r2["removed_ids"] == [] and r2["updated_ids"] == []
    assert m.update_calls == 0   # external_memory=True 不重复驱动 memory.update
    assert [r["seq"] for r in ad.snapshot()] == [1]


def test_occluded_hide_and_recover_incremental():
    m = _Mem([_r(11, 1, "西风", 900), _r(12, 2, "发财", 1100)])
    ad = FilteredHistoryLedgerAdapter(m, hide_occluded=True, use_fp_filter=False)
    ad.update(1.0, [])
    # 发财短暂进入 occluded → 视图移除（增量 removed_ids 显式通知）
    m.rows = [_r(11, 1, "西风", 900), _r(12, 2, "发财", 1100, track_state="occluded")]
    r2 = ad.update(2.0, [])
    assert r2["removed_ids"] == [12] and r2["added"] == []
    assert [r["ledger_id"] for r in ad.snapshot()] == [11]
    # 重新观测到 → 同一 ledger_id 回来（复用 track_id，不换身份）
    m.rows = [_r(11, 1, "西风", 900), _r(12, 2, "发财", 1100)]
    r3 = ad.update(3.0, [])
    assert r3["removed_ids"] == [] and len(r3["added"]) == 1 and r3["added"][0]["ledger_id"] == 12


def test_external_memory_false_delegates_update():
    m = _Mem([_r(11, 1, "西风", 900)])
    ad = FilteredHistoryLedgerAdapter(m, external_memory=False, use_fp_filter=False)
    ad.update(1.0, [{"tile": "西风", "box": [900, 380, 990, 440]}])
    assert m.update_calls == 1


def test_box_worker_emits_noop_when_ledger_unchanged():
    m = _Mem([_r(11, 1, "西风", 900)])
    ledger = FilteredHistoryLedgerAdapter(m, use_fp_filter=False)

    class _Eng:
        def analyze_frame(self, frame, rules, **kw):
            return {"table": [], "hand": []}

    w = BoxWorker(engine=_Eng(), rules={}, ledger=ledger)
    frame = __import__("numpy").zeros((64, 64, 3), dtype="uint8")
    first = w.process_frame(frame, seq=1, capture_t=1.0, media_t=1.0, force=True)
    second = w.process_frame(frame, seq=2, capture_t=1.3, media_t=1.3, force=True)
    assert first["hud"].get("noop") in (False, None) or len(first["hud"].get("added", [])) == 1
    assert second["hud"].get("noop") is True
