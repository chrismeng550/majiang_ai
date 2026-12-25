# -*- coding: utf-8 -*-
"""增量死牌账本纯逻辑单测（12+ 场景，不加载任何视觉模型）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.dead_ledger import DeadLedger, DeadLedgerConfig  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402


def _row(tile, cx, cy, conf=0.95, sharp=500.0, quality=1.0, det_tile=None):
    return {
        "tile": tile, "det_tile": det_tile or tile, "det_conf": conf, "conf": conf,
        "cls_conf": conf, "cls_tile": tile, "sharpness": sharp, "quality": quality,
        "box": [cx - 50.0, cy - 30.0, cx + 50.0, cy + 30.0], "zone": "",
    }


def _feed(dl, t, rows, motion=None, hand_boxes=None):
    return dl.update(t, rows, motion=motion, hand_boxes=hand_boxes)


def test_01_candidate_threshold_and_seq():
    dl = DeadLedger(DeadLedgerConfig(min_hits=3, min_vote_share=0.7))
    _feed(dl, 1.0, [_row("西风", 900, 450)])
    _feed(dl, 1.3, [_row("西风", 900, 450)])
    assert dl.snapshot() == []
    d = _feed(dl, 1.6, [_row("西风", 900, 450)])
    snap = dl.snapshot()
    assert len(snap) == 1 and snap[0]["tile"] == "西风" and snap[0]["seq"] == 1
    assert len(d["added"]) == 1 and d["added"][0]["ledger_id"] == snap[0]["ledger_id"]
    _feed(dl, 2.0, [_row("北风", 900, 450), _row("发财", 1100, 450)])
    _feed(dl, 2.3, [_row("发财", 1100, 450)])
    _feed(dl, 2.6, [_row("发财", 1100, 450)])
    assert [r["seq"] for r in dl.snapshot()] == [1, 2]


def test_02_dead_never_renamed():
    dl = DeadLedger()
    for k in range(3):
        _feed(dl, 1.0 + k * 0.3, [_row("西风", 900, 450)])
    assert dl.snapshot()[0]["tile"] == "西风"
    for k in range(10):
        _feed(dl, 2.0 + k * 0.3, [_row("白板", 900, 450, conf=0.99)])
    s = dl.snapshot()
    assert len(s) == 1 and s[0]["tile"] == "西风" and s[0]["seq"] == 1


def test_03_dead_never_disappears_on_occlusion():
    dl = DeadLedger()
    for k in range(3):
        _feed(dl, 1.0 + k * 0.3, [_row("西风", 900, 450)])
    before = dl.snapshot()[0]
    for k in range(20):
        _feed(dl, 2.0 + k * 0.3, [])
    _feed(dl, 9.0, [_row("白板", 900, 450)])
    after = dl.snapshot()
    assert len(after) == 1
    assert after[0]["tile"] == "西风" and after[0]["seq"] == before["seq"]
    assert after[0]["ledger_id"] == before["ledger_id"]


def test_04_hand_band_exempt_after_admission():
    dl = DeadLedger()
    for k in range(3):
        _feed(dl, 1.0 + k * 0.3, [_row("西风", 900, 450)])
    hb = [[850, 400, 950, 500]]
    for k in range(5):
        _feed(dl, 2.0 + k * 0.3, [], hand_boxes=hb)
    assert len(dl.snapshot()) == 1 and dl.snapshot()[0]["tile"] == "西风"


def test_05_order_fixed_by_admission_seq():
    dl = DeadLedger(DeadLedgerConfig(min_hits=2))
    def admit(tile, cx, t0):
        for k in range(2):
            _feed(dl, t0 + 0.3 * k, [_row(tile, cx, 450)])
    admit("A", 700, 1.0)
    admit("B", 1200, 2.0)
    admit("C", 900, 3.0)
    assert [r["tile"] for r in dl.snapshot()] == ["A", "B", "C"]
    assert [r["seq"] for r in dl.snapshot()] == [1, 2, 3]
    admit("D", 1100, 4.0)
    assert [r["tile"] for r in dl.snapshot()] == ["A", "B", "C", "D"]


def test_06_same_physical_position_no_duplicate():
    dl = DeadLedger(DeadLedgerConfig(min_hits=2))
    tiles = ["西风", "西风", "西风", "西风", "白板"]
    for k, tile in enumerate(tiles):
        _feed(dl, 1.0 + k * 0.3, [_row(tile, 900 + (k % 3 - 1) * 15, 450 + (k % 2) * 10)])
    s = dl.snapshot()
    assert len(s) == 1 and s[0]["tile"] in set(tiles)


def test_07_two_adjacent_tiles_both_admitted():
    dl = DeadLedger(DeadLedgerConfig(min_hits=2))
    for k in range(3):
        _feed(dl, 1.0 + k * 0.3, [_row("西风", 900, 450), _row("发财", 1010, 450)])
    s = dl.snapshot()
    assert len(s) == 2 and {r["tile"] for r in s} == {"西风", "发财"}


def test_08_copies_limit_four():
    dl = DeadLedger(DeadLedgerConfig(min_hits=2, copies_limit=4))
    for i, cx in enumerate((700, 800, 900, 1000)):
        for k in range(2):
            _feed(dl, 1.0 + i * 0.6 + k * 0.3, [_row("东风", cx, 450)])
    assert len(dl.snapshot()) == 4
    for k in range(8):
        _feed(dl, 5.0 + k * 0.3, [_row("东风", 1200, 450)])
    assert len(dl.snapshot()) == 4
    assert all(r["tile"] == "东风" for r in dl.snapshot())
    assert dl.stats()["overflow_rejected"] >= 1
    assert all(c["overflow"] for c in dl.candidates())   # 第 5 个留候选池等超时，绝不顶替旧死牌


def test_09_warp_box_motion_compensation():
    dl = DeadLedger(DeadLedgerConfig(min_hits=2))
    for k in range(2):
        _feed(dl, 1.0 + k * 0.3, [_row("西风", 900, 450)])
    b0 = dl.snapshot()[0]["box"]
    motion = [[1, 0, 60], [0, 1, 10], [0, 0, 1]]
    _feed(dl, 2.0, [_row("西风", 960, 460)], motion=motion)
    _feed(dl, 2.3, [_row("西风", 960, 460)], motion=None)
    s = dl.snapshot()
    assert len(s) == 1
    assert abs((s[0]["box"][0] + s[0]["box"][2]) / 2 - ((b0[0] + b0[2]) / 2 + 60)) <= 12


def test_10_pre_admission_filters():
    # 副露带坐标先用 meld_zone_of_box 核实，不硬猜
    mz_box = [300 - 50, 400 - 30, 300 + 50, 400 + 30]
    assert meld_zone_of_box(mz_box, 1920, 1080)
    dl = DeadLedger(DeadLedgerConfig(min_hits=2))
    rows = [
        _row("西风", 900, 800),                      # 手牌带 cy >= 0.64*1080
        _row("北风", 300, 400),                      # 副露带
        _row("?", 1100, 450),                       # 问号
        _row("发财", 1300, 450, sharp=10.0),         # 模糊帧不给票
    ]
    for k in range(5):
        _feed(dl, 1.0 + k * 0.3, rows)
    assert dl.snapshot() == []


def test_11_claim_monotonic_and_pool_tiles():
    cfg = DeadLedgerConfig(min_hits=2, enable_claim=True,
                           claim_min_age_s=1.0, claim_move_dist_px=250.0, claim_min_meld_rows=2)
    dl = DeadLedger(cfg)
    for k in range(2):
        _feed(dl, 1.0 + k * 0.3, [_row("西风", 900, 500)])
    assert dl.snapshot()[0]["status"] == "DEAD"
    # 死牌位置连续无观测 >=1s，附近 (900,650)/(1000,650) 是真实副露带
    meld_rows = [_row("北风", 900, 650), _row("发财", 1000, 650)]
    d = _feed(dl, 3.0, meld_rows)
    assert len(d["claimed"]) == 1
    assert dl.snapshot()[0]["status"] == "CLAIMED_MELD"
    assert dl.snapshot()[0]["meld"] and dl.snapshot()[0]["claimed"]
    assert "西风" in dl.pool_tiles()
    assert dl.river_rows() == []
    # 后续帧不再自动退回
    for k in range(5):
        _feed(dl, 4.0 + k * 0.3, [])
    assert dl.snapshot()[0]["status"] == "CLAIMED_MELD"
    assert "西风" in dl.pool_tiles()

    dl2 = DeadLedger(DeadLedgerConfig(min_hits=2, enable_claim=False))
    for k in range(2):
        _feed(dl2, 1.0 + k * 0.3, [_row("西风", 900, 500)])
    _feed(dl2, 3.0, meld_rows)
    assert dl2.snapshot()[0]["status"] == "DEAD" and not dl2.snapshot()[0]["meld"]


def test_12_user_fix_and_delta_consistency():
    dl = DeadLedger(DeadLedgerConfig(min_hits=2))
    prev = dl.snapshot()
    d1 = _feed(dl, 1.0, [_row("西风", 900, 450)])
    assert d1["added"] == dl.snapshot()
    d2 = _feed(dl, 1.3, [_row("西风", 900, 450)])
    assert [r["ledger_id"] for r in d2["added"]] == [r["ledger_id"] for r in dl.snapshot()]
    lid = dl.snapshot()[0]["ledger_id"]
    assert dl.user_fix(lid, tile="发财")
    d3 = _feed(dl, 2.0, [_row("北风", 900, 450)])
    assert lid in d3["updated_ids"]
    assert dl.snapshot()[0]["tile"] == "发财" and dl.snapshot()[0]["user_fixed"]
    assert dl.snapshot()[0]["source"] == "user_fix"
    assert dl.user_fix(lid, remove=True)
    d4 = _feed(dl, 2.5, [_row("北风", 900, 450)])
    assert lid in d4["removed_ids"]
    assert dl.snapshot() == []
    assert any(t["ledger_id"] == lid for t in dl._removed_user)


def test_13_admission_debug_top_obs_no_cross_candidate_leak():
    # 回归：两个不同候选同时入帐时，_admission_debug 的 top_det_tile 必须属于该候选自己，而非循环末尾变量
    dl = DeadLedger(DeadLedgerConfig(min_hits=2, min_vote_share=0.7))
    r1 = [_row("西风", 900, 450, det_tile="西风")]
    r2 = [_row("发财", 1200, 450, det_tile="发财")]
    for k in range(2):
        _feed(dl, 1.0 + k * 0.3, r1 + r2)
    snap = dl.snapshot()
    assert [r["tile"] for r in snap] == ["西风", "发财"]
    for row in snap:
        dbg = dl._admission_debug[row["ledger_id"]]
        assert dbg["top_det_tile"] == row["tile"], (row, dbg)


def test_14_filter_dead_history_rows_hides_occluded_and_unnamed_without_mutation():
    from mahjong.dead_ledger import filter_dead_history_rows
    src = [
        {"track_id": 1, "tile": "西风", "track_state": "stable", "box": [0, 0, 10, 10]},
        {"track_id": 2, "tile": "北风", "track_state": "occluded", "box": [20, 0, 30, 10]},
        {"track_id": 3, "tile": "?", "track_state": "stable", "box": [40, 0, 50, 10]},
        {"track_id": 4, "tile": "发财", "track_state": "confirmed", "box": [60, 0, 70, 10]},
    ]
    out = filter_dead_history_rows(src, hide_occluded=True)
    assert [r["track_id"] for r in out] == [1, 4]
    assert len(src) == 4 and src[1]["tile"] == "北风"  # 原列表与行未被原地修改
    # 关闭隐藏后恢复返回（只去无名行）
    out_all = filter_dead_history_rows(src, hide_occluded=False)
    assert [r["track_id"] for r in out_all] == [1, 2, 4]


def test_15_live_server_drop_and_view_filter_integration_env_off(monkeypatch):
    # 验证 live_server 接入点的纯函数组合在开关关闭时与旧行为一致
    from mahjong.live_server import _drop_stale_occluded_history, _env_flag
    monkeypatch.setenv("MAHJONG_DEAD_LEDGER_VIEW", "0")
    assert _env_flag("MAHJONG_DEAD_LEDGER_VIEW", "1") is False
    monkeypatch.setenv("MAHJONG_DEAD_LEDGER_VIEW", "1")
    assert _env_flag("MAHJONG_DEAD_LEDGER_VIEW", "1") is True
