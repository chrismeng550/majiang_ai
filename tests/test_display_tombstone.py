# -*- coding: utf-8 -*-
"""RT 第十轮纯显示墓碑单测（MAHJONG_DISPLAY_TOMBSTONE，默认关）。

- 开关关：update 逐字返回输入（无灰显行）。
- 行消失 ≥0.45s 且 <ttl：输出灰显行（display_ghost=True，牌名/框/seq 冻结）。
- 消失 ≥ttl：彻底删除。
- 零 TableMemory 交互：只读行 dict，不改输入行。
"""
from mahjong.display_tombstone import DisplayTombstone, install_display_tombstone, tombstone_enabled


def _row(tid, tile, x=400, y=300):
    return {"tile": tile, "box": [x, y, x + 80, y + 100], "track_id": tid, "seq": tid, "first_t": 60.0}


def test_disabled_returns_input_verbatim():
    ts = DisplayTombstone(enabled=False)
    rows = [_row(1, "西风"), _row(2, "北风")]
    assert ts.update(rows, 61.0) == rows
    assert ts.update([], 62.0) == []


def test_ghost_after_gap_and_expire_after_ttl():
    ts = DisplayTombstone(ttl_s=3.0, gap_s=0.45)
    assert ts.update([_row(1, "西风"), _row(2, "北风")], 61.0)
    out = ts.update([_row(1, "西风")], 61.2)   # 0.2s 消失：不灰显
    assert len(out) == 1
    out = ts.update([_row(1, "西风")], 61.6)   # 0.6s 消失：灰显
    assert len(out) == 2
    ghost = [r for r in out if r.get("display_ghost")]
    assert len(ghost) == 1 and ghost[0]["track_id"] == 2 and ghost[0]["tile"] == "北风"
    assert ghost[0]["box"] == [400, 300, 480, 400] and ghost[0]["seq"] == 2
    out = ts.update([_row(1, "西风")], 65.0)   # 超 ttl：彻底删除
    assert len(out) == 1 and not any(r.get("display_ghost") for r in out)


def test_reappear_counts_ghosted_and_refreshes():
    ts = DisplayTombstone(ttl_s=3.0, gap_s=0.45)
    ts.update([_row(1, "西风")], 61.0)
    ts.update([], 61.6)                       # 灰显
    out = ts.update([_row(1, "西风")], 62.0)  # 重新出现
    assert ts.ghosted_count == 1
    assert len(out) == 1 and not out[0].get("display_ghost")
    # 再次消失后按新 last_seen_t 计时
    out = ts.update([], 62.3)
    assert len(out) == 0                       # 0.3s < gap，不灰显
    out = ts.update([], 62.6)
    assert len(out) == 1 and out[0].get("display_ghost")


def test_install_default_off_noop():
    class Rec:
        pass

    rec = Rec()
    stats = install_display_tombstone(rec, enabled=False)
    assert stats["enabled"] is False and stats["installed"] is False
    assert not getattr(rec, "_display_tombstone_installed", False)
    assert tombstone_enabled({}) is False
    assert tombstone_enabled({"MAHJONG_DISPLAY_TOMBSTONE": "1"}) is True
    stats = install_display_tombstone(rec, enabled=True)
    assert stats["installed"] is True
    assert hasattr(rec, "_display_tombstone")
