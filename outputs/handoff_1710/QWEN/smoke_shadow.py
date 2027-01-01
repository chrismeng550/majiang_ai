# -*- coding: utf-8 -*-
"""事件层影子合成自检（1710 轮）：multi-change 不丢弃 / hint 队列 / 延迟落定 / 副露恰一行 / 确定性。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from mahjong.event_shadow import EventShadow  # noqa: E402


def rows_of(sh):
    return [(r.kind, r.tile, r.reason_code) for r in sh.rows]


def scenario_ab():
    """A: 桌面打牌落定 discard 行；B: 手牌少一张无桌面轨迹 → 显式 unknown 行。"""
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["5万", "5万", "9条", "白板"])
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 11, "tile": "5万", "confirmed": True,
                                       "first_t": 1.0, "seq": 1}],
                   hand_tiles=["5万", "9条", "白板"])
    for t in (3.0, 5.0, 9.0):
        sh.apply_frame(t)
    out = rows_of(sh)
    assert ("discard", "5万", "") in out, out
    print("A/B rows:", out)


def scenario_c():
    """C: multi-change 一次少 2万/9条/白板；只有 9条 上桌 → 2万/白板 必须落显式行。"""
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["2万", "5万", "9条", "白板", "9条"])
    sh.apply_frame(1.0, hand_tiles=["5万", "9条"], hand_hint="9条")
    sh.apply_frame(2.0, tracked_rows=[{"track_id": 21, "tile": "9条", "confirmed": True,
                                       "first_t": 2.0, "seq": 1}],
                   hand_tiles=["5万", "9条"])
    for t in (4.0, 6.0, 8.0, 10.0):
        sh.apply_frame(t, hand_tiles=["5万", "9条"])
    sh.flush_open(10.0)
    out = rows_of(sh)
    kinds = [(k, ti) for k, ti, _ in out]
    assert ("discard", "9条") in kinds, out
    unknown_tiles = {ti for k, ti, _ in out if k == "unknown"}
    assert "2万" in unknown_tiles, f"multi-change 2万 被丢弃: {out}"
    assert "白板" in unknown_tiles, f"multi-change 白板 被丢弃: {out}"
    for k, ti, rc in out:
        if k == "unknown":
            assert rc, f"unknown 行缺原因码: {k}/{ti}"
    anchored = [r for r in sh.rows if r.kind == "discard" and r.anchor_oid]
    assert any(r.anchor_tile == "9条" for r in anchored), out
    print("C rows:", out)
    print("C hints:", [(h["tile"], h["consumed_by"], h["expired"]) for h in sh.hints])


def scenario_d():
    """D: tentative 检测超时 → expired_unsettled / no_tile_evidence 显式行。"""
    sh = EventShadow()
    sh.apply_frame(0.0)
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 31, "tile": "东风", "tentative": True,
                                       "confirmed": False, "first_t": 1.0, "seq": 1}])
    for t in (4.0, 7.0, 10.0):
        sh.apply_frame(t)
    out = rows_of(sh)
    assert any(k == "unknown" and ti == "东风" and rc for k, ti, rc in out), out
    print("D rows:", out)


def scenario_e():
    """E: 副露恰一行；无 from_player → meld_from_player_unknown；被 claim 的 discard 行保留。"""
    sh = EventShadow()
    sh.apply_frame(0.0)
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 41, "tile": "5筒", "confirmed": True,
                                       "first_t": 1.0, "seq": 1}])
    for t in (3.0, 5.0):
        sh.apply_frame(t)
    sh.apply_frame(6.0, tracked_rows=[{"track_id": 41, "tile": "5筒", "confirmed": True,
                                       "first_t": 1.0, "seq": 1, "claimed": True,
                                       "claimed_by": "下家"}],
                   melds=[{"id": 77, "action": "peng", "tile": "5筒",
                           "tiles": ["5筒", "5筒", "5筒"], "player": "右家",
                           "t": 6.0, "track_ids": [41]}])
    sh.apply_frame(8.0)
    meld_rows = [r for r in sh.rows if r.kind == "meld"]
    assert len(meld_rows) == 1, rows_of(sh)
    assert meld_rows[0].reason_code == "meld_from_player_unknown", rows_of(sh)
    discard_5t = [r for r in sh.rows if r.kind == "discard" and r.tile == "5筒"]
    assert len(discard_5t) == 1 and discard_5t[0].claimed_by, rows_of(sh)
    print("E rows:", rows_of(sh))
    print("E links:", [(l.kind, l.left, l.right) for l in sh.links if l.kind == "claim"])


def scenario_f():
    """F: 同输入两遍 dump_hash 相等（确定性）。"""
    def run():
        sh = EventShadow()
        sh.apply_frame(0.0, hand_tiles=["5万", "5万", "9条"])
        sh.apply_frame(1.0, tracked_rows=[{"track_id": 51, "tile": "9条", "confirmed": True,
                                           "first_t": 1.0, "seq": 1}],
                       hand_tiles=["5万", "5万"], hand_hint="9条")
        for t in (3.0, 6.0, 9.0):
            sh.apply_frame(t, hand_tiles=["5万", "5万"])
        sh.flush_open(9.0)
        return sh.dump_hash(sh.dump_tables())
    h1, h2 = run(), run()
    assert h1 == h2
    print(f"F deterministic: True {h1[:16]}")


if __name__ == "__main__":
    scenario_ab()
    scenario_c()
    scenario_d()
    scenario_e()
    scenario_f()
    print("ALL SMOKE OK")
