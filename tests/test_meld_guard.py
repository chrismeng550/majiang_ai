# -*- coding: utf-8 -*-
"""副露守卫（meld_guard）与手牌顶边细条过滤的单测（纯合成，无模型/视频/数据库）。"""
from __future__ import annotations

import threading
import types

from mahjong.meld_guard import (
    MeldGuardState, apply_meld_guard, detect_meld_lines, filter_hand_edge_slivers,
    meld_band_of_box, _meld_kind,
)


def _track(tile, box, tid, **kw):
    d = dict(
        label=tile, box=list(box), track_id=tid, meld_id=None, confirmed=True, misses=0,
        hidden=False, predeal=False, claimed=False, user_fixed=False, mark_key=None,
        zone_source="det", cls_conf=0.95, det_conf=0.95, first_t=1.0, zone="", state="active",
    )
    d.update(kw)
    return types.SimpleNamespace(**d)


class _Mem:
    def __init__(self):
        self.melds = []
        self._next_meld_id = 1
        self._lock = threading.Lock()


def _row(tile, box, tid=None, **kw):
    d = {"tile": tile, "box": list(box), "track_id": tid, "first_t": 1.0, "confirmed": True}
    d.update(kw)
    return d


def test_meld_kind_order_agnostic_and_gang():
    assert _meld_kind(["西风", "西风", "西风"]) == ("peng", "西风", ["西风"] * 3)
    # 吃：不管摆放顺序（1万 3万 2万 / 2万 1万 3万 等）
    for labels in (["1万", "3万", "2万"], ["2万", "1万", "3万"], ["3万", "2万", "1万"]):
        k = _meld_kind(labels)
        assert k is not None and k[0] == "chi" and sorted(k[2]) == sorted(["1万", "2万", "3万"])
    assert _meld_kind(["4条", "5条", "6条"])[0] == "chi"
    assert _meld_kind(["1筒", "2筒", "3筒"])[0] == "chi"
    assert _meld_kind(["5筒", "5筒", "5筒", "5筒"]) == ("gang", "5筒", ["5筒"] * 4)
    # 不成立：跨花色/不连续/两张
    assert _meld_kind(["1万", "2万", "4万"]) is None
    assert _meld_kind(["1万", "2筒", "3条"]) is None
    assert _meld_kind(["西风", "西风", "南风"]) is None
    assert _meld_kind(["1万", "1万", "1万", "2万"]) is None


def test_meld_bands_and_slivers():
    assert meld_band_of_box([1450, 470, 1620, 530], 1920, 1080) == "下家"   # 右侧副露排尾段
    assert meld_band_of_box([1200, 330, 1300, 380], 1920, 1080) == ""       # 中央牌河右缘（x=0.65）不在外围副露带
    assert meld_band_of_box([700, 640, 850, 690], 1920, 1080) == "我"
    rows = [
        _row("9万", [1348, 668, 1467, 686], 1),    # 手牌顶边细横条（高 18px，中心 y=0.627H）
        _row("9条", [564, 656, 701, 686], 2),      # 同上（高 30px）
        _row("7筒", [1104, 418, 1224, 522], 3),    # 正常牌河行（高 104px）
        _row("2万", [839, 585, 950, 626], 4),      # 正常 我副露带牌（高 41px，y=0.56H 不在细条带）
        _row("9万", [1348, 668, 1467, 686], 5, user=True),  # 用户行永不丢
    ]
    kept = filter_hand_edge_slivers(rows, 1920, 1080)
    assert [r["track_id"] for r in kept] == [3, 4, 5]


def test_detect_and_apply_peng_chi_line_with_tail():
    # 下家副露排：吃 2/3/4万 + 碰 南风（都在原副露带内）+ 尾段 1万/2万（在原多边形外、右侧外围带内）
    tracks = [
        _track("2万", [1287, 290, 1378, 325], 11),
        _track("3万", [1317, 317, 1407, 351], 12),
        _track("4万", [1348, 340, 1436, 372], 13),
        _track("南风", [1383, 391, 1507, 426], 14),
        _track("南风", [1418, 419, 1579, 487], 15),
        _track("南风", [1452, 449, 1557, 495], 16),
        _track("1万", [1478, 480, 1613, 523], 17),   # 尾牌（副露排的一部分，但牌型不完整）
        _track("2万", [1526, 514, 1669, 567], 18),
    ]
    lines = detect_meld_lines(tracks, frame_w=1920, frame_h=1080)
    assert len(lines) == 1
    ln = lines[0]
    assert ln["player"] == "下家" and ln["chain_only"] is False
    kinds = sorted(g["action"] for g in ln["groups"])
    assert kinds == ["chi", "peng"]
    assert set(ln["extra_track_ids"]) == {17, 18}

    hist = [_row("1万", [1478, 480, 1613, 523], 17), _row("2万", [1526, 514, 1669, 567], 18),
            _row("红中", [837, 374, 978, 432], 30), _row("7条", [755, 320, 869, 360], 31)]
    mem = _Mem()
    state = MeldGuardState(min_hits=2)
    # 第 1 帧：多帧确认未到 → 不过滤、不登记
    out1, new1 = apply_meld_guard(hist, tracks, t=10.0, memory=mem, state=state)
    assert len(out1) == 4 and not new1 and not mem.melds
    # 第 2 帧：确认 → 尾牌 1万/2万 从牌河剔除，副露登记进 memory.melds，轨迹标 meld_id
    out2, new2 = apply_meld_guard(hist, tracks, t=10.4, memory=mem, state=state)
    assert [r["tile"] for r in out2] == ["红中", "7条"]
    assert len(new2) == 2 and len(mem.melds) == 2
    assert {m["action"] for m in new2} == {"chi", "peng"}
    assert all(m["source"] == "meld_guard" and m["uncertain"] is True for m in new2)
    assert all(t.meld_id is not None for t in tracks)
    # 第 3 帧：同一组不重复登记
    out3, new3 = apply_meld_guard(hist, tracks, t=10.8, memory=mem, state=state)
    assert not new3 and len(mem.melds) == 2
    assert [r["tile"] for r in out3] == ["红中", "7条"]


def test_river_consecutive_tiles_in_center_not_swallowed():
    # 中央牌河里的 1条/2条/3条（GT 中间出牌区）不能被当副露吞掉
    tracks = [
        _track("1条", [982, 350, 1089, 392], 1),
        _track("2条", [1075, 344, 1188, 383], 2),
        _track("3条", [1115, 313, 1225, 357], 3),
    ]
    assert detect_meld_lines(tracks, frame_w=1920, frame_h=1080) == []
    hist = [_row("1条", [982, 350, 1089, 392], 1), _row("2条", [1075, 344, 1188, 383], 2),
            _row("3条", [1115, 313, 1225, 357], 3)]
    state = MeldGuardState(min_hits=2)
    for i in range(3):
        out, new = apply_meld_guard(hist, tracks, t=5.0 + i, state=state)
        assert [r["tile"] for r in out] == ["1条", "2条", "3条"] and not new


def test_chain_only_fallback_needs_4_tiles_in_band():
    # 无牌型（牌名被噪声打乱）但 4 张紧贴共线在右侧副露带 → 第 2 帧起整排剔除
    tracks = [
        _track("2万", [1287, 290, 1378, 325], 21),
        _track("4万", [1318, 317, 1407, 351], 22),
        _track("2万", [1360, 362, 1475, 400], 23),
        _track("南风", [1418, 419, 1579, 487], 24),
        _track("1万", [1478, 480, 1613, 523], 25),
    ]
    lines = detect_meld_lines(tracks, frame_w=1920, frame_h=1080)
    assert any(ln.get("chain_only") for ln in lines)
    hist = [_row(t.label, t.box, t.track_id) for t in tracks] + [_row("红中", [837, 374, 978, 432], 99)]
    state = MeldGuardState(min_hits=2)
    out1, _ = apply_meld_guard(hist, tracks, t=20.0, state=state)
    assert len(out1) == 6
    out2, _ = apply_meld_guard(hist, tracks, t=20.4, state=state)
    assert [r["tile"] for r in out2] == ["红中"]
    # 只有 3 张紧贴共线不触发兜底
    three = tracks[:3]
    assert not any(ln.get("chain_only") for ln in detect_meld_lines(three, frame_w=1920, frame_h=1080))


def test_existing_meld_not_duplicated():
    tracks = [
        _track("南风", [1383, 391, 1507, 426], 31),
        _track("南风", [1418, 419, 1579, 487], 32),
        _track("南风", [1452, 449, 1557, 495], 33),
    ]
    mem = _Mem()
    mem.melds.append({"id": 7, "action": "peng", "tile": "南风", "tiles": ["南风"] * 3,
                      "track_ids": [31, 32, 33], "boxes": [t.box for t in tracks], "source": "meld_zone"})
    mem._next_meld_id = 8
    state = MeldGuardState(min_hits=1)
    hist = [_row("南风", [1383, 391, 1507, 426], 31)]
    out, new = apply_meld_guard(hist, tracks, t=30.0, memory=mem, state=state)
    assert out == [] and new == [] and len(mem.melds) == 1
    assert all(t.meld_id == 7 for t in tracks)


def test_user_rows_never_removed_by_guard():
    tracks = [
        _track("西风", [1383, 391, 1507, 426], 41),
        _track("西风", [1418, 419, 1579, 487], 42),
        _track("西风", [1452, 449, 1557, 495], 43),
    ]
    state = MeldGuardState(min_hits=1)
    hist = [_row("西风", [1383, 391, 1507, 426], 41, user=True)]
    out, new = apply_meld_guard(hist, tracks, t=30.0, state=state)
    assert len(out) == 1 and out[0].get("user") is True


def test_river_tail_view_wires_guard_and_sliver_with_flag_fallback():
    """_apply_river_tail_view 默认接入副露守卫与细条过滤；flag_overrides 可一键回退。"""
    import threading as _th
    from mahjong.live_server import _apply_river_tail_view

    class _Rec:
        def __init__(self, ov=None):
            self.flag_overrides = dict(ov or {})
            self.table_memory = _Mem()
            self.video_path = ""
            self._bowl_view_gate = None
            self._river_stabilizer = None
            self._river_epoch = 0

    tracks = [
        _track("南风", [1383, 391, 1507, 426], 51),
        _track("南风", [1418, 419, 1579, 487], 52),
        _track("南风", [1452, 449, 1557, 495], 53),
        _track("1万", [1478, 480, 1613, 523], 54),
        _track("2万", [1526, 514, 1669, 567], 55),
    ]
    hist = [_row("1万", [1478, 480, 1613, 523], 54), _row("2万", [1526, 514, 1669, 567], 55),
            _row("9万", [1348, 668, 1467, 686], 56), _row("红中", [837, 374, 978, 432], 57)]

    rec = _Rec({"MAHJONG_RIVER_STABILIZER": "0", "MAHJONG_RIVER_DISPLAY_HOLD": "0"})
    out1 = _apply_river_tail_view(rec, hist, t=40.0, all_tr=tracks)
    assert [r["tile"] for r in out1] == ["1万", "2万", "红中"]   # 细条 9万 被丢；第 1 帧副露未确认
    out2 = _apply_river_tail_view(rec, hist, t=40.4, all_tr=tracks)
    assert [r["tile"] for r in out2] == ["红中"]                 # 第 2 帧：副露排（含尾牌 1万/2万）剔除
    assert any(m.get("source") == "meld_guard" for m in rec.table_memory.melds)

    rec_off = _Rec({"MAHJONG_RIVER_STABILIZER": "0", "MAHJONG_RIVER_DISPLAY_HOLD": "0",
                    "MAHJONG_MELD_GUARD": "0"})
    out_off = _apply_river_tail_view(rec_off, hist, t=40.0, all_tr=tracks)
    assert [r["tile"] for r in out_off] == ["1万", "2万", "9万", "红中"]   # 回退旧行为：全保留
