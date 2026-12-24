# -*- coding: utf-8 -*-
"""Step 5A-R3：手牌出牌证据 v2 单元测试（横带过滤 / 顺序无关集合 / 摸切与抖动 / 遮挡容忍）。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong import live_server as LS  # noqa: E402

FRAME_H = 1080.0
BASE13 = ["1筒", "2筒", "5筒", "5筒", "7筒", "2万", "2万", "4万", "7万", "8万", "8万", "3条", "5条"]


def make_rows(tiles, conf=0.9, y0=700.0, h=180.0, w=75.0, x0=300.0, step=80.0, confs=None):
    rows = []
    for i, tile in enumerate(tiles):
        c = float(confs[i]) if confs else float(conf)
        rows.append({
            "tile": tile, "conf": c,
            "box": [x0 + i * step, y0, x0 + i * step + w, y0 + h],
        })
    return rows


def feed(tracker, t0, tiles_list, dt=0.3, **kw):
    """依次喂入若干帧，返回最后一帧的结果列表。"""
    out = []
    for i, tiles in enumerate(tiles_list):
        out.append(tracker.update(round(t0 + i * dt, 3), make_rows(tiles, **kw)))
    return out


def has_discard(results, tile=None):
    return [r for r in results if r.get("discard") and (tile is None or r["discard"] == tile)]


def test_rest_count_mapping():
    assert LS._hand_rest_count(0) == 0
    assert LS._hand_rest_count(14) == 13
    assert LS._hand_rest_count(13) == 13
    assert LS._hand_rest_count(12) == 13
    assert LS._hand_rest_count(11) == 10
    assert LS._hand_rest_count(10) == 10
    assert LS._hand_rest_count(9) == 10
    assert LS._hand_rest_count(8) == 7
    assert LS._hand_rest_count(7) == 7
    assert LS._hand_rest_count(6) == 7
    assert LS._hand_rest_count(5) == 4
    assert LS._hand_rest_count(4) == 4
    assert LS._hand_rest_count(3) == 4
    assert LS._hand_rest_count(2) == 1
    assert LS._hand_rest_count(1) == 1


def test_tile_sort_key_order():
    tiles = ["白板", "红中", "发财", "西风", "东风", "5条", "1筒", "9筒", "1万"]
    ordered = sorted(tiles, key=LS._hand_tile_sort_key)
    assert ordered == ["1万", "1筒", "9筒", "5条", "东风", "西风", "红中", "发财", "白板"]
    # 注意：箭牌顺序按 中→发→白（红中 在 发财 前）
    # 顺序无关：同牌集合不同排列排序后相等
    assert sorted(BASE13, key=LS._hand_tile_sort_key) == sorted(list(reversed(BASE13)), key=LS._hand_tile_sort_key)


def test_filter_hand_rows_band_conf_dup_and_raw_tile():
    rows = make_rows(BASE13, conf=0.9)
    # 低置信
    rows.append({"tile": "红中", "conf": 0.2, "box": [1500, 700, 1575, 880]})
    # 不在手牌横带（画面上方）
    rows.append({"tile": "东风", "conf": 0.9, "box": [300, 120, 375, 300]})
    # 偏离横带基准（y 偏下很多）
    rows.append({"tile": "南风", "conf": 0.9, "box": [300, 1000, 375, 1180]})
    # 与第一张重叠的重复框（低置信应被丢）
    rows.append({"tile": "9万", "conf": 0.5, "box": [302, 702, 377, 882]})
    # 原始牌名优先（TileVoter 改写前）
    rows[0] = {**rows[0], "tile": "9万", "tile_raw": "1筒"}
    kept, dropped, ref = LS._filter_hand_rows(rows, None, frame_h=FRAME_H)
    assert len(kept) == len(BASE13)
    assert dropped >= 4
    assert kept[0]["tile"] == "1筒"
    assert ref and ref["h"] == 180.0 and ref["w"] == 75.0
    # 基准延续：第二帧只给少量行时仍用旧基准
    kept2, _, ref2 = LS._filter_hand_rows(make_rows(BASE13[:3]), ref, frame_h=FRAME_H)
    assert len(kept2) == 3 and ref2 is not None


def test_hand_v2_switch(monkeypatch):
    monkeypatch.delenv("MAHJONG_HAND_V2", raising=False)
    assert LS._hand_v2_enabled() is True
    monkeypatch.setenv("MAHJONG_HAND_V2", "0")
    assert LS._hand_v2_enabled() is False
    monkeypatch.setenv("MAHJONG_HAND_V2", "1")
    assert LS._hand_v2_enabled() is True


def test_init_waits_for_stable_rest_count_after_partial_frame():
    # 首帧只认出 10 张（遮挡/残缺）不能直接当 10 张基线锁死；看到 13 张完整手牌立即初始化
    tr = LS.HandEvidenceTracker()
    r = tr.update(0.0, make_rows(BASE13[:10]))
    assert r["reason"] == "init_wait" and tr.current == []
    r = tr.update(0.3, make_rows(BASE13[:10]))
    assert r["reason"] == "init_wait" and tr.current == []
    r = tr.update(0.6, make_rows(BASE13))
    assert r["reason"] == "init" and len(tr.current) == 13 and r["full_n"] == 13


def test_init_accepts_melded_10_tile_hand_when_stable():
    # 副露后 10 张手牌：连续稳定观测 >=2 次且持续 >=1.2s 才作为基线
    tr = LS.HandEvidenceTracker()
    r = tr.update(0.0, make_rows(BASE13[:10]))
    assert r["reason"] == "init_wait" and tr.current == []
    r = tr.update(1.5, make_rows(BASE13[:10]))
    assert r["reason"] == "init" and len(tr.current) == 10 and r["full_n"] == 10


def test_init_requires_min_hand_and_full_n():
    tr = LS.HandEvidenceTracker()
    r = tr.update(0.0, make_rows(BASE13[:7]))
    assert r["reason"] == "init_wait" and tr.current == []
    r = tr.update(0.3, make_rows(BASE13))
    assert r["reason"] == "init" and r["full_n"] == 13 and len(tr.current) == 13
    r = tr.update(0.6, make_rows(BASE13))
    assert r["reason"] == "stable" and r["full"] is True


def test_order_insensitive_stable():
    tr = LS.HandEvidenceTracker()
    tr.update(0.0, make_rows(BASE13))
    # 换手/重排：同一组牌不同顺序，不应产生任何变化
    shuffled = list(reversed(BASE13))
    for i in range(4):
        r = tr.update(0.3 + i * 0.3, make_rows(shuffled))
        assert r["reason"] == "stable" and not r["changed"] and r["discard"] is None


def test_draw_then_tsumogiri_discard():
    tr = LS.HandEvidenceTracker()
    for i in range(5):
        tr.update(i * 0.3, make_rows(BASE13))
    # 摸到 9筒（14 张）
    r = tr.update(1.5, make_rows(BASE13 + ["9筒"]))
    assert r["reason"] == "draw" and r["added"] == ["9筒"] and r["full_n"] == 13
    tr.update(1.8, make_rows(BASE13 + ["9筒"]))  # 摸牌被看到第 2 帧
    # 打回 9筒（摸切）
    res = feed(tr, 2.1, [BASE13, BASE13, BASE13])
    discs = has_discard(res, "9筒")
    assert len(discs) == 1
    assert discs[0]["reason"] == "discard_tsumogiri"
    assert discs[0]["quality"] >= 0.7 and discs[0]["full"] is True
    assert len(tr.current) == 13 and "9筒" not in tr.current


def test_draw_jitter_single_frame_no_discard():
    tr = LS.HandEvidenceTracker()
    for i in range(5):
        tr.update(i * 0.3, make_rows(BASE13))
    r = tr.update(1.5, make_rows(BASE13 + ["9筒"]))  # 只出现 1 帧
    assert r["reason"] == "draw"
    res = feed(tr, 1.8, [BASE13, BASE13, BASE13, BASE13])
    assert not has_discard(res)
    assert any(x["reason"] == "draw_jitter" for x in res)
    assert len(tr.current) == 13 and "9筒" not in tr.current


def test_one_less_discard_after_draw():
    tr = LS.HandEvidenceTracker()
    for i in range(5):
        tr.update(i * 0.3, make_rows(BASE13))
    # 摸到 7筒（14 张）持续 3 帧
    for i in range(3):
        r = tr.update(1.5 + i * 0.3, make_rows(BASE13 + ["7筒"]))
    assert r["reason"] == "stable"
    # 打出 发财（base13 里的 5条? 这里用 3条 换出：14 张去掉 3条 -> 13 张，手里留着 7筒）
    new13 = [x for x in BASE13 if x != "3条"] + ["7筒"]
    res = feed(tr, 2.4, [new13, new13, new13])
    discs = has_discard(res, "3条")
    assert len(discs) == 1 and discs[0]["reason"] == "discard"
    assert discs[0]["quality"] >= 0.7 and discs[0]["full_n"] == 13


def test_one_swap_discard_requires_settled():
    # 刚初始化（旧状态未稳定）时，1 换 1 不直接判出牌，而是接受为新手牌基线
    tr = LS.HandEvidenceTracker()
    tr.update(0.0, make_rows(BASE13))
    swapped = [x for x in BASE13 if x != "3条"] + ["红中"]
    res = feed(tr, 0.3, [swapped] * 6)
    assert not has_discard(res)
    assert any(x["reason"] == "state_reset" for x in res)
    assert "红中" in tr.current and "3条" not in tr.current


def test_one_swap_discard_after_stable_state():
    tr = LS.HandEvidenceTracker()
    for i in range(6):
        tr.update(i * 0.3, make_rows(BASE13))
    swapped = [x for x in BASE13 if x != "3条"] + ["红中"]
    res = feed(tr, 1.8, [swapped, swapped, swapped])
    discs = has_discard(res, "3条")
    assert len(discs) == 1 and discs[0]["reason"] == "discard"
    assert discs[0]["added"] == ["红中"] and discs[0]["quality"] >= 0.7


def test_occlusion_frames_ignored_and_do_not_clear_pending():
    tr = LS.HandEvidenceTracker()
    for i in range(6):
        tr.update(i * 0.3, make_rows(BASE13))
    swapped = [x for x in BASE13 if x != "3条"] + ["红中"]
    # 1 帧完整变化 → 夹 2 帧遮挡（12 张、9 张）→ 再 2 帧完整变化
    seq = [swapped, BASE13[:12], BASE13[:9], swapped, swapped]
    res = feed(tr, 1.8, seq)
    assert all(x["reason"] != "occlusion" or x["discard"] is None for x in res)
    assert any(x["reason"] == "occlusion" for x in res)
    discs = has_discard(res, "3条")
    assert len(discs) == 1 and discs[0]["added"] == ["红中"]


def test_partial_frames_do_not_trigger_discard():
    tr = LS.HandEvidenceTracker()
    for i in range(6):
        tr.update(i * 0.3, make_rows(BASE13))
    # 长时间缺 1 张（12 张遮挡，不是静息张数）不应产出出牌，也不应把基线改成 12 张
    res = feed(tr, 1.8, [BASE13[:12]] * 8)
    assert not has_discard(res)
    assert tr._full_n == 13 and len(tr.current) == 13
    # 遮挡解除回到 13 张 → 稳定，无出牌
    res2 = feed(tr, 4.5, [BASE13, BASE13])
    assert not has_discard(res2) and res2[-1]["reason"] == "stable"


def test_multi_missing_is_not_discard_and_not_baseline():
    tr = LS.HandEvidenceTracker()
    for i in range(6):
        tr.update(i * 0.3, make_rows(BASE13))
    # 一次少 2 张（11 张，不是静息张数）：只能是遮挡，不产出出牌，也不改基线
    fewer = [x for x in BASE13 if x not in ("3条", "5条")]
    res = feed(tr, 1.8, [fewer] * 8)
    assert not has_discard(res)
    assert not any(x["reason"] == "state_reset" for x in res)
    assert tr._full_n == 13 and len(tr.current) == 13


def test_reshuffle_same_count_is_state_reset_not_discard():
    tr = LS.HandEvidenceTracker()
    for i in range(6):
        tr.update(i * 0.3, make_rows(BASE13))
    # 同张数但换了 2 张（整体换手/重排 + 误读）：不产出出牌，持续久了接受为新手牌
    other = [x for x in BASE13 if x not in ("3条", "5条")] + ["红中", "白板"]
    res = feed(tr, 1.8, [other] * 6)
    assert not has_discard(res)
    assert any(x["reason"] == "state_reset" for x in res)
    assert tr.current == sorted(other, key=LS._hand_tile_sort_key)


def test_low_baseline_after_meld_then_discard():
    tr = LS.HandEvidenceTracker()
    for i in range(6):
        tr.update(i * 0.3, make_rows(BASE13))
    ten = ["3万", "3万", "3万", "1筒", "3筒", "6筒", "8筒", "2条", "7条", "东风"]
    # 副露后只剩 10 张：连续完整看到 3 次且持续 >=1.2s 接受为新基线
    res = feed(tr, 1.8, [ten] * 5)
    assert any(x["reason"] == "state_reset" for x in res)
    assert tr._full_n == 10 and len(tr.current) == 10
    # 1 换 1：东风 → 1筒
    ten2 = [x for x in ten if x != "东风"] + ["1筒"]
    res2 = feed(tr, 4.0, [ten2, ten2, ten2])
    discs = has_discard(res2, "东风")
    assert len(discs) == 1 and discs[0]["full_n"] == 10 and discs[0]["quality"] >= 0.6


def test_transient_low_state_not_accepted_as_baseline():
    tr = LS.HandEvidenceTracker()
    for i in range(6):
        tr.update(i * 0.3, make_rows(BASE13))
    ten = ["2万", "7万", "8万", "1筒", "2筒", "5筒", "5筒", "5条", "白板", "白板"]
    # 10 张只出现 1 次，其余都是更少的子集（遮挡缝隙）：不应接受为基线
    seq = [ten, ten[:8], ten[:7], ten[:5], ten[:3]]
    res = feed(tr, 1.8, seq)
    assert not any(x["reason"] == "state_reset" for x in res)
    assert tr._full_n == 13 and len(tr.current) == 13


def test_observe_false_keeps_state():
    tr = LS.HandEvidenceTracker()
    for i in range(4):
        tr.update(i * 0.3, make_rows(BASE13))
    swapped = [x for x in BASE13 if x != "3条"] + ["红中"]
    tr.update(1.2, make_rows(swapped))
    r = tr.update(1.5, [], observe=False)
    assert r["discard"] is None and tr._pending_obs == 1
    assert tr.change_pending() is True
    # 继续观测 2 帧完整变化 → 确认
    r1 = tr.update(1.8, make_rows(swapped))
    r2 = tr.update(2.1, make_rows(swapped))
    assert r1["discard"] is None and r2["discard"] == "3条"


def test_reset_and_empty():
    tr = LS.HandEvidenceTracker()
    for i in range(4):
        tr.update(i * 0.3, make_rows(BASE13))
    tr.reset(BASE13 + ["7筒"])
    assert len(tr.current) == 14 and tr._full_n == 13 and tr._pending is None
    # 连续空观测达到 empty_after 后清空手牌
    res = [tr.update(2.0 + i * 0.3, []) for i in range(tr.empty_after)]
    assert res[-1]["reason"] == "empty" and tr.current == []


def test_quality_increases_with_confirmation():
    tr = LS.HandEvidenceTracker()
    for i in range(6):
        tr.update(i * 0.3, make_rows(BASE13))
    swapped = [x for x in BASE13 if x != "3条"] + ["红中"]
    res = feed(tr, 1.8, [swapped] * 5)
    disc = [r for r in res if r.get("discard")]
    assert len(disc) == 1
    assert 0.55 <= disc[0]["quality"] <= 0.95
    assert disc[0]["reason"] == "discard"


def test_change_pending_covers_draw_window():
    """摸牌被采用后、打牌尚未看到时 change_pending() 为 True（供线上提前复核手牌）。"""
    tr = LS.HandEvidenceTracker()
    for i in range(6):
        tr.update(i * 0.3, make_rows(BASE13))
    assert tr.change_pending() is False
    # 摸到 9筒：立即采用，且进入“等待打牌”窗口
    r = tr.update(1.8, make_rows(BASE13 + ["9筒"]))
    assert r["reason"] == "draw" and tr.change_pending() is True
    tr.update(2.1, make_rows(BASE13 + ["9筒"]))
    res = feed(tr, 2.4, [BASE13] * 3)
    disc = has_discard(res, "9筒")
    assert len(disc) == 1 and disc[0]["reason"] == "discard_tsumogiri"
    assert tr.change_pending() is False


# ---------------------------------------------------------------------------
# R4：跨牌伪框剔除（实拍 t=66：白板与7筒之间横跨两牌的框被 0.993 认成发财，
# 污染手牌锁定并伪造“我打发财”事件）
# ---------------------------------------------------------------------------

def test_filter_hand_rows_removes_straddle_box():
    # 跨两牌的伪框：比单张牌明显更宽（~1.5×中位牌宽）且同时压住左右邻居
    rows = [
        {"tile": "白板", "conf": 0.99, "box": [1409.0, 677.0, 1540.0, 850.0]},
        {"tile": "发财", "conf": 0.99, "box": [1490.0, 677.0, 1690.0, 855.0]},   # 横跨白板/7筒
        {"tile": "7筒", "conf": 0.68, "box": [1596.0, 686.0, 1732.0, 858.0]},
    ]
    kept, dropped, _ref = LS._filter_hand_rows(rows, frame_h=FRAME_H)
    tiles = [r["tile"] for r in kept]
    assert "发财" not in tiles and "白板" in tiles and "7筒" in tiles, tiles
    assert dropped >= 1


def test_filter_hand_rows_keeps_real_13_tile_hand_with_adjacent_overlap():
    # 实拍 t=66.81/69.77 几何：13 张正常手牌，相邻框 IoU 约 0.05~0.18，全部保留
    # （旧规则两侧 IoU>=0.10 会把第 7~11 张连续误删，HUD 只剩 10 张）
    xs = [116, 257, 391, 520, 645, 765, 881, 990, 1099, 1205, 1308, 1409, 1573]
    tiles = ["1筒", "2筒", "5筒", "5筒", "2万", "2万", "4万", "7万", "8万", "8万", "5条", "白板", "7筒"]
    rows = []
    for i, (x, tile) in enumerate(zip(xs, tiles)):
        w = 136 if i < 12 else 167
        rows.append({"tile": tile, "conf": 0.99, "box": [float(x), 665.0, float(x + w), 851.0]})
    kept, _dropped, _ref = LS._filter_hand_rows(rows, frame_h=FRAME_H)
    assert [r["tile"] for r in kept] == tiles
    assert len(kept) == 13


def test_filter_hand_rows_keeps_tilted_hand_with_large_cy_offset():
    # 手牌被抬起/斜放：单张中心 y 偏离横带中位约 0.7 牌高，仍应保留（旧容差 0.42 会误删）
    rows = make_rows(BASE13[:10], y0=700.0)
    rows.append({"tile": "8万", "conf": 0.95, "box": [1100.0, 826.0, 1240.0, 1010.0]})  # cy≈918, 偏离≈0.7h
    kept, _dropped, _ref = LS._filter_hand_rows(rows, frame_h=FRAME_H)
    assert "8万" in [r["tile"] for r in kept]
    # 偏离过大（>1.5 牌高）仍应剔除
    rows2 = make_rows(BASE13[:10], y0=700.0)
    rows2.append({"tile": "9万", "conf": 0.95, "box": [1100.0, 1000.0, 1240.0, 1180.0]})
    kept2, _d2, _ref2 = LS._filter_hand_rows(rows2, frame_h=FRAME_H)
    assert "9万" not in [r["tile"] for r in kept2]


def test_filter_hand_rows_keeps_normal_adjacent_overlap():
    # 正常手牌：相邻轻微重叠（只压一侧），不能被误删
    rows = [
        {"tile": "1筒", "conf": 0.99, "box": [100.0, 650.0, 240.0, 850.0]},
        {"tile": "2筒", "conf": 0.99, "box": [225.0, 655.0, 360.0, 850.0]},
        {"tile": "5筒", "conf": 0.99, "box": [345.0, 658.0, 480.0, 850.0]},
    ]
    kept, _dropped, _ref = LS._filter_hand_rows(rows, frame_h=FRAME_H)
    assert [r["tile"] for r in kept] == ["1筒", "2筒", "5筒"]


def test_occlusion_candidate_window_accepts_stable_10_after_12_tile_frames():
    """R8-P4：残缺帧候选随窗口滑动，不再锁死在第一组（如 12 张）上。

    实拍 100s 碰 2万+打 4万 后手牌 10 张，但残缺帧先出现 12/9/8 张；旧逻辑候选锁在 12 张
    （非静息张数）→ 永远不接受稳定的 10 张基线 → HandLock 一直停在旧 13 张。
    """
    tr = LS.HandEvidenceTracker()
    for i in range(6):
        tr.update(i * 0.3, make_rows(BASE13))
    assert len(tr.current) == 13 and tr._full_n == 13
    ten = [x for x in BASE13 if x not in ("2万", "2万", "4万")]
    assert len(ten) == 10
    twelve = [x for x in BASE13 if x != "5条"]
    seq = [twelve, twelve, twelve, BASE13[:9], BASE13[:8],
           ten, BASE13[:9], ten, ten, ten]
    out = feed(tr, 1.8, seq)
    assert not has_discard(out)
    assert any(x["reason"] == "state_reset" for x in out)
    assert len(tr.current) == 10 and tr._full_n == 10
    assert sorted(tr.current, key=LS._hand_tile_sort_key) == sorted(ten, key=LS._hand_tile_sort_key)
    last = [x for x in out if x["reason"] == "state_reset"][-1]
    assert last["full"] is True


# ---------------------------------------------------------------------------
# R8-P5：换牌确认滞后——候选按“核心增减”累计，不被噪声帧清零
# 实拍 76.2–84.3s 白板→3条：中间夹着 12 张遮挡帧、多出 1~2 张误检牌（9筒/7筒）的帧，
# 整手集合每帧都被改写 → 旧逻辑每次重置确认计数，出牌被拖到 8s 后才确认。
# ---------------------------------------------------------------------------
# 与实拍手牌一致：白板（后来打出）在手里，没有 3条
HAND_W = ["1筒", "2筒", "5筒", "5筒", "7筒", "2万", "2万", "4万", "7万", "8万", "8万", "5条", "白板"]


def _swap_base(remove_tile, add_tiles):
    return [x for x in HAND_W if x != remove_tile] + list(add_tiles)


def test_one_swap_confirms_through_noisy_superset_frames():
    """1 换 1 的候选遇到“核心变化 + 多出来的噪声牌”的帧，确认计数继续累计（不被清零）。"""
    tr = LS.HandEvidenceTracker()
    for i in range(6):
        tr.update(i * 0.3, make_rows(HAND_W))
    x1 = _swap_base("白板", ["3条"])                       # 白板→3条（核心变化）
    noisy = [x for x in HAND_W if x not in ("白板", "5条")] + ["3条", "7筒"]   # 核心 + 噪声(5条被挡/多出7筒)
    res = feed(tr, 1.8, [x1, x1, noisy])
    assert res[-1]["reason"] == "discard" and res[-1]["discard"] == "白板"
    assert res[-1]["added"] == ["3条"] and res[-1]["removed"] == ["白板"]
    assert "3条" in tr.current and "白板" not in tr.current and len(tr.current) == 13


def test_occlusion_and_extra_drawn_tile_do_not_reset_pending_swap():
    """实拍顺序：swap、swap、12 张遮挡、噪声帧、14 张（多摸/误检一张）→ 第 3 个一致观测即确认。"""
    tr = LS.HandEvidenceTracker()
    for i in range(6):
        tr.update(i * 0.3, make_rows(HAND_W))
    x1 = _swap_base("白板", ["3条"])
    twelve = [x for x in x1 if x != "5条"]
    noisy = [x for x in HAND_W if x not in ("白板", "5条")] + ["3条", "7筒"]
    seq = [x1, twelve, x1, noisy, twelve, noisy]
    res = feed(tr, 1.8, seq)
    discs = has_discard(res, "白板")
    assert len(discs) == 1 and discs[0]["reason"] == "discard"
    assert len(tr.current) == 13 and "3条" in tr.current
    assert tr.current.count("7筒") == 1    # 噪声多出来的那张 7筒 不带进新手牌


def test_noisy_first_candidate_shrinks_to_core_and_keeps_start_time():
    """先看到“核心+噪声”的候选、随后噪声消失：核心收窄但已累计的观测保留 → 第 3 帧即确认。"""
    tr = LS.HandEvidenceTracker()
    for i in range(6):
        tr.update(i * 0.3, make_rows(HAND_W))
    x1 = _swap_base("白板", ["3条"])
    noisy = [x for x in HAND_W if x not in ("白板", "5条")] + ["3条", "7筒"]
    res = feed(tr, 1.8, [noisy, x1, x1])
    assert res[0]["reason"] == "confirming" and res[1]["reason"] == "confirming"
    assert res[2]["reason"] == "discard" and res[2]["discard"] == "白板"
    assert res[2]["removed"] == ["白板"] and res[2]["added"] == ["3条"]


def test_incompatible_candidate_restarts_pending():
    """互不相容的新候选（换了另一张牌）要重新计数，不能借上一候选的观测提前确认。"""
    tr = LS.HandEvidenceTracker()
    for i in range(6):
        tr.update(i * 0.3, make_rows(HAND_W))
    x1 = _swap_base("白板", ["3条"])
    y = _swap_base("白板", ["9万"])
    res = feed(tr, 1.8, [x1, y, y])
    assert not has_discard(res)          # y 只看到 2 帧（0.3s）：不能确认
    assert tr._pending_obs == 2
    r = tr.update(2.7, make_rows(y))
    assert r["reason"] == "discard" and r["discard"] == "白板" and r["added"] == ["9万"]


# ---------------------------------------------------------------------------
# R8-P12：手牌显示按真实物理顺序（从左到右），不按花色重排
# ---------------------------------------------------------------------------

def test_order_tiles_by_box_returns_physical_left_to_right():
    # 真实摆放（左→右）：1筒 2万 白板 2万 3条 5筒；HandLock 内部点数排序是 2万 2万 1筒 3条 5筒 白板
    tiles = sorted(["1筒", "2万", "白板", "2万", "3条", "5筒"], key=LS._hand_tile_sort_key)
    physical = ["1筒", "2万", "白板", "2万", "3条", "5筒"]
    rows = [{"tile": t, "box": [100.0 + i * 90, 700, 180.0 + i * 90, 860]} for i, t in enumerate(physical)]
    assert LS._order_tiles_by_box(tiles, rows) == physical
    assert tiles != physical, "测试前提：点数排序与物理顺序不同"


def test_order_tiles_by_box_falls_back_when_multiset_differs():
    tiles = ["2万", "4万", "5筒"]
    rows = [{"tile": "2万", "box": [300, 700, 380, 860]}, {"tile": "4万", "box": [100, 700, 180, 860]},
            {"tile": "白板", "box": [200, 700, 280, 860]}]   # 把 5筒 认成了 白板
    assert LS._order_tiles_by_box(tiles, rows) == tiles


def test_order_tiles_by_box_falls_back_when_occluded_rows_missing():
    tiles = ["2万", "4万", "5筒"]
    rows = [{"tile": "5筒", "box": [300, 700, 380, 860]}, {"tile": "2万", "box": [100, 700, 180, 860]}]
    assert LS._order_tiles_by_box(tiles, rows) == tiles


def test_filter_hand_band_history_drops_hand_band_rows_only():
    """R8-P13：中心落在本家手牌带（cy/h>=0.64，如手牌带误锁的 5筒）不进未归属历史；桌面行保留。"""
    hist = [
        {"track_id": 8, "tile": "5筒", "box": [480, 672, 580, 752]},    # cy=712 / 1080 = 0.659 手牌带
        {"track_id": 1, "tile": "西风", "box": [950, 420, 1030, 480]},  # cy=450 / 1080 = 0.417 桌面
    ]
    out = LS._filter_hand_band_history(hist, [], 1920, 1080)
    assert [r["tile"] for r in out] == ["西风"]
    assert LS._filter_hand_band_history([], [], 1920, 1080) == []


def test_drop_stale_occluded_history_removes_only_long_missing_occluded():
    """R8-P14：occluded 且 misses>8 的残留去掉；active 即使 misses 大、occluded 但 misses≤8 都保留。"""
    class T:
        def __init__(self, tid, st, m):
            self.track_id, self.state, self.misses = tid, st, m

    hist = [
        {"track_id": 1, "tile": "西风"},
        {"track_id": 2, "tile": "白板"},
        {"track_id": 3, "tile": "北风"},
        {"track_id": 4, "tile": "发财"},
    ]
    tracks = [T(1, "occluded", 9), T(2, "occluded", 4), T(3, "active", 12), T(4, "active", 0)]
    out = LS._drop_stale_occluded_history(hist, tracks, max_misses=8)
    assert [r["track_id"] for r in out] == [2, 3, 4]
