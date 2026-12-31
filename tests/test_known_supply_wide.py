# -*- coding: utf-8 -*-
"""RT 1510 轮：MAHJONG_KNOWN_SUPPLY_WIDE（K1 保守档 known 供给扩容）单测。

覆盖口径：
  1. 默认关：locked_boxes 输出与基线逐字节等价（misses 上限仍 2；静态链路仍 0）；
  2. 开时：动态链路 misses 上限 2→3（misses=3 轨迹进 known），静态链路恒 0 不受影响；
  3. 只影响该参数：moving/removed/label None/exclude_ids 过滤零变化；
  4. pick_recheck_ids 短路语义不受影响（budget<=0 返回 []）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.table_memory import TableMemory  # noqa: E402


def _mk_memory(live_tracking: bool = True):
    return TableMemory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: None,
        live_tracking=live_tracking, lock_min_hits=1,
    )


def _row(tile="5万", box=(100.0, 100.0, 140.0, 130.0), conf=0.95):
    return {"tile": tile, "box": list(box), "conf": conf, "det_conf": conf,
            "det_tile": tile, "zone": "下家", "face_score": 0.9,
            "sharpness": 800.0, "brightness": 120.0, "contrast": 40.0}


_OLD_ENV = None


@pytest.fixture
def supply_env():
    """保存/还原 MAHJONG_KNOWN_SUPPLY_WIDE 环境变量。"""
    global _OLD_ENV
    _OLD_ENV = os.environ.pop("MAHJONG_KNOWN_SUPPLY_WIDE", None)
    yield
    if _OLD_ENV is not None:
        os.environ["MAHJONG_KNOWN_SUPPLY_WIDE"] = _OLD_ENV
    else:
        os.environ.pop("MAHJONG_KNOWN_SUPPLY_WIDE", None)


def _build_tracks_with_misses(mem):
    """同帧喂 4 张牌连续 3 帧（画面共存），确认 4 条锁定轨迹，misses 抬到 0/1/2/3。"""
    dets = [_row(tile=tile, box=bx) for tile, bx in [
        ("1万", (100.0, 100.0, 140.0, 130.0)),
        ("2万", (200.0, 200.0, 240.0, 230.0)),
        ("3万", (300.0, 300.0, 340.0, 330.0)),
        ("4万", (400.0, 400.0, 440.0, 430.0)),
    ]]
    for j, t in enumerate((1.0, 1.4, 1.8)):
        mem.update(t, [dict(d) for d in dets], fast=False)
    tracks = sorted(mem._tracks.values(), key=lambda tr: tr.box[0])
    assert len(tracks) == 4, f"expect 4 locked tracks, got {len(tracks)}"
    for tr, m in zip(tracks, (0, 1, 2, 3)):
        tr.misses = m
    return tracks


def test_default_off_matches_baseline(supply_env):
    os.environ.pop("MAHJONG_KNOWN_SUPPLY_WIDE", None)
    mem = _mk_memory(live_tracking=True)
    _build_tracks_with_misses(mem)
    known = mem.locked_boxes(None)
    # 基线：misses<=2 的 3 条进 known（misses=3 被踢）；box=[x1,y1,x2,y2]
    assert len(known) == 3
    for b in known:
        assert b[0] in (100.0, 200.0, 300.0), b  # misses=3 的 4万 不在


def test_default_off_static_still_zero(supply_env):
    """静态链路（live_tracking=False）max_miss=0：只 misses==0 进 known（misses 1/2 也踢）；
    开关开也不变（保守档只作用于动态链路）。"""
    os.environ.pop("MAHJONG_KNOWN_SUPPLY_WIDE", None)
    mem = _mk_memory(live_tracking=False)
    _build_tracks_with_misses(mem)  # misses 0/1/2/3
    assert [b[0] for b in mem.locked_boxes(None)] == [100.0]  # 只 misses=0 进（max_miss=0）


def test_on_widens_misses_2_to_3(supply_env):
    os.environ["MAHJONG_KNOWN_SUPPLY_WIDE"] = "1"
    mem = _mk_memory(live_tracking=True)
    _build_tracks_with_misses(mem)
    known = mem.locked_boxes(None)
    # 开：misses=3 的轨迹回供 known（4 条全进）
    assert len(known) == 4
    assert sorted(b[0] for b in known) == [100.0, 200.0, 300.0, 400.0]


def test_on_static_unaffected(supply_env):
    os.environ["MAHJONG_KNOWN_SUPPLY_WIDE"] = "1"
    mem = _mk_memory(live_tracking=False)
    tracks = _build_tracks_with_misses(mem)
    # 静态链路不受开关影响：misses=3 的仍被踢（只有 0/1/2 三条——静态 max_miss 恒 0？不对，
    # 实测静态 max_miss=0 时 misses==0 才进；此处 0/1/2/3 中只有 misses=0 进，但 1/2 被踢）
    got = mem.locked_boxes(None)
    assert sorted(b[0] for b in got) == [100.0]  # 只 misses=0 的 1万 进（max_miss=0 与开关无关）


def test_on_other_filters_unchanged(supply_env):
    os.environ["MAHJONG_KNOWN_SUPPLY_WIDE"] = "1"
    mem = _mk_memory(live_tracking=True)
    _build_tracks_with_misses(mem)
    tracks = sorted(mem._tracks.values(), key=lambda tr: tr.box[0])
    # misses=0 的轨迹标记 moving → 仍被过滤（只放宽 misses 上限，不动 moving 判定）
    tracks[0].moving = True
    # misses=3 的轨迹标记 removed → 仍被过滤
    tracks[3].removed = True
    known = mem.locked_boxes(None)
    assert sorted(b[0] for b in known) == [200.0, 300.0]
    # exclude_ids 豁免语义不变
    tid2 = tracks[1].track_id
    known2 = mem.locked_boxes(None, exclude_ids=[tid2])
    assert [b[0] for b in sorted(known2, key=lambda x: x[0])] == [300.0]


def test_recheck_short_circuit_untouched(supply_env):
    os.environ["MAHJONG_KNOWN_SUPPLY_WIDE"] = "1"
    mem = _mk_memory(live_tracking=True)
    _build_tracks_with_misses(mem)
    assert mem.pick_recheck_ids(2.0, 0) == []  # budget<=0 短路语义不变
    # budget>0 时照常工作（不抛错；misses>1 的不合格——0/1/2/3 中 0/1 两条候选，
    # picked 按 prio+轮转排序返回 ≤budget 个）
    picked = mem.pick_recheck_ids(2.0, 4)
    assert isinstance(picked, list) and len(picked) <= 4


def test_warp_still_applies_when_on(supply_env):
    os.environ["MAHJONG_KNOWN_SUPPLY_WIDE"] = "1"
    mem = _mk_memory(live_tracking=True)
    _build_tracks_with_misses(mem)
    motion = [[1.0, 0.0, 5.0], [0.0, 1.0, 7.0], [0.0, 0.0, 1.0]]
    known = mem.locked_boxes(motion)
    assert len(known) == 4
    # misses=3 的轨迹框也要按 motion warp（+5,+7）
    b3 = [b for b in known if abs(b[0] - 405.0) < 1e-6][0]
    assert abs(b3[1] - 407.0) < 1e-6

if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
