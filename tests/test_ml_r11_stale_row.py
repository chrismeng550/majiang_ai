# -*- coding: utf-8 -*-
"""ML R11：MAHJONG_STALE_ROW_RELEASE 陈旧行释放/重绑候选单测。

覆盖：关闭态双缓存快照 SHA256 逐字节一致、释放触发/从牌河链移除、保护名单、
复活（连续 2 帧重新匹配）、重绑接管与防级联、距离/张数/同名门槛、每帧上限、
模式解析。行为用例直接构造轨迹状态并走 update() 尾部扫描，避免关联层吸收干扰。
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.table_memory import ACTIVE, TableMemory, TileTrack  # noqa: E402
from mahjong.tiles import BASIC_TILE_NAMES  # noqa: E402

# 改前（HEAD=f46327c，未接入候选）实测双缓存回放快照 SHA256
PRE_EDIT_SHA = {
    "dense": "65dbc45da2245031e52abc32d6c9b25798ee14aa0cb60b28823a3516f151828b",
    "sparse": "f678c00350f50889ebd1ab0994b9caf316deaa58337ab8253841cbcc673f2223",
}


def _mem(mode):
    saved = os.environ.get("MAHJONG_STALE_ROW_RELEASE")
    if mode is None:
        os.environ.pop("MAHJONG_STALE_ROW_RELEASE", None)
    else:
        os.environ["MAHJONG_STALE_ROW_RELEASE"] = mode
    try:
        return TableMemory({str(t): 4 for t in BASIC_TILE_NAMES},
                           turn_order=("我", "下家", "对家", "上家"), ownership=False)
    finally:
        if saved is None:
            os.environ.pop("MAHJONG_STALE_ROW_RELEASE", None)
        else:
            os.environ["MAHJONG_STALE_ROW_RELEASE"] = saved


def _tr(tid, label, x, first_t, seq, misses=0, hits=5, y=300.0, w=90.0, **kw):
    tr = TileTrack(tid, seq, [x, y, x + w, y + w * 1.3], "下家", first_t,
                   [x, y, x + w, y + w * 1.3], first_t + 0.6)
    tr.label = label
    tr.label_source = "auto"
    tr.confirmed = True
    tr.decided = True
    tr.state = ACTIVE
    tr.hits = hits
    tr.misses = misses
    for k, v in kw.items():
        setattr(tr, k, v)
    return tr


def _put(m, *trs):
    m._mark_deal(9.0, sticky=False)   # 已发牌：这些轨迹不是「开局就有」
    for tr in trs:
        m._tracks[tr.track_id] = tr
        m._last_t = max(float(m._last_t or 0.0), tr.last_t)


def _row(tile, x, y=300.0, w=90.0, conf=0.9):
    return {"box": [x, y, x + w, y + w * 1.3], "tile": tile, "conf": conf,
            "cls_tile": tile, "cls_conf": conf, "det_tile": tile, "det_conf": conf,
            "cls_skipped": False, "zone": "下家"}


def _chain_ids(m):
    return {tr.track_id for tr in m._chain()}


def test_default_off_and_dual_cache_snapshot_sha256():
    saved = dict(os.environ)
    try:
        os.environ.pop("MAHJONG_STALE_ROW_RELEASE", None)
        assert _mem(None).stale_row_mode == ""
        assert _mem("0").stale_row_mode == ""
        sys.path.insert(0, str(ROOT / "outputs/handoff_1226/ML_r11/scripts"))
        sys.path.insert(0, str(ROOT / "outputs/pkg_live"))
        import stale_row_off_snapshot as S
        missing = [c for c in S.CACHES.values() if not (ROOT / "outputs/pkg_live" / c).exists()]
        if missing:
            pytest.skip(f"改前基准缓存缺失（未随库）：{missing}，跳过逐位比对")
        for name, cache in S.CACHES.items():
            h, _ = S.snap(cache)
            assert h == PRE_EDIT_SHA[name], (name, h)
    finally:
        os.environ.clear()
        os.environ.update(saved)


def test_off_mode_never_touches_tracks():
    m = _mem("0")
    o = _tr(1, "西风", 400.0, 10.0, 1, misses=4)
    n = _tr(2, "北风", 455.0, 11.0, 2, misses=0, hits=3)
    _put(m, o, n)
    m.update(12.0, [], motion=None, fast=False)
    assert not o.ghost_stale and o.srr_cnt == 0
    assert m._stale_row_events == []
    assert 1 in _chain_ids(m)


def test_release_ghosts_row_and_removes_from_chain():
    m = _mem("1")
    assert m.stale_row_mode == "release"
    o = _tr(1, "西风", 400.0, 10.0, 1, misses=3)
    n = _tr(2, "北风", 455.0, 11.0, 2, misses=0, hits=3)
    _put(m, o, n)
    assert 1 in _chain_ids(m)
    m.update(12.0, [], motion=None, fast=False)
    assert o.ghost_stale is True and o.ghost_hits == 0
    assert 1 not in _chain_ids(m)
    assert 2 in _chain_ids(m)
    ev = m._stale_row_events
    assert ev and ev[0]["mode"] == "release" and ev[0]["old"] == 1 and ev[0]["new"] == 2
    assert any(f["track_id"] == 1 and "释放" in f["reason"] for f in m.fixes)


def test_revive_after_two_consecutive_matches():
    m = _mem("1")
    o = _tr(1, "西风", 400.0, 10.0, 1, misses=3)
    n = _tr(2, "北风", 455.0, 11.0, 2, misses=0, hits=3)
    _put(m, o, n)
    m.update(12.0, [], motion=None, fast=False)
    assert o.ghost_stale is True
    # 旧行位置重新被连续看到：第 1 帧仍 ghost，第 2 帧复活
    m.update(12.3, [_row("西风", 400.0)], motion=None, fast=False)
    tr1 = m._tracks.get(1)
    assert tr1 is not None
    hit1 = tr1.ghost_stale and tr1.ghost_hits == 1
    m.update(12.6, [_row("西风", 400.0)], motion=None, fast=False)
    tr1 = m._tracks.get(1)
    assert hit1 and tr1.ghost_stale is False and tr1.ghost_hits == 0


def test_six_protections_never_released():
    for kw in ({"user_fixed": True}, {"event_frozen": True}, {"mark_key": "mk"},
               {"claimed": True}, {"meld_id": 5}, {"pending_association": True}):
        m = _mem("1")
        o = _tr(1, "西风", 400.0, 10.0, 1, misses=3, **kw)
        n = _tr(2, "北风", 455.0, 11.0, 2, misses=0, hits=3)
        _put(m, o, n)
        m.update(12.0, [], motion=None, fast=False)
        assert not o.ghost_stale, kw
        assert m._stale_row_events == [] or not [e for e in m._stale_row_events if e["old"] == 1], kw


def test_thresholds_far_fewmiss_samepos_and_min_new_hits():
    # 距离过远（>stale_row_dist）
    m = _mem("1")
    o = _tr(1, "西风", 400.0, 10.0, 1, misses=4)
    n = _tr(2, "北风", 400.0 + 300.0, 11.0, 2, misses=0, hits=4)
    _put(m, o, n)
    m.update(12.0, [], motion=None, fast=False)
    assert not o.ghost_stale

    # miss 不足（2 < stale_row_min_misses=3）
    m2 = _mem("1")
    o2 = _tr(1, "西风", 400.0, 10.0, 1, misses=1)
    n2 = _tr(2, "北风", 455.0, 11.0, 2, misses=0, hits=4)
    _put(m2, o2, n2)
    m2.update(12.0, [], motion=None, fast=False)   # o2.misses→2 仍 <3
    assert not o2.ghost_stale

    # 同名且几乎同位：不越权（hist_dedup 负责）
    m3 = _mem("1")
    o3 = _tr(1, "西风", 400.0, 10.0, 1, misses=3)
    n3 = _tr(2, "西风", 405.0, 11.0, 2, misses=0, hits=4)
    _put(m3, o3, n3)
    m3.update(12.0, [], motion=None, fast=False)
    assert not o3.ghost_stale and m3._stale_row_events == []

    # 新行 hits 不足（<stale_row_new_hits=2）
    m4 = _mem("1")
    o4 = _tr(1, "西风", 400.0, 10.0, 1, misses=3)
    n4 = _tr(2, "北风", 455.0, 11.0, 2, misses=0, hits=1)
    _put(m4, o4, n4)
    m4.update(12.0, [], motion=None, fast=False)
    assert not o4.ghost_stale


def test_rebind_takes_label_position_and_removes_new():
    m = _mem("rebind")
    assert m.stale_row_mode == "rebind"
    o = _tr(1, "西风", 400.0, 10.0, 1, misses=3)
    n = _tr(2, "北风", 455.0, 11.0, 2, misses=0, hits=3)
    _put(m, o, n)
    m.update(12.0, [], motion=None, fast=False)
    assert o.label == "北风" and o.label_source == "stale_rebind"
    assert o.box[0] == 455.0 and not o.ghost_stale
    assert 2 not in m._tracks   # 新行被合并消失（本帧末 purge 删除）
    ids = _chain_ids(m)
    assert ids == {1}, f"重绑后牌河应只剩一条行: {ids}"
    assert any(f["track_id"] == 1 and "重绑" in f["reason"] and f["to"] == "北风" for f in m.fixes)


def test_no_cascade_max_changes_and_max_per_frame():
    # 同一旧行最多处理一次（srr_cnt 上限）
    m = _mem("rebind")
    o = _tr(1, "西风", 400.0, 10.0, 1, misses=3, srr_cnt=m.stale_row_max_changes)
    n = _tr(2, "北风", 455.0, 11.0, 2, misses=0, hits=3)
    _put(m, o, n)
    m.update(12.0, [], motion=None, fast=False)
    assert o.label == "西风" and o.label_source == "auto" and m._stale_row_events == []

    # 本帧已被合并掉的行不得再当“旧行”连环改名
    m2 = _mem("rebind")
    o1 = _tr(1, "西风", 400.0, 10.0, 1, misses=3)
    n1 = _tr(2, "北风", 455.0, 11.0, 2, misses=3, hits=3)   # 也会先被 3 接管？顺序按 track_id：o1↔n1 先配
    n2 = _tr(3, "红中", 510.0, 11.5, 3, misses=0, hits=3)
    _put(m2, o1, n1, n2)
    m2.update(12.0, [], motion=None, fast=False)
    ev_olds = [e["old"] for e in m2._stale_row_events]
    assert ev_olds.count(1) <= 1 and ev_olds.count(2) <= 1
    # 链式改名被切断：id1 最多改一次名
    assert o1.label == "红中" or o1.label == "北风"   # 单次接管（不会 西风→红中→…继续）
    assert o1.srr_cnt <= 1

    # 每帧上限
    m3 = _mem("release")
    m3.stale_row_max_per_frame = 1
    for i in range(1, 5):
        _put(m3, _tr(10 * i + 1, "西风", 100.0 + 400 * i, 10.0, i, misses=4),
             _tr(10 * i + 2, "北风", 155.0 + 400 * i, 11.0, i + 4, misses=0, hits=3))
    m3.update(12.0, [], motion=None, fast=False)
    assert len(m3._stale_row_events) == 1


def test_mode_parsing_env_values():
    saved = dict(os.environ)
    try:
        for v, want in [("0", ""), ("", ""), ("false", ""), ("off", ""), ("no", ""),
                        ("1", "release"), ("release", "release"), ("REBIND", "rebind"),
                        ("rebind", "rebind"), ("on", "release")]:
            assert _mem(v).stale_row_mode == want, (v, want)
    finally:
        os.environ.clear()
        os.environ.update(saved)
