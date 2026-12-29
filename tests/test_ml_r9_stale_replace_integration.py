# -*- coding: utf-8 -*-
"""ML R9：ML R8 s2_prod 接入 TableMemory._observe 的生产开关/保护/防抖/回退一致性单测。"""
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.table_memory import TableMemory, TileTrack  # noqa: E402
from mahjong.tiles import BASIC_TILE_NAMES  # noqa: E402

# 改动前（git 未改 table_memory.py 时）用同脚本生成的 120 帧回放快照 SHA256
PRE_EDIT_OFF_SHA256 = "5e2c3da0c1e632a1ed5debe312533ecaabd7b5ed551974c8478d495a0235231d"


def _mem(**kw):
    copies = {str(t): 4 for t in BASIC_TILE_NAMES}
    return TableMemory(
        copies, turn_order=("我", "下家", "对家", "上家"), start_player="我",
        ownership=False, **kw,
    )


def _track(tid=1, label="西风"):
    tr = TileTrack(tid, 1, [100.0, 100.0, 180.0, 200.0], "下家", 0.0, [100.0, 100.0, 180.0, 200.0], 0.0)
    tr.label = label
    tr.label_source = "auto"
    tr.confirmed = True
    tr.hits = 6
    return tr


def _det(tile, conf=0.99, det_tile=None, **kw):
    d = {"box": [100.0, 100.0, 180.0, 200.0], "tile": tile, "conf": 0.9,
         "cls_tile": tile, "cls_conf": conf, "det_tile": det_tile if det_tile is not None else tile,
         "cls_skipped": False}
    d.update(kw)
    return d


def test_default_off_and_byte_identical_off_snapshot(monkeypatch):
    monkeypatch.delenv("MAHJONG_ML_R8_STALE_REPLACE", raising=False)
    m0 = _mem()
    assert m0.ml_r8_stale_replace is False and m0._stale_replace_state is None

    sys.path.insert(0, str(ROOT / "outputs/handoff_1226/ML_r9/scripts"))
    sys.path.insert(0, str(ROOT / "outputs/pkg_live"))
    _v5 = ROOT / "outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl"
    if not _v5.exists():
        pytest.skip("改前基准缓存 cache_dyn_40_100_s3_v5.pkl 不在本机（仅旧机器/未随库），跳过逐位比对")
    import off_snapshot as S

    hashes = []
    for val in (None, "0", "false", "off"):
        h, _ = S.snap_for_env(val)
        hashes.append(h)
        m = _mem()
        if m.ml_r8_stale_replace:
            pytest.fail("开关应默认关闭")
        assert m._stale_replace_state is None
    # 非 1/true/on/yes 的值（如 off）也按关闭处理
    assert len(set(hashes)) == 1 and hashes[0] == PRE_EDIT_OFF_SHA256, hashes
    monkeypatch.undo()


def test_env_truthy_values(monkeypatch):
    for v in ("1", "true", "on", "yes"):
        monkeypatch.setenv("MAHJONG_ML_R8_STALE_REPLACE", v)
        assert _mem().ml_r8_stale_replace is True
    for v in ("0", "", "false", "no"):
        monkeypatch.setenv("MAHJONG_ML_R8_STALE_REPLACE", v)
        assert _mem().ml_r8_stale_replace is False


def test_on_triggers_replace_sets_fields_and_fix(monkeypatch):
    monkeypatch.setenv("MAHJONG_ML_R8_STALE_REPLACE", "1")
    m = _mem()
    tr = _track(label="西风")
    m._observe(tr, _det("北风", 0.995), 10.0)
    assert tr.label == "西风" and tr.label_source == "auto"
    m._observe(tr, _det("北风", 0.998), 10.3)
    assert tr.label == "北风" and tr.label_source == "ml_r8_replace"
    assert tr.votes == {"北风": 0.998}
    assert tr.conflict is False and tr.label_conflict is None
    r8_fixes = [f for f in m.fixes if f["reason"] == "R8连续高置信分类冲突替换"]
    assert len(r8_fixes) == 1
    assert r8_fixes[0]["from"] == "西风" and r8_fixes[0]["to"] == "北风" and r8_fixes[0]["track_id"] == tr.track_id


def test_six_protected_flags_never_replaced(monkeypatch):
    monkeypatch.setenv("MAHJONG_ML_R8_STALE_REPLACE", "1")
    m = _mem()
    flags = [{"user_fixed": True}, {"event_frozen": True}, {"mark_key": "u1"},
             {"claimed": True}, {"meld_id": 3}, {"pending_association": True}]
    for i, fl in enumerate(flags):
        tr = _track(tid=100 + i, label="西风")
        for k, v in fl.items():
            setattr(tr, k, v)
        for step in range(8):
            m._observe(tr, _det("北风", 0.999), 10.0 + step * 0.5)
        assert tr.label == "西风" and tr.label_source == "auto", fl
    assert not [f for f in m.fixes if f["reason"] == "R8连续高置信分类冲突替换"]


def test_cooldown_1p5s_and_max_changes_2(monkeypatch):
    monkeypatch.setenv("MAHJONG_ML_R8_STALE_REPLACE", "1")
    m = _mem()
    tr = _track(label="西风")
    # 第一次替换：10.0 / 10.3 -> 10.3 变 北风
    m._observe(tr, _det("北风", 0.99), 10.0)
    m._observe(tr, _det("北风", 0.99), 10.3)
    assert tr.label == "北风"
    # 冷却 1.5s 内（10.4 / 11.0 / 11.5 / 11.7）全部拦下，不改成 西风
    for tt in (10.4, 11.0, 11.5, 11.7):
        m._observe(tr, _det("西风", 0.99), tt)
        assert tr.label == "北风", f"t={tt} 冷却被突破"
    # 冷却后（>=11.8）重新累计 2 帧（11.85 / 12.2）才允许第二次替换
    m._observe(tr, _det("西风", 0.99), 11.85)
    assert tr.label == "北风"
    m._observe(tr, _det("西风", 0.99), 12.2)
    assert tr.label == "西风"
    # 已达单轨迹最多 2 次：再过冷却后也不能第 3 次改回 北风
    for tt in (13.0, 14.0, 14.3, 16.0, 16.3):
        m._observe(tr, _det("北风", 0.99), tt)
        assert tr.label == "西风"
    r8_fixes = [f for f in m.fixes if f["reason"] == "R8连续高置信分类冲突替换"]
    assert len(r8_fixes) == 2


def test_cls_skipped_frames_do_not_use_cls_evidence(monkeypatch):
    monkeypatch.setenv("MAHJONG_ML_R8_STALE_REPLACE", "1")
    m = _mem()
    tr = _track(label="西风")
    # 即使 d 里残留 cls_tile/cls_conf，只要 cls_skipped=True 就不作为新分类证据
    for i in range(8):
        m._observe(tr, _det("西风", 0.999, cls_tile="北风", cls_skipped=True), 10.0 + i * 0.3)
    assert tr.label == "西风"
    assert tr.label_source == "auto"


def test_reset_clears_state_and_runtime_off_stops(monkeypatch):
    monkeypatch.setenv("MAHJONG_ML_R8_STALE_REPLACE", "1")
    m = _mem()
    tr = _track(label="西风")
    m._observe(tr, _det("北风", 0.99), 10.0)   # streak=1，state 已创建
    assert m._stale_replace_state is not None and len(m._stale_replace_state.tracks) == 1
    m.reset()
    assert m._stale_replace_state.tracks == {}

    tr2 = _track(tid=2, label="西风")
    m.ml_r8_stale_replace = False   # 运行时关断
    for i in range(6):
        m._observe(tr2, _det("北风", 0.99), 20.0 + i * 0.3)
    assert tr2.label == "西风"
    assert m._stale_replace_state.tracks == {}


def test_mem_update_end_to_end_off_vs_on(monkeypatch):
    def run(on):
        monkeypatch.setenv("MAHJONG_ML_R8_STALE_REPLACE", "1" if on else "0")
        m = _mem()   # 默认 strong_refresh=False，隔离被测钩子
        # 连续多帧观测同一框，前期给 西风、后期给高置信 北风
        for i in range(14):
            tile = "西风" if i < 4 else "北风"
            m.update(10.0 + i * 0.3, [_det(tile, 0.99)], motion=None, fast=False)
        labels_src = [tr.label_source for tr in m._tracks.values() if tr.live]
        return [tr.label for tr in m._tracks.values() if tr.live], labels_src, [
            f for f in m.fixes if f["reason"] == "R8连续高置信分类冲突替换"
        ]

    lbl_off, src_off, fix_off = run(False)
    lbl_on, src_on, fix_on = run(True)
    assert "ml_r8_replace" not in src_off and len(fix_off) == 0
    assert "ml_r8_replace" in src_on and len(fix_on) >= 1
    assert lbl_off != lbl_on or fix_on[0]["from"] != fix_on[0]["to"]
