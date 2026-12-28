# -*- coding: utf-8 -*-
"""P3 候选策略纯合成单测（不加载 ONNX/pkl/GT，<10s）。"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "outputs" / "mainline_1228"
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mahjong.tm_models import TileTrack  # noqa: E402
from mahjong.tm_labels import TableMemoryLabelsMixin  # noqa: E402
from mahjong.river_ledger import apply_strict_lock_policy  # noqa: E402
from P3_lock_anchor_policy import (  # noqa: E402
    RECOMMENDED_CONFIG,
    apply_p3_lock_anchor_policy,
    cls_contradicts_label,
    locked_match_gate_score,
)


def _track(tid=1, label="西风", box=(900, 400, 1000, 460), **kw):
    b = list(box)
    return TileTrack(
        track_id=tid, seq=tid, box=b, zone="", first_t=0.0,
        first_box=list(b), last_t=1.0, label=label,
        label_source="auto" if label else "", **kw,
    )


def _fake_memory(tracks=None):
    """构造仅含必要属性/方法的轻量记忆，绑定真实 _match_score 与可插桩钩子。"""
    m = types.SimpleNamespace()
    m._tracks = {t.track_id: t for t in (tracks or [])}
    m._gone = []
    m.fixes = []
    m.gate = 0.45
    m.size_ratio = 2.5
    m.live_tracking = True
    m.settle_tol = 0.14
    m.assoc_min_vel = 0.25
    m.transfer_dist = 4.0
    m.jump_guard_dist = 1.6
    m.rebind_dist = 1.0
    m.revive_gone_move_dist = 1.8
    m.allow_stable_refresh = True
    m.strong_refresh = True
    m.refresh_moved = False
    m.stale_row_mode = ""
    m.ml_r8_stale_replace = False
    m._match_score = types.MethodType(TableMemoryLabelsMixin._match_score, m)
    m._maybe_reid = types.MethodType(lambda self, tr, t: None, m)
    m._apply_copies_rule = types.MethodType(lambda self, t, hand_tiles=None: None, m)
    m._observe = types.MethodType(lambda self, tr, d, t: None, m)
    m._pair_transfers = types.MethodType(lambda self, t, dets, free, tracks, prim, pend: (set(), {}), m)
    m._rebind_occluded = types.MethodType(lambda self, t, dets, free, tracks, prim, pend, amb: set(), m)
    m._revive_gone = types.MethodType(lambda self, t, dets, free, tracks, prim, pend, amb: set(), m)
    m.update = types.MethodType(lambda self, t, rows, **kw: [], m)
    return m


def test_01_default_off_is_strict_noop():
    m = _fake_memory([_track()])
    before = (m.gate, m.transfer_dist, id(m._match_score), id(m._apply_copies_rule), dict(m.__dict__))
    ret = apply_p3_lock_anchor_policy(m)
    assert ret == {}
    assert (m.gate, m.transfer_dist, id(m._match_score), id(m._apply_copies_rule)) == before[:4]
    assert set(m.__dict__) == set(before[4])


def test_02_enabled_returns_effective_config_and_changes_instance():
    m = _fake_memory([_track()])
    ret = apply_p3_lock_anchor_policy(m, enabled=True, config={"guard_transfer_diff_det_conf": 0.75})
    assert ret["guard_transfer_diff_det_conf"] == 0.75
    assert ret["clean_copies_fixes"] is True
    assert m.transfer_dist == RECOMMENDED_CONFIG["transfer_dist"]


def test_03_cls_contradicts_label_basics():
    row = {"cls_tile": "发财", "cls_conf": 0.9, "cls_source": "cls_vote"}
    assert cls_contradicts_label(row, "西风") is True
    assert cls_contradicts_label(row, "发财") is False
    assert cls_contradicts_label({"cls_tile": "发财", "cls_conf": 0.5}, "西风") is False
    # det_tile 绝不作否决依据
    assert cls_contradicts_label({"det_tile": "发财", "det_conf": 0.99}, "西风") is False
    # cls_fast1 默认不算可信证据
    assert cls_contradicts_label({"cls_tile": "发财", "cls_conf": 0.95, "cls_source": "cls_fast1"}, "西风") is False
    assert cls_contradicts_label({"cls_tile": "发财", "cls_conf": 0.95, "cls_source": "cls_fast1"}, "西风", trust_fast1=True) is True
    # cls_skipped 不算
    assert cls_contradicts_label({"cls_tile": "发财", "cls_conf": 0.95, "cls_skipped": True}, "西风") is False


def test_04_locked_match_gate_score_pure_function():
    tr = _track(box=(900, 400, 1000, 460), label="西风")
    kw = dict(base_gate=0.45, locked_gate=0.25, size_ratio=2.5,
              live_tracking=False, settle_tol=0.14, assoc_min_vel=0.25)
    # 相距 0.35 牌宽：base 接受，locked 拒绝
    ref = [900, 400, 1000, 460]
    far = [935, 400, 1035, 460]
    assert locked_match_gate_score(far, ref, tr, **kw) is None
    kw2 = dict(kw, locked_gate=0.45)
    assert locked_match_gate_score(far, ref, tr, **kw2) is not None
    # 非锁定轨迹即使传 locked_gate=0.25 也走 base_gate
    tr_nolabel = _track(label=None)
    assert locked_match_gate_score(far, ref, tr_nolabel, **kw) is not None


def test_05_locked_gate_tightens_only_locked_tracks():
    tr = _track(box=(900, 400, 1000, 460), label="西风")
    m = _fake_memory([tr])
    apply_p3_lock_anchor_policy(m, enabled=True,
                                config={**{k: RECOMMENDED_CONFIG[k] for k in RECOMMENDED_CONFIG},
                                        "locked_gate": 0.25, "guard_transfer_diff_det_conf": 0.0})
    far = [935, 400, 1035, 460]  # 0.35 牌宽
    assert m._match_score(far, tr.box, tr) is None           # 锁定轨迹被收紧
    tr2 = _track(tid=2, box=(900, 400, 1000, 460), label=None)
    assert m._match_score(far, tr2.box, tr2) is not None     # 非锁定轨迹不变
    assert m.gate == 0.45                                     # gate 已恢复


def test_06_motion_normal_tracking_not_broken():
    # 镜头整体平移 100px 后，先 warp 轨迹框，再与检测框匹配（正常跟踪不误伤）
    tr = _track(box=(900, 400, 1000, 460), label="西风")
    m = _fake_memory([tr])
    apply_p3_lock_anchor_policy(m, enabled=True)  # 推荐配置 locked_gate=0.45
    shifted = [1000, 400, 1100, 460]
    assert m._match_score(shifted, tr.box, tr) is None  # 1 牌宽 > gate，必须靠 motion warp 后才匹配
    tr.box = [1000, 400, 1100, 460]  # 模拟 warp_box(tr.box, motion) 的结果
    warped = [1005, 400, 1105, 460]  # 检测框与 warp 后轨迹只差 5px
    assert m._match_score(warped, tr.box, tr) is not None


def test_07_instance_isolation():
    tr = _track()
    a = _fake_memory([tr])
    b = _fake_memory([_track()])
    orig_b_match = id(b._match_score)
    orig_b_dist = b.transfer_dist
    apply_p3_lock_anchor_policy(a, enabled=True, config={"guard_transfer_diff_det_conf": 0.75})
    assert id(b._match_score) == orig_b_match and b.transfer_dist == orig_b_dist
    assert a.transfer_dist == RECOMMENDED_CONFIG["transfer_dist"]


def test_08_copies_fixes_note_not_leaked():
    tr = _track()
    m = _fake_memory([tr])

    def _orig_copies(self, t, hand_tiles=None):
        tr.label = "发财"
        self.fixes.append({"msg": "自动纠正：西风→发财（西风 已出现 5 张）"})
        tr.conflict = True

    m._apply_copies_rule = types.MethodType(_orig_copies, m)
    apply_strict_lock_policy(m)  # v1 先装
    apply_p3_lock_anchor_policy(m, enabled=True, config={**RECOMMENDED_CONFIG, "clean_copies_fixes": True})
    m._apply_copies_rule(1.0, [])
    assert len(m.fixes) == 0
    assert tr.label == "西风"       # 锁后不改名
    assert tr.conflict is True      # conflict 不能恢复（供 fp_filter 隐藏错名行）


def test_09_guard_transfer_filters_highconf_foreign_det():
    tr = _track(label="西风")
    m = _fake_memory([tr])
    captured = {}

    def _orig_transfers(self, t, dets, free, tracks, prim, pend):
        captured["free"] = list(free)
        return set(), {}

    m._pair_transfers = types.MethodType(_orig_transfers, m)
    apply_p3_lock_anchor_policy(m, enabled=True, config={**RECOMMENDED_CONFIG, "guard_transfer_diff_det_conf": 0.65})
    dets = [
        {"box": [900, 400, 1000, 460], "det_tile": "发财", "det_conf": 0.95},  # 高置信异牌 → 排除
        {"box": [1100, 400, 1200, 460], "det_tile": "西风", "det_conf": 0.95},  # 同牌 → 保留
        {"box": [1300, 400, 1400, 460], "det_tile": "发财", "det_conf": 0.30},  # 低置信 → 保留
    ]
    rows = [{"box": d["box"], "det_tile": d["det_tile"], "det_conf": d["det_conf"]} for d in dets]
    m.update(1.0, rows)
    m._pair_transfers(1.0, dets, [0, 1, 2], [tr], {}, {})
    assert captured["free"] == [1, 2]


def test_10_no_future_frame_no_history_preload():
    # 策略函数签名不接收未来帧；enabled=False 不触碰任何历史库
    import inspect
    sig = inspect.signature(apply_p3_lock_anchor_policy)
    assert "enabled" in sig.parameters and "config" in sig.parameters
    m = _fake_memory([_track()])
    apply_p3_lock_anchor_policy(m, enabled=False)
    assert m.fixes == []


def test_11_class_methods_untouched():
    m = _fake_memory([_track()])
    id_match = id(TableMemoryLabelsMixin._match_score)
    id_rule = id(m._apply_copies_rule)
    apply_p3_lock_anchor_policy(m, enabled=True)
    assert id(TableMemoryLabelsMixin._match_score) == id_match
    # 新实例仍是原方法
    m2 = _fake_memory([_track()])
    assert id(m2._apply_copies_rule) != id(m._apply_copies_rule)


def test_12_locked_label_never_changed_by_policy():
    tr = _track(label="北风")
    m = _fake_memory([tr])
    apply_p3_lock_anchor_policy(m, enabled=True)
    for i in range(5):
        m._apply_copies_rule(float(i), [])
        m._observe(tr, {"box": [900, 400, 1000, 460], "det_tile": "发财", "det_conf": 0.99}, float(i))
    assert tr.label == "北风"


def test_13_recommended_config_serializable():
    import json
    s = json.dumps(RECOMMENDED_CONFIG)
    assert json.loads(s) == RECOMMENDED_CONFIG


def test_14_unknown_config_key_rejected():
    m = _fake_memory([_track()])
    with pytest.raises(ValueError):
        apply_p3_lock_anchor_policy(m, enabled=True, config={"bogus_key": 1})
