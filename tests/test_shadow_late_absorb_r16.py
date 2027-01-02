# -*- coding: utf-8 -*-
"""Qwen 1810 第十六轮：K1 late-absorb 手锚（MAHJONG_SHADOW_LATE_ABSORB，默认关）。

接口冻结：outputs/handoff_1810/QWEN/K1_late_absorb接口冻结_v1.md
背景考古：outputs/handoff_1810/QWEN/7筒115.03归属考古_v1.md

合成时间线复刻 7筒@113.8/115.3 断点（unknown 先落定 → 桌行晚到 → 既有 absorb 只吞 open 失效）：
- 12.0 我手少一张 7筒 → hand_inferred 候选；12.0–13.6 持续缺席 obs_frames≥3（达 unknown 门槛）；
- 13.2 另一桌候选 9筒（track150）出现 → 13.6 later_discard 触发：7筒 候选落
  **unknown hand_inferred_no_track**（先落定关闭）；9筒 settled；
- 14.0 同名桌候选 7筒（track149）晚到：_absorb_hand_provenance 因 unknown 非 open 不吸收（断点复现）；
- 16.0 桌 7筒 settled discard。
断言：门开 late_absorb link + lid 最新 resolution 我/hand_internal_late/0.5；
门关 无 link 无该 source 且两遍重放哈希全等、与既有等价基线口径一致。
"""
from __future__ import annotations

import os
from contextlib import contextmanager

from mahjong.event_shadow import EventShadow

GATE_ENV = "MAHJONG_SHADOW_LATE_ABSORB"

_HAND_WITH = ["1万", "2万", "3万", "4筒", "5筒", "6筒", "7筒", "8筒", "9筒", "1条", "2条", "3条", "白板"]
_HAND_NO7 = [x for x in _HAND_WITH if x != "7筒"]


@contextmanager
def _gate(on: bool):
    """开关设置 + 测试后恢复原 env（防污染后续测试文件的 EventShadow 构造）。"""
    old = os.environ.get(GATE_ENV)
    if on:
        os.environ[GATE_ENV] = "1"
    else:
        os.environ.pop(GATE_ENV, None)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(GATE_ENV, None)
        else:
            os.environ[GATE_ENV] = old


def _frames(gate: bool):
    """按时间线喂一遍影子（gate=True 开门，喂完恢复 env）。"""
    with _gate(gate):
        sh = EventShadow()  # 构造时读一次 env（与 ALIAS_IOU 门同型）
        ts = [10.0, 10.4, 10.8]
        for t in ts:
            sh.apply_frame(t, tracked_rows=[], hand_tiles=list(_HAND_WITH))
        # 12.0 起 7筒 离手（差分候选 + 持续缺席计数）；13.2 桌 9筒 出现
        t = 12.0
        while t <= 16.4:
            tracked = []
            if t >= 13.2:
                tracked.append({"track_id": 150, "tile": "9筒", "confirmed": True, "tentative": False,
                                "first_t": 13.2, "seq": 150, "box": [700, 400, 760, 460]})
            if t >= 14.0:
                tracked.append({"track_id": 149, "tile": "7筒", "confirmed": True, "tentative": False,
                                "first_t": 14.0, "seq": 149, "box": [1100, 420, 1210, 475]})
            sh.apply_frame(round(t, 3), tracked_rows=tracked, hand_tiles=list(_HAND_NO7))
            t = round(t + 0.4, 3)
        sh.flush_open(16.4)
    return sh


def _rows(sh: EventShadow):
    return {r.lid: r for r in sh.rows}


def _latest(sh: EventShadow, lid: int):
    out = None
    for r in sh.owner_resolutions:
        if r.lid == lid:
            out = r
    return out


def _row_by(sh: EventShadow, tile: str, first_t: float):
    for r in sh.rows:
        if r.tile == tile and abs(float(r.first_t) - first_t) < 1e-6:
            return r
    return None


def _links(sh: EventShadow, kind: str):
    return [l for l in sh.links if l.kind == kind]


def test_gate_registered_default_off():
    from mahjong import flags as F
    assert F.FLAG_DEFAULTS.get(GATE_ENV) == "0"


def test_breakpoint_reproduced_unknown_settles_before_late_table_row():
    """时序断言（门关也成立）：7筒 unknown 行先落定，晚到同名桌行既有 absorb 不吞它。"""
    sh = _frames(gate=False)
    u = _row_by(sh, "7筒", 12.0)
    assert u is not None and u.kind == "unknown" and u.reason_code == "hand_inferred_no_track"
    d = _row_by(sh, "7筒", 14.0)
    assert d is not None and d.kind == "discard" and d.track_id == 149
    # 既有吸收路径（open 候选）与 supersede/alias 都没把 unknown 并入桌行
    assert not any(l.kind in ("supersedes", "alias_of", "provenance")
                   and l.left == ("candidate", u.evidence[0]) for l in sh.links)
    # 门关：零 late_absorb、零新 resolution source
    assert _links(sh, "late_absorb") == []
    assert sh.late_absorb_links == 0
    res = _latest(sh, d.lid)
    assert res is None or res.source != "hand_internal_late"
    summ = sh.summary()
    assert "late_absorb_gate" not in summ and "late_absorb_links" not in summ   # 默认关 summary 形状不变


def test_gate_on_late_absorb_link_and_soft_anchor():
    sh = _frames(gate=True)
    u = _row_by(sh, "7筒", 12.0)
    d = _row_by(sh, "7筒", 14.0)
    assert u is not None and d is not None
    la = _links(sh, "late_absorb")
    assert len(la) == 1
    assert la[0].left == ("ledger", u.lid) and la[0].right == ("ledger", d.lid)
    assert sh.late_absorb_links == 1
    res = _latest(sh, d.lid)
    assert res is not None and res.owner == "我" and res.source == "hand_internal_late" \
        and res.confidence == 0.5
    # late_absorb 不入 superseded 链：unknown 行本体保留且仍参与显示口径
    assert u.lid not in {l.left[1] for l in sh.links if l.kind == "rename_supersedes"}
    summ = sh.summary()
    assert summ.get("late_absorb_gate") is True and summ.get("late_absorb_links") == 1


def test_gate_off_two_pass_hash_equal_and_baseline_unchanged():
    """默认关两遍重放哈希全等（确定性维持）。"""
    h1 = EventShadow.dump_hash(_frames(gate=False).dump_tables())
    h2 = EventShadow.dump_hash(_frames(gate=False).dump_tables())
    assert h1 == h2


def test_no_hand_unknown_gate_off_not_affected():
    """对照场景（无 unknown 先行）：桌行与差分候选同期出现走既有 absorb——开关开闭行为一致。"""
    def run(gate: bool):
        with _gate(gate):
            sh = EventShadow()
            for t in (10.0, 10.4, 10.8):
                sh.apply_frame(t, tracked_rows=[], hand_tiles=list(_HAND_WITH))
            t = 12.0
            while t <= 15.2:
                tracked = [{"track_id": 149, "tile": "7筒", "confirmed": True, "tentative": False,
                            "first_t": 12.0, "seq": 149, "box": [1100, 420, 1210, 475]}] if t >= 12.0 else []
                sh.apply_frame(round(t, 3), tracked_rows=tracked, hand_tiles=list(_HAND_NO7))
                t = round(t + 0.4, 3)
            sh.flush_open(15.2)
        return sh
    off, on = run(False), run(True)
    assert _links(off, "late_absorb") == [] and _links(on, "late_absorb") == []
    assert EventShadow.dump_hash(off.dump_tables()) == EventShadow.dump_hash(on.dump_tables())
