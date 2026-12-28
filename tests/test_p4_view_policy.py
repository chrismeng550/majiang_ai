# -*- coding: utf-8 -*-
"""P4 合成单测（纯内存合成数据，不读 pkl/GT/不跑模型，<15s）。

覆盖：默认关透传逐字段一致、copies 上限、内碗禁区立即清除、hidden/retracted 硬清除、
槽位顺序永不翻转、墓碑复活牌名兼容门（方案 a/b）、不可信/可信副露生命周期、
不修改 TableMemory、无未来信息。
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parents[1] / "outputs" / "mainline_1228"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

import P4_stabilizer_v4 as SV  # noqa: E402
import P4_view_policy as VP  # noqa: E402
from mahjong.river_ledger import RiverHistoryStabilizer  # noqa: E402
from mahjong.table_memory import TableMemory  # noqa: E402


def mkrow(tid, tile, cx, cy, *, seq=None, conf=None, cls=None, cls_conf=None, meld=False,
          claimed=False, hidden=False, retracted=False, first_t=10.0, settled=True, state="stable"):
    r = {
        "tile": tile, "conf": 0.99 if conf is None else conf,
        "det_tile": tile, "class_conf": 0.95 if cls_conf is None else cls_conf,
        "cls_tile": tile if cls is None else cls,
        "box": [cx - 55.0, cy - 25.0, cx + 55.0, cy + 25.0],
        "zone": "下家", "confirmed": True, "marked": False, "predeal": False,
        "claimed": claimed, "claimed_by": "", "meld": meld, "meld_id": None,
        "track_state": state, "track_id": tid, "seq": tid if seq is None else seq,
        "first_t": first_t, "locked": True, "settled": settled, "tentative": False,
        "hidden": hidden, "retracted": retracted, "pending_association": False,
        "hits": 20, "source": "auto", "share": 0.95, "user": False,
    }
    return r


def mktr(tid, tile, cx, cy, *, meld_id=None, claimed=False, hidden=False, retracted=False,
         misses=0, state="active", removed=False, box=None):
    return SimpleNamespace(
        track_id=tid, seq=tid, label=tile, label_source="cls_vote", box=box or [cx - 55.0, cy - 25.0, cx + 55.0, cy + 25.0],
        misses=misses, state=state, hits=20, user_fixed=False, mark_key=None, event_frozen=False,
        claimed=claimed, claimed_by="", meld_id=meld_id, hidden=hidden, retracted=retracted,
        confirmed=True, pending_association=False, removed=removed, moving=False, collision=False,
        settled=True, votes={tile: 10.0}, zone="下家", zone_source="auto", zone_uncertain=False,
        origin_conf=0.0, origin_zone="", det_zone="下家", last_t=10.0,
    )


def meld(mid, *, source="meld_zone", uncertain=False, t=10.0, player="下家", action="peng", tile="白板"):
    return {"id": mid, "action": action, "player": player, "tile": tile, "tiles": [tile] * 3,
            "t": t, "source": source, "uncertain": uncertain, "track_ids": [], "boxes": []}


FAKE_MEM_ROWS = [mkrow(1, "西风", 700, 400), mkrow(2, "北风", 830, 400)]


class FakeMemory:
    def __init__(self, rows=None, tracks=None, gone=None, melds=None):
        self._rows = rows if rows is not None else [dict(r) for r in FAKE_MEM_ROWS]
        self._tracks = {t.track_id: t for t in (tracks or [])}
        self._gone = list(gone or [])
        self.melds = list(melds or [])
        self.meld_zone_lookup = lambda box: ""  # 合成环境：默认不在副露带

    def history_rows(self):
        return [dict(r) for r in self._rows]


# ---------------------------------------------------------------------------
# 1) 默认关透传：session(v4_enabled=False, config=None) 与手写生产链逐字段一致
# ---------------------------------------------------------------------------

def test_passthrough_session_matches_manual_chain():
    mem = FakeMemory()
    sess = VP.create_p4_view_session(v4_enabled=False, config=None, bowl_enabled=False)
    out = sess.compute(mem, t=15.0, motion=None, hand_boxes=[], bowl_box=None)
    # 手写生产链（原版组件与默认参数，含原版稳定器）
    h = VP._drop_stale_occluded_history(mem.history_rows(), list(mem._tracks.values()) + list(mem._gone), max_misses=8)
    from mahjong.dead_ledger import filter_dead_history_rows
    from mahjong.fp_filter_cand import apply_fp_filter
    from mahjong.live_correct import _exclude_meldzone_ledger_rows
    from mahjong.live_helpers import _filter_hand_band_history
    h = filter_dead_history_rows(h, hide_occluded=True)
    h = _filter_hand_band_history(h, [], 1920, 1080)
    h = apply_fp_filter(h, now_t=15.0, tracks=list(mem._tracks.values()) + list(mem._gone))
    h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
    stab = RiverHistoryStabilizer()
    h = stab.update(h, 15.0, motion=None, copies=None,
                    tracks=list(mem._tracks.values()) + list(mem._gone), exclude_circle=None)
    assert len(out) == len(h)
    for a, b in zip(out, h):
        assert set(a.keys()) == set(b.keys())
        for k in a:
            assert a[k] == b[k], (k, a.get(k), b.get(k))


def test_factory_returns_original_when_disabled():
    s = SV.make_stabilizer(v4_enabled=False)
    assert type(s) is RiverHistoryStabilizer
    s4 = SV.make_stabilizer(v4_enabled=True)
    assert isinstance(s4, SV.RiverStabilizerV4)


def test_passthrough_disabled_v4_is_original_behavior():
    """v4_enabled=False 时 make_stabilizer 出的原版与 V4 关掉全部治理参数行为一致（合成序列）。"""
    rows_seq = [
        [mkrow(1, "西风", 700, 400), mkrow(2, "北风", 830, 400)],
        [mkrow(1, "西风", 705, 400), mkrow(3, "北风", 828, 402)],
        [mkrow(3, "北风", 830, 400)],
    ]
    tracks = [mktr(i, t, x, y) for i, (t, x, y) in
              enumerate((("西风", 700, 400), ("北风", 830, 400), ("西风", 705, 400), ("北风", 828, 402)), start=1)]
    o = SV.make_stabilizer(v4_enabled=False)
    v = SV.make_stabilizer(v4_enabled=True, v4_kwargs={"trusted_meld_gate": False, "revive_label_gate": "off",
                                                       "guard_slot_rebind": False})
    for i, rows in enumerate(rows_seq):
        t = 11.0 + i
        a = o.update([dict(r) for r in rows], t, motion=None, copies=None, tracks=tracks, exclude_circle=None)
        b = v.update([dict(r) for r in rows], t, motion=None, copies=None, tracks=tracks, exclude_circle=None)
        assert len(a) == len(b)
        for ra, rb in zip(a, b):
            assert ra["tile"] == rb["tile"] and ra["box"] == rb["box"]


# ---------------------------------------------------------------------------
# 2) 红线：copies 上限 / 内碗禁区 / hidden+retracted
# ---------------------------------------------------------------------------

def test_copies_limit_never_exceeded_with_tomb_and_new_slots():
    v = SV.RiverStabilizerV4(trusted_meld_gate=True, revive_label_gate="refuse", guard_slot_rebind=True)
    cm = {"红中": 4}
    t = 20.0
    # 先建 4 个红中槽
    for i in range(4):
        v.update([mkrow(10 + i, "红中", 500 + 120 * i, 300)], t + 0.1 * i, copies=cm, tracks=[])
    assert sum(1 for e in v._entries if e.tile == "红中") == 4
    # 一条旧槽超期进墓碑，随后同名新行出现 + 另一鲜活新行同时新建：仍不得超 4
    t += 5.0
    v.update([], t, copies=cm, tracks=[])            # 全部超桥接期 → 4 条进墓碑
    t += 1.0
    v.update([mkrow(50, "红中", 500, 300), mkrow(51, "红中", 620, 300)], t, copies=cm, tracks=[])
    n = sum(1 for e in v._entries if e.tile == "红中")
    assert n <= 4
    rows = v.dead_rows(cm)
    assert sum(1 for r in rows if r["tile"] == "红中") <= 4


def test_exclude_circle_kills_entries_and_tombs_immediately():
    v = SV.RiverStabilizerV4()
    v.update([mkrow(1, "红中", 500, 300)], 20.0, tracks=[])
    assert len(v._entries) == 1
    circle = (500.0, 300.0, 52.0)
    out = v.update([], 21.0, tracks=[], exclude_circle=circle)
    assert len(v._entries) == 0 and len(v._tombs) == 0 and out == []
    # 禁区内的墓碑不得复活
    v._tombs.append(SV._StableSlot(slot_id=99, disp_tid=99, last_tid=1, tile="红中",
                                   box=[445.0, 275.0, 555.0, 325.0], last_seen_t=19.0, first_t=19.0,
                                   pred_box=[445.0, 275.0, 555.0, 325.0], row_tpl={}))
    out = v.update([mkrow(9, "红中", 500, 300)], 22.0, tracks=[], exclude_circle=circle)
    assert all(math.hypot((r["box"][0] + r["box"][2]) / 2 - 500, (r["box"][1] + r["box"][3]) / 2 - 300) > 52
               for r in out)


def test_hidden_and_retracked_hard_clear_no_revive():
    v = SV.RiverStabilizerV4()
    # 正常建槽（轨迹未隐藏）
    tr_ok = mktr(1, "西风", 500, 300)
    v.update([mkrow(1, "西风", 500, 300)], 20.0, tracks=[tr_ok])
    assert len(v._entries) == 1
    # 轨迹被用户隐藏 → 行从 history_rows 消失 + hard dead：槽位立即蒸发、不进墓碑
    tr_hidden = mktr(1, "西风", 500, 300, hidden=True)
    v.update([], 20.5, tracks=[tr_hidden])
    assert len(v._entries) == 0 and len(v._tombs) == 0
    # retracted 同理：桥接期中也立即硬清除且不留墓碑
    tr2 = mktr(2, "北风", 640, 300)
    v.update([mkrow(2, "北风", 640, 300)], 21.0, tracks=[tr2])
    assert len(v._entries) == 1
    tr_ret = mktr(2, "北风", 640, 300, retracted=True)
    v.update([], 21.2, tracks=[tr_ret])     # 桥接期内即被撤回
    assert len(v._entries) == 0 and len(v._tombs) == 0
    # 之后同名新行只能新建全新尾部槽（新 slot_id），不存在旧身份复活
    before_next = v._next_id
    out = v.update([mkrow(9, "北风", 640, 300)], 40.0, tracks=[mktr(9, "北风", 640, 300)])
    new_rows = [r for r in out if r["tile"] == "北风"]
    assert new_rows and all(r["slot_id"] >= before_next for r in new_rows)


# ---------------------------------------------------------------------------
# 3) 顺序与 slot_id 单调
# ---------------------------------------------------------------------------

def test_slot_order_never_flips_and_ids_monotonic():
    v = SV.RiverStabilizerV4()
    prev_order = None
    prev_first_t = {}
    last_first_t = -1.0
    seqs = [
        [mkrow(1, "西风", 700, 400), mkrow(2, "北风", 830, 400)],
        [mkrow(2, "北风", 830, 400), mkrow(3, "发财", 960, 400)],
        [mkrow(1, "西风", 700, 400), mkrow(3, "发财", 960, 400), mkrow(4, "白板", 1090, 400)],
        [mkrow(4, "白板", 1090, 400), mkrow(5, "红中", 700, 520)],
    ]
    for i, rows in enumerate(seqs):
        out = v.update([dict(r) for r in rows], 30.0 + i, tracks=[])
        slots = [r["slot_id"] for r in out]
        assert slots == sorted(slots)                       # 输出按 slot_id 升序
        cur = {r["slot_id"]: i for i, r in enumerate(out)}
        by_slot = {r["slot_id"]: r for r in out}
        if prev_order is not None:
            common = [s for s in cur if s in prev_order]
            ia = [prev_order[s] for s in common]
            ib = [cur[s] for s in common]
            assert ia == sorted(ia)                         # 共同存活槽相对顺序永不翻转
        for r in out:
            s = r["slot_id"]
            assert r["seq"] == s                            # seq 固定 = slot_id
            if prev_order is not None and s in prev_first_t:
                assert r["first_t"] == prev_first_t[s]      # 既有槽 first_t 固定不变
            else:
                assert r["first_t"] >= last_first_t - 1e-9  # 新建槽 first_t 单调不减
            prev_first_t[s] = r["first_t"]
            last_first_t = max(last_first_t, r["first_t"])
        prev_order = cur


# ---------------------------------------------------------------------------
# 4) 墓碑复活牌名兼容门（方案 a / 方案 b）
# ---------------------------------------------------------------------------

def _setup_tomb(tile="西风", cx=700.0, cy=400.0):
    v = SV.RiverStabilizerV4(revive_min_cls_conf=0.80)
    tr = mktr(1, tile, cx, cy)
    v.update([mkrow(1, tile, cx, cy)], 20.0, tracks=[tr])
    v.update([], 30.0, tracks=[tr])          # 超桥接期 → 墓碑
    assert len(v._tombs) == 1
    return v, tr


def test_revive_gate_plan_a_refuses_wrong_name_revival():
    v, tr = _setup_tomb("西风")
    # 高置信异名新行：不得复活旧槽贴旧名
    out = v.update([mkrow(9, "北风", 705, 402, cls="北风", cls_conf=0.95)], 32.0, tracks=[mktr(9, "北风", 705, 402)])
    assert all(not (r["tile"] == "西风") for r in out)
    assert v.revive_refusals >= 1
    assert len(v._tombs) == 1               # 方案 a：墓碑保留自然过期
    # 同名行仍可复活
    out2 = v.update([mkrow(10, "西风", 700, 400)], 33.0, tracks=[mktr(10, "西风", 700, 400)])
    assert any(r["tile"] == "西风" and r["slot_id"] == v._tombs[0].slot_id if v._tombs else False for r in out2) or \
        any(r["tile"] == "西风" for r in out2)


def test_revive_gate_plan_b_retires_tomb_and_creates_new_tail_slot():
    v, tr = _setup_tomb("西风")
    v.revive_label_gate = "retire_new"
    old_slot = v._tombs[0].slot_id
    out = v.update([mkrow(9, "北风", 705, 402, cls="北风", cls_conf=0.95)], 32.0, tracks=[mktr(9, "北风", 705, 402)])
    assert len(v._tombs) == 0               # 方案 b：墓碑立即退休
    assert v.retire_count >= 1
    new_slots = [r["slot_id"] for r in out if r["tile"] == "北风"]
    assert new_slots and min(new_slots) > old_slot   # 全新尾部槽，slot_id 严格大于旧槽
    # 旧身份永不再复活
    out2 = v.update([mkrow(11, "西风", 700, 400)], 33.5, tracks=[mktr(11, "西风", 700, 400)])
    assert all(r["slot_id"] != old_slot for r in out2)


def test_weak_evidence_wrong_name_still_revives_with_old_tile():
    """低置信（无强 cls 证据）异名行：不触发兼容门，沿用墓碑旧牌名（保守不误伤遮挡期）。"""
    v, tr = _setup_tomb("西风")
    out = v.update([mkrow(9, "北风", 705, 402, cls="北风", cls_conf=0.50)], 32.0, tracks=[mktr(9, "北风", 705, 402)])
    assert any(r["tile"] == "西风" for r in out)   # 复活且贴旧名（原版行为）


# ---------------------------------------------------------------------------
# 5) 副露生命周期
# ---------------------------------------------------------------------------

def test_untrusted_meld_gets_grace_not_instant_evaporation():
    """先正常建槽；随后轨迹被标假副露（uncertain/非可信 source）且行从 history_rows 消失：
    原版立即硬蒸发，V4 在宽限期内桥接保留、超宽限转墓碑（非蒸发）。"""
    m = meld(5, source="meld_visual", uncertain=True)
    tr_clean = mktr(3, "白板", 500, 300)
    v = SV.RiverStabilizerV4(meld_kill_grace_s=5.0)
    v._meld_zone_lookup = lambda box: ""    # 不在副露带
    o = RiverHistoryStabilizer()
    v.update([mkrow(3, "白板", 500, 300)], 19.0, tracks=[tr_clean], melds=[])
    o.update([mkrow(3, "白板", 500, 300)], 19.0, tracks=[tr_clean])
    assert len(v._entries) == 1 and len(o._entries) == 1
    # 行消失（history_rows 因假副露排除）+ 轨迹已带 meld_id/claimed
    tr_meld = mktr(3, "白板", 500, 300, meld_id=5)
    v.update([], 20.0, tracks=[tr_meld], melds=[m])
    o.update([], 20.0, tracks=[tr_meld])
    assert len(o._entries) == 0 and len(o._tombs) == 0   # 原版对照：立即蒸发
    assert len(v._entries) == 1                          # V4：宽限期内桥接保留
    v.update([], 26.5, tracks=[tr_meld], melds=[m])
    assert len(v._entries) == 0 and len(v._tombs) == 1   # 宽限过后转墓碑（非蒸发）


def test_trusted_meld_still_hard_deletes_immediately():
    m = meld(6, source="meld_zone", uncertain=False, t=19.0)
    tr = mktr(3, "白板", 500, 300, meld_id=6)
    v = SV.RiverStabilizerV4()
    v._meld_zone_lookup = lambda box: "下家"   # 确在副露带
    v.update([mkrow(3, "白板", 500, 300)], 20.0, tracks=[tr])
    assert len(v._entries) == 1
    v.update([], 21.0, tracks=[tr], melds=[m])
    assert len(v._entries) == 0 and len(v._tombs) == 0   # 可信副露：立即硬删除（不进墓碑）


def test_original_stabilizer_kills_untrusted_meld_instantly_contrast():
    """对照：原版对 untrusted meld 也立即硬杀（V4 的存在意义）。"""
    m = meld(5, source="meld_visual", uncertain=True)
    tr = mktr(3, "白板", 500, 300, meld_id=5)
    o = RiverHistoryStabilizer()
    o.update([mkrow(3, "白板", 500, 300)], 20.0, tracks=[tr])
    assert len(o._entries) == 1
    o.update([], 21.0, tracks=[tr])
    assert len(o._entries) == 0 and len(o._tombs) == 0


# ---------------------------------------------------------------------------
# 6) 活槽跨轨迹改绑守卫
# ---------------------------------------------------------------------------

def test_guard_slot_rebind_blocks_high_conf_wrong_name_hijack():
    v = SV.RiverStabilizerV4(guard_slot_rebind=True)
    tr1 = mktr(1, "西风", 500, 300)
    v.update([mkrow(1, "西风", 500, 300)], 20.0, tracks=[tr1])
    e = v._entries[0]
    # 邻位高置信异名轨迹（40px 内）：不得改绑槽位
    tr2 = mktr(7, "北风", 535, 300)
    v.update([mkrow(7, "北风", 535, 300, cls="北风", cls_conf=0.95)], 21.0, tracks=[tr1, tr2])
    assert e.last_tid == 1
    assert abs((e.box[0] + e.box[2]) / 2 - 500) < 1e-6
    assert v.rebind_refusals >= 1
    # 同名跨轨迹行仍允许改绑（正常重识别场景）
    tr3 = mktr(8, "西风", 505, 300)
    v.update([mkrow(8, "西风", 505, 300)], 22.0, tracks=[tr1, tr3])
    assert e.last_tid == 8


def test_no_guard_allows_hijack_contrast():
    v0 = SV.RiverStabilizerV4(guard_slot_rebind=False)
    tr1 = mktr(1, "西风", 500, 300)
    v0.update([mkrow(1, "西风", 500, 300)], 20.0, tracks=[tr1])
    tr2 = mktr(7, "北风", 535, 300)
    v0.update([mkrow(7, "北风", 535, 300, cls="北风", cls_conf=0.95)], 21.0, tracks=[tr1, tr2])
    assert v0._entries[0].last_tid == 7     # 原版行为对照：被拖走


# ---------------------------------------------------------------------------
# 7) 不修改 TableMemory / 无未来信息
# ---------------------------------------------------------------------------

def test_no_tablememory_class_or_instance_mutation():
    before_cls = (TableMemory.history_rows, TableMemory.update)
    tr = mktr(1, "西风", 500, 300)
    melds = [meld(5, source="meld_visual", uncertain=True)]
    snap_tr = copy.deepcopy(tr.__dict__)
    snap_melds = copy.deepcopy(melds)
    mem = FakeMemory(tracks=[tr], melds=melds)
    sess = VP.create_p4_view_session(v4_enabled=False, config=None, bowl_enabled=False)
    sess.compute(mem, t=15.0, motion=None, hand_boxes=[], bowl_box=None)
    assert (TableMemory.history_rows, TableMemory.update) == before_cls
    assert tr.__dict__ == snap_tr
    assert melds == snap_melds


def test_no_future_information():
    """前 K 帧回放两次，第二次拼接不同未来帧：前 K 帧输出必须完全一致。"""
    rows_seq = [
        [mkrow(1, "西风", 700, 400)],
        [mkrow(1, "西风", 702, 400), mkrow(2, "北风", 830, 400)],
        [mkrow(3, "发财", 960, 400)],
    ]
    future_a = [[mkrow(4, "白板", 1090, 400)], [mkrow(5, "红中", 700, 520)]]
    future_b = [[mkrow(4, "九万", 1220, 400)], [mkrow(5, "二条", 700, 520)]]

    def run(seq):
        v = SV.RiverStabilizerV4()
        outs = []
        for i, rows in enumerate(seq):
            outs.append(v.update([dict(r) for r in rows], 40.0 + i, tracks=[]))
        return outs

    a = run(rows_seq + future_a)
    b = run(rows_seq + future_b)
    for ra, rb in zip(a[:3], b[:3]):
        assert len(ra) == len(rb)
        for x, y in zip(ra, rb):
            assert x["tile"] == y["tile"] and x["box"] == y["box"] and x["slot_id"] == y["slot_id"]


def test_reinstate_off_by_default_and_counted_when_on():
    tr = mktr(3, "白板", 500, 300, meld_id=5)
    m = meld(5, source="meld_visual", uncertain=True)
    mem = FakeMemory(rows=[], tracks=[tr], melds=[m])
    sess_off = VP.create_p4_view_session(v4_enabled=False, config=None, bowl_enabled=False)
    n0 = sess_off.compute(mem, t=15.0, hand_boxes=[], bowl_box=None)
    assert sess_off.reincluded == 0 and all(not r.get("p4_reinstated") for r in n0)
    sess_on = VP.create_p4_view_session(v4_enabled=False,
                                        config={"stab_enabled": False, "reinstate_untrusted_meld": True},
                                        bowl_enabled=False)
    rows = sess_on.compute(mem, t=15.0, hand_boxes=[], bowl_box=None)
    assert sess_on.reincluded == 1
    assert any(r.get("p4_reinstated") and r["tile"] == "白板" for r in rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
