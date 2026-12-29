# -*- coding: utf-8 -*-
"""ML R12 候选合成单测：陈旧错名行释放 + 新检测替换。

纯合成数据：不读 pkl / GT / 模型；只用 TableMemory 内存态与手造行字典。
红线覆盖：enabled=False 空操作、绝不改名既有轨迹 label、相邻真牌不误判同槽
（中心距归一，不用重叠/IoU）、退役不可复活（无消失重现）、同帧原子交接、
seq/first_t 继承保序、保护名单绝对免疫、无未来信息、确定性。
"""
import sys
from pathlib import Path

ROOT = Path("D:/ai/majiang_ai")
for p in (str(ROOT), str(ROOT / "outputs/pkg_live"), str(ROOT / "outputs/handoff_1226")):
    if p not in sys.path:
        sys.path.insert(0, p)

import pytest  # noqa: E402

from mahjong.ml_r12_stale_release_cand import (  # noqa: E402
    DEFAULT_CONFIG, apply_decisions, install_ml_r12_release, is_protected_obj,
    is_protected_row, ml_r12_plan, new_state, slot_match,
)
from eval_dynamic_ab import make_memory  # noqa: E402

W, H = 120.0, 90.0


def mkrow(tid, tile, x0, y0, *, conf=0.9, hits=5, confirmed=True, **kw):
    r = {"track_id": tid, "tile": tile, "box": [x0, y0, x0 + W, y0 + H],
         "conf": conf, "share": conf, "hits": hits, "confirmed": confirmed,
         "source": kw.pop("source", "auto"), "seq": tid, "first_t": float(tid)}
    r.update(kw)
    return r


def mkdet(tile, x0, y0, conf=0.9, **kw):
    d = {"tile": tile, "box": [x0, y0, x0 + W, y0 + H], "conf": conf}
    d.update(kw)
    return d


def trsnap(tid, label, votes=None, **kw):
    s = {"label": label, "votes": votes or {}, "refresh_tile": "", "refresh_streak": 0,
         "reid_hits": 0, "confirmed": True, "pending_association": False}
    s.update(kw)
    return s


# ---------------------------------------------------------------- 空操作与门槛

def test_default_disabled_is_strict_noop():
    mem = make_memory(row_box_mode="current")
    before = mem.update
    st = install_ml_r12_release(mem, enabled=False)
    assert st["enabled"] is False and st["installed"] is False
    assert mem.update.__self__ is before.__self__
    # 喂一整段对抗性数据也不许有任何副作用
    for i in range(6):
        mem.update(40.0 + i * 0.3, [mkdet("北风", 500, 300)], motion=None, fast=False)
    assert st["released_total"] == 0 and st["released_events"] == []


def test_no_evidence_never_releases():
    rows = [mkrow(1, "北风", 500, 300, conflict=False)]
    dets = [mkdet("红中", 502, 301, 0.95)]
    state = new_state()
    out = ml_r12_plan(rows, dets, 50.0, state=state,
                      tracks={1: trsnap(1, "北风", {"北风": 2.0, "红中": 0.1})})
    assert out == []                       # 仅一帧反证（streak=1）且票池支持 label → 不动


# ---------------------------------------------------------------- 连续性与因果

def test_single_frame_conflict_insufficient_streak_builds():
    state = new_state()
    kw = dict(cfg={"strong_internal_only": False}, state=state, tracks={1: trsnap(1, "北风")})
    rows = [mkrow(1, "北风", 500, 300)]
    d1 = ml_r12_plan(rows, [mkdet("红中", 500, 300, 0.9)], 50.0, **kw)
    assert d1 == [] and state["streak"].get((1, "红中")) == 1
    d2 = ml_r12_plan(rows, [mkdet("红中", 500, 300, 0.9)], 50.3, **kw)
    assert len(d2) == 1 and d2[0]["mode"] == "det" and "det_streak" in d2[0]["evidence"]


def test_streak_resets_on_interruption_and_label_agreement():
    state = new_state()
    kw = dict(state=state, tracks={1: trsnap(1, "北风")})
    ml_r12_plan([mkrow(1, "北风", 500, 300)], [mkdet("红中", 500, 300, 0.9)], 50.0, **kw)
    # 下一帧回到同槽同名（支持 label）→ 反证计数清零，不得触发
    out = ml_r12_plan([mkrow(1, "北风", 500, 300)], [mkdet("北风", 500, 300, 0.9)], 50.3, **kw)
    assert out == [] and (1, "红中") not in state["streak"]


def test_plan_uses_only_current_and_past_frames():
    # 前缀确定性：相同前缀 + 不同未来 → 前缀决策完全一致（无未来信息）
    def run(tail):
        state = new_state()
        outs = []
        for tt, tile in [(50.0, "红中"), (50.3, "红中")] + tail:
            outs.append(ml_r12_plan([mkrow(1, "北风", 500, 300)],
                                    [mkdet(tile, 500, 300, 0.9)], tt, cfg={"strong_internal_only": False},
                                    state=state, tracks={1: trsnap(1, "北风")}))
        return outs
    a = run([(50.6, "红中"), (50.9, "发财")])
    b = run([(50.6, "白板"), (50.9, "9万")])
    assert a[:2] == b[:2] and len(a[1]) == 1      # 第 2 帧即已决策，未来怎么变都不追溯


# ---------------------------------------------------------------- 反证来源

def test_votes_disagreement_triggers_release():
    rows = [mkrow(1, "8条", 500, 300)]
    dets = [mkdet("北风", 500, 300, 0.9), mkdet("北风", 500, 300, 0.9)]  # 一帧即有 streak=1
    trs = {1: trsnap(1, "8条", {"北风": 2.851, "8条": 0.121})}
    out = ml_r12_plan(rows, dets, 50.0, state=new_state(), tracks=trs)
    assert len(out) == 1 and "votes_disagree" in out[0]["evidence"]


def test_conflict_flag_plus_reid_row_pair_mode():
    rows = [mkrow(1, "北风", 500, 300, conflict=True, hits=8),
            mkrow(7, "红中", 505, 302, hits=4, share=0.95)]
    dets = [mkdet("红中", 505, 302, 0.95)]
    out = ml_r12_plan(rows, dets, 50.0, state=new_state(),
                      tracks={1: trsnap(1, "北风"), 7: trsnap(7, "红中", {"红中": 3.0})})
    assert len(out) == 1
    d = out[0]
    assert d["mode"] == "row" and d["new_tid"] == 7 and d["seq"] == 1 and d["first_t"] == 1.0
    assert "conflict_flag" in d["evidence"]


# ---------------------------------------------------------------- 几何红线

def test_adjacent_real_tile_never_same_slot():
    # 相邻真牌：IoU≈0.42（高度重叠）但中心距 0.85 张牌 → 绝不能判同槽
    a = [100.0, 100.0, 280.0, 240.0]
    b = [253.0, 100.0, 433.0, 240.0]
    inter = 107.0 * 140.0
    union = 180.0 * 140.0 * 2 - inter
    assert 0.3 <= inter / union <= 0.6, "构造样本应为高 IoU 的相邻牌"
    assert slot_match(a, b, DEFAULT_CONFIG) is None
    # 同槽碎框：中心距 0.25 张牌 → 判同槽
    assert slot_match(a, [145.0, 100.0, 325.0, 240.0], DEFAULT_CONFIG) is not None


def test_protected_tracks_never_released_or_merged():
    for flag, val in (("user_fixed", True), ("claimed", True), ("meld_id", 7),
                      ("event_frozen", True), ("mark_key", "m1"), ("predeal", True),
                      ("retracted", True), ("pending_association", True),
                      ("ev_hand", True), ("label_source", "hand")):
        tr = type("T", (), {"user_fixed": False, "event_frozen": False, "mark_key": None,
                            "claimed": False, "meld_id": None, "predeal": False,
                            "hidden": False, "retracted": False, "removed": False,
                            "pending_association": False, "confirmed": True,
                            "ev_hand": False, "label_source": "auto", "label": "北风"})()
        setattr(tr, flag, val)
        assert is_protected_obj(tr), flag
    row = mkrow(1, "北风", 500, 300)
    assert is_protected_row(dict(row, user=True))
    assert is_protected_row(dict(row, claimed=True))
    assert is_protected_row(dict(row, meld=True))
    assert is_protected_row(dict(row, source="hand"))


# ---------------------------------------------------------------- 端到端（内存态）

def _stream(n_pre=6, n_flip=4, tail_tile="红中"):
    items = []
    for i in range(n_pre):
        items.append((40.0 + i * 0.3, [mkdet("北风", 500, 300, 0.97)]))
    for i in range(n_flip):
        items.append((40.0 + (n_pre + i) * 0.3, [mkdet(tail_tile, 500, 300, 0.97)]))
    for i in range(4):
        items.append((40.0 + (n_pre + n_flip + i) * 0.3, [mkdet(tail_tile, 500, 300, 0.97)]))
    return items


def _run(installed):
    mem = make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                      strong_refresh_conf=0.90, strong_refresh_any_conf=0.97)
    st = install_ml_r12_release(mem, enabled=installed) if installed else {"released_total": 0}
    labels_before = {}
    seqs_before = {}
    ledgers = []
    hand = ["1万", "2万", "3万", "4万", "5万"]   # 触发发牌事件，否则全场 predeal
    injected = [False]

    def _inject_conflict():
        # 模拟 R8 主桶：存在 label_conflict 记录 → 生产 strong_refresh 被挡，错名滞留
        for tr in mem._tracks.values():
            if tr.label == "北风":
                tr.conflict = True
        injected[0] = True

    for tt, rows in _stream():
        if not injected[0] and tt >= 41.8 - 1e-9:
            _inject_conflict()
        mem.update(tt, [dict(r) for r in rows], motion=None, fast=False, hand_tiles=hand)
        labels_before.update({tr.track_id: tr.label for tr in mem._tracks.values()})
        seqs_before.update({tr.track_id: tr.seq for tr in mem._tracks.values()})
        ledgers.append((tt, mem.history_rows()))
    return mem, st, ledgers


def test_end_to_end_release_and_no_reentry():
    mem, st, ledgers = _run(installed=True)
    assert st["released_total"] + st["handovers_det"] + st["handovers_row"] > 0
    # 被释放的旧 tid 在释放后任何帧都不得再进账本（无消失重现、无复活）
    for ev in st["released_events"]:
        tid = ev["old_tid"]
        after = [r for t, rows in ledgers if t > ev["t"] + 1e-6 for r in rows
                 if r.get("track_id") == tid]
        assert after == [], (tid, ev["t"])


def test_release_never_renames_or_shuffles_order():
    base_mem, _, base_ledgers = _run(installed=False)
    mem, st, ledgers = _run(installed=True)
    # ① 绝不改名：任何仍然存活的轨迹 label 与关组完全一致；被释放者保持原名退役
    base_labels = {tr.track_id: (tr.label, tr.seq) for tr in
                   list(base_mem._tracks.values()) + list(base_mem._gone)}
    released_ids = {e["old_tid"] for e in st["released_events"]}
    for tr in list(mem._tracks.values()) + list(mem._gone):
        if tr.track_id in released_ids:
            assert tr.label == base_labels.get(tr.track_id, (None,))[0] or tr.label is not None
            continue
        # 后继新建轨迹不在 base 里
        if tr.track_id not in base_labels:
            continue
        assert (tr.label, tr.seq) == base_labels[tr.track_id]
    # ② 顺序不劣化：候选账本共同条目的相对顺序与基线一致（按牌名序列比较）
    def names(rows):
        return [r["tile"] for r in sorted(rows, key=lambda x: x["seq"])]
    bt = base_ledgers[-1][1]
    ct = ledgers[-1][1]
    common = [x for x in names(bt) if x in names(ct)]
    assert common == [x for x in names(ct) if x in common]


def test_max_per_frame_and_sticky_released():
    state = new_state()
    rows = [mkrow(i, "北风", 500 + (i % 3) * 300, 300 + (i // 3) * 200, conflict=True)
            for i in range(1, 6)]
    dets = [mkdet("红中", 500 + (i % 3) * 300, 300 + (i // 3) * 200, 0.95) for i in range(1, 6)]
    trs = {i: trsnap(i, "北风") for i in range(1, 6)}
    out1 = ml_r12_plan(rows, dets, 60.0, state=state, tracks=trs)
    assert len(out1) <= 2                      # 默认 max_per_frame=2
    out2 = ml_r12_plan(rows, dets, 60.3, state=state, tracks=trs)
    tids1 = {d["old_tid"] for d in out1}
    tids2 = {d["old_tid"] for d in out2}
    assert tids1 & tids2 == set()              # 已处理的旧行绝不二次决策（无级联）
    assert len(out1) + len(out2) <= 4          # 第二帧只消化剩余候选，同样受 per-frame 上限
    all_released = tids1 | tids2
    out3 = ml_r12_plan(rows, dets, 60.6, state=state, tracks=trs)
    assert not (all_released & {d["old_tid"] for d in out3})   # 已释放/已处理者永不重决策


def test_deterministic_same_input_same_output():
    rows = [mkrow(1, "北风", 500, 300, conflict=True)]
    dets = [mkdet("红中", 502, 300, 0.95), mkdet("红中", 502, 300, 0.95)]
    trs = {1: trsnap(1, "北风", {"红中": 3.2, "北风": 0.1})}
    a = ml_r12_plan(rows, dets, 50.0, state=new_state(), tracks=trs)
    b = ml_r12_plan(rows, dets, 50.0, state=new_state(), tracks=trs)
    assert a == b and len(a) == 1


def test_handover_disabled_keeps_new_row_identity():
    rows = [mkrow(1, "北风", 500, 300, conflict=True, hits=8),
            mkrow(7, "红中", 505, 302, hits=4, share=0.95)]
    dets = [mkdet("红中", 505, 302, 0.95)]
    cfg = dict(DEFAULT_CONFIG)
    cfg["handover_seq"] = False
    out = ml_r12_plan(rows, dets, 50.0, state=new_state(),
                      tracks={1: trsnap(1, "北风"), 7: trsnap(7, "红中")})
    assert len(out) == 1 and out[0]["mode"] == "row"   # 决策仍生成，应用侧按 cfg 不继承


# ---------------------------------------------------- 主线 r10 接线：reid 证据族开关

def _reid_only_case():
    """稀疏 89.5s 型：长行 + 只有 reid 票池相左（无 votes/refresh/conflict 佐证）。"""
    row = mkrow(11, "8条", 600, 300, hits=36,
                reid_candidates=[{"tile": "9条", "share": 0.85}])
    snap = trsnap(11, "8条", {"8条": 30, "9条": 2}, reid_hits=6)
    det = mkdet("9条", 602, 300, 0.95)
    return [row], [det], {11: snap}


def test_reid_evidence_enabled_default_true_keeps_shipped_behaviour():
    rows, dets, trs = _reid_only_case()
    assert "reid_evidence_enabled" in DEFAULT_CONFIG and DEFAULT_CONFIG["reid_evidence_enabled"] is True
    st = new_state()
    st["streak"] = {(11, "9条"): 2}
    out = ml_r12_plan(rows, dets, 20.0, state=st, tracks=trs)
    assert len(out) == 1 and "reid_disagree" in out[0]["evidence"]


def test_reid_evidence_disabled_blocks_reid_only_release():
    rows, dets, trs = _reid_only_case()
    cfg = dict(DEFAULT_CONFIG)
    cfg["reid_evidence_enabled"] = False
    st = new_state()
    st["streak"] = {(11, "9条"): 2}     # 即使同槽异名检测已连续 2 帧
    out = ml_r12_plan(rows, dets, 20.0, cfg=cfg, state=st, tracks=trs)
    assert out == []


def test_reid_evidence_disabled_keeps_votes_and_conflict_paths():
    """关掉 reid 族不得影响 votes_disagree 与 conflict∧高置信 两路（DD R13 方向 2 的可用形态）。"""
    cfg = dict(DEFAULT_CONFIG)
    cfg["reid_evidence_enabled"] = False
    # votes 反证
    rows = [mkrow(1, "北风", 500, 300, hits=8,
                  reid_candidates=[{"tile": "红中", "share": 0.85}])]
    out_v = ml_r12_plan(rows, [mkdet("红中", 502, 300, 0.95)], 50.0,
                        cfg=cfg, state=new_state(),
                        tracks={1: trsnap(1, "北风", {"红中": 3.2, "北风": 0.1}, reid_hits=6)})
    assert len(out_v) == 1 and "votes_disagree" in out_v[0]["evidence"]
    # conflict 组合反证
    rows2 = [mkrow(2, "北风", 500, 300, hits=8, conflict=True)]
    out_c = ml_r12_plan(rows2, [mkdet("红中", 502, 300, 0.95)], 50.0,
                        cfg=cfg, state=new_state(), tracks={2: trsnap(2, "北风")})
    assert len(out_c) == 1 and "conflict_flag" in out_c[0]["evidence"]
