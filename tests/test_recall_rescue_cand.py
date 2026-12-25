# -*- coding: utf-8 -*-
"""视图层补入准入门单测（D2-R2）：全部用合成 dict，不加载 ONNX、不碰 TableMemory。"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.recall_rescue_cand import infer_gate, recover_missing_dead_rows  # noqa: E402


def vrow(tile, cx, cy, tid=None, seq=None):
    return {"tile": tile, "box": [cx - 40, cy - 27, cx + 40, cy + 27], "track_id": tid, "seq": seq}


def cand(tile="西风", cx=800, cy=420, tid=11, gate="b_unconfirmed", hits=3, share=0.9,
         class_conf=0.95, det_conf=0.9, misses=0, **kw):
    d = {"track_id": tid, "tile": tile, "box": [cx - 40, cy - 27, cx + 40, cy + 27],
         "seq": tid, "first_t": 1.0, "last_t": 2.0, "hits": hits, "share": share,
         "class_conf": class_conf, "det_conf": det_conf, "conf": 0.9, "misses": misses,
         "confirmed": gate == "b_unconfirmed" and kw.pop("confirmed", True) or True,
         "in_history": gate != "b_unconfirmed", "in_chain": gate not in ("b_unconfirmed", "c_pending"),
         "in_hr": gate == "i_view", "in_view": False, "gate": gate}
    d.update(kw)
    return d


def test_enabled_false_returns_shallow_copy_only():
    view = [vrow("发财", 100, 400, 1), vrow("红中", 200, 400, 2)]
    out = recover_missing_dead_rows(view, [cand()], enabled=False)
    assert [r["tile"] for r in out] == ["发财", "红中"]
    assert out is not view and out[0] is not view[0]


def test_rescue_appends_at_tail_and_keeps_existing_order():
    view = [vrow("发财", 100, 400, 1, 1), vrow("红中", 200, 400, 2, 2)]
    out = recover_missing_dead_rows(view, [cand("西风", 900, 420, 11)])
    assert [r["tile"] for r in out[:2]] == ["发财", "红中"]      # 原有条目顺序一字不动
    assert out[-1]["tile"] == "西风" and out[-1]["rescued"] is True
    assert out[-1]["rescue_gate"] == "b_unconfirmed"


def test_never_deletes_or_renames_existing_rows():
    view = [vrow("北风", 100, 400, 1, 1)]
    out = recover_missing_dead_rows(view, [cand("白板", 105, 402, 7)])   # 同位置候选
    assert len(out) == 1 and out[0]["tile"] == "北风"                    # 不覆盖、不删除、不改名


def test_position_dedup_against_existing_and_newly_added():
    view = [vrow("发财", 100, 400, 1)]
    out = recover_missing_dead_rows(view, [cand("西风", 110, 405, 11), cand("西风", 1000, 420, 12)])
    assert [r["tile"] for r in out] == ["发财", "西风"]                  # 第一个被位置去重挡掉
    assert out[-1]["track_id"] == 12


def test_two_candidates_same_position_only_one_added():
    view = []
    out = recover_missing_dead_rows(view, [cand("西风", 500, 420, 21), cand("西风", 505, 422, 22)])
    assert len(out) == 1


def test_copies_limit_four_is_respected():
    view = [vrow("西风", 100 + 90 * i, 400, 10 + i) for i in range(4)]
    out = recover_missing_dead_rows(view, [cand("西风", 900, 420, 31), cand("东风", 1000, 420, 32)])
    tiles = [r["tile"] for r in out]
    assert tiles.count("西风") == 4                                       # 不再补第 5 张西风
    assert "东风" in tiles                                                # 别的牌名不受影响


def test_evidence_thresholds_block_weak_candidates():
    view = []
    assert recover_missing_dead_rows(view, [cand(hits=1)]) == []                 # hits 不足
    assert recover_missing_dead_rows(view, [cand(share=0.5)]) == []              # 票占比不足
    assert recover_missing_dead_rows(view, [cand(class_conf=0.2, det_conf=0.3)]) == []   # 置信不足
    assert recover_missing_dead_rows(view, [cand(misses=9)]) == []               # 连续漏检过多
    assert len(recover_missing_dead_rows(view, [cand()])) == 1                   # 门槛满足则补入


def test_identity_hard_blocks_and_explicit_allow():
    view = []
    assert recover_missing_dead_rows(view, [cand(claimed=True)]) == []
    assert recover_missing_dead_rows(view, [cand(hidden=True)]) == []
    assert recover_missing_dead_rows(view, [cand(retracted=True)]) == []
    assert recover_missing_dead_rows(view, [cand(gate="e_predeal", predeal=True)]) == []   # 默认不补 predeal
    assert recover_missing_dead_rows(view, [cand(gate="d_meld", meld_id=3)]) == []         # 默认不补副露候补
    assert len(recover_missing_dead_rows(view, [cand(gate="e_predeal", predeal=True)],
                                        allow_gates=("e_predeal",), allow_predeal=True)) == 1


def test_user_fixed_candidate_is_not_double_added():
    view = [vrow("西风", 800, 420, 11, 5)]
    out = recover_missing_dead_rows(view, [cand("西风", 800, 420, 11, user_fixed=True)])
    assert len(out) == 1


def test_gate_whitelist_filters():
    view = []
    assert recover_missing_dead_rows(view, [cand(gate="i_view")], allow_gates=("b_unconfirmed",)) == []
    assert len(recover_missing_dead_rows(view, [cand(gate="i_view")], allow_gates=("i_view",))) == 1


def test_inputs_are_not_mutated():
    view = [vrow("发财", 100, 400, 1, 1)]
    cs = [cand("西风", 900, 420, 11)]
    snap_view = [dict(r) for r in view]
    snap_c = [dict(r) for r in cs]
    recover_missing_dead_rows(view, cs)
    assert view == snap_view
    assert "rescued" not in view[0] and "rescued" not in cs[0]


def test_stronger_evidence_wins_when_copies_limit_binds():
    view = [vrow("西风", 100, 400, 1), vrow("西风", 200, 400, 2), vrow("西风", 300, 400, 3)]  # 已有 3 张
    strong = cand("西风", 900, 420, 21, hits=6, share=0.99)
    weak = cand("西风", 1200, 420, 22, hits=2, share=0.62)
    out = recover_missing_dead_rows(view, [weak, strong])          # 故意把弱的放前面
    assert len(out) == 4 and out[-1]["track_id"] == 21             # 只剩 1 个名额给证据更强的


def test_infer_gate_priority():
    assert infer_gate({"gate": "g_copies"}) == "g_copies"
    assert infer_gate({"claimed": True, "pending_association": True}) == "h_flag"
    assert infer_gate({"pending_association": True, "predeal": True}) == "c_pending"
    assert infer_gate({"predeal": True, "meld_id": 2}) == "e_predeal"
    assert infer_gate({"meld_id": 2}) == "d_meld"
    assert infer_gate({"confirmed": False, "copies_drop": True}) == "b_unconfirmed"
    assert infer_gate({"state": "tentative"}) == "b_unconfirmed"
    assert infer_gate({"in_history": True, "confirmed": True, "copies_drop": True}) == "g_copies"
    assert infer_gate({"in_history": True, "confirmed": True, "dedup_drop": True}) == "f_dedup"
    assert infer_gate({"in_history": True, "confirmed": True, "in_hr": True, "in_view": False}) == "i_view"
    assert infer_gate({"in_history": True, "confirmed": True, "in_view": True}) == "in_view"


def test_max_age_s_blocks_stale_tracks():
    view = []
    c = cand("西风", 900, 420, 41)
    c["last_t"] = 5.0
    assert len(recover_missing_dead_rows(view, [c], now_t=5.4, max_age_s=1.0)) == 1
    assert recover_missing_dead_rows(view, [c], now_t=9.0, max_age_s=1.0) == []    # 太久没再观测到
