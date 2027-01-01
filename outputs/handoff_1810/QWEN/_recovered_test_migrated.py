# -*- coding: utf-8 -*-
"""事件层 A+D 影子 v2（mahjong/event_shadow.py）单元测试（1810 轮）。

v2 语义：纯 append-only（claim link-only，行不改写）/ rename supersede 证据门（连续 3 确认帧）/
unknown 准入门槛 + 显式 dropped 审计 / 内外源锚分源 / owner 求解（OwnerResolution 表）/
原因码对齐 DD 枚举表 v1（meld 拆两档；multi_change_ambiguous 已删）。
生产钩子字节等价由 test_server_arch_guards 的 AST 守卫覆盖
（MAHJONG_EVENT_LAYER_SHADOW 已入 _DEFAULT_OFF_HOOKS 白名单），这里补运行时默认值断言。
"""
from __future__ import annotations

from mahjong.event_shadow import DEAD_LEDGER_ID_BASE, DROP_REASONS, REASON_CODES, EventShadow


def _kinds(sh: EventShadow):
    return [(r.kind, r.tile, r.reason_code) for r in sh.rows]


# ---------------------------------------------------------------- 求解 1
def test_hand_diff_single_removal_explicit_unknown():
    """手牌少一张、无桌面轨迹 → 恰 1 显式 unknown 行（不静默丢）。"""
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["5万", "5万", "9条"])
    sh.apply_frame(1.0, hand_tiles=["5万", "9条"])
    for t in (4.0, 8.0):
        sh.apply_frame(t, hand_tiles=["5万", "9条"])
    rows = [r for r in sh.rows if r.tile == "5万"]
    assert len(rows) == 1
    assert rows[0].kind == "unknown"
    assert rows[0].reason_code == "hand_inferred_no_track"


def test_multi_change_not_dropped():
    """一次少三张、只有 9条 上桌 → 2万/白板 必须各落显式行（multi-change 不丢弃）。"""
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["2万", "5万", "9条", "白板", "9条"])
    sh.apply_frame(1.0, hand_tiles=["5万", "9条"])
    sh.apply_frame(2.0, tracked_rows=[{"track_id": 21, "tile": "9条", "confirmed": True,
                                       "first_t": 2.0, "seq": 1}],
                   hand_tiles=["5万", "9条"])
    for t in (4.0, 6.5, 9.0):
        sh.apply_frame(t, hand_tiles=["5万", "9条"])
    sh.flush_open(9.0)
    out = _kinds(sh)
    discard_9s = [r for r in sh.rows if r.kind == "discard" and r.tile == "9条"]
    assert len(discard_9s) == 1
    unk = {r.tile for r in sh.rows if r.kind == "unknown"}
    assert "2万" in unk and "白板" in unk, out
    for r in sh.rows:
        if r.kind == "unknown":
            assert r.reason_code, out


def test_hand_flicker_merged_single_event():
    """同名候选在窗口内反复移除/恢复 → 合并为一个事件（抖颤不重复计数）。"""
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["5万", "9条", "白板"])
    sh.apply_frame(1.0, hand_tiles=["9条", "白板"])       # 5万 消失
    sh.apply_frame(1.5, hand_tiles=["5万", "9条", "白板"])  # 5万 恢复（误检）
    sh.apply_frame(2.0, hand_tiles=["9条", "白板"])       # 5万 又消失
    sh.apply_frame(6.0, hand_tiles=["9条", "白板"])
    sh.flush_open(6.0)
    cands = [c for c in sh.candidates if c.source == "hand_inferred" and "5万" in c.posterior]
    assert len(cands) == 1
    rows = [r for r in sh.rows if r.tile == "5万"]
    assert len(rows) == 1


# ---------------------------------------------------------------- 求解 2
def test_hint_queue_two_hints_two_candidates():
    """连续两帧两个 hint（不同牌名）→ 两个候选各自带锚，不互相覆盖（治 DS F4 单槽覆盖）。"""
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["1万", "2万", "3万"])
    sh.apply_frame(1.0, hand_tiles=["2万", "3万"], hand_hint="1万")
    sh.apply_frame(1.5, hand_tiles=["3万"], hand_hint="2万")
    sh.apply_frame(7.0, hand_tiles=["3万"])
    sh.flush_open(7.0)
    anchored = [r for r in sh.rows if r.anchor_source == "external"]
    assert {r.anchor_tile for r in anchored} == {"1万", "2万"}
    ext = [h for h in sh.hints if h["src"] == "external"]
    assert len(ext) == 2 and all(h["consumed_by"] is not None for h in ext)


def test_hint_expired_explicit_link():
    """hint 到期无候选消费 → expired + hint_expired 链（不静默消失）。"""
    sh = EventShadow()
    sh.apply_frame(0.0, hand_hint="红中")
    sh.apply_frame(2.0)
    sh.apply_frame(10.0)
    assert sh.hints[0]["expired"] is True
    kinds = [l.kind for l in sh.links]
    assert "hint_expired" in kinds


def test_confirmed_table_candidate_settles_discard():
    sh = EventShadow()
    sh.apply_frame(0.0)
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 11, "tile": "5万", "confirmed": True,
                                       "first_t": 1.0, "seq": 1}])
    for t in (3.0, 5.0):
        sh.apply_frame(t)
    out = _kinds(sh)
    assert ("discard", "5万", "") in out
    assert len([r for r in sh.rows if r.track_id == 11]) == 1


def test_tentative_deadline_to_expired_unknown():
    """持续 3 观测帧的 tentative 到期 → expired_unsettled 显式行（门槛达标）。"""
    sh = EventShadow()
    sh.apply_frame(0.0)
    row = {"track_id": 31, "tile": "东风", "tentative": True, "confirmed": False,
           "first_t": 1.0, "seq": 1}
    for t in (1.0, 2.0, 3.0, 7.0, 10.0):
        sh.apply_frame(t, tracked_rows=[row])
    rows = [r for r in sh.rows if r.track_id == 31]
    assert len(rows) == 1 and rows[0].kind == "unknown"
    assert rows[0].reason_code == "expired_unsettled"
    assert not sh.dropped


def test_rename_requires_confirm_gate_and_supersedes_new_row():
    """v2 改名裁决：连续 3 确认帧 → supersede 新行；2 帧以内不产行；旧行逐字段不变。"""
    sh = EventShadow()
    sh.apply_frame(0.0)
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 41, "tile": "白板", "confirmed": True,
                                       "first_t": 1.0, "seq": 1}])
    for t in (3.0, 5.0):
        sh.apply_frame(t)
    old = dict(sh.rows[0].__dict__)
    new_row = {"track_id": 41, "tile": "发财", "confirmed": True, "first_t": 1.0, "seq": 1}
    sh.apply_frame(6.0, tracked_rows=[new_row])
    sh.apply_frame(7.0, tracked_rows=[new_row])
    assert len(sh.rows) == 1 and dict(sh.rows[0].__dict__) == old  # 证据门未满
    sh.apply_frame(8.0, tracked_rows=[new_row])                    # 第 3 确认帧
    assert len(sh.rows) == 2
    assert sh.rows[1].tile == "发财" and sh.rows[1].supersedes_lid == old["lid"]
    assert dict(sh.rows[0].__dict__) == old                        # 旧行不变（纯 append-only）
    assert any(l.kind == "rename_supersedes" and l.left == ("ledger", old["lid"])
               for l in sh.links)
    sh.apply_frame(9.0, tracked_rows=[new_row])
    assert len([l for l in sh.links if l.kind == "rename_supersedes"]) == 1  # 同链只一次


def test_track_alias_fragment_single_row():
    """感知重编号碎片轨（同名同首刻 ±1.5s）→ 恰 1 行 + alias_of 链。"""
    sh = EventShadow()
    sh.apply_frame(0.0)
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 51, "tile": "3筒", "confirmed": True,
                                       "first_t": 1.0, "seq": 1}])
    for t in (3.0, 5.0):
        sh.apply_frame(t)
    # 同牌名、首刻在别名窗(±1.5s)外的另一条 track（感知轨断裂另起 id）
    sh.apply_frame(6.0, tracked_rows=[{"track_id": 52, "tile": "3筒", "confirmed": True,
                                       "first_t": 2.0, "seq": 1}])
    sh.apply_frame(8.0)
    assert len([r for r in sh.rows if r.tile == "3筒"]) == 1
    assert any(l.kind == "alias_of" and l.right[1] != 51 for l in sh.links)


# ---------------------------------------------------------------- 副露恰一行
def test_meld_exactly_one_and_claim_keeps_discard_row():
    sh = EventShadow()
    sh.apply_frame(0.0)
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 61, "tile": "5筒", "confirmed": True,
                                       "first_t": 1.0, "seq": 1}])
    for t in (3.0, 5.0):
        sh.apply_frame(t)
    sh.apply_frame(6.0,
                   tracked_rows=[{"track_id": 61, "tile": "5筒", "confirmed": True,
                                  "first_t": 1.0, "seq": 1, "claimed": True,
                                  "claimed_by": "右家"}],
                   melds=[{"id": 77, "action": "peng", "tile": "5筒",
                           "tiles": ["5筒", "5筒", "5筒"], "player": "右家",
                           "t": 6.0, "track_ids": [61]}])
    sh.apply_frame(8.0)
    meld_rows = [r for r in sh.rows if r.kind == "meld"]
    assert len(meld_rows) == 1
    assert meld_rows[0].reason_code == "meld_from_player_unknown"
    discard_rows = [r for r in sh.rows if r.kind == "discard" and r.tile == "5筒"]
    assert len(discard_rows) == 1 and discard_rows[0].claimed_by == "右家"
    # meld 重复推送不产生第二行
    sh.apply_frame(9.0, melds=[{"id": 77, "action": "peng", "tile": "5筒",
                                "tiles": ["5筒", "5筒", "5筒"], "player": "右家",
                                "t": 6.0, "track_ids": [61]}])
    assert len([r for r in sh.rows if r.kind == "meld"]) == 1


def test_meld_with_from_player_no_reason_code():
    sh = EventShadow()
    sh.apply_frame(2.0, melds=[{"id": 88, "action": "chi", "tile": "4条",
                                "tiles": ["3条", "4条", "5条"], "player": "上家",
                                "from_player": "本家", "t": 2.0, "track_ids": []}])
    meld_rows = [r for r in sh.rows if r.kind == "meld"]
    assert len(meld_rows) == 1 and meld_rows[0].reason_code == ""
    assert meld_rows[0].claimed_by == "本家"


# ---------------------------------------------------------------- DeadLedger 假 id
def test_dead_ledger_fake_id_assoc_link():
    sh = EventShadow()
    sh.apply_frame(0.0)
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 71, "tile": "9万", "confirmed": True,
                                       "first_t": 1.0, "seq": 1}])
    for t in (3.0, 5.0):
        sh.apply_frame(t)
    fake_tid = 71 + DEAD_LEDGER_ID_BASE
    sh.apply_frame(6.0, greedy_history=[{"track_id": fake_tid, "tile": "9万",
                                          "first_t": 1.0}])
    assoc = [l for l in sh.links if l.kind == "dead_ledger_assoc"]
    assert len(assoc) == 1
    assert assoc[0].left == ("dead_ledger", 71)
    # 影子本体不为假 id 建候选/行
    assert all(c.track_id != fake_tid for c in sh.candidates)
    assert all(r.track_id != fake_tid for r in sh.rows)


# ---------------------------------------------------------------- 确定性 / 守卫
def test_determinism_same_input_same_hash():
    def run() -> str:
        sh = EventShadow()
        sh.apply_frame(0.0, hand_tiles=["5万", "5万", "9条"])
        sh.apply_frame(1.0, tracked_rows=[{"track_id": 81, "tile": "9条", "confirmed": True,
                                           "first_t": 1.0, "seq": 1}],
                       hand_tiles=["5万", "5万"], hand_hint="9条")
        for t in (3.0, 6.0, 9.0):
            sh.apply_frame(t, hand_tiles=["5万", "5万"])
        sh.flush_open(9.0)
        return sh.dump_hash(sh.dump_tables())
    assert run() == run()


def test_unknown_rows_always_have_reason_code():
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["1筒"])
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 91, "tentative": True, "confirmed": False,
                                       "first_t": 1.0, "seq": 1}])
    for t in (4.0, 7.0, 10.0):
        sh.apply_frame(t)
    sh.flush_open(10.0)
    for r in sh.rows:
        if r.kind == "unknown":
            assert r.reason_code in REASON_CODES


def test_flag_default_off_registered():
    """生产开关必须登记且默认 0（守卫测试另验 AST 层逐字节等价）。"""
    from mahjong.flags import FLAG_DEFAULTS
    assert FLAG_DEFAULTS["MAHJONG_EVENT_LAYER_SHADOW"] == "0"
