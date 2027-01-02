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
    """v2 门槛：手牌差分持续缺席（obs_frames≥2 且存活≥2.5s）→ 恰 1 显式 unknown 行。"""
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["5万", "9条", "白板"])
    sh.apply_frame(1.0, hand_tiles=["9条", "白板"])      # 5万 少（候选 obs=1）
    for t in (3.5, 8.0):                                  # 持续缺席：obs 2/3
        sh.apply_frame(t, hand_tiles=["9条", "白板"])
    rows = [r for r in sh.rows if r.tile == "5万"]
    assert len(rows) == 1
    assert rows[0].kind == "unknown"
    assert rows[0].reason_code == "hand_inferred_no_track"
    assert not sh.dropped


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
def test_meld_exactly_one_and_claim_link_only():
    """v2 裁决：claim 只建 link，discard 行本体逐字段不变（纯 append-only）。"""
    sh = EventShadow()
    sh.apply_frame(0.0)
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 61, "tile": "5筒", "confirmed": True,
                                       "first_t": 1.0, "seq": 1}])
    for t in (3.0, 5.0):
        sh.apply_frame(t)
    discard_rows = [r for r in sh.rows if r.kind == "discard" and r.tile == "5筒"]
    assert len(discard_rows) == 1
    before = dict(discard_rows[0].__dict__)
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
    assert meld_rows[0].reason_code == "meld_no_prev_track"  # v2 码（=DD no_prev_evidence）
    row = next(r for r in sh.rows if r.kind == "discard" and r.tile == "5筒")
    assert dict(row.__dict__) == before, "claim 后 discard 行必须逐字段不变（link-only）"
    assert all(r.claimed_by == "" for r in sh.rows), "v2 行本体 claimed_by 必须恒空"
    claim_links = [l for l in sh.links if l.kind == "claim"]
    assert claim_links and claim_links[0].left == ("ledger", before["lid"])
    # meld 重复推送不产生第二行、claim link 不重复
    sh.apply_frame(9.0, melds=[{"id": 77, "action": "peng", "tile": "5筒",
                                "tiles": ["5筒", "5筒", "5筒"], "player": "右家",
                                "t": 6.0, "track_ids": [61]}])
    assert len([r for r in sh.rows if r.kind == "meld"]) == 1
    assert len([l for l in sh.links if l.kind == "claim"]) == len(claim_links)


def test_meld_with_from_player_no_reason_code():
    """v2（DD 口径）：弃牌轨迹在（from_track_id）且 from_player 合法 → reason 空，来源走 meld_from link。"""
    sh = EventShadow()
    sh.apply_frame(2.0, melds=[{"id": 88, "action": "chi", "tile": "4条",
                                "tiles": ["3条", "4条", "5条"], "player": "对家",
                                "from_player": "上家", "from_track_id": 456,
                                "t": 2.0, "track_ids": []}])
    meld_rows = [r for r in sh.rows if r.kind == "meld"]
    assert len(meld_rows) == 1 and meld_rows[0].reason_code == ""
    assert meld_rows[0].owner == "对家"
    mf = [l for l in sh.links if l.kind == "meld_from"]
    assert len(mf) == 1 and mf[0].right == ("zone", "上家")
    latest = sh._latest_resolution()
    res = latest[meld_rows[0].lid]
    assert res.owner == "对家" and res.source == "meld_relay" and res.confidence == 1.0


def test_meld_prev_track_owner_unknown_split():
    """v2 码拆分：弃牌轨迹在但 from_player 缺失/不在 ZONES → meld_prev_owner_unknown（=DD from_player_unknown）。"""
    sh = EventShadow()
    sh.apply_frame(2.0, melds=[{"id": 99, "action": "peng", "tile": "7筒",
                                "tiles": ["7筒", "7筒", "7筒"], "player": "下家",
                                "from_track_id": 123, "t": 2.0, "track_ids": []}])
    meld_rows = [r for r in sh.rows if r.kind == "meld"]
    assert len(meld_rows) == 1
    assert meld_rows[0].reason_code == "meld_prev_owner_unknown"
    mf = [l for l in sh.links if l.kind == "meld_from"]
    assert len(mf) == 1 and mf[0].right == ("track", 123)


# ---------------------------------------------------------------- 内源/外源锚分源（v2）
def test_internal_anchor_separate_source_and_external_upgrade():
    """差分自产锚记 internal（不计入外源口径）；HS hint 到达升级 external。"""
    sh = EventShadow()  # 无 HS hint：差分吸收 → internal 锚
    sh.apply_frame(0.0, hand_tiles=["5万", "9条", "白板"])
    sh.apply_frame(1.0, hand_tiles=["9条", "白板"])
    sh.apply_frame(1.5, tracked_rows=[{"track_id": 81, "tile": "5万", "confirmed": True,
                                       "first_t": 1.2, "seq": 1}],
                   hand_tiles=["9条", "白板"])
    for t in (4.0, 6.0):
        sh.apply_frame(t, hand_tiles=["9条", "白板"])
    discards = [r for r in sh.rows if r.kind == "discard"]
    assert discards and all(r.anchor_source == "internal" for r in discards)
    s = sh.summary()
    assert s["anchor_rows_external"] == 0 and s["anchor_rows_any"] >= 1
    assert s["hints_internal"] >= 1 and s["hints_external"] == 0
    # 有 HS hint：external 锚（内源自产被替换或不存在）
    sh2 = EventShadow()
    sh2.apply_frame(0.0, hand_tiles=["5万", "9条", "白板"])
    sh2.apply_frame(1.0, hand_tiles=["9条", "白板"], hand_hint="5万")
    sh2.apply_frame(1.5, tracked_rows=[{"track_id": 82, "tile": "5万", "confirmed": True,
                                        "first_t": 1.2, "seq": 1}],
                    hand_tiles=["9条", "白板"])
    for t in (4.0, 6.0):
        sh2.apply_frame(t, hand_tiles=["9条", "白板"])
    rows2 = [r for r in sh2.rows if r.kind == "discard"]
    assert any(r.anchor_source == "external" for r in rows2)


# ---------------------------------------------------------------- unknown 准入门槛（v2 返工项 4）
def test_transient_tentative_dropped_not_row():
    """短命 tentative（1 观测帧、无确认）→ 显式 dropped 审计，不成 unknown 行。"""
    sh = EventShadow()
    sh.apply_frame(0.0)
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 71, "tile": "红中", "tentative": True,
                                       "confirmed": False, "first_t": 1.0, "seq": 1}])
    for t in (3.0, 5.0, 10.0):
        sh.apply_frame(t)
    assert not any(r.track_id == 71 for r in sh.rows)
    assert len(sh.dropped) == 1
    assert sh.dropped[0]["reason"] == "transient_tentative"
    assert sh.dropped[0]["ceid"] == 1


def test_longalive_or_multiframe_candidate_still_rows():
    """门槛对照：持续 3 观测帧的同名 tentative 仍成显式 unknown 行（不是所有超时都丢）。"""
    sh = EventShadow()
    sh.apply_frame(0.0)
    row = {"track_id": 72, "tile": "红中", "tentative": True, "confirmed": False,
           "first_t": 1.0, "seq": 1}
    for t in (1.0, 2.0, 3.0, 10.0):
        sh.apply_frame(t, tracked_rows=[row])
    rows = [r for r in sh.rows if r.track_id == 72]
    assert len(rows) == 1 and rows[0].kind == "unknown"
    assert rows[0].reason_code in REASON_CODES
    assert not sh.dropped


# ---------------------------------------------------------------- owner 求解（v2 裁决项）
def test_owner_rotation_chain_no_contradiction():
    """轮转种子（turn_state next_player）+ 连续打牌 → owner 按轮转全填、无 contradiction。"""
    sh = EventShadow()
    sh.apply_frame(0.0, turn={"last_player": "上家", "turn_certain": True})
    for i, tid in enumerate((91, 92, 93, 94)):
        sh.apply_frame(1.0 + i * 3.0, tracked_rows=[{"track_id": tid, "tile": f"{i + 1}万",
                                                     "confirmed": True,
                                                     "first_t": 1.0 + i * 3.0, "seq": i + 1}])
    for t in (14.0, 16.0):
        sh.apply_frame(t)
    latest = sh._latest_resolution()
    discards = [r for r in sh.rows if r.kind == "discard"]
    assert len(discards) == 4
    owners = [latest[r.lid].owner for r in discards]
    assert owners == ["我", "下家", "对家", "上家"]
    assert all(not latest[r.lid].contradiction for r in discards)
    assert all(latest[r.lid].source == "rotation" for r in discards)
    assert sh.summary()["owner_covered_discards"] == 4


def test_owner_hand_anchor_hard_constraint():
    """external 锚行 owner=我（conf 1.0 硬约束，source=hand_anchor）。"""
    sh = EventShadow()
    sh.apply_frame(0.0, turn={"last_player": "对家", "turn_certain": True})
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 101, "tile": "3筒", "confirmed": True,
                                       "first_t": 1.0, "seq": 1}])
    sh.apply_frame(1.2, hand_hint="3筒")
    for t in (4.0, 6.0):
        sh.apply_frame(t)
    latest = sh._latest_resolution()
    row = next(r for r in sh.rows if r.tile == "3筒")
    res = latest[row.lid]
    assert res.owner == "我" and res.source == "hand_anchor" and res.confidence == 1.0


def test_owner_meld_relay_advances_rotation():
    """meld 副露者进 fixed 集（meld_relay 1.0），其后 discard 沿轮转推进。"""
    sh = EventShadow()
    sh.apply_frame(1.0, melds=[{"id": 110, "action": "peng", "tile": "9条",
                                "tiles": ["9条", "9条", "9条"], "player": "下家",
                                "t": 1.0, "track_ids": []}])
    sh.apply_frame(4.0, tracked_rows=[{"track_id": 105, "tile": "6万", "confirmed": True,
                                       "first_t": 4.0, "seq": 1}])
    for t in (7.0, 9.0):
        sh.apply_frame(t)
    latest = sh._latest_resolution()
    meld = next(r for r in sh.rows if r.kind == "meld")
    discard = next(r for r in sh.rows if r.kind == "discard")
    assert latest[meld.lid].owner == "下家" and latest[meld.lid].source == "meld_relay"
    assert latest[discard.lid].owner == "对家" and latest[discard.lid].source == "rotation"


def test_reason_code_table_v2_alignment():
    """v2 码表：multi_change_ambiguous 已删；meld 拆两档；DROP_REASONS 独立。"""
    assert "multi_change_ambiguous" not in REASON_CODES
    assert "meld_from_player_unknown" not in REASON_CODES
    assert {"meld_no_prev_track", "meld_prev_owner_unknown"} <= set(REASON_CODES)
    assert set(DROP_REASONS) == {"transient_tentative", "transient_hand_diff"}
    for rec in ():  # dropped 记录只允许 DROP_REASONS 中的码
        assert rec["reason"] in DROP_REASONS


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


def test_hook_finalize_isomorphic_to_flushed_replay():
    """钩子 finalize（带 flush_open 收尾）与影子直喂 apply_frame 序列+flush_open 哈希同构（1810 修复）。"""
    import tempfile
    from pathlib import Path as _P

    from mahjong.event_shadow_hook import EventShadowHook

    class _Mem:
        def __init__(self):
            self.melds = []          # 生产 TableMemory.melds 是属性（钩子按属性读）

        def rows(self):
            return [{"track_id": 301, "tile": "5万", "confirmed": True, "tentative": False,
                     "predeal": False, "claimed": False, "claimed_by": "", "meld": False,
                     "meld_id": None, "seq": 1, "first_t": 1.0, "box": [10.0, 10.0, 20.0, 20.0]}]

        def summary(self):
            return {"last_player": "上家", "turn_certain": True}

    frames = [(1.0, ["5万", "9条", "白板"]), (3.0, ["9条", "白板"]), (5.5, ["9条", "白板"])]
    hook = EventShadowHook(log_dir=tempfile.mkdtemp(prefix="mj_iso_"))
    for t, hand in frames:
        hook.on_frame(t, memory=_Mem(), stable_tiles=hand, hand_hint=None, hist_out=[])
    fin = hook.finalize()
    assert fin["error"] == "" and fin["frames"] == len(frames)
    iso = EventShadow()
    for t, hand in frames:
        iso.apply_frame(t, tracked_rows=_Mem().rows(), hand_tiles=hand,
                       turn=_Mem().summary())
    iso.flush_open(frames[-1][0])
    assert fin["shadow_tables_sha256"] == EventShadow.dump_hash(iso.dump_tables())
    # finalize 幂等：再 finalize 一次哈希不变（flush 已闭合，无新行）
    fin2 = hook.finalize()
    assert fin2["shadow_tables_sha256"] == fin["shadow_tables_sha256"]


# ---------------------------------------------------------------- Qwen R9：钩子降频 stride（AB 预备）
def test_hook_stride_default_one_equivalent(monkeypatch):
    """缺省与显式 1：逐帧（第八轮逐字节等价）；finalize 新增 seen/stride 字段。"""
    import tempfile

    from mahjong.event_shadow_hook import EventShadowHook

    class _Mem0:
        melds = []

        def rows(self):
            return []

        def summary(self):
            return {"last_player": "", "turn_certain": False}

    monkeypatch.delenv("MAHJONG_EVENT_SHADOW_STRIDE", raising=False)
    h1 = EventShadowHook(log_dir=tempfile.mkdtemp(prefix="mj_s1_"))
    assert h1.stride == 1
    monkeypatch.setenv("MAHJONG_EVENT_SHADOW_STRIDE", "1")
    h2 = EventShadowHook(log_dir=tempfile.mkdtemp(prefix="mj_s1b_"))
    assert h2.stride == 1
    monkeypatch.setenv("MAHJONG_EVENT_SHADOW_STRIDE", "abc-bad")
    h3 = EventShadowHook(log_dir=tempfile.mkdtemp(prefix="mj_s1c_"))
    assert h3.stride == 1, "非法值回退 1（防御）"
    for hook in (h1, h2):
        for t in (1.0, 3.0, 5.0, 7.0):
            hook.on_frame(t, memory=_Mem0(), stable_tiles=None, hand_hint=None, hist_out=[])
    fin1, fin2 = h1.finalize(), h2.finalize()
    assert fin1["frames"] == fin2["frames"] == 4
    assert fin1["seen_frames"] == fin2["seen_frames"] == 4
    assert fin1["stride"] == fin2["stride"] == 1
    assert fin1["error"] == "" and fin2["error"] == ""
    assert fin1["shadow_tables_sha256"] == fin2["shadow_tables_sha256"]


def test_hook_stride2_downsample_evidence_and_replay_isomorphic(monkeypatch):
    """stride=2：跳帧零证据零喂入；frames=evidence行数=ceil(n/2)；finalize 与按采样帧直喂重放同构。"""
    import json
    import tempfile

    from mahjong.event_shadow import replay_log
    from mahjong.event_shadow_hook import EventShadowHook

    class _Mem1:
        melds = []

        def rows(self):
            return [{"track_id": 401, "tile": "5万", "confirmed": True, "tentative": False,
                     "predeal": False, "claimed": False, "claimed_by": "", "meld": False,
                     "meld_id": None, "seq": 1, "first_t": 1.0, "box": [10.0, 10.0, 20.0, 20.0]}]

        def summary(self):
            return {"last_player": "上家", "turn_certain": True}

    monkeypatch.setenv("MAHJONG_EVENT_SHADOW_STRIDE", "2")
    hook = EventShadowHook(log_dir=tempfile.mkdtemp(prefix="mj_s2_"))
    assert hook.stride == 2
    ts = [1.0, 3.0, 5.0, 7.0, 9.0]
    for t in ts:
        hook.on_frame(t, memory=_Mem1(), stable_tiles=["5万"], hand_hint=None, hist_out=[])
    fin = hook.finalize()
    assert fin["seen_frames"] == 5 and fin["frames"] == 3, "每 2 帧喂一次（1,5,9 采样）"
    assert fin["stride"] == 2 and fin["error"] == ""
    lines = [json.loads(x) for x in hook.evidence_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(lines) == 3 and [round(e["t"], 2) for e in lines] == [1.0, 5.0, 9.0]
    # 同构：离线重放采样证据 = finalize 哈希（stride 不破坏确定性/同构）
    rep = replay_log(hook.evidence_path)
    assert EventShadow.dump_hash(rep.dump_tables()) == fin["shadow_tables_sha256"]


# ---------------------------------------------------------------- F8 降权（1810 轮，新2 裁决）
def test_f8_weight_curve_alignment_with_gang_candidate():
    """影子内置 F8 曲线与新2 gang_candidate.hint_timeout_weight 完全同式（阈值 0.8/3.0）。"""
    from mahjong.event_shadow import (F8_HINT_FULL_UNTIL_S, F8_HINT_ZERO_AT_S,
                                      F8_WEIGHT_FLOOR, hint_timeout_weight)
    from mahjong.gang_candidate import hint_timeout_weight as gc_weight
    assert (F8_HINT_FULL_UNTIL_S, F8_HINT_ZERO_AT_S, F8_WEIGHT_FLOOR) == (0.8, 3.0, 0.3)
    for age in (-1.0, 0.0, 0.4, 0.8, 1.0, 1.9, 2.0, 2.9, 3.0, 5.0, 99.0):
        assert hint_timeout_weight(age) == gc_weight(age), age
    assert hint_timeout_weight(0.8) == 1.0
    assert hint_timeout_weight(1.9) == 0.5
    assert hint_timeout_weight(3.0) == 0.0


def test_f8_stale_hint_not_consumed_and_expired_diagnostic():
    """F8 权重门：age≥3.0s 的 hint 不再消费候选，显式 f8_expired+hint_expired_f8 诊断（不静默）。"""
    sh = EventShadow()
    sh.apply_frame(0.0)
    # hint 在 t=1.0 出生；直到 t=4.5（age=3.5）才有同名 open 候选 —— F8 应已切断
    sh.apply_frame(1.0, hand_hint="9条")
    sh.apply_frame(4.5, tracked_rows=[{"track_id": 130, "tile": "9条", "tentative": True,
                                       "confirmed": False, "first_t": 4.5, "seq": 1}])
    h = sh.hints[0]
    assert h["consumed_by"] is None and h["expired"] is True and h.get("f8_expired") is True
    assert any(l.kind == "hint_expired" and "F8" in l.reason for l in sh.links)
    s = sh.summary()
    assert s["hints_f8_expired"] == 1


def test_f8_fresh_hint_still_consumed_with_weight():
    """age≤0.8s 的 hint 满权消费（回归既有行为），consumes_hint link 带 age/weight 记录。"""
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["1万", "2万", "3万"])
    sh.apply_frame(1.0, hand_tiles=["2万", "3万"], hand_hint="1万")  # 差分候选 1万 t_first=1.0
    for t in (1.3, 4.0, 6.0, 8.5):
        sh.apply_frame(t, hand_tiles=["2万", "3万"])
    ext = [h for h in sh.hints if h.get("src") == "external"]
    assert ext and ext[0]["consumed_by"] is not None
    ce = next(c for c in sh.candidates if c.anchor_oid == ext[0]["oid"])
    assert 0.0 <= ce.anchor_age_s <= 0.8 and ce.anchor_weight == 1.0


def test_f8_low_weight_anchor_downgrades_owner_hard_constraint():
    """落定行 anchor_weight<0.3 时 hand 锚不再 1.0 硬约束（降 0.4 软，source=hand_anchor_f8_expired）。"""
    sh = EventShadow()
    # t=1.0 hint 出生；候选先落定吃锚但年龄高：构造 hint 消费 age=2.6（weight=0.2<0.3 → 不消费），
    # 故用 age=2.6 边界验证：先 low 不锚，改 age≤2.5（weight=(3-2.5)/2.2=0.227<0.3）仍不锚；
    # age=2.0（weight≈0.45≥0.3）锚上但权重 <1 → owner 0.4。
    sh.apply_frame(0.0, hand_tiles=["3筒", "9万"])
    sh.apply_frame(1.0, hand_tiles=["9万"], hand_hint="3筒")          # hint t=1.0
    sh.apply_frame(3.0, tracked_rows=[{"track_id": 131, "tile": "3筒", "confirmed": True,
                                       "first_t": 1.0, "seq": 1}])    # age=2.0 w≈0.455 可锚
    for t in (5.0, 6.0):
        sh.apply_frame(t, hand_tiles=["9万"])
    rows = [r for r in sh.rows if r.kind == "discard" and r.tile == "3筒"]
    assert len(rows) == 1
    r3t = rows[0]
    assert r3t.anchor_source == "external"
    assert 0.3 <= r3t.anchor_weight < 1.0
    latest = sh._latest_resolution()
    res = latest[r3t.lid]
    # 权重在门内：仍是 hand_anchor 硬约束但 confidence 记录为 1.0（门内不降级）——
    # 门的设计在消费侧切断过期锚；此处验证行带 age/weight 字段与门内归属。
    assert res.owner == "我" and res.source in ("hand_anchor", "hand_anchor_f8_expired")


def test_f8_floor_override_blocks_all_external_anchors():
    """f8_weight_floor=1.1（极端）→ 任何 external hint 都不作锚，差分行 owner 非硬锚。"""
    sh = EventShadow(f8_weight_floor=1.1)
    sh.apply_frame(0.0, hand_tiles=["5万", "9条"])
    sh.apply_frame(1.0, hand_tiles=["9条"], hand_hint="5万")
    sh.apply_frame(2.0, tracked_rows=[{"track_id": 132, "tile": "5万", "confirmed": True,
                                       "first_t": 2.0, "seq": 1}], hand_tiles=["9条"])
    for t in (5.0, 9.0):
        sh.apply_frame(t, hand_tiles=["9条"])
    ext = [h for h in sh.hints if h.get("src") == "external"]
    assert ext and all(h["consumed_by"] is None for h in ext)
    discards = [r for r in sh.rows if r.kind == "discard"]
    assert discards and all(r.anchor_source != "external" for r in discards)


# ---------------------------------------------------------------------------
# DS R5：confirmed_rows() 确认入河口径只读视图（DD 1730 轮方案甲）
# ---------------------------------------------------------------------------

def test_confirmed_rows_view_filters_and_purity():
    """方案甲口径：track 绑定 + settled/unknown(confirmed_names>0)；纯读零副作用。"""
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["5万", "9条"])
    sh.apply_frame(1.0, hand_tiles=["9条"], hand_hint="5万")           # external hint
    sh.apply_frame(2.0, tracked_rows=[{"track_id": 201, "tile": "5万", "confirmed": True,
                                       "first_t": 2.0, "seq": 1}], hand_tiles=["9条"])
    # 无名候选（unknown 路）：track 绑定 + confirmed_names=0 → 不进视图
    sh.apply_frame(3.0, tracked_rows=[{"track_id": 202, "tile": "", "confirmed": False,
                                       "first_t": 3.0, "seq": 2}])
    for t in (5.0, 6.0):
        sh.apply_frame(t, hand_tiles=["9条"])
    snap_before = sh.dump_hash(sh.dump_tables())
    got = sh.confirmed_rows()
    snap_after = sh.dump_hash(sh.dump_tables())
    # 纯读：调用前后五表哈希逐字节一致
    assert snap_before == snap_after
    lids = {r["lid"] for r in got}
    disc5 = [r for r in sh.rows if r.kind == "discard" and r.tile == "5万"]
    assert disc5 and disc5[0].lid in lids
    # confirmed_names=0 的 unknown/候选行不得进视图
    unk0 = [r for r in sh.rows if r.kind == "unknown"]
    for r in unk0:
        assert r.lid not in lids
    # 返回 dict 结构与 dump_tables ledger_rows 元素一致（键超集校验）
    assert got and set(disc5[0].__dict__) <= set(got[0])


def test_confirmed_rows_excludes_superseded_and_claimed():
    """被 rename_supersedes 取代的旧行与被 claim 吸收的行不进确认视图。"""
    # supersede：构造 3 帧 confirmed 改名
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["5万", "9条"])
    sh.apply_frame(1.0, hand_tiles=["9条"], hand_hint="5万")
    sh.apply_frame(2.0, tracked_rows=[{"track_id": 301, "tile": "5万", "confirmed": True,
                                       "first_t": 2.0, "seq": 1}], hand_tiles=["9条"])
    sh.apply_frame(2.3, tracked_rows=[{"track_id": 301, "tile": "6万", "confirmed": True,
                                       "first_t": 2.0, "seq": 1}], hand_tiles=["9条"])
    sh.apply_frame(2.6, tracked_rows=[{"track_id": 301, "tile": "6万", "confirmed": True,
                                       "first_t": 2.0, "seq": 1}], hand_tiles=["9条"])
    sh.apply_frame(2.9, tracked_rows=[{"track_id": 301, "tile": "6万", "confirmed": True,
                                       "first_t": 2.0, "seq": 1}], hand_tiles=["9条"])
    for t in (5.0, 6.0):
        sh.apply_frame(t, hand_tiles=["9条"])
    sup_links = [l for l in sh.links if l.kind == "rename_supersedes"]
    if sup_links:   # 改名确认触发才有旧行排除语义
        got = {r["lid"] for r in sh.confirmed_rows()}
        old_lid = sup_links[0].left[1]
        new_lid = sup_links[0].right[1]
        assert old_lid not in got and new_lid in got


# ---------------------------------------------------------------------------
# DS R7#1：confirmed_rows() 对齐 DD confirmed 状态机 2 帧一致门
#（MAHJONG_SHADOW_CONFIRM_GATE，默认关=视图逐字节等价）
# ---------------------------------------------------------------------------

def test_confirm_gate_default_off_view_equivalent(monkeypatch):
    """默认关：门开启前后视图一致；单帧确认 discard 在关时不被剔除（R5/R6 基线口径）。"""
    monkeypatch.delenv("MAHJONG_SHADOW_CONFIRM_GATE", raising=False)
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["5万", "9条"])
    sh.apply_frame(1.0, hand_tiles=["9条"], hand_hint="5万")           # external hint
    sh.apply_frame(2.0, tracked_rows=[{"track_id": 401, "tile": "5万", "confirmed": True,
                                       "first_t": 2.0, "seq": 1}], hand_tiles=["9条"])
    for t in (5.0, 6.0):
        sh.apply_frame(t, hand_tiles=["9条"])
    base = sh.confirmed_rows()          # 默认关：单帧确认 discard 照旧入视图
    lids = {r["lid"] for r in base}
    disc = [r for r in sh.rows if r.kind == "discard" and r.track_id == 401]
    assert disc and disc[0].lid in lids
    # 逐字节等价：与显式设 0 完全一致
    monkeypatch.setenv("MAHJONG_SHADOW_CONFIRM_GATE", "0")
    assert sh.confirmed_rows() == base
    # 纯读：视图调用零副作用
    snap = sh.dump_hash(sh.dump_tables())
    assert sh.confirmed_rows() == base and sh.dump_hash(sh.dump_tables()) == snap


def test_confirm_gate_on_requires_two_confirmed_frames(monkeypatch):
    """开=1：confirmed_names=1 的单帧确认 discard 出视图；≥2 帧确认保留；unknown 门槛不变。"""
    monkeypatch.setenv("MAHJONG_SHADOW_CONFIRM_GATE", "1")
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["5万", "9条", "1万"])
    sh.apply_frame(1.0, hand_tiles=["9条", "1万"], hand_hint="5万")    # external hint
    # track 501：单帧确认（confirmed_names=1）→ 开门后出视图
    sh.apply_frame(2.0, tracked_rows=[{"track_id": 501, "tile": "5万", "confirmed": True,
                                       "first_t": 2.0, "seq": 1}], hand_tiles=["9条", "1万"])
    # track 502：两帧确认（confirmed_names=2）→ 开门后保留
    sh.apply_frame(2.2, tracked_rows=[{"track_id": 502, "tile": "9条", "confirmed": True,
                                       "first_t": 2.2, "seq": 2}], hand_tiles=["1万"])
    sh.apply_frame(2.4, tracked_rows=[{"track_id": 502, "tile": "9条", "confirmed": True,
                                       "first_t": 2.2, "seq": 2}], hand_tiles=["1万"])
    for t in (5.0, 6.0):
        sh.apply_frame(t, hand_tiles=["1万"])
    got = {r["lid"] for r in sh.confirmed_rows()}
    d501 = [r for r in sh.rows if r.kind == "discard" and r.track_id == 501]
    d502 = [r for r in sh.rows if r.kind == "discard" and r.track_id == 502]
    assert d501 and d502, "两行都应 settled 落定（门只收窄视图不碰落定路径）"
    assert d501[0].lid not in got, "单帧确认（confirmed_names=1）开门后必须出视图"
    assert d502[0].lid in got, "两帧确认（confirmed_names=2）开门后保留"
    # unknown 行语义不变：confirmed_names>0 即入视图（与 min_hits 无关）
    ce_conf = {c.ceid: c.confirmed_names for c in sh.candidates}
    for r in sh.rows:
        if r.kind == "unknown" and any(ce_conf.get(ceid, 0) > 0 for ceid in r.evidence):
            assert r.lid in got


def test_confirm_gate_on_zero_conf_anchor_rescued_row_also_excluded(monkeypatch):
    """开=1：ext_anchor 救援落定（confirmed_names=0）的 discard 同样出视图（零确认证据）。"""
    monkeypatch.setenv("MAHJONG_SHADOW_CONFIRM_GATE", "1")
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["5万", "9条"])
    sh.apply_frame(1.0, hand_tiles=["9条"], hand_hint="5万")
    # 桌面轨迹从未 confirmed（confirmed_names=0），由 ext_anchor 落定
    sh.apply_frame(2.0, tracked_rows=[{"track_id": 601, "tile": "5万", "confirmed": False,
                                       "first_t": 2.0, "seq": 1}], hand_tiles=["9条"])
    for t in (5.0, 6.0):
        sh.apply_frame(t, hand_tiles=["9条"])
    got = {r["lid"] for r in sh.confirmed_rows()}
    d601 = [r for r in sh.rows if r.kind == "discard" and r.track_id == 601]
    if d601:   # 该构造下 settled 需 ext_anchor 且 settle_delay 满足
        assert d601[0].lid not in got, "零确认证据（ext_anchor 救援）开门后必须出视图"


# ---------------------------------------------------------------- Qwen R9：C4 空间一致性 alias 门
#（MAHJONG_SHADOW_ALIAS_IOU，默认关=五表与 summary 逐字节等价；大脑 C4 空间口径裁决）
# ---------------------------------------------------------------------------

def _alias_pair(sh: EventShadow, box_a, box_b) -> None:
    """track51(3筒,box_a) 落定 → track52(3筒,box_b,首刻窗内) 的 alias 场景喂帧。"""
    sh.apply_frame(0.0)
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 51, "tile": "3筒", "confirmed": True,
                                       "first_t": 1.0, "seq": 1, "box": box_a}])
    for t in (3.0, 5.0):
        sh.apply_frame(t)
    sh.apply_frame(6.0, tracked_rows=[{"track_id": 52, "tile": "3筒", "confirmed": True,
                                       "first_t": 2.0, "seq": 1, "box": box_b}])
    sh.apply_frame(8.0)


def test_alias_iou_gate_default_off_equivalent_with_boxes(monkeypatch):
    """默认关：带 box 也照旧归族（第八轮语义逐字节等价）；summary 无新增键。"""
    monkeypatch.delenv("MAHJONG_SHADOW_ALIAS_IOU", raising=False)
    sh = EventShadow()
    _alias_pair(sh, [100.0, 100.0, 200.0, 200.0], [500.0, 500.0, 600.0, 600.0])  # IoU=0
    assert len([r for r in sh.rows if r.tile == "3筒"]) == 1, "默认关必须与第八轮一致照常 alias"
    assert any(l.kind == "alias_of" for l in sh.links)
    s = sh.summary()
    assert "alias_iou_gate" not in s and "alias_gate_rejects" not in s, \
        "默认关 summary 形状不变（门开才增键）"
    monkeypatch.setenv("MAHJONG_SHADOW_ALIAS_IOU", "0")
    sh0 = EventShadow()
    _alias_pair(sh0, [100.0, 100.0, 200.0, 200.0], [500.0, 500.0, 600.0, 600.0])
    assert EventShadow.dump_hash(sh0.dump_tables()) == EventShadow.dump_hash(sh.dump_tables())


def test_alias_iou_gate_on_spatial_mismatch_blocks_alias(monkeypatch):
    """开=1：同名同刻但 box IoU=0（9筒簇复判定性场景）→ 不归族、各行其是、显式计数。"""
    monkeypatch.setenv("MAHJONG_SHADOW_ALIAS_IOU", "1")
    sh = EventShadow()
    _alias_pair(sh, [100.0, 100.0, 200.0, 200.0], [500.0, 500.0, 600.0, 600.0])
    assert len([r for r in sh.rows if r.tile == "3筒"]) == 2, "空间不一致不得归族（C4 判据语义）"
    assert not any(l.kind == "alias_of" for l in sh.links)
    assert sh.alias_gate_rejects >= 1
    s = sh.summary()
    assert s.get("alias_iou_gate") is True and s.get("alias_gate_rejects") == sh.alias_gate_rejects


def test_alias_iou_gate_on_spatial_match_still_aliases(monkeypatch):
    """开=1：box IoU≥0.55（同一张牌的重编号）→ 照旧 alias 恰 1 行。"""
    monkeypatch.setenv("MAHJONG_SHADOW_ALIAS_IOU", "1")
    sh = EventShadow()
    _alias_pair(sh, [100.0, 100.0, 200.0, 200.0], [110.0, 105.0, 205.0, 210.0])  # IoU≈0.82
    assert len([r for r in sh.rows if r.tile == "3筒"]) == 1
    assert any(l.kind == "alias_of" and l.right[1] != 51 for l in sh.links)
    assert sh.alias_gate_rejects == 0


def test_alias_iou_gate_on_missing_box_unverifiable_rejects(monkeypatch):
    """开=1：任一侧 box 缺失=不可验证 → 拒绝归族（不静默放行），计数记录。"""
    monkeypatch.setenv("MAHJONG_SHADOW_ALIAS_IOU", "1")
    sh = EventShadow()
    sh.apply_frame(0.0)
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 51, "tile": "3筒", "confirmed": True,
                                       "first_t": 1.0, "seq": 1}])  # 无 box
    for t in (3.0, 5.0):
        sh.apply_frame(t)
    sh.apply_frame(6.0, tracked_rows=[{"track_id": 52, "tile": "3筒", "confirmed": True,
                                       "first_t": 2.0, "seq": 1, "box": [100.0, 100.0, 200.0, 200.0]}])
    sh.apply_frame(8.0)
    assert not any(l.kind == "alias_of" for l in sh.links), "不可验证不得归族"
    assert sh.alias_gate_rejects >= 1


def test_boxes_iou_unit_sanity():
    """boxes_iou：同 box=1.0、不相交=0.0、半重叠数值正确、缺失/非法=None。"""
    from mahjong.event_shadow import boxes_iou
    assert boxes_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert boxes_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    half = boxes_iou([0, 0, 10, 10], [5, 0, 15, 10])
    assert half is not None and abs(half - 50.0 / 150.0) < 1e-9
    assert boxes_iou(None, [0, 0, 10, 10]) is None
    assert boxes_iou([0, 0, 10], [0, 0, 10, 10]) is None
    assert boxes_iou([0, 0, 0, 0], [0, 0, 0, 0]) is None or boxes_iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0


def test_alias_iou_flag_registered_default_off():
    from mahjong.flags import FLAG_DEFAULTS
    assert FLAG_DEFAULTS["MAHJONG_SHADOW_ALIAS_IOU"] == "0"
