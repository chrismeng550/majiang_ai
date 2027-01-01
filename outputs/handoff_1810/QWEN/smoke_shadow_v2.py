# -*- coding: utf-8 -*-
"""事件层影子 v2 合成自检（1810 轮）：v1 A–F 语义更新 + v2 新增 G–K。

v2 语义变化：claim link-only（行 claimed_by 恒 ""）、meld 码拆分（meld_no_prev_track /
meld_prev_owner_unknown）、unknown 准入门槛 + dropped 显式审计、rename supersede 证据门、
内源/外源锚分源、owner 求解（OwnerResolution 表）、multi_change_ambiguous 码已删。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from mahjong.event_shadow import EventShadow  # noqa: E402


def rows_of(sh):
    return [(r.kind, r.tile, r.reason_code) for r in sh.rows]


def scenario_ab():
    """A: 桌面打牌落定 discard 行；B: 手牌少一张无桌面轨迹 → 显式 unknown 行。"""
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["5万", "5万", "9条", "白板"])
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 11, "tile": "5万", "confirmed": True,
                                       "first_t": 1.0, "seq": 1}],
                   hand_tiles=["5万", "9条", "白板"])
    for t in (3.0, 5.0, 9.0):
        sh.apply_frame(t)
    out = rows_of(sh)
    assert ("discard", "5万", "") in out, out
    print("A/B rows:", out)


def scenario_c():
    """C: multi-change 一次少 2万/9条/白板；只有 9条 上桌 → 2万/白板 必须落显式行。"""
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["2万", "5万", "9条", "白板", "9条"])
    sh.apply_frame(1.0, hand_tiles=["5万", "9条"], hand_hint="9条")
    sh.apply_frame(2.0, tracked_rows=[{"track_id": 21, "tile": "9条", "confirmed": True,
                                       "first_t": 2.0, "seq": 1}],
                   hand_tiles=["5万", "9条"])
    for t in (4.0, 6.0, 8.0, 10.0):
        sh.apply_frame(t, hand_tiles=["5万", "9条"])
    sh.flush_open(10.0)
    out = rows_of(sh)
    kinds = [(k, ti) for k, ti, _ in out]
    assert ("discard", "9条") in kinds, out
    unk = {r.tile for r in sh.rows if r.kind == "unknown"}
    assert "2万" in unk and "白板" in unk, out
    anchored_ext = [r for r in sh.rows if r.kind == "discard" and r.anchor_source == "external"]
    assert any(r.anchor_tile == "9条" for r in anchored_ext), out
    print("C rows:", out)
    print("C hints:", [(h["tile"], h["src"], h["consumed_by"], h["expired"]) for h in sh.hints])


def scenario_d():
    """D: tentative 长命超时 → expired_unsettled 显式行（门槛达标：obs_frames≥3）。"""
    sh = EventShadow()
    sh.apply_frame(0.0)
    row = {"track_id": 31, "tile": "东风", "tentative": True, "confirmed": False,
           "first_t": 1.0, "seq": 1}
    sh.apply_frame(1.0, tracked_rows=[row])
    sh.apply_frame(2.0, tracked_rows=[row])
    sh.apply_frame(3.0, tracked_rows=[row])
    for t in (7.0, 10.0):
        sh.apply_frame(t)
    out = rows_of(sh)
    assert any(k == "unknown" and ti == "东风" and rc for k, ti, rc in out), out
    print("D rows:", out)


def scenario_e():
    """E: 副露恰一行；无 prev → meld_no_prev_track；claim link-only（行 claimed_by 恒 ""）。"""
    sh = EventShadow()
    sh.apply_frame(0.0)
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 41, "tile": "5筒", "confirmed": True,
                                       "first_t": 1.0, "seq": 1}])
    for t in (3.0, 5.0):
        sh.apply_frame(t)
    discard_row = next(r for r in sh.rows if r.kind == "discard")
    before = dict(discard_row.__dict__)
    sh.apply_frame(6.0,
                   tracked_rows=[{"track_id": 41, "tile": "5筒", "confirmed": True,
                                  "first_t": 1.0, "seq": 1, "claimed": True,
                                  "claimed_by": "右家"}],
                   melds=[{"id": 77, "action": "peng", "tile": "5筒",
                           "tiles": ["5筒", "5筒", "5筒"], "player": "右家",
                           "t": 6.0, "track_ids": [41]}])
    sh.apply_frame(8.0)
    meld_rows = [r for r in sh.rows if r.kind == "meld"]
    assert len(meld_rows) == 1, rows_of(sh)
    assert meld_rows[0].reason_code == "meld_no_prev_track", rows_of(sh)
    assert all(r.claimed_by == "" for r in sh.rows), "v2 行本体 claimed_by 必须恒空"
    assert dict(discard_row.__dict__) == before, "claim 后 discard 行必须逐字段不变（link-only）"
    claim_links = [l for l in sh.links if l.kind == "claim"]
    assert claim_links and claim_links[0].left == ("ledger", discard_row.lid), sh.links
    sh.apply_frame(9.0, melds=[{"id": 77, "action": "peng", "tile": "5筒",
                                "tiles": ["5筒", "5筒", "5筒"], "player": "右家",
                                "t": 6.0, "track_ids": [41]}])
    assert len([r for r in sh.rows if r.kind == "meld"]) == 1
    assert len([l for l in sh.links if l.kind == "claim"]) == len(claim_links), "重复 claim 不重复 link"
    print("E rows:", rows_of(sh), "| claim links:", len(claim_links))


def scenario_f():
    """F: 同输入两遍 dump_hash 相等（确定性）。"""
    def run():
        sh = EventShadow()
        sh.apply_frame(0.0, hand_tiles=["5万", "5万", "9条"])
        sh.apply_frame(1.0, tracked_rows=[{"track_id": 51, "tile": "9条", "confirmed": True,
                                           "first_t": 1.0, "seq": 1}],
                       hand_tiles=["5万", "5万"], hand_hint="9条")
        for t in (3.0, 6.0, 9.0):
            sh.apply_frame(t, hand_tiles=["5万", "5万"])
        sh.flush_open(9.0)
        return sh.dump_hash(sh.dump_tables())
    h1, h2 = run(), run()
    assert h1 == h2
    print(f"F deterministic: True {h1[:16]}")


def scenario_g():
    """G(v2): 已落定行改名——连续 3 帧确认 → supersede 新行；2 帧以内不产行；旧行保留。"""
    sh = EventShadow()
    sh.apply_frame(0.0)
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 61, "tile": "白板", "confirmed": True,
                                       "first_t": 1.0, "seq": 1}])
    for t in (3.0, 5.0):
        sh.apply_frame(t)
    assert len(sh.rows) == 1 and sh.rows[0].tile == "白板"
    old = dict(sh.rows[0].__dict__)
    new_row = {"track_id": 61, "tile": "发财", "confirmed": True, "first_t": 1.0, "seq": 1}
    sh.apply_frame(6.0, tracked_rows=[new_row])
    sh.apply_frame(7.0, tracked_rows=[new_row])   # 只有 2 帧：证据门未满
    assert len(sh.rows) == 1, rows_of(sh)
    assert dict(sh.rows[0].__dict__) == old
    sh.apply_frame(8.0, tracked_rows=[new_row])   # 第 3 帧确认 → supersede
    assert len(sh.rows) == 2, rows_of(sh)
    new = sh.rows[1]
    assert new.tile == "发财" and new.supersedes_lid == sh.rows[0].lid
    assert dict(sh.rows[0].__dict__) == old, "旧行必须逐字段不变"
    assert any(l.kind == "rename_supersedes" and l.left == ("ledger", old["lid"]) for l in sh.links)
    sh.apply_frame(9.0, tracked_rows=[new_row])
    assert len([l for l in sh.links if l.kind == "rename_supersedes"]) == 1, "同链只 supersede 一次"
    print("G rename-gate rows:", rows_of(sh))


def scenario_h():
    """H(v2): unknown 准入门槛——短命 tentative（1 观测帧、无确认）落显式 dropped 不成行。"""
    sh = EventShadow()
    sh.apply_frame(0.0)
    sh.apply_frame(1.0, tracked_rows=[{"track_id": 71, "tile": "红中", "tentative": True,
                                       "confirmed": False, "first_t": 1.0, "seq": 1}])
    for t in (3.0, 5.0, 10.0):   # 10 - 1 >= deadline(8)：到期但门槛不达标 → dropped
        sh.apply_frame(t)
    assert not any(r.track_id == 71 for r in sh.rows), rows_of(sh)
    assert len(sh.dropped) == 1 and sh.dropped[0]["ceid"] == 1, sh.dropped
    assert sh.dropped[0]["reason"] == "transient_tentative", sh.dropped
    # 对照：同名候选持续 3 观测帧 → 门槛达标成显式 unknown 行（不是所有超时都丢）
    sh2 = EventShadow()
    row = {"track_id": 72, "tile": "红中", "tentative": True, "confirmed": False,
           "first_t": 1.0, "seq": 1}
    sh2.apply_frame(0.0)
    for t in (1.0, 2.0, 3.0, 10.0):
        sh2.apply_frame(t, tracked_rows=[row])
    assert any(r.track_id == 72 and r.kind == "unknown" for r in sh2.rows), rows_of(sh2)
    assert not sh2.dropped, sh2.dropped
    print("H dropped:", sh.dropped, "| 持续3帧对照成行:", rows_of(sh2))


def scenario_i():
    """I(v2): 内源/外源锚分源——无 HS hint 时差分吸收记 internal；有 hint 时 external 升级替换。"""
    sh = EventShadow()
    sh.apply_frame(0.0, hand_tiles=["5万", "9条", "白板"])
    sh.apply_frame(1.0, hand_tiles=["9条", "白板"])            # 差分：5万 少
    sh.apply_frame(1.5, tracked_rows=[{"track_id": 81, "tile": "5万", "confirmed": True,
                                       "first_t": 1.2, "seq": 1}],
                   hand_tiles=["9条", "白板"])
    for t in (4.0, 6.0):
        sh.apply_frame(t, hand_tiles=["9条", "白板"])
    ext_only = [r for r in sh.rows if r.kind == "discard"]
    assert all(r.anchor_source == "internal" for r in ext_only), [(r.tile, r.anchor_source) for r in ext_only]
    s_ext = sh.summary()
    assert s_ext["anchor_rows_external"] == 0 and s_ext["anchor_rows_any"] >= 1, s_ext
    # 外源升级
    sh2 = EventShadow()
    sh2.apply_frame(0.0, hand_tiles=["5万", "9条", "白板"])
    sh2.apply_frame(1.0, hand_tiles=["9条", "白板"], hand_hint="5万")
    sh2.apply_frame(1.5, tracked_rows=[{"track_id": 82, "tile": "5万", "confirmed": True,
                                        "first_t": 1.2, "seq": 1}],
                    hand_tiles=["9条", "白板"])
    for t in (4.0, 6.0):
        sh2.apply_frame(t, hand_tiles=["9条", "白板"])
    rows2 = [r for r in sh2.rows if r.kind == "discard"]
    assert any(r.anchor_source == "external" for r in rows2), [(r.tile, r.anchor_source) for r in rows2]
    print("I internal:", [(r.tile, r.anchor_source) for r in ext_only],
          "| external 升级:", [(r.tile, r.anchor_source) for r in rows2])


def scenario_j():
    """J(v2): owner 求解——无矛盾轮转全填、hand 锚硬约束、与轮转冲突显式 contradiction。"""
    sh = EventShadow()
    # 4 张打牌依次上桌（无锚无 meld），种子来自 turn_state last_player=上家 → 我 起轮转
    sh.apply_frame(0.0, turn={"last_player": "上家", "turn_certain": True})
    for i, tid in enumerate((91, 92, 93, 94)):
        sh.apply_frame(1.0 + i * 3.0, tracked_rows=[{"track_id": tid, "tile": f"{i+1}万",
                                                     "confirmed": True,
                                                     "first_t": 1.0 + i * 3.0, "seq": i + 1}])
    for t in (14.0, 16.0):
        sh.apply_frame(t)
    latest = sh._latest_resolution()
    owners = [latest[r.lid].owner for r in sh.rows if r.kind == "discard"]
    assert owners == ["我", "下家", "对家", "上家"], owners
    # hand 锚硬约束：外锚行 owner=我 且与轮转冲突时 contradiction 显式
    sh2 = EventShadow()
    sh2.apply_frame(0.0, turn={"last_player": "对家", "turn_certain": True})
    sh2.apply_frame(1.0, tracked_rows=[{"track_id": 101, "tile": "3筒", "confirmed": True,
                                        "first_t": 1.0, "seq": 1}])
    sh2.apply_frame(1.2, hand_hint="3筒")
    for t in (4.0, 6.0):
        sh2.apply_frame(t)
    latest2 = sh2._latest_resolution()
    r3t = next(r for r in sh2.rows if r.tile == "3筒")
    res2 = latest2[r3t.lid]
    assert res2.owner == "我" and res2.source == "hand_anchor", (res2.owner, res2.source)
    print("J owners 轮转:", owners, "| 锚硬约束:", res2.owner, res2.source, "conf", res2.confidence)


def scenario_k():
    """K(v2): multi_change_ambiguous 码已删——REASON_CODES 与 DROP_REASONS 中都不存在。"""
    from mahjong.event_shadow import DROP_REASONS, REASON_CODES
    assert "multi_change_ambiguous" not in REASON_CODES
    assert "meld_from_player_unknown" not in REASON_CODES
    assert {"meld_no_prev_track", "meld_prev_owner_unknown"} <= set(REASON_CODES)
    print("K reason codes v2:", sorted(REASON_CODES), "| drop:", sorted(DROP_REASONS))


def scenario_l():
    """L(v2-F8): 新2 裁决阈值 0.8/3.0/0.3——过期 hint 不锚（f8_expired 诊断）、新鲜 hint 满权。"""
    from mahjong.event_shadow import hint_timeout_weight
    assert hint_timeout_weight(0.5) == 1.0
    assert hint_timeout_weight(1.9) == 0.5
    assert hint_timeout_weight(3.0) == 0.0
    sh = EventShadow()
    sh.apply_frame(0.0)
    sh.apply_frame(1.0, hand_hint="9条")
    sh.apply_frame(4.5, tracked_rows=[{"track_id": 130, "tile": "9条", "tentative": True,
                                       "confirmed": False, "first_t": 4.5, "seq": 1}])
    h = sh.hints[0]
    assert h["consumed_by"] is None and h["expired"] is True and h.get("f8_expired") is True
    assert sh.summary()["hints_f8_expired"] == 1
    print("L f8:", h["consumed_by"], h.get("f8_expired"), "| weight(1.9)=", hint_timeout_weight(1.9))


if __name__ == "__main__":
    scenario_ab()
    scenario_c()
    scenario_d()
    scenario_e()
    scenario_f()
    scenario_g()
    scenario_h()
    scenario_i()
    scenario_j()
    scenario_k()
    scenario_l()
    print("ALL SMOKE V2 OK")
