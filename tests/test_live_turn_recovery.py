# -*- coding: utf-8 -*-
"""动态视频识别 P1：TableMemory live 轮转链自洽恢复（opt-in）与手牌锚点机制回归。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from mahjong.table_memory import HandStabilizer, TableMemory
from mahjong.tiles import BASIC_TILE_NAMES

COPIES = {tile: 4 for tile in BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]


def _det(tile, x, y=300, w=80, h=110, zone="对家", conf=0.9, **extra):
    row = {"tile": tile, "conf": conf, "box": [x, y, x + w, y + h], "zone": zone}
    row.update(extra)
    return row


def _mem(**kwargs):
    kwargs.setdefault("turn_order", ("我", "下家", "对家", "上家"))
    kwargs.setdefault("start_player", "我")
    return TableMemory(COPIES, **kwargs)


def _upd(mem, t, rows, **kw):
    kw.setdefault("hand_tiles", HAND)
    return mem.update(t, rows, **kw)


def _place(mem, rows, t0, **kw):
    _upd(mem, t0, rows, **kw)
    return _upd(mem, t0 + 1.0, rows, **kw)


def _grow(mem, rows, tiles, start=1.0, step=2.0, zone="对家"):
    """逐张上桌（每张确认间隔 start/step），返回最后一次 update 的行。"""
    out = []
    for i, tile in enumerate(tiles):
        rows.append(_det(tile, 100 + 300 * i, zone=zone))
        out = _place(mem, rows, start + step * i)
    return out


def _by_tile(rows):
    return {r["tile"]: r for r in rows}


# ---------------------------------------------------------------------------
# 1) 默认关闭：与旧语义 100% 一致
# ---------------------------------------------------------------------------

def test_default_off_keeps_legacy_uncertain_chain():
    mem = _mem()
    assert mem.live_turn_recovery is False
    rows = []
    out = _grow(mem, rows, ["5万", "6条", "3筒", "9万", "东风"])
    assert [r["zone_uncertain"] for r in out] == [True] * 5
    assert [r["zone_source"] for r in out] == ["det", "turn", "turn", "turn", "turn"]
    assert mem.summary()["turn_certain"] is False


# ---------------------------------------------------------------------------
# 2) 开启：冷启动连续 3 张干净弃牌 → 恢复轮转链，证据分层（低于强锚点）
# ---------------------------------------------------------------------------

def test_live_turn_recovery_cold_start_three_clean_discards():
    mem = _mem(live_turn_recovery=True)
    rows = []
    out = _grow(mem, rows, ["5万", "6条", "3筒", "9万"])
    seed, t2, t3, t4 = out[0], out[1], out[2], out[3]

    # 第一张是画面区域猜测（det）：不参与恢复计数，也不会被“洗白”
    assert seed["zone_source"] == "det" and seed["zone_uncertain"] is True
    # 后面三张干净轮转牌：恢复为确定，但来源是 turn_recovered、置信度 0.75（低于 hand 0.9 / user 1.0 / turn 0.85）
    assert [t2["zone"], t3["zone"], t4["zone"]] == ["上家", "我", "下家"]
    for r in (t2, t3, t4):
        assert r["zone_uncertain"] is False and r["owner_unknown"] is False
        assert r["zone_source"] == "turn_recovered"
        assert r["zone_conf"] == pytest.approx(0.75)
    assert mem.summary()["turn_certain"] is True

    # 恢复后继续按逆时针轮转推进：后续牌走正常确定轮转（turn 0.85）
    rows.append(_det("东风", 1300, zone="对家"))
    out = _place(mem, rows, 9.0)
    r5 = _by_tile(out)["东风"]
    assert r5["zone"] == "对家" and r5["zone_uncertain"] is False
    assert r5["zone_source"] == "turn" and r5["zone_conf"] == pytest.approx(0.85)
    assert mem.summary()["turn_certain"] is True


def test_recovery_requires_consecutive_clean_tiles_within_gap():
    """两张干净牌还不够；第三张间隔超过 turn_recover_max_gap 时重新计数。"""
    mem = _mem(live_turn_recovery=True, turn_recover_streak=3, turn_recover_max_gap=12.0)
    rows = []
    out = _grow(mem, rows, ["5万", "6条", "3筒"])
    assert [r["zone_uncertain"] for r in out] == [True, True, True]
    assert out[2]["zone_source"] == "turn"
    # 第三张 clean（确认时间 6.0）之后，下一张隔了 16 秒（> 12）：不能接着凑成 3 张
    rows.append(_det("9万", 1000, zone="对家"))
    out = _place(mem, rows, 21.0)
    r4 = _by_tile(out)["9万"]
    assert r4["zone_uncertain"] is True and r4["zone_source"] == "turn"
    # 再连续两张（间隔 2 秒）→ 与上一张组成新的连续 3 张：只恢复这 3 张（9万/东风/发财）
    rows.append(_det("东风", 1300, zone="对家"))
    out = _place(mem, rows, 23.0)
    rows.append(_det("发财", 1600, zone="对家"))
    out = _place(mem, rows, 25.0)
    m = _by_tile(out)
    for tile in ("9万", "东风", "发财"):
        assert m[tile]["zone_source"] == "turn_recovered" and m[tile]["zone_uncertain"] is False
    # 更早的三张没有一起被洗白
    for tile in ("5万", "6条", "3筒"):
        assert m[tile]["zone_uncertain"] is True


# ---------------------------------------------------------------------------
# 3) 真实歧义/冲突/碰撞/待确认必须打断恢复计数，且自身保持待确认
# ---------------------------------------------------------------------------

def test_origin_ambiguous_breaks_recovery_and_stays_uncertain():
    mem = _mem(live_turn_recovery=True)
    rows = []
    _grow(mem, rows, ["5万", "6条"])                       # det 种子 + 1 张干净轮转
    rows.append(_det("3筒", 700, zone="对家", origin_ambiguous=True))
    out = _place(mem, rows, 5.0)
    amb = _by_tile(out)["3筒"]
    assert amb["zone_source"] == "origin_ambiguous"
    assert amb["zone_uncertain"] is True and amb["owner_unknown"] is True

    # 计数被打断：再两张干净牌仍不够（要重新连续 3 张）
    rows.append(_det("9万", 1000, zone="对家"))
    out = _place(mem, rows, 7.0)
    rows.append(_det("东风", 1300, zone="对家"))
    out = _place(mem, rows, 9.0)
    assert all(r["zone_uncertain"] for r in out)
    assert _by_tile(out)["6条"]["zone_source"] == "turn"

    # 第三张干净牌 → 只恢复恢复段内这 3 张
    rows.append(_det("发财", 1600, zone="对家"))
    out = _place(mem, rows, 11.0)
    m = _by_tile(out)
    for tile in ("9万", "东风", "发财"):
        assert m[tile]["zone_source"] == "turn_recovered" and m[tile]["zone_uncertain"] is False
    assert m["3筒"]["zone_uncertain"] is True and m["3筒"]["zone_source"] == "origin_ambiguous"
    assert m["6条"]["zone_uncertain"] is True and m["6条"]["zone_source"] == "turn"


def test_collision_breaks_recovery_and_stays_uncertain():
    mem = _mem(live_turn_recovery=True)
    rows = []
    out = _grow(mem, rows, ["5万", "6条"])                 # 1 张干净轮转（上家）
    assert _by_tile(out)["6条"]["zone_source"] == "turn"
    # 模拟 update 里新出现的碰撞轨迹（与落点周围碰撞重组时 _new_track 收到的 d 相同）
    mem._new_track(5.0, {
        "box": [2000, 300, 2080, 410], "tile": "红中", "conf": 0.9, "collision": True,
    })
    # 打断：再两张干净牌仍不够；第三张才凑够新的连续 3 张
    rows.append(_det("3筒", 700, zone="对家"))
    out = _place(mem, rows, 5.0)
    rows.append(_det("9万", 1000, zone="对家"))
    out = _place(mem, rows, 7.0)
    assert _by_tile(out)["6条"]["zone_uncertain"] is True
    rows.append(_det("东风", 1300, zone="对家"))
    out = _place(mem, rows, 9.0)
    m = _by_tile(out)
    for tile in ("3筒", "9万", "东风"):
        assert m[tile]["zone_source"] == "turn_recovered" and m[tile]["zone_uncertain"] is False
    assert m["6条"]["zone_uncertain"] is True and m["6条"]["zone_source"] == "turn"


def test_pending_association_breaks_recovery_and_stays_uncertain():
    mem = _mem(live_turn_recovery=True)
    rows = []
    out = _grow(mem, rows, ["5万", "6条"])
    assert _by_tile(out)["6条"]["zone_source"] == "turn"
    # 模拟主关联歧义/身份转移歧义产生的新轨迹（update 中 dets[i]["pending_association"]=True 的路径）
    amb = mem._new_track(5.0, {
        "box": [2000, 300, 2080, 410], "tile": "红中", "conf": 0.9,
        "collision": True, "pending_association": True, "assoc_candidates": [1],
    })
    assert amb.pending_association is True and amb.zone_uncertain is True
    # pending 轨迹不进牌河、也不会被恢复成确定
    rows.append(_det("3筒", 700, zone="对家"))
    out = _place(mem, rows, 5.0)
    rows.append(_det("9万", 1000, zone="对家"))
    out = _place(mem, rows, 7.0)
    assert _by_tile(out)["6条"]["zone_uncertain"] is True
    rows.append(_det("东风", 1300, zone="对家"))
    out = _place(mem, rows, 9.0)
    m = _by_tile(out)
    for tile in ("3筒", "9万", "东风"):
        assert m[tile]["zone_source"] == "turn_recovered" and m[tile]["zone_uncertain"] is False
    assert m["6条"]["zone_uncertain"] is True and m["6条"]["zone_source"] == "turn"


def test_same_player_conflict_breaks_recovery_and_stays_uncertain():
    mem = _mem(live_turn_recovery=True)
    rows = []
    out = _grow(mem, rows, ["5万", "6条"])                 # 干净 #1：上家
    assert mem.summary()["last_player"] == "上家"
    # 模拟“上一张被同一个人吃碰拿走”的轮转覆盖：expected == last_player → 同人连打冲突
    mem._next_override = "上家"
    rows.append(_det("3筒", 700, zone="对家"))
    out = _place(mem, rows, 5.0)
    r3 = _by_tile(out)["3筒"]
    assert r3["conflict"] is True and r3["zone_uncertain"] is True and r3["owner_unknown"] is True
    # 冲突后恢复计数清零：清掉 override 后再两张干净牌仍不够
    mem._next_override = None
    rows.append(_det("9万", 1000, zone="对家"))
    out = _place(mem, rows, 7.0)
    rows.append(_det("东风", 1300, zone="对家"))
    out = _place(mem, rows, 9.0)
    assert _by_tile(out)["6条"]["zone_uncertain"] is True
    assert _by_tile(out)["9万"]["zone_uncertain"] is True
    # 第三张干净牌 → 只恢复冲突之后的这 3 张；冲突牌与其前面的候选保持待确认
    rows.append(_det("发财", 1600, zone="对家"))
    out = _place(mem, rows, 11.0)
    m = _by_tile(out)
    for tile in ("9万", "东风", "发财"):
        assert m[tile]["zone_source"] == "turn_recovered" and m[tile]["zone_uncertain"] is False
    assert m["3筒"]["conflict"] is True and m["3筒"]["zone_uncertain"] is True
    assert m["6条"]["zone_uncertain"] is True and m["6条"]["zone_source"] == "turn"


# ---------------------------------------------------------------------------
# 4) 用户确认 / 手牌强锚点：覆盖并重排下游
# ---------------------------------------------------------------------------

def test_user_confirm_after_recovery_rederives_downstream():
    mem = _mem(live_turn_recovery=True)
    rows = []
    out = _grow(mem, rows, ["5万", "6条", "3筒", "9万"])
    assert out[1]["zone_source"] == "turn_recovered"
    # 用户点一下第一张是“我”打的：整条链按新锚点重排，后续回到正常确定轮转
    mem.confirm(out[0]["track_id"], zone="我")
    rows_now = mem.rows()
    assert [r["zone"] for r in rows_now] == ["我", "下家", "对家", "上家"]
    assert all(r["zone_uncertain"] is False for r in rows_now)
    assert rows_now[0]["zone_source"] == "user" and rows_now[0]["zone_conf"] == pytest.approx(1.0)
    assert rows_now[1]["zone_source"] == "turn" and rows_now[1]["zone_conf"] == pytest.approx(0.85)
    assert mem.summary()["turn_certain"] is True


def test_hand_discard_anchor_overrides_uncertain_chain_and_reattributes():
    """live 恢复模式下，手牌减少是强锚点：即使与不确定链的期望冲突也立即确立并重排下游。"""
    mem = _mem(live_turn_recovery=True)
    rows = [_det("5万", 100, zone="我")]                    # det 猜测=我 → 下一张按轮转应是下家
    out = _place(mem, rows, 1.0)
    assert out[0]["zone"] == "我" and out[0]["zone_uncertain"] is True

    rows.append(_det("6条", 400, zone="下家"))
    _upd(mem, 3.0, rows, hand_discard="6条")
    out = _upd(mem, 4.0, rows, hand_discard="6条")
    mine = _by_tile(out)["6条"]
    assert mine["zone"] == "我" and mine["zone_uncertain"] is False
    assert mine["zone_source"] == "hand" and mine["zone_conf"] >= 0.9
    assert mine["conflict"] is False
    assert mem.summary()["turn_certain"] is True

    # 下游按新锚点重排：我 → 下家，且为正常确定轮转
    rows.append(_det("3筒", 700, zone="对家"))
    out = _place(mem, rows, 6.0)
    nxt = _by_tile(out)["3筒"]
    assert nxt["zone"] == "下家" and nxt["zone_uncertain"] is False
    assert nxt["zone_source"] == "turn"


# ---------------------------------------------------------------------------
# 5) 子任务 2 回归：skip_hand 回填帧不能清掉 HandStabilizer 观测到的待确认变化
# ---------------------------------------------------------------------------

def test_hand_stabilizer_observe_false_keeps_pending_change_for_next_recheck():
    stab = HandStabilizer(empty_after=8, stable_min=2, min_hand=10)
    base = ["1万", "2万", "3万", "4万", "5万", "6万", "7万", "8万", "9万", "1筒", "2筒", "3筒", "红中"]
    stab.reset(base)
    for i in range(3):                                      # 连续稳定观测
        assert stab.update(10.0 + i, base)["discard"] is None
    shorter = base[:-1]                                     # 少了一张：红中（我打出的牌）
    first = stab.update(20.0, shorter)
    assert first["discard"] is None and first["held"] is True
    # skip_hand 帧回填的是锁定手牌（不是新观测）：observe=False，不能清掉待确认的 shorter
    held = stab.update(20.5, base, observe=False)
    assert held["discard"] is None and held["tiles"] == base
    second = stab.update(22.0, shorter)                     # 下一次复核仍是 shorter → 确认打出
    assert second["discard"] == "红中"
    assert second["tiles"] == shorter


def test_hand_stabilizer_observe_true_old_behavior_still_clears_pending():
    """对照：默认 observe=True 时，回填旧手牌确实会清掉 pending（旧行为，保证兼容）。"""
    stab = HandStabilizer(empty_after=8, stable_min=2, min_hand=10)
    base = ["1万", "2万", "3万", "4万", "5万", "6万", "7万", "8万", "9万", "1筒", "2筒", "3筒", "红中"]
    stab.reset(base)
    for i in range(3):
        stab.update(10.0 + i, base)
    shorter = base[:-1]
    assert stab.update(20.0, shorter)["discard"] is None
    assert stab.update(20.5, base)["discard"] is None         # 清掉 pending
    assert stab.update(22.0, shorter)["discard"] is None      # 又要重新等下一次确认
    assert stab.update(23.0, shorter)["discard"] == "红中"


# ---------------------------------------------------------------------------
# 6) live_server 环境变量开关（默认开；=0 回退 P0 语义）
# ---------------------------------------------------------------------------

def test_ensure_table_memory_turn_recovery_env_toggle(monkeypatch, tmp_path):
    from mahjong.live_server import _ensure_table_memory, _live_turn_recovery_enabled

    class _Doc:
        def effective_rules(self):
            return {"tile_set": "basic_136", "turn_order": ("我", "下家", "对家", "上家")}

    def _record():
        return SimpleNamespace(
            video_path=str(tmp_path / "v.mp4"), learning_dir=str(tmp_path / "learn"),
            doc=_Doc(), table_memory=None,
        )

    monkeypatch.setenv("MAHJONG_LIVE_TURN_RECOVERY", "0")
    assert _live_turn_recovery_enabled() is False
    rec0 = _record()
    mem0 = _ensure_table_memory(rec0)
    assert mem0.live_turn_recovery is False and rec0.live_turn_recovery is False

    monkeypatch.setenv("MAHJONG_LIVE_TURN_RECOVERY", "1")
    assert _live_turn_recovery_enabled() is True
    rec1 = _record()
    mem1 = _ensure_table_memory(rec1)
    assert mem1.live_turn_recovery is True and rec1.live_turn_recovery is True

    monkeypatch.delenv("MAHJONG_LIVE_TURN_RECOVERY", raising=False)
    assert _live_turn_recovery_enabled() is True            # 默认开启
