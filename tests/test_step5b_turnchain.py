# -*- coding: utf-8 -*-
"""Step 5B 归属轮转链回归：副露接棒、歧义降级传递、快速解除、静态零回归、归属指标兼容。"""
from __future__ import annotations

import sys
from pathlib import Path

from mahjong.table_memory import TableMemory
from mahjong.table_regions import meld_zone_of_box
from mahjong.tiles import BASIC_TILE_NAMES

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live_audit"))
from track_metrics_lib import compute_owner_metrics  # noqa: E402

COPIES = {t: 4 for t in BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]
# 上家副露带三张白板（79.1s GT 案例）
SHANG_MELD = ([393, 295, 507, 420], [500, 285, 600, 340], [580, 285, 680, 340])


def _det(tile, x, y=300, w=80, h=110, zone="", **extra):
    return {"tile": tile, "conf": 0.95, "box": [x, y, x + w, y + h], "zone": zone, **extra}


def _mem(**kw):
    kw.setdefault("turn_order", ("我", "下家", "对家", "上家"))
    kw.setdefault("start_player", "我")
    kw.setdefault("live_tracking", True)
    kw.setdefault("live_turn_recovery", True)
    kw.setdefault("meld_zone_lookup", lambda box: meld_zone_of_box(box, 1920, 1080))
    return TableMemory(COPIES, **kw)


def _feed_meld(mem, t0=1.0):
    rows = [_det("白板", b[0], b[1], b[2] - b[0], b[3] - b[1]) for b in SHANG_MELD]
    for t in (t0, t0 + 1, t0 + 2):
        mem.update(t, rows, hand_tiles=HAND)
    return mem.melds[0]


# ---------------------------------------------------------------------------
# 1) 上家碰白板后下一张由“上家”打（截图主诉）
# ---------------------------------------------------------------------------

def test_meld_override_assigns_next_discard_to_melder():
    off = _mem(live_meld_turn=False)
    on = _mem(live_meld_turn=True)
    for mem in (off, on):
        _feed_meld(mem)
        for t in (5.0, 6.0, 7.0, 8.0):
            mem.update(t, [_det("5万", 900, 360, 80, 50)], hand_tiles=HAND)
    h_off = [r for r in off.history_rows() if r["tile"] == "5万"]
    h_on = [r for r in on.history_rows() if r["tile"] == "5万"]
    assert h_on and h_on[-1]["zone"] == "上家", h_on
    assert h_on[-1]["zone_uncertain"] is False
    assert h_off and h_off[-1]["zone"] != "上家", h_off   # 未开启时仍按 det 猜/待确认


def test_meld_override_survives_auto_reattribute():
    mem = _mem(live_meld_turn=True)
    meld = _feed_meld(mem)
    assert meld["player"] == "上家" and meld["uncertain"] is False
    assert mem._meld_override == "上家"
    # 模拟自动重排（live 下碰撞解除会频繁触发），旧实现会在这里抹掉 override
    mem._reattribute(user=False)
    assert mem._meld_override == "上家"
    assert mem._next_override == "上家"
    for t in (5.0, 6.0, 7.0, 8.0):
        mem.update(t, [_det("5万", 900, 360, 80, 50)], hand_tiles=HAND)
    h = [r for r in mem.history_rows() if r["tile"] == "5万"]
    assert h and h[-1]["zone"] == "上家", h


def test_meld_override_expires_after_12s():
    mem = _mem(live_meld_turn=True)
    _feed_meld(mem)
    assert mem._meld_override == "上家"
    # 12s 后无新弃牌消费：不再影响后续轮转
    for t in (20.0, 21.0, 22.0, 23.0):
        mem.update(t, [_det("5万", 900, 360, 80, 50)], hand_tiles=HAND)
    assert mem._meld_override is None


# ---------------------------------------------------------------------------
# 2) 单张歧义降级传递：牌本身 owner_unknown，但下游轮转不永久断
# ---------------------------------------------------------------------------

def _collision_track(mem, t=1.0, tile="4筒", x=820):
    """建一条已确认、带 collision 的轨迹，直接驱动 _decide（绕开自动解除，专测歧义传递分支）。"""
    mem.update(t, [_det(tile, x, 360, 80, 50)], hand_tiles=HAND)
    tr = mem.get(mem.rows()[0]["track_id"])
    tr.collision = True
    tr.decided = False
    return tr


def test_ambiguity_pass_keeps_owner_unknown_but_continues_chain():
    mem = _mem(live_ambiguity_pass=True)
    # 先建一条“我打的”强锚点（手牌证据），它才能作为降级传递的依据
    anchor = _det("3筒", 700, 360, 80, 50, ev_hand=True)
    for t in (1.0, 2.0, 3.0):
        mem.update(t, [anchor], hand_tiles=HAND[:-1])
    anchor_tr = mem.get(mem.rows()[0]["track_id"])
    anchor_tr.zone, anchor_tr.zone_source, anchor_tr.owner_locked = "我", "hand", True
    anchor_tr.decided = True
    # 再建一条带 collision 的歧义牌
    tr = _collision_track(mem, t=5.0, tile="4筒", x=820)
    mem._last_player = "我"
    mem._last_discard_id = anchor_tr.track_id
    mem._turn_certain = True
    mem._decide(tr, None, 6.0, replay=False)
    assert tr.owner_unknown is True and tr.zone_uncertain is True
    assert tr.ambiguity_passed is True
    assert mem._turn_certain is True and mem._last_player == "我"


def test_ambiguity_pass_off_keeps_old_semantics():
    mem = _mem(live_ambiguity_pass=False)
    tr = _collision_track(mem)
    mem._last_player = "我"
    mem._turn_certain = True
    mem._decide(tr, None, 2.0, replay=False)
    assert tr.ambiguity_passed is False
    assert mem._turn_certain is False
    assert tr.owner_unknown is True


# ---------------------------------------------------------------------------
# 3) collision/pending 快速解除（默认 0 = 旧 2 帧）
# ---------------------------------------------------------------------------

def test_fast_flag_release_enabled_vs_default():
    def run(hits):
        mem = _mem(live_flag_release_hits=hits)
        row = _det("7万", 700, 360, 80, 50)
        for t in (1.0, 2.0):
            mem.update(t, [row], hand_tiles=HAND)
        tid = mem.rows()[0]["track_id"]
        tr = mem.get(tid)
        tr.pending_association = True
        tr.hits = 4
        tr.misses = 0
        tr.moving = False
        mem.update(3.0, [row], hand_tiles=HAND)
        return tr.pending_association
    assert run(3) is False   # 单帧高置信即解除
    assert run(0) is True    # 默认仍需 2 帧


# ---------------------------------------------------------------------------
# 4) 静态链路零回归 + 归属指标旧 dump 兼容
# ---------------------------------------------------------------------------

def test_static_zero_regression_with_new_params_off():
    a = TableMemory(COPIES, turn_order=("我", "下家", "对家", "上家"), start_player="我")
    b = TableMemory(COPIES, turn_order=("我", "下家", "对家", "上家"), start_player="我",
                    live_meld_turn=False, live_ambiguity_pass=False, live_flag_release_hits=0)
    rows = [_det("3筒", 700, 360, 80, 50), _det("5万", 820, 360, 80, 50)]
    for t in (1.0, 2.0, 3.0):
        ra = a.update(t, rows)
        rb = b.update(t, rows)
    ka = [(r["tile"], r["zone"], r["zone_source"], r["zone_uncertain"]) for r in ra]
    kb = [(r["tile"], r["zone"], r["zone_source"], r["zone_uncertain"]) for r in rb]
    assert ka == kb


def test_owner_metrics_accept_old_dump_without_input_t_tid():
    og = [{"t": 1.0, "tile": "5万", "player": "我", "action": "discard", "meld": False}]
    dump = [{"t": 1.0, "fast": False, "rows": [
        {"tile": "5万", "zone": "我", "unc": False, "cx": 900, "cy": 360,
         "src": "auto", "hits": 2, "ft": 1.0}]}]
    m = compute_owner_metrics(og, dump, (0.0, 10.0))
    assert m["available"] is True and m["matched"] == 1
    assert m["owner_top1"] == 1.0 and m["chain_break_count"] == 0


# ---------------------------------------------------------------------------
# 5) Step5B-R2：弱 origin 降级融合 / 副露召回 / 两牌 pending 锚点
# ---------------------------------------------------------------------------

def _weak_origin_case(weak, conf, samples):
    """建一条确定链（我打 3筒），下一张 5万 带与轮转冲突的 origin 证据。

    轮转期望=下家；origin 指对家 → 冲突。返回 5万 轨迹的决策状态。
    """
    mem = _mem(origin_weak_mode=weak)
    for t in (1.0, 2.0, 3.0):
        mem.update(t, [_det("3筒", 700, 360, 80, 50)],
                   hand_tiles=HAND[:-1], hand_discard="3筒" if t >= 2.0 else None)
    for t in (9.0, 10.0, 11.0, 12.0, 13.0):
        mem.update(t, [_det("5万", 900, 360, 80, 50,
                            origin_zone="对家", origin_conf=conf, origin_samples=samples)],
                   hand_tiles=HAND)
    tr = [x for x in mem._tracks.values() if x.label == "5万"][0]
    return tr


def test_weak_origin_conflict_keeps_turn_zone_with_low_conf():
    """弱 origin 冲突：保留轮转 zone 但 uncertain + conf≈0.4（不洪水留空），牌本身仍 unknown。"""
    tr = _weak_origin_case(True, 0.65, 1)
    assert tr.zone == "下家" and tr.zone_source == "turn", (tr.zone, tr.zone_source)
    assert tr.zone_uncertain is True and tr.owner_unknown is True
    assert abs(tr.zone_conf - 0.4) < 1e-6, tr.zone_conf


def test_weak_origin_conflict_samples_shortfall_is_weak():
    """conf 够但 samples<3 也按弱证据：conf=0.75/s2 仍降级保留轮转猜测。"""
    tr = _weak_origin_case(True, 0.75, 2)
    assert tr.zone == "下家" and tr.zone_source == "turn"
    assert tr.zone_uncertain is True and abs(tr.zone_conf - 0.4) < 1e-6


def test_strong_origin_conflict_still_leaves_unknown():
    """强 origin（conf≥0.72 且 samples≥3）冲突仍留空，不被弱证据模式洗白。"""
    tr = _weak_origin_case(True, 0.90, 5)
    assert tr.zone == "" and tr.zone_source == "origin_conflict"
    assert tr.zone_uncertain is True and tr.owner_unknown is True


def test_weak_origin_mode_off_old_conflict_semantics():
    """弱证据模式关闭：弱 origin 冲突仍按旧语义留空（零回归）。"""
    tr = _weak_origin_case(False, 0.65, 1)
    assert tr.zone == "" and tr.zone_source == "origin_conflict"
    assert tr.owner_unknown is True


def _feed_boxes(mem, boxes, t0=1.0):
    rows = [_det("白板", b[0], b[1], b[2] - b[0], b[3] - b[1]) for b in boxes]
    for t in (t0, t0 + 1, t0 + 2):
        mem.update(t, rows, hand_tiles=HAND)


def test_two_same_tiles_in_meld_zone_create_pending_anchor():
    """副露带内两张同牌 → pending 副露锚点（不确认、不进牌河、不建立 meld）。"""
    mem = _mem()
    _feed_boxes(mem, [SHANG_MELD[0], SHANG_MELD[1]])
    assert len(mem.pending_melds) >= 1
    pm = mem.pending_melds[0]
    assert pm["player"] == "上家" and pm["tile"] == "白板"
    assert len(mem.melds) == 0
    assert all(mem.get(tid).pending_meld for tid in pm["track_ids"])


def test_third_tile_promotes_pending_to_confirmed_meld():
    """同牌第三张出现 → pending 转正为确认副露，接棒锚点指向副露者。"""
    mem = _mem(live_meld_turn=True)
    _feed_boxes(mem, [SHANG_MELD[0], SHANG_MELD[1]])
    assert mem.pending_melds and not mem.melds
    # 每帧全量检测：第三张出现时前两张仍在画面里
    rows3 = [_det("白板", b[0], b[1], b[2] - b[0], b[3] - b[1]) for b in SHANG_MELD]
    mem.update(4.0, rows3, hand_tiles=HAND)
    assert len(mem.melds) == 1
    assert mem.melds[0]["player"] == "上家" and mem.melds[0]["tile"] == "白板"
    for t in (6.0, 7.0, 8.0):
        mem.update(t, [_det("5万", 900, 360, 80, 50)], hand_tiles=HAND)
    h = [r for r in mem.history_rows() if r["tile"] == "5万"]
    assert h and h[-1]["zone"] == "上家", h


def test_meld_recall_v2_off_keeps_old_single_candidate_semantics():
    """副露召回 v2 关闭：多候选仍整组跳过（零回归）。"""
    mem = _mem(meld_recall_v2=False)
    # 两组不同牌同时落在上家副露带 → 旧逻辑多候选跳过
    rows = [_det("白板", 393, 295, 114, 125), _det("白板", 500, 285, 100, 55),
            _det("3万", 580, 285, 100, 55)]
    for t in (1.0, 2.0, 3.0):
        mem.update(t, rows, hand_tiles=HAND)
    assert len(mem.melds) == 0


# ---------------------------------------------------------------------------
# R4：手牌锁定 1换1 差异必须能触发重锁（实拍 7筒 被幽灵框错认成发财后锁死）
# ---------------------------------------------------------------------------

def test_hand_lock_relocks_on_single_tile_swap():
    from mahjong.table_memory import HandLock

    lock = HandLock(lock_frames=2, min_tiles=10, min_conf=0.55)
    base = ["1筒", "2筒", "5筒", "5筒", "2万", "2万", "4万", "7万", "8万", "8万", "5条", "白板", "发财"]
    fixed = ["1筒", "2筒", "5筒", "5筒", "2万", "2万", "4万", "7万", "8万", "8万", "5条", "白板", "7筒"]

    def rows(tiles):
        return [{"tile": t, "conf": 0.99, "box": [100 + i * 110, 640, 220 + i * 110, 850]}
                for i, t in enumerate(tiles)]

    lock.update(1.0, rows(base))
    r = lock.update(2.0, rows(base))
    assert r["locked"] and "发财" in r["tiles"]
    # 连续 3 帧正确观测（1换1 差异）→ 必须重锁成 7筒
    for t in (3.0, 4.0, 5.0):
        r = lock.update(t, rows(fixed))
    assert r["relocked"] is True and "7筒" in r["tiles"] and "发财" not in r["tiles"], r["tiles"]
    # 单帧差异不足以重锁（保护：recheck_frames 之前的抖动不翻锁）
    lock2 = HandLock(lock_frames=2, min_tiles=10, min_conf=0.55)
    lock2.update(1.0, rows(fixed))
    lock2.update(2.0, rows(fixed))
    lock2.update(3.0, rows(base))          # 1 帧差异
    r = lock2.update(4.0, rows(fixed))     # 又回到原样
    assert r.get("relocked") is not True and "7筒" in r["tiles"]


# ---------------------------------------------------------------------------
# R4：turn_recovered 必须等链上出现强锚点（冷启动相位不可自证，防整串 confidently wrong）
# ---------------------------------------------------------------------------

def _rot_tiles():
    return [("9万", 500, "我"), ("3筒", 700, "下家"), ("5条", 900, "对家"),
            ("东风", 1100, "上家"), ("白板", 600, "我")]


def _feed_rotation(mem, hand_from=0):
    """累积喂入（每张牌 2 帧才确认），返回最后一帧 rows。y=500 避开所有副露带。
    hand_from：从第几张起才识别到手牌（>0 模拟中途接入，发牌时已有河牌→不锚庄家）。"""
    rows = []
    out = []
    for i, (tile, x, dz) in enumerate(_rot_tiles()):
        ht = HAND if i >= hand_from else ()
        rows.append(_det(tile, x, 500, 80, 50, zone=dz))
        out = mem.update(1.0 + i * 1.1, list(rows), hand_tiles=ht)
        out = mem.update(1.6 + i * 1.1, list(rows), hand_tiles=ht)
    return out


def test_cold_start_without_anchor_never_recovers():
    mem = _mem(live_recovery_require_anchor=True)
    _feed_rotation(mem, hand_from=3)   # 中途接入：发牌时桌面已有牌，庄家相位未知
    assert mem._dealer_anchor is None
    out = mem.rows()
    assert not any(r["zone_source"] == "turn_recovered" for r in out), out


def test_cold_start_recovery_default_off_keeps_p1_semantics():
    """轮转计数关：P1 原语义（纯干净轮转也能恢复）零回归。"""
    mem = _mem(live_rotation_counting=False)
    assert mem.live_rotation_counting is False
    out = _feed_rotation(mem)
    assert any(r["zone_source"] == "turn_recovered" for r in out), out


def test_hand_anchor_enables_certain_propagation():
    mem = _mem(live_recovery_require_anchor=True)
    hand_after = [t for t in HAND if t != "9万"]
    rows9 = [_det("9万", 500, 360, 80, 50, zone="我")]
    mem.update(1.0, rows9, hand_tiles=list(HAND))
    mem.update(2.0, rows9, hand_tiles=hand_after, hand_discard="9万")
    assert mem._anchored is True
    rows = rows9 + [_det("3筒", 700, 360, 80, 50, zone="下家")]
    mem.update(3.0, rows, hand_tiles=hand_after)
    out = mem.update(4.0, rows, hand_tiles=hand_after)
    r = next((x for x in out if x["tile"] == "3筒"), None)
    assert r is not None and r["zone"] == "下家" and r["zone_uncertain"] is False, r


# ---------------------------------------------------------------------------
# R5：轮转计数——每张新入河牌消耗一个轮次槽位（含待确认牌），相位不再跳变
# ---------------------------------------------------------------------------

def _rot_mem(**kw):
    kw.setdefault("live_rotation_counting", True)
    return _mem(**kw)


def test_rotation_counting_keeps_phase_through_ambiguous_tile():
    """手牌锚定 我→ 下家；一张 origin_ambiguous 待确认牌占掉 下家 槽位后，
    下一张必须指向 对家（旧逻辑：待确认牌打断链，下一张重复猜 下家/从头猜）。"""
    mem = _rot_mem()
    hand_after = [t for t in HAND if t != "3万"]
    rows = [_det("3万", 500, 500, 80, 50, zone="我")]
    mem.update(1.0, rows, hand_tiles=list(HAND))
    mem.update(2.0, rows, hand_tiles=hand_after, hand_discard="3万")   # 锚点：我打的
    assert mem._next_turn == "下家"
    rows.append(_det("5万", 700, 500, 80, 50, zone="我"))
    mem.update(3.0, rows, hand_tiles=hand_after)
    mem.update(4.0, rows, hand_tiles=hand_after)
    r5 = next(x for x in mem.rows() if x["tile"] == "5万")
    assert r5["zone"] == "下家", r5   # 轮转计数给出的确定归属
    # 第三张：origin 歧义 → 待确认，但必须消耗 对家 槽位
    rows.append(_det("7万", 900, 500, 80, 50, zone="对家", origin_ambiguous=True))
    mem.update(5.0, rows, hand_tiles=hand_after)
    mem.update(6.0, rows, hand_tiles=hand_after)
    assert mem._next_turn == "上家", mem._next_turn
    # 第四张：应指向 上家（而不是重复 对家 或回到猜测）
    rows.append(_det("9万", 1100, 500, 80, 50, zone="对家"))
    mem.update(7.0, rows, hand_tiles=hand_after)
    out = mem.update(8.0, rows, hand_tiles=hand_after)
    r9 = next(x for x in out if x["tile"] == "9万")
    assert r9["zone"] == "上家", r9


def test_rotation_counting_off_keeps_legacy_phase_behavior():
    """开关关：待确认牌不打断旧链语义（下一张仍按 _next_of(_last_player)）。"""
    mem = _mem(live_rotation_counting=False)
    assert mem.live_rotation_counting is False
    hand_after = [t for t in HAND if t != "3万"]
    rows = [_det("3万", 500, 500, 80, 50, zone="我")]
    mem.update(1.0, rows, hand_tiles=list(HAND))
    mem.update(2.0, rows, hand_tiles=hand_after, hand_discard="3万")
    assert mem._next_turn is None
    rows.append(_det("7万", 900, 500, 80, 50, zone="对家", origin_ambiguous=True))
    mem.update(3.0, rows, hand_tiles=hand_after)
    out = mem.update(4.0, rows, hand_tiles=hand_after)
    r7 = next(x for x in out if x["tile"] == "7万")
    assert r7["zone"] == "" and r7["zone_source"] == "origin_ambiguous", r7


def test_rotation_counting_meld_reanchors_counter():
    """副露确认后计数器重锚到副露者：下一张归副露者。"""
    mem = _rot_mem(live_meld_turn=True)
    _feed_meld(mem)   # 上家碰白板
    assert mem._next_turn == "上家"
    rows = [_det(b[0] and "5万", 900, 500, 80, 50, zone="对家") for b in ()] or \
        [_det("白板", b[0], b[1], b[2] - b[0], b[3] - b[1]) for b in SHANG_MELD] + \
        [_det("5万", 900, 500, 80, 50, zone="对家")]
    mem.update(9.0, rows, hand_tiles=HAND)
    out = mem.update(10.0, rows, hand_tiles=HAND)
    r5 = next((x for x in out if x["tile"] == "5万"), None)
    assert r5 is not None and r5["zone"] == "上家", r5


def test_dealer_anchor_from_deal_starts_rotation():
    """R5：待开局整局盯盘（dealer_anchor 显式开）→ 庄家=第一个出牌人（免费强锚点），
    之后每张按轮转确定归属，无需人工确认第一张。"""
    mem = _rot_mem(dealer_anchor=True)
    mem.update(1.0, [], hand_tiles=HAND)          # 识别到手牌 = 发牌
    assert mem._next_turn == "我" and mem._anchored is True
    rows = [_det("西风", 500, 500, 80, 50, zone="对家")]
    for t in (2.0, 2.8, 3.6, 4.4):
        mem.update(t, list(rows), hand_tiles=HAND)
    out = mem.rows()
    r = next(x for x in out if x["tile"] == "西风")
    assert r["zone"] == "我" and r["zone_uncertain"] is False, r
    rows.append(_det("北风", 700, 500, 80, 50, zone="对家"))
    for t in (5.0, 5.8, 6.6, 7.4):
        mem.update(t, list(rows), hand_tiles=HAND)
    out = mem.rows()
    r2 = next(x for x in out if x["tile"] == "北风")
    assert r2["zone"] == "下家" and r2["zone_uncertain"] is False, r2


def test_dealer_anchor_skipped_when_river_exists():
    """即使开了 dealer_anchor，中途接入（发牌时已有河牌）也不锚相位。"""
    mem = _rot_mem(dealer_anchor=True)
    rows = [_det("9万", 500, 500, 80, 50, zone="对家")]
    mem.update(1.0, rows, hand_tiles=())          # 先有牌、没认到手牌（未发牌）
    mem.update(2.0, rows, hand_tiles=())
    mem.update(3.0, rows, hand_tiles=HAND)        # 此时才发牌：已有河牌 → 相位未知
    assert mem._dealer_anchor is None and mem._next_turn is None
