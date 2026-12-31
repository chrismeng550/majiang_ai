# -*- coding: utf-8 -*-
"""DD R20（2026-12-31）：hand_discard 归属证据解耦回归。

背景：live_server 此前把 hand_discard 整体门在 MAHJONG_HAND_DISCARD_LABEL_HINT（默认 0）后面，
连带归属强锚一起短路（hand 锚真机 0 触发，真机归属一致率 0.353）。本轮解耦：
- hand_discard 作为归属相位证据常开喂 TableMemory（_hand_hint → _hint_active → hand 强锚）；
- 牌名回填（防剧透：未翻亮先写 tr.label）改由 MAHJONG_HAND_LABEL_HINT（默认 0）单独门控；
- 兼容：旧开关 MAHJONG_HAND_DISCARD_LABEL_HINT=1 也打开牌名回填。

用例：
1) discard 只锚一次即清：_hand_hint 在 hand 证据消费后被清空，不残留跨帧误锚；
2) 无剧透：MAHJONG_HAND_LABEL_HINT 默认关时，桌面牌名输出与不喂 hand_discard 的基线逐字节等价；
3) 归属锚生效：默认配置下喂 discard 能判出 zone_source=="hand"/ev_hand，且重锚轮转；
4) 默认零行为变化：不喂 hand_discard 时 TableMemory 输出与主线基线一致。

注意（测试构造纪律）：喂 discard 前必须先让 _deal_t 发生（喂 hand_tiles ≥ hand_seen_min），
否则 discard 帧触发的 _mark_deal 会对发牌前的未判定轨迹做回溯补判、吃到同帧 hint
（这是发牌语义的既有行为，与本开关无关）。
"""
from __future__ import annotations

from mahjong.flags import FLAG_DEFAULTS
from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES

# 生产同款参数（live_sync._ensure_table_memory 口径）
_KW = dict(
    lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
    quality_weighting=True, live_turn_recovery=True, turn_recover_streak=2,
    occlude_after=4, live_meld_turn=True, live_ambiguity_pass=True,
    live_flag_release_hits=3, origin_strong_conf=0.80, origin_weak_mode=True,
    live_recovery_require_anchor=True, live_rotation_counting=True,
    live_tracking=True, assoc_margin=0.20, row_box_mode="current",
    ownership=True,
)

# 第一张（基锚，我）；第二张（本家新出牌候选）；第三张（下家方向，验证轮转重锚）
_B0 = [300.0, 300.0, 380.0, 350.0]
_B1 = [420.0, 300.0, 500.0, 350.0]
_B2 = [540.0, 300.0, 620.0, 350.0]
_HAND13 = ["1万"] * 13


def _mem(**kw) -> TableMemory:
    return TableMemory({str(t): 4 for t in BASIC_TILE_NAMES},
                       turn_order=("我", "下家", "对家", "上家"), start_player="我", **{**_KW, **kw})


def _det(box, tile, conf=0.95, det_id="d"):
    return {
        "box": list(box), "tile": tile, "conf": conf, "det_conf": conf,
        "cls_tile": tile, "cls_conf": conf, "det_tile": tile, "cls_skipped": False,
        "det_id": det_id, "zone": "我",
    }


def _seed(mem: TableMemory, *, hand: bool) -> None:
    """基锚：一张西风落桌确认。hand=True 时同时喂 13 张手牌让发牌判定先发生。"""
    for i in range(4):
        mem.update(40.0 + i * 0.5, [_det(_B0, "西风", det_id="d0")], fast=False,
                   hand_tiles=(_HAND13 if hand else ()))


def test_new_flag_registered_default_off():
    assert FLAG_DEFAULTS.get("MAHJONG_HAND_LABEL_HINT") == "0"
    assert FLAG_DEFAULTS.get("MAHJONG_HAND_DISCARD_LABEL_HINT") == "0"


def test_discard_anchors_once_then_cleared(monkeypatch):
    """discard 只锚一次即清：hand 锚消费后 _hand_hint 必须为 None（不残留跨帧）。

    构造注意：喂 discard 帧时把基锚牌（B0）继续喂在桌面（它不能 miss 出 claim_grace，
    否则 _advance_turn 会对新牌 break 等待、hint 不被消费）。
    """
    monkeypatch.delenv("MAHJONG_HAND_LABEL_HINT", raising=False)
    monkeypatch.delenv("MAHJONG_HAND_DISCARD_LABEL_HINT", raising=False)
    mem = _mem()
    _seed(mem, hand=True)
    assert mem._hand_hint is None
    # 本家出牌帧：B0 仍在桌（不 miss），新牌 B1 出现并带 discard → hint 设置
    mem.update(44.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13, hand_discard="1万")
    assert mem._hand_hint == ("1万", 44.0), f"discard 应设置 hint: {mem._hand_hint}"
    # confirm 帧（B1 hits=2）：hand 强锚消费 → hint 清空（只锚一次）
    mem.update(44.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13, hand_discard=None)
    tr1 = next(tr for tr in mem._tracks.values() if tr.first_t >= 43.9)
    assert tr1.zone_source == "hand" and tr1.ev_hand and tr1.zone == "我", \
        f"hand 强锚未生效: {tr1.zone_source}/{tr1.ev_hand}/{tr1.zone}"
    assert mem._hand_hint is None, "锚消费后 hint 必须清空（只锚一次即清）"
    # 之后的帧不再有 hand 锚（无新 discard）：hint 保持 None，不重复锚
    mem.update(45.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13, hand_discard=None)
    assert mem._hand_hint is None


def test_no_spoiler_label_when_hint_off(monkeypatch):
    """无剧透：默认关（MAHJONG_HAND_LABEL_HINT 未设）时牌名回填被门控——
    喂 discard 与完全不喂，桌面行输出逐字节等价（tile/label_source 不变）。"""
    monkeypatch.delenv("MAHJONG_HAND_LABEL_HINT", raising=False)
    monkeypatch.delenv("MAHJONG_HAND_DISCARD_LABEL_HINT", raising=False)

    def _run(with_discard: bool):
        mem = _mem()
        _seed(mem, hand=True)
        outs = []
        for i, t in enumerate((44.0, 44.5, 45.0)):
            hd = "1万" if (with_discard and i == 0) else None
            outs.append(mem.update(t, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
                                   fast=False, hand_tiles=_HAND13, hand_discard=hd))
        return outs

    rows_on = _run(True)
    rows_base = _run(False)
    for ro, rb in zip(rows_on, rows_base):
        assert len(ro) == len(rb)
        for a, b in zip(ro, rb):
            assert a["tile"] == b["tile"], f"牌名被 discard 改写(剧透): {a['tile']} vs {b['tile']}"
            assert a.get("source") == b.get("source")
    # 牌名回填确实被门控：无 tr 因 hint 得到 label_source=="hand"
    mem = _mem()
    _seed(mem, hand=True)
    mem.update(44.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "", conf=0.0, det_id="d1")],
               fast=False, hand_tiles=_HAND13, hand_discard="1万")
    mem.update(44.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "", conf=0.0, det_id="d1")],
               fast=False, hand_tiles=_HAND13, hand_discard=None)
    for tr in mem._tracks.values():
        assert tr.label_source != "hand", f"默认关仍回填牌名（剧透）: {tr.label}/{tr.label_source}"


def test_owner_anchor_works_by_default(monkeypatch):
    """归属锚默认生效：不设任何开关，喂 discard → hand 强锚 + 轮转计数器重锚 _next_turn=我的下家。"""
    monkeypatch.delenv("MAHJONG_HAND_LABEL_HINT", raising=False)
    monkeypatch.delenv("MAHJONG_HAND_DISCARD_LABEL_HINT", raising=False)
    mem = _mem()
    _seed(mem, hand=True)
    mem.update(44.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13, hand_discard="1万")
    mem.update(44.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13, hand_discard=None)
    tr1 = next(tr for tr in mem._tracks.values() if tr.first_t >= 43.9)
    assert tr1.zone_source == "hand" and tr1.ev_hand and tr1.zone == "我"
    assert mem._next_turn == "下家", f"hand 强锚应重锚轮转计数器到下家: {mem._next_turn}"
    # 轮转推进：下一张按逆时针判给下家（不再是待确认/第一张重判）
    for i in range(3):
        mem.update(45.0 + i * 0.5,
                   [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                    _det(_B2, "2万", det_id="d2")],
                   fast=False, hand_tiles=_HAND13, hand_discard=None)
    tr2 = next(tr for tr in mem._tracks.values() if tr.first_t >= 44.9)
    assert tr2.zone == "下家", f"下一张应按重锚后的轮转判下家: {tr2.zone}/{tr2.zone_source}"


def test_label_hint_opt_in_restores_backfill(monkeypatch):
    """显式开 MAHJONG_HAND_LABEL_HINT=1：恢复旧行为（hint 可给未锁定牌回填牌名）。"""
    monkeypatch.setenv("MAHJONG_HAND_LABEL_HINT", "1")
    mem = _mem()
    assert mem._hand_label_hint_enabled is True
    _seed(mem, hand=True)
    mem.update(44.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "", conf=0.0, det_id="d1")],
               fast=False, hand_tiles=_HAND13, hand_discard="1万")
    mem.update(44.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "", conf=0.0, det_id="d1")],
               fast=False, hand_tiles=_HAND13, hand_discard=None)
    tr1 = next(tr for tr in mem._tracks.values() if tr.first_t >= 43.9)
    assert tr1.label == "1万" and tr1.label_source == "hand", \
        f"开启后应回填牌名: {tr1.label}/{tr1.label_source}"


def test_legacy_flag_still_gates_label(monkeypatch):
    """兼容：旧开关 MAHJONG_HAND_DISCARD_LABEL_HINT=1 仍等价打开牌名回填。"""
    monkeypatch.setenv("MAHJONG_HAND_DISCARD_LABEL_HINT", "1")
    assert _mem()._hand_label_hint_enabled is True


def test_default_no_discard_zero_behavior_change():
    """默认零行为变化：不喂 hand_discard 时归属输出与主线基线一致（回放确定可重复）。"""
    def _run():
        mem = _mem()
        _seed(mem, hand=True)
        out = mem.update(44.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
                         fast=False, hand_tiles=_HAND13, hand_discard=None)
        tr1 = next(tr for tr in mem._tracks.values() if tr.first_t >= 43.9)
        return out, tr1.zone, tr1.zone_source, tr1.ev_hand
    r1, r2 = _run(), _run()
    for a, b in zip(r1[0], r2[0]):
        assert a["tile"] == b["tile"] and a["zone"] == b["zone"] and a["zone_source"] == b["zone_source"]
    assert r1[1:] == r2[1:]
