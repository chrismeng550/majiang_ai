# -*- coding: utf-8 -*-
"""动态/实时链路修复（2026-12-22）：副露带、长期副露扫描、重复框吸收、弃牌历史、归属稳定、全屏。"""
from __future__ import annotations

from mahjong.glasses import build_glasses_view, build_rivers, load_ruleset_config
from mahjong.glasses_page import render_glasses_page
from mahjong.live import SYNC_MODE, LiveAnalysisSession
from mahjong.table_memory import TableMemory
from mahjong.table_regions import meld_zone_of_box
from mahjong.tiles import BASIC_TILE_NAMES

COPIES = {t: 4 for t in BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]


def _det(tile, box, zone="", **extra):
    row = {"tile": tile, "conf": 0.95, "box": list(box), "zone": zone}
    row.update(extra)
    return row


def _mem(**kw):
    kw.setdefault("turn_order", ("我", "下家", "对家", "上家"))
    kw.setdefault("start_player", "我")
    kw.setdefault("live_tracking", True)
    kw.setdefault("live_turn_recovery", True)
    kw.setdefault("meld_zone_lookup", lambda box: meld_zone_of_box(box, 1920, 1080))
    return TableMemory(COPIES, **kw)


def _meta():
    return {
        "session_id": "sid_dyn", "video_name": "v.mp4", "start_time": 0.0, "end_time": 120.0,
        "mode": SYNC_MODE, "is_simulated": False,
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136,
                 "tile_set": "basic_136", "tiles": []},
    }


# ---------------------------------------------------------------------------
# 1) 副露带：本家副露带覆盖“立着手牌正上方这一横排”（实测 labels_v3 120/180/300s）
# ---------------------------------------------------------------------------

def test_my_meld_zone_covers_row_in_front_of_hand():
    # 120s 截图中本家碰 2万：三张牌在立着手牌正上方 (x≈0.51~0.62, y≈0.59)
    for box in ([896, 604, 1049, 668], [1026, 597, 1155, 672], [1118, 600, 1254, 676]):
        assert meld_zone_of_box(box, 1920, 1080) == "我"
    # 中央牌河（y≈0.35）仍然不属于副露带
    assert meld_zone_of_box([850, 330, 980, 390], 1920, 1080) == ""
    # 上家 / 下家副露带保持原有几何
    assert meld_zone_of_box([420, 285, 520, 340], 1920, 1080) == "上家"
    assert meld_zone_of_box([1320, 400, 1440, 460], 1920, 1080) == "下家"


# ---------------------------------------------------------------------------
# 2) 长期副露扫描：4 秒后补看到的牌也能凑成副露（旧逻辑只看 first_t 4 秒内）
# ---------------------------------------------------------------------------

def test_live_meld_scan_detects_group_even_if_tiles_first_seen_far_apart():
    mem = _mem()
    b1 = [896, 604, 1049, 668]
    b2 = [1026, 597, 1155, 672]
    b3 = [1118, 600, 1254, 676]
    # 第一张牌先出现并确认；4 秒后另外两张才被认出来（旧逻辑会因 first_t 超过 4 秒永远漏掉）
    for t in (10.0, 11.0, 12.0):
        mem.update(t, [_det("2万", b1, "我")], hand_tiles=HAND)
    for i, t in enumerate((20.0, 21.0, 22.0)):
        out = mem.update(t, [_det("2万", b1, "我"), _det("2万", b2, "我"), _det("2万", b3, "我")], hand_tiles=HAND)
    assert mem.melds, "副露带里三张 2万 应被识别为碰"
    meld = mem.melds[0]
    assert meld["player"] == "我" and meld["action"] == "peng" and meld["tile"] == "2万"
    assert meld["source"] == "meld_zone" and meld["uncertain"] is False
    # 副露牌不算打出的牌：不进牌河历史
    hist = mem.history_rows()
    assert all(r["tile"] != "2万" for r in hist if r.get("meld"))
    # 再次喂入同位置的三张牌（重检成新轨迹）不应重复记两条副露
    for t in (23.0, 24.0, 25.0):
        mem.update(t, [_det("2万", b1, "我"), _det("2万", b2, "我"), _det("2万", b3, "我")], hand_tiles=HAND)
    assert sum(1 for m in mem.melds if m["player"] == "我" and m["tile"] == "2万") == 1


# ---------------------------------------------------------------------------
# 3) 重复框吸收：同一张牌被整帧/ROI 检测重复框住，不再每帧多造 pending 轨迹
# ---------------------------------------------------------------------------

def test_live_tracking_absorbs_overlapping_duplicate_detections():
    mem = _mem()
    base = [900, 300, 1030, 350]
    dup = [915, 302, 1040, 356]        # 同一张牌的第二个重叠框
    big = [895, 290, 1045, 362]        # 把这张牌整体框住的稍大框
    for t in (1.0, 2.0, 3.0):
        out = mem.update(t, [_det("7筒", base), _det("7筒", dup), _det("7筒", big)], hand_tiles=HAND)
    live = [tr for tr in mem._tracks.values() if tr.live]
    assert len(live) == 1, [(tr.track_id, tr.box) for tr in live]
    assert live[0].pending_association is False
    assert len(out) == 1 and out[0]["tile"] == "7筒"


# ---------------------------------------------------------------------------
# 4) 弃牌历史：牌被手挡住/移出画面后，仍留在 history_rows（牌河/记牌不丢牌）
# ---------------------------------------------------------------------------

def test_history_rows_keeps_confirmed_tiles_after_they_leave_view():
    mem = _mem(remove_locked_after=3, occlude_after=1, remove_after=3)
    box = [850, 320, 965, 365]
    for t in (1.0, 2.0, 3.0, 4.0):
        mem.update(t, [_det("9筒", box, "对家")], hand_tiles=HAND)
    before = {r["tile"] for r in mem.history_rows()}
    assert "9筒" in before
    # 连续 5 帧看不到（被手挡住/离开画面）：可见行消失，但弃牌历史仍保留
    for i in range(5):
        out = mem.update(5.0 + i, [], hand_tiles=HAND)
    assert all(r["tile"] != "9筒" for r in out)
    hist = mem.history_rows()
    assert any(r["tile"] == "9筒" for r in hist)


# ---------------------------------------------------------------------------
# 5) 归属稳定：live_tracking 下自动重排不改变已锁定归属；用户重排才解除锁定
# ---------------------------------------------------------------------------

def test_owner_locked_keeps_zone_on_auto_reattribute_but_not_on_user_replay():
    # R5 轮转计数会按庄家锚点重新锁定归属（与本用例验证的“用户重排解锁”语义正交），
    # 这里固定关闭轮转计数，保持本用例原始验证目标。
    mem = _mem(live_rotation_counting=False)
    b1, b2 = [800, 330, 910, 375], [1000, 330, 1110, 375]   # 中央牌河，不在任何副露带
    for t in (1.0, 2.0, 3.0, 4.0):
        mem.update(t, [_det("3筒", b1, "对家"), _det("5万", b2, "下家")], hand_tiles=HAND)
    trs = sorted(mem._tracks.values(), key=lambda x: x.seq)
    tr = trs[0]
    tr.zone, tr.zone_source, tr.zone_uncertain = "对家", "turn", False
    tr.decided, tr.owner_locked = True, True
    before = (tr.zone, tr.zone_source, tr.zone_uncertain)
    # 自动重排：锁定归属保持不变
    mem._reattribute(user=False)
    assert (tr.zone, tr.zone_source, tr.zone_uncertain) == before
    # 用户重排：解除锁定，可被重新判定（这里首张 det_zone=对家 → det 来源、待确认）
    mem._reattribute(user=True)
    assert tr.owner_locked is False
    assert tr.zone == "对家" and tr.zone_source == "det" and tr.zone_uncertain is True


# ---------------------------------------------------------------------------
# 6) ev_turn：按轮转确定归属的牌进入牌河；旧静态行（无 ev_turn）仍列待确认
# ---------------------------------------------------------------------------

def test_turn_witnessed_rows_enter_river_but_legacy_rows_stay_pending():
    row = {
        "tile": "西风", "zone": "下家", "zone_source": "turn", "zone_uncertain": False,
        "ev_turn": True, "first_t": 3.0, "track_id": 9, "seq": 2, "tile_conf": 0.9,
    }
    rivers, pending = build_rivers([], [row])
    assert pending == []
    assert rivers["下家"]["auto"] == ["西风"]
    assert rivers["下家"]["ordered"][0]["tile"] == "西风"
    # turn_recovered 同样可用
    row2 = dict(row, zone_source="turn_recovered", tile="9筒", zone="上家", first_t=4.0, seq=3)
    rivers2, pending2 = build_rivers([], [row2])
    assert pending2 == [] and rivers2["上家"]["auto"] == ["9筒"]
    # 旧静态行没有 ev_turn：保持原契约（只有轮转推断 → 待确认，不进牌河）
    legacy = {k: v for k, v in row.items() if k != "ev_turn"}
    rivers3, pending3 = build_rivers([], [legacy])
    assert rivers3["下家"]["auto"] == []
    assert pending3[0]["reason"] == "action_unverified"


def test_glasses_view_prefers_table_history_for_rivers_and_counter():
    from mahjong.game_io import GameDocument

    rules = load_ruleset_config("hainan_mahjong")
    doc = GameDocument.create_new(rules)
    sess = LiveAnalysisSession(doc, 0.0, 120.0, mode=SYNC_MODE, video_name="v.mp4")
    auto = {
        "ok": True, "t": 30.0,
        "hand_tiles": ["1万"], "hand": [{"tile": "1万", "conf": 0.9, "box": [0, 0, 10, 10]}],
        # 当前可见桌面只有 9筒；西风已被手挡住（不在 table 里但仍在弃牌历史）
        "table": [{"tile": "9筒", "zone": "对家", "zone_source": "turn_recovered",
                   "zone_uncertain": False, "ev_turn": True, "conf": 0.9, "box": [10, 10, 20, 20]}],
        "table_history": [
            {"tile": "西风", "zone": "下家", "zone_source": "turn", "zone_uncertain": False,
             "ev_turn": True, "conf": 0.9, "box": [30, 30, 40, 40], "first_t": 12.0, "track_id": 1, "seq": 1},
            {"tile": "9筒", "zone": "对家", "zone_source": "turn_recovered", "zone_uncertain": False,
             "ev_turn": True, "conf": 0.9, "box": [10, 10, 20, 20], "first_t": 20.0, "track_id": 2, "seq": 2},
        ],
        "melds": [], "table_by_zone": {"对家": ["9筒"]}, "n_dets": 2, "frame_w": 1920, "frame_h": 1080,
        "turn": {"turn_certain": True, "next_player": "我", "last_placed": {
            "player": "对家", "tile": "9筒", "t": 20.0, "source": "turn_recovered", "certain": True}},
    }
    view = build_glasses_view(doc, rules, sess.analysis_at(30.0), [], 30.0, _meta(), auto_result=auto)
    by_name = {o["name"]: o for o in view["opponents"]}
    assert view["rivers"]["下家"]["auto"] == ["西风"]
    assert view["rivers"]["对家"]["auto"] == ["9筒"]
    assert by_name["下家"]["visible_tiles"] == ["西风"]
    assert by_name["对家"]["visible_tiles"] == ["9筒"]
    # 牌河/记牌用历史：被挡住的西风也扣减记牌器
    remaining = {c["tile"]: c["remaining"] for c in view["tile_counter"]}
    assert remaining["西风"] == 3


# ---------------------------------------------------------------------------
# 7) 全屏观看：浏览器全屏 + CSS 沉浸模式兜底、Esc 退出、状态记忆、底部按钮
# ---------------------------------------------------------------------------

def test_glasses_page_fullscreen_immersive_fallback():
    html = render_glasses_page("sid_fs", _meta())
    for token in (
        'id="btn-fullscreen"',
        'id="btn-fullscreen-foot"',
        'id="btn-exit-immersive"',
        'body.immersive .topbar{display:none!important}',
        'body.immersive .controls{display:none!important}',
        'function applyImmersive(',
        'function toggleFullscreen(',
        'mahjong_glasses_immersive_v1',
        'clampHudPanel',
        "e.code === 'Escape' && document.body.classList.contains('immersive')",
    ):
        assert token in html, token


def test_r8_env_switches_defaults(monkeypatch):
    """R8-P1b 开关默认值：强刷新默认开、tentative 输出阈值默认 0.30，均可用环境变量一键回退。"""
    import pytest
    from mahjong import live_server as ls
    for k in ("MAHJONG_STRONG_REFRESH", "MAHJONG_TENTATIVE_MIN"):
        monkeypatch.delenv(k, raising=False)
    assert ls._strong_refresh_enabled() is True
    assert ls._tentative_min_conf() == pytest.approx(0.30)
    monkeypatch.setenv("MAHJONG_STRONG_REFRESH", "0")
    monkeypatch.setenv("MAHJONG_TENTATIVE_MIN", "1.0")
    assert ls._strong_refresh_enabled() is False
    assert ls._tentative_min_conf() == pytest.approx(1.0)
