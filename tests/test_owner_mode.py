# -*- coding: utf-8 -*-
"""归属（谁打的）功能默认关闭、可手动开启：未归属栏、待确认清空、owner_mode 开关。"""
import json
import urllib.error
import urllib.request

import pytest

from mahjong.glasses import UNOWNED_ZONE, UNKNOWN_ZONE, build_glasses_view, load_ruleset_config
from mahjong.live_server import LiveServer, SYNC_MODE, LiveAnalysisSession
from mahjong.game_io import GameDocument

HAND = ["1筒", "2筒", "5筒", "5筒", "2万", "4万", "7万", "8万", "8万", "5条", "白板", "发财", "3万"]


def _build_doc():
    return GameDocument.create_new(load_ruleset_config("hainan_mahjong"))


def _auto(rows, turn=None):
    return {
        "ok": True, "hand_tiles": HAND, "hand": [], "hand_conf": 0.9, "hand_locked": True,
        "table": rows, "table_by_zone": {}, "turn": dict(turn or {}), "melds": [], "auto_fixes": [],
        "n_dets": len(rows), "frame_w": 1920, "frame_h": 1080,
    }


def _row(tile, i, zone="", zone_source="", zone_uncertain=True):
    return {
        "tile": tile, "conf": 0.9, "share": 1.0, "uncertain": False,
        "box": [100 + 60 * i, 300, 170 + 60 * i, 410], "zone": zone, "zone_source": zone_source,
        "zone_uncertain": zone_uncertain, "owner_unknown": not zone, "confirmed": bool(zone),
        "ev_turn": zone_source in ("turn", "turn_recovered"),
        "marked": False, "predeal": False, "claimed": False, "meld": False, "meld_id": None,
        "first_t": 1.0 + i, "seq": i + 1, "track_id": i + 1, "locked": True, "settled": True,
        "tentative": False, "occluded": False, "user": False, "corrected": False,
        "event_id": None, "owner_conf": 0.85, "event_status": "pending",
    }


def _view(rows, owner_enabled):
    doc = _build_doc()
    sess = LiveAnalysisSession(doc, 0.0, 60.0, mode=SYNC_MODE, video_name="tiny.mp4")
    meta = {
        "session_id": "sid_test", "video_name": "tiny.mp4", "start_time": 0.0, "end_time": 60.0,
        "mode": SYNC_MODE, "is_simulated": False,
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136, "tile_set": "basic_136",
                 "tiles": list(load_ruleset_config("hainan_mahjong").get("tiles") or [])},
    }
    return build_glasses_view(
        doc, doc.effective_rules(), sess.analysis_at(10.0), [], 10.0, meta,
        auto_result=_auto(rows), owner_enabled=owner_enabled,
    )


def test_owner_off_moves_all_auto_tiles_to_unowned_and_clears_pending():
    rows = [
        _row("西风", 0),                                   # 归属未知 → 原本进待确认
        _row("9万", 1, zone="对家", zone_source="turn", zone_uncertain=False),  # 原本按轮转归属对家
    ]
    view = _view(rows, owner_enabled=False)
    assert view["owner_enabled"] is False
    assert view["pending"] == []
    unowned = view["rivers"][UNOWNED_ZONE]
    assert unowned["auto"] == ["西风", "9万"]
    assert [x["tile"] for x in unowned["ordered"]] == ["西风", "9万"]
    for p in ("我", "下家", "对家", "上家"):
        assert view["rivers"][p]["auto"] == []
    assert view["table_by_zone"] == {UNOWNED_ZONE: ["西风", "9万"]}
    assert any("归属显示已关闭" in n for n in view["notes"])
    assert not any("出牌顺序校验未通过" in n for n in view["notes"])


def test_owner_on_keeps_original_attribution_behavior():
    rows = [
        _row("西风", 0),
        _row("9万", 1, zone="对家", zone_source="turn", zone_uncertain=False),
    ]
    view = _view(rows, owner_enabled=True)
    assert view["owner_enabled"] is True
    assert [p["tile"] for p in view["pending"]] == ["西风"]
    assert view["rivers"]["对家"]["auto"] == ["9万"]
    assert UNOWNED_ZONE not in view["rivers"]
    assert view["table_by_zone"].get(UNKNOWN_ZONE) == ["西风"]
    assert view["table_by_zone"].get("对家") == ["9万"]


def _make_tiny_video(path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    if not writer.isOpened():
        pytest.skip("当前 OpenCV 无法写入测试视频")
    for _ in range(120):
        writer.write(np.full((180, 320, 3), (40, 110, 60), dtype=np.uint8))
    writer.release()
    return path


def _post(base, path, data):
    req = urllib.request.Request(
        base + path, data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _get(base, path):
    with urllib.request.urlopen(base + path, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def test_owner_mode_default_off_and_can_be_toggled_via_api(tmp_path, monkeypatch):
    monkeypatch.delenv("MAHJONG_OWNER_ENABLED", raising=False)
    # 阶段 1：归属是中级及以上档位功能；本用例验证“有权益时默认关、可在 HUD 开关”
    monkeypatch.setenv("MAHJONG_USER_TIER", "intermediate")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4")
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games")
    base = server.base_url
    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=10.0, auto_enabled=False,
        )
        rec = server.get_session(sid)
        rec.auto_enabled = True
        rec.auto_status = "running"
        rec.auto_result = {
            "ok": True, "t": 1.0, "bucket": 1, "fast": False,
            "hand": [], "hand_tiles": HAND, "hand_conf": 0.9, "hand_locked": True,
            "table": [_row("西风", 0)], "table_by_zone": {}, "turn": {}, "melds": [],
            "auto_fixes": [], "n_dets": 1, "frame_w": 1920, "frame_h": 1080,
        }

        # 默认：归属关闭 → 待确认空、牌进“未归属”
        view = _get(base, f"/api/glasses/{sid}?t=1.5")
        assert view["owner_enabled"] is False
        assert view["pending"] == []
        assert view["rivers"][UNOWNED_ZONE]["auto"] == ["西风"]
        assert view["rivers"]["对家"]["auto"] == []

        # 手动开启 → 恢复按轮转/待确认
        status, res = _post(base, f"/api/glasses/{sid}/owner_mode", {"t": 1.5, "on": True})
        assert status == 200, res
        assert "开启归属" in res["message"]
        view = _get(base, f"/api/glasses/{sid}?t=1.5")
        assert view["owner_enabled"] is True
        assert [p["tile"] for p in view["pending"]] == ["西风"]
        assert UNOWNED_ZONE not in view["rivers"]

        # 再关闭 → 回到未归属
        status, res = _post(base, f"/api/glasses/{sid}/owner_mode", {"t": 1.5, "on": False})
        assert status == 200, res
        assert "关闭归属" in res["message"]
        view = _get(base, f"/api/glasses/{sid}?t=1.5")
        assert view["owner_enabled"] is False
        assert view["pending"] == []
        assert view["rivers"][UNOWNED_ZONE]["auto"] == ["西风"]
    finally:
        server.stop()


def test_owner_env_default_can_enable(tmp_path, monkeypatch):
    monkeypatch.setenv("MAHJONG_OWNER_ENABLED", "1")
    monkeypatch.setenv("MAHJONG_USER_TIER", "intermediate")  # 阶段 1：需中级及以上权益，环境变量才可改默认开
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4")
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games")
    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=10.0, auto_enabled=False,
        )
        assert server.get_session(sid).owner_enabled is True
    finally:
        server.stop()


def test_owner_off_hides_attribution_in_turn_and_notes_and_page_has_unowned_bar():
    rows = [_row("白板", 0, zone="对家", zone_source="turn", zone_uncertain=False)]
    doc = _build_doc()
    sess = LiveAnalysisSession(doc, 0.0, 60.0, mode=SYNC_MODE, video_name="tiny.mp4")
    meta = {
        "session_id": "sid_test", "video_name": "tiny.mp4", "start_time": 0.0, "end_time": 60.0,
        "mode": SYNC_MODE, "is_simulated": False,
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136, "tile_set": "basic_136",
                 "tiles": list(load_ruleset_config("hainan_mahjong").get("tiles") or [])},
    }
    turn = {
        "next_player": "上家", "last_player": "对家", "turn_certain": True,
        "last_placed": {"t": 9.0, "tile": "白板", "player": "对家", "certain": False, "source": "turn"},
        "hand_seen": True,
    }
    auto = _auto(rows, turn=turn)
    view = build_glasses_view(
        doc, doc.effective_rules(), sess.analysis_at(10.0), [], 10.0, meta,
        auto_result=auto, owner_enabled=False,
    )
    # 归属关闭：不向界面暴露谁打的/轮到谁/待确认
    assert view["turn"]["last_placed"]["player"] == ""
    assert view["turn"]["last_placed"]["certain"] is True
    assert view["turn"]["last_placed"]["tile"] == "白板"
    assert "next_player" not in view["turn"] and "turn_certain" not in view["turn"]
    assert view["turn"]["hand_seen"] is True
    notes = "\n".join(view["notes"])
    assert "待确认" not in notes and "谁打的不看画面位置" not in notes
    assert "归属显示已关闭" in notes
    # 开启归属后恢复原语义
    view_on = build_glasses_view(
        doc, doc.effective_rules(), sess.analysis_at(10.0), [], 10.0, meta,
        auto_result=auto, owner_enabled=True,
    )
    assert view_on["turn"]["last_placed"]["player"] == "对家"
    assert view_on["turn"]["next_player"] == "上家"

    from mahjong.glasses_page import render_glasses_page
    html = render_glasses_page("sid_test", meta)
    assert 'id="hud-unowned-river"' in html and 'id="hud-unowned-tiles"' in html
    assert 'id="btn-owner-float"' in html and '>归属：关</button>' in html
    assert "归属已关 · 只显示牌名" in html
    assert "新增识别 <b>" in html and "监测中（无新增）" in html  # 归属关闭时只有新增轨迹才报牌名，无新增不冒充
