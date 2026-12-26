# -*- coding: utf-8 -*-
"""智能眼镜模拟测试：玩法选择、记牌器、真实事件同步、服务端路由与手动录入。"""
import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from mahjong.events import Event
from mahjong.game_io import GameDocument
from mahjong.glasses import (
    FINISHED,
    PLAYING,
    WAITING,
    build_event_from_payload,
    build_glasses_view,
    compute_tile_counter,
    list_ruleset_options,
    load_ruleset_config,
    normalize_hand_input,
    qiqihar_ting_checks,
)
from mahjong.glasses_page import render_glasses_page, render_landing_page
from mahjong.live import SYNC_MODE, LiveAnalysisSession, build_replay_document
from mahjong.live_server import LiveServer


def _make_tiny_video(path: Path, frames: int = 60, fps: float = 10.0, size=(320, 180)) -> Path:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        pytest.skip("当前 OpenCV 无法写入测试视频")
    width, height = size
    for i in range(frames):
        frame = np.full((height, width, 3), (40, 110 + (i % 30), 60), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def _meta(rule_id="qiqihar_mahjong", name="齐齐哈尔麻将", tile_count=112, tiles=None, start=0.0, end=60.0):
    return {
        "session_id": "sid_test",
        "video_name": "tiny.mp4",
        "start_time": start,
        "end_time": end,
        "mode": SYNC_MODE,
        "is_simulated": False,
        "rule": {
            "id": rule_id, "name": name, "tile_count": tile_count,
            "tile_set": "basic_108_plus_zhong_112" if tile_count == 112 else "basic_136",
            "tiles": tiles or [],
        },
    }


# ---------------------------------------------------------------------------
# 玩法选择
# ---------------------------------------------------------------------------

def test_list_ruleset_options_contains_both_games():
    options = list_ruleset_options()
    ids = [o["id"] for o in options]
    assert ids == ["hainan_mahjong", "qiqihar_mahjong"]
    by_id = {o["id"]: o for o in options}
    assert by_id["hainan_mahjong"]["tile_count"] == 136
    assert by_id["qiqihar_mahjong"]["tile_count"] == 112
    assert by_id["hainan_mahjong"]["rule_items"] == 42
    assert by_id["qiqihar_mahjong"]["rule_items"] == 47
    assert by_id["qiqihar_mahjong"]["core_fans"]
    assert by_id["qiqihar_mahjong"]["config"]["tile_set"] == "basic_108_plus_zhong_112"


def test_load_ruleset_config_and_normalize_hand():
    cfg = load_ruleset_config("qiqihar_mahjong")
    assert cfg["tile_set"] == "basic_108_plus_zhong_112"
    hand = normalize_hand_input("1万 2万 三万 红中", cfg)
    assert hand == ["1万", "2万", "3万", "红中"]
    assert normalize_hand_input(["1万", "红中"], cfg) == ["1万", "红中"]
    assert normalize_hand_input("", cfg) == []
    with pytest.raises(ValueError, match="不在当前规则允许的牌集合"):
        normalize_hand_input("东风", cfg)  # 112 张牌池没有风牌
    with pytest.raises(ValueError):
        normalize_hand_input(123, cfg)


# ---------------------------------------------------------------------------
# 记牌器
# ---------------------------------------------------------------------------

def test_tile_counter_for_112_and_136():
    qq = load_ruleset_config("qiqihar_mahjong")
    events = [
        Event(1.0, "下家", "discard", "5万", confirmed=True),
        Event(2.0, "对家", "peng", "红中", tiles=["红中"] * 3, confirmed=True),
        Event(3.0, "上家", "draw", "5万", confirmed=True),  # 摸牌不计入已见
    ]
    counter = compute_tile_counter(qq, events, own_hand=["1万", "红中"])
    assert len(counter) == 28
    assert sum(c["total"] for c in counter) == 112
    by_tile = {c["tile"]: c for c in counter}
    assert by_tile["5万"]["seen"] == 1 and by_tile["5万"]["remaining"] == 3
    assert by_tile["红中"]["seen"] == 4 and by_tile["红中"]["remaining"] == 0
    assert by_tile["1万"]["seen"] == 1 and by_tile["1万"]["remaining"] == 3
    assert by_tile["9条"]["remaining"] == 4

    hainan = load_ruleset_config("hainan_mahjong")
    counter136 = compute_tile_counter(hainan, [], own_hand=["东风"])
    assert len(counter136) == 34
    assert sum(c["total"] for c in counter136) == 136
    assert {c["tile"]: c["remaining"] for c in counter136}["东风"] == 3
    with pytest.raises(ValueError, match="不在当前玩法牌池"):
        compute_tile_counter(hainan, [], own_hand=["不存在"])


def test_tile_counter_counts_melds_flowers_and_caps():
    hainan_144 = load_ruleset_config("hainan_mahjong")
    hainan_144["tile_set"] = "basic_136_plus_flowers_144"
    hainan_144["flowers"]["enabled"] = True
    events = [
        Event(1.0, "我", "discard", "1万", confirmed=True),
        Event(2.0, "我", "ming_gang", "2万", tiles=["2万"] * 4, confirmed=True),
        Event(3.0, "我", "flower", "春", confirmed=True),
        Event(4.0, "我", "zimo", "3万", confirmed=True),  # 胡牌牌张不重复计入
    ]
    counter = compute_tile_counter(hainan_144, events)
    by_tile = {c["tile"]: c for c in counter}
    assert by_tile["1万"]["remaining"] == 3
    assert by_tile["2万"]["remaining"] == 0
    assert by_tile["春"]["total"] == 1 and by_tile["春"]["remaining"] == 0
    assert by_tile["3万"]["remaining"] == 4


# ---------------------------------------------------------------------------
# 齐齐哈尔听牌静态检查
# ---------------------------------------------------------------------------

def test_qiqihar_ting_checks():
    hand = ["1万", "2万", "3万", "5万", "6万", "7万", "红中"]
    checks = {c["name"]: c for c in qiqihar_ting_checks(hand, [])}
    assert checks["开门（吃 / 碰 / 明杠）"]["ok"] is False
    assert checks["带幺九（红中可代）"]["ok"] is True
    assert checks["有刻牌（一对红中可代）"]["ok"] is False
    assert checks["不能手把一"]["ok"] is True

    # 有碰（开门）+ 红中对（代刻）+ 手牌 4 张以上
    hand2 = ["红中", "红中", "1万", "2万", "3万", "4万"]
    melds = [{"type": "peng", "tiles": ["9条"] * 3}]
    checks2 = {c["name"]: c for c in qiqihar_ting_checks(hand2, melds)}
    assert checks2["开门（吃 / 碰 / 明杠）"]["ok"] is True
    assert checks2["带幺九（红中可代）"]["ok"] is True
    assert checks2["有刻牌（一对红中可代）"]["ok"] is True

    # 暗杠不算开门
    checks3 = {c["name"]: c for c in qiqihar_ting_checks(hand2, [{"type": "an_gang", "tiles": ["5筒"] * 4}])}
    assert checks3["开门（吃 / 碰 / 明杠）"]["ok"] is False

    # 手牌不足 4 张：手把一
    checks4 = {c["name"]: c for c in qiqihar_ting_checks(["1万", "1万", "1万"], [{"type": "peng", "tiles": ["9条"] * 3}])}
    assert checks4["不能手把一"]["ok"] is False
    assert qiqihar_ting_checks([], []) == []


# ---------------------------------------------------------------------------
# HUD 视图：等待开局 → 真实事件同步
# ---------------------------------------------------------------------------

def _session_with_rules(rule_id="qiqihar_mahjong"):
    cfg = load_ruleset_config(rule_id)
    doc = GameDocument.create_new(cfg)
    sess = LiveAnalysisSession(doc, 0.0, 60.0, mode=SYNC_MODE, video_name="tiny.mp4")
    return doc, sess


def test_glasses_view_waiting_does_not_fabricate():
    doc, sess = _session_with_rules()
    meta = _meta()
    view = build_glasses_view(doc, doc.effective_rules(), sess.analysis_at(0.0), [], 0.0, meta)
    assert view["phase"] == WAITING
    assert view["records"] == []
    assert view["state"]["wall_remaining"] is None
    assert len(view["tile_counter"]) == 28
    assert all(c["remaining"] == c["total"] for c in view["tile_counter"])
    assert view["latest_event"] is None
    assert any("等待识别" in n or "不会编造" in n for n in view["notes"])
    assert view["own_hand"] == []
    assert view["checks"] == []
    assert view["opponents"] == []  # 没有出牌记录时不显示对手危险牌


def test_glasses_view_syncs_with_real_events_and_hand():
    doc, sess = _session_with_rules()
    meta = _meta()
    # 10 秒时下家打出 5万；5 秒时不应看到（防未来泄漏）
    doc.add_event(Event(10.0, "下家", "discard", "5万", confirmed=True))
    early = build_glasses_view(doc, doc.effective_rules(), sess.analysis_at(5.0), [], 5.0, meta)
    assert early["phase"] == WAITING and early["records"] == []
    assert {c["tile"]: c["remaining"] for c in early["tile_counter"]}["5万"] == 4

    view = build_glasses_view(
        doc, doc.effective_rules(), sess.analysis_at(10.0),
        ["1万", "2万", "3万", "红中"], 10.0, meta,
    )
    assert view["phase"] == PLAYING
    assert len(view["records"]) == 1
    assert view["latest_event"]["tile"] == "5万"
    remaining = {c["tile"]: c["remaining"] for c in view["tile_counter"]}
    assert remaining["5万"] == 3 and remaining["1万"] == 3 and remaining["红中"] == 3
    assert view["own_hand"] == ["1万", "2万", "3万", "红中"]
    assert len(view["checks"]) == 5
    assert view["opponents"] and view["opponents"][0]["name"] == "下家"
    assert view["opponents"][0]["discard_count"] == 1
    assert view["state"]["wall_remaining"] is not None


def test_glasses_view_hainan_hand_facts():
    doc, sess = _session_with_rules("hainan_mahjong")
    meta = _meta("hainan_mahjong", "海南麻将", 136, tiles=list(load_ruleset_config("hainan_mahjong")["scoring"]["fan_table"])[:0])
    doc.add_event(Event(1.0, "我", "discard", "东风", confirmed=True))
    view = build_glasses_view(
        doc, doc.effective_rules(), sess.analysis_at(2.0),
        ["1万", "1万", "2万", "3万", "红中"], 2.0, meta,
    )
    names = [c["name"] for c in view["checks"]]
    assert "手牌张数" in names and "胡牌前提" in names
    detail = {c["name"]: c["detail"] for c in view["checks"]}
    assert "5 张" in detail["手牌张数"]


# ---------------------------------------------------------------------------
# 事件构造与 SYNC 模式
# ---------------------------------------------------------------------------

def test_build_event_from_payload():
    cfg = load_ruleset_config("qiqihar_mahjong")
    ev = build_event_from_payload({"t": 12.5, "player": "下家", "action": "discard", "tile": "5万"}, cfg)
    assert ev.action == "discard" and ev.tiles == ["5万"] and ev.timestamp == 12.5 and ev.source == "manual"
    peng = build_event_from_payload({"t": 13, "player": "对家", "action": "peng", "tile": "红中", "from_player": "下家"}, cfg)
    assert peng.tiles == ["红中"] * 3
    gang = build_event_from_payload({"t": 14, "player": "我", "action": "an_gang", "tile": "9筒"}, cfg)
    assert gang.tiles == ["9筒"] * 4 and gang.from_player is None
    with pytest.raises(ValueError, match="不支持"):
        build_event_from_payload({"t": 1, "player": "我", "action": "fly", "tile": "1万"}, cfg)
    draw = build_event_from_payload({"t": 1, "player": "我", "action": "draw", "tile": "1万"}, cfg)
    assert draw.action == "draw" and draw.tiles == ["1万"]
    with pytest.raises(ValueError, match="三张牌"):
        build_event_from_payload({"t": 1, "player": "我", "action": "chi", "tiles": "1万 2万"}, cfg)
    with pytest.raises(ValueError, match="点炮"):
        build_event_from_payload({"t": 1, "player": "我", "action": "dianpao", "tile": "1万"}, cfg)
    with pytest.raises(ValueError, match="不在当前牌集合"):
        build_event_from_payload({"t": 1, "player": "我", "action": "discard", "tile": "东风"}, cfg)


def test_build_replay_document_sync_mode_is_empty():
    cfg = load_ruleset_config("hainan_mahjong")
    doc = GameDocument.create_new(cfg)
    sync_doc, mode = build_replay_document(doc, 0.0, 30.0, mode=SYNC_MODE, video_name="v.mp4")
    assert mode == SYNC_MODE
    assert sync_doc.events == []
    assert sync_doc.metadata["mode"] == SYNC_MODE


# ---------------------------------------------------------------------------
# 页面渲染
# ---------------------------------------------------------------------------

def test_render_pages_escape_meta():
    landing = render_landing_page(
        [{"id": "hainan_mahjong", "name": "海南麻将（综合整理版）", "short_name": "海南麻将",
          "region": "海南省", "tile_count": 136, "tile_set": "basic_136", "summary": "有番才能胡",
          "rule_items": 42, "fan_types": 29, "open_questions": 16, "status_label": "资料已整理",
          "core_fans": ["平胡"]}],
        ["a<b>.mp4"],
        [{"session_id": "abc123", "video_name": "v.mp4", "rule_name": "海南麻将", "start_time": 0, "end_time": 60}],
    )
    assert "选择麻将玩法" in landing
    assert "实时分析大屏" in landing and "abc123" in landing
    assert "__RULESETS__" not in landing

    html = render_glasses_page("sid1", _meta())
    assert "智能眼镜模拟" in html and "记牌器" in html and "等待开局" in html
    assert 'var SID = "sid1"' in html
    assert "__META__" not in html and "__SID__" not in html
    evil = dict(_meta(), video_name="</script><script>alert(1)</script>")
    html2 = render_glasses_page("sid2", evil)
    assert "</script><script>alert(1)" not in html2


# ---------------------------------------------------------------------------
# 服务端：首页 → 眼镜页 → 录入 → 同步
# ---------------------------------------------------------------------------

def test_glasses_server_flow(tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4", frames=60, fps=10.0)
    games = tmp_path / "games"
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=games)
    base = server.base_url
    try:
        def fetch(path):
            with urllib.request.urlopen(base + path, timeout=20) as response:
                return response.status, response.read()

        status, body = fetch("/")
        index_html = body.decode("utf-8")
        assert status == 200
        assert "选择麻将玩法" in index_html and "实时分析大屏" in index_html
        assert "海南麻将" in index_html and "齐齐哈尔麻将" in index_html
        assert "tiny.mp4" in index_html

        status, body = fetch("/api/rulesets")
        payload = json.loads(body.decode("utf-8"))
        assert [r["id"] for r in payload["rulesets"]] == ["hainan_mahjong", "qiqihar_mahjong"]

        # 选择齐齐哈尔麻将 → 302 → 眼镜页（auto=0：关闭自动识别，测试手动录入链路）
        status, body = fetch("/glasses?rule=qiqihar_mahjong&video=tiny.mp4&start=0&end=5&auto=0")
        page_html = body.decode("utf-8")
        assert status == 200
        assert "智能眼镜模拟" in page_html and "记牌器" in page_html
        sid = None
        for rec in server.sessions.values():
            sid = rec.session_id
        assert sid
        assert sid in page_html

        status, body = fetch(f"/api/glasses/{sid}?t=0")
        view = json.loads(body.decode("utf-8"))
        assert view["phase"] == WAITING
        assert view["rule"]["tile_count"] == 112
        assert len(view["tile_counter"]) == 28
        assert view["records"] == []

        def post(path, data):
            req = urllib.request.Request(
                base + path, data=json.dumps(data).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as response:
                    return response.status, json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                return exc.code, json.loads(exc.read().decode("utf-8"))

        status, res = post(f"/api/glasses/{sid}/hand", {"t": 0, "tiles": "1万 2万 3万 红中"})
        assert status == 200 and "4 张" in res["message"]
        assert res["view"]["own_hand"] == ["1万", "2万", "3万", "红中"]
        assert len(res["view"]["checks"]) == 5

        status, res = post(f"/api/glasses/{sid}/event", {"t": 2.0, "player": "下家", "action": "discard", "tile": "5万"})
        assert status == 200
        assert res["view"]["phase"] == PLAYING
        assert len(res["view"]["records"]) == 1
        remaining = {c["tile"]: c["remaining"] for c in res["view"]["tile_counter"]}
        assert remaining["5万"] == 3

        # 1 秒时仍看不到 2 秒的出牌（时间同步）
        status, body = fetch(f"/api/glasses/{sid}?t=1.0")
        early = json.loads(body.decode("utf-8"))
        assert early["records"] == []
        assert {c["tile"]: c["remaining"] for c in early["tile_counter"]}["5万"] == 4

        # 非法牌（东风不在 112 张牌池）返回 400
        status, res = post(f"/api/glasses/{sid}/event", {"t": 3.0, "player": "下家", "action": "discard", "tile": "东风"})
        assert status == 400 and "不在当前牌集合" in res["error"]

        status, res = post(f"/api/glasses/{sid}/undo", {"t": 2.0})
        assert status == 200 and res["view"]["records"] == []

        # 会话文件已落盘
        saved = games / f"glasses_{sid}.json"
        assert saved.exists()
    finally:
        server.stop()


def test_glasses_payload_shows_slightly_stale_auto_result(tmp_path, monkeypatch):
    """播放时识别线程落后几秒仍展示最近一次结果（带滞后标记），而不是整块退回“等待识别”。"""
    monkeypatch.setenv("MAHJONG_USER_TIER", "intermediate")  # 阶段 1：归属展示属中级及以上权益
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4", frames=120, fps=10.0)
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games")
    base = server.base_url
    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=11.0, auto_enabled=False,
        )
        rec = server.get_session(sid)
        rec.owner_enabled = True  # 本用例断言桌面牌归属（对家）随视图返回，显式开启归属
        # 模拟识别线程已产出 t=1.0 的（快速模式）结果，当前画面已到 t=4.5（滞后 3.5 秒）
        rec.auto_enabled = True
        rec.auto_status = "running"
        rec.auto_result = {
            "ok": True, "t": 1.0, "bucket": 1, "fast": True,
            "hand": [{"tile": "1筒", "conf": 0.9, "box": [0.0, 0.0, 10.0, 10.0]}],
            "hand_tiles": ["1筒"], "hand_conf": 0.9,
            "table": [{"tile": "5万", "zone": "对家", "conf": 0.8, "box": [20.0, 30.0, 40.0, 50.0]}],
            "table_by_zone": {"对家": ["5万"]}, "n_dets": 2,
            "frame_w": 1920, "frame_h": 1080,
        }
        with urllib.request.urlopen(f"{base}/api/glasses/{sid}?t=4.5", timeout=20) as response:
            view = json.loads(response.read().decode("utf-8"))
        assert view["phase"] == PLAYING
        assert view["own_hand"] == ["1筒"]
        assert view["recognition"]["auto"] is True
        # 学习模式画框所需的数据：原图宽高 + 带 box 的手牌/桌面牌行
        assert view["recognition"]["frame_w"] == 1920
        assert view["recognition"]["frame_h"] == 1080
        assert view["own_hand_rows"][0]["box"] == [0.0, 0.0, 10.0, 10.0]
        assert view["table_tiles"][0]["box"] == [20.0, 30.0, 40.0, 50.0]
        assert view["table_tiles"][0]["zone"] == "对家"
        assert view["recognition"]["stale_s"] == pytest.approx(3.5, abs=0.01)
        assert view["recognition"]["fresh"] is False
        assert view["recognition"]["fast"] is True
        assert any("滞后约 3.5 秒" in n for n in view["notes"])

        # 拖动到很远的时点（滞后 9 秒 > AUTO_STALE_TOL）→ 丢弃旧结果，回到等待状态
        with urllib.request.urlopen(f"{base}/api/glasses/{sid}?t=10.0", timeout=20) as response:
            far = json.loads(response.read().decode("utf-8"))
        assert far["phase"] == WAITING
        assert far["recognition"]["auto"] is False
    finally:
        server.stop()


def test_opening_glasses_page_enables_auto_for_legacy_session(tmp_path):
    """旧入口/Streamlit 创建的会话若未开启自动识别，打开眼镜页时应自动补开，避免一直空白“等待识别”。"""
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4", frames=60, fps=10.0)
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games")
    base = server.base_url
    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=5.0, auto_enabled=False,
        )
        rec = server.get_session(sid)
        assert rec.auto_enabled is False and rec.auto_status == "off"

        with urllib.request.urlopen(f"{base}/glasses/{sid}", timeout=20) as response:
            assert response.status == 200
            html = response.read().decode("utf-8")
        assert "智能眼镜模拟" in html
        # 页面打开后自动识别线程已补开；模型/依赖缺失时线程会退到 unavailable，
        # 这也属于“已补开并尝试识别”的结果，只要线程确实启动即可。
        assert rec.auto_enabled is True
        assert rec.auto_status in ("warming", "running", "unavailable")
        assert rec.auto_thread is not None
    finally:
        server.stop()


def test_learn_mode_correction_loop_applies_to_auto(tmp_path, monkeypatch):
    monkeypatch.setenv("MAHJONG_ALLOW_HISTORY_PRELOAD", "1")
    monkeypatch.setenv("MAHJONG_LIVE_CORRECTIONS", "1")
    monkeypatch.setenv("MAHJONG_TRACK_FIX_MEMORY", "1")
    """学习模式闭环：点框纠正（POST /hand、/correct）写入学习库后，同视频同帧的自动识别结果自动应用纠正。"""
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4", frames=120, fps=10.0)
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games")
    base = server.base_url

    def post(path, data):
        req = urllib.request.Request(
            base + path, data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def fetch(path):
        with urllib.request.urlopen(base + path, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))

    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=11.0, auto_enabled=False,
        )
        rec = server.get_session(sid)
        rec.owner_enabled = True  # 本用例断言桌面牌归属纠正（对家→下家），显式开启归属
        rec.auto_enabled = True
        rec.auto_status = "running"
        # 模拟自动识别 t=2.0：手牌识别错一张（5万，实际 6万），桌面牌归属错（对家，实际下家）
        rec.auto_result = {
            "ok": True, "t": 2.0, "bucket": 2, "fast": False,
            "hand": [{"tile": "5万", "conf": 0.7, "box": [0.0, 0.0, 10.0, 10.0]}],
            "hand_tiles": ["5万"], "hand_conf": 0.7,
            "table": [{"tile": "9筒", "zone": "对家", "conf": 0.8, "box": [20.0, 30.0, 40.0, 50.0]}],
            "table_by_zone": {"对家": ["9筒"]}, "n_dets": 2,
            "frame_w": 1920, "frame_h": 1080,
        }

        # 用户在画面上点手牌框纠正：5万 → 6万（remember 写入学习库）
        status, res = post(f"/api/glasses/{sid}/hand", {"t": 2.0, "tiles": "6万", "remember": True})
        assert status == 200
        assert "学习库" in res["message"]

        # 用户点桌面牌框纠正：牌名 9筒 → 8筒，归属 对家 → 下家
        status, res = post(f"/api/glasses/{sid}/correct", {"t": 2.0, "table": [{
            "box": [20.0, 30.0, 40.0, 50.0], "predicted": "9筒", "prev_zone": "对家",
            "tile": "8筒", "zone": "下家", "delete": False,
        }]})
        assert status == 200
        assert "学习库" in res["message"]

        # 清除会话内的手动覆盖，模拟“下次打开会话”——纠正应从学习库自动应用到识别结果
        rec.manual_override = False
        rec.auto_result["hand_tiles"] = ["5万"]
        rec.auto_result["hand"][0]["tile"] = "5万"
        rec.auto_result["table"][0]["tile"] = "9筒"
        rec.auto_result["table"][0]["zone"] = "对家"

        view = fetch(f"/api/glasses/{sid}?t=2.0")
        assert view["own_hand"] == ["6万"], view["own_hand"]
        assert view["table_tiles"][0]["tile"] == "8筒"
        assert view["table_tiles"][0]["zone"] == "下家"
        assert view["recognition"]["user_corrections"] >= 1
        assert view["recognition"]["learning_total"] >= 1
    finally:
        server.stop()


def test_glasses_view_marked_mode_uses_river_inference():
    """有标记时：对手的听牌风险/危险牌按标记出的牌河推演；自动识别判定归属的桌面牌也列进各家的出牌里。"""
    doc, sess = _session_with_rules("hainan_mahjong")
    meta = _meta("hainan_mahjong", "海南麻将", 136)
    doc.add_event(Event(1.0, "下家", "discard", "9筒", confirmed=True))
    doc.add_event(Event(2.0, "对家", "discard", "红中", confirmed=True))
    auto = {
        "ok": True, "t": 3.0, "status": "running",
        "hand_tiles": ["1万"], "hand": [{"tile": "1万", "conf": 0.9, "box": [0, 0, 10, 10]}], "hand_conf": 0.9,
        "table": [{"tile": "白板", "zone": "上家", "zone_source": "origin", "ev_origin": True,
                   "conf": 0.6, "box": [0, 0, 10, 10]}],
        "table_by_zone": {"上家": ["白板"]}, "n_dets": 1, "frame_w": 1920, "frame_h": 1080,
    }
    view = build_glasses_view(
        doc, doc.effective_rules(), sess.analysis_at(3.0), [], 3.0, meta, auto_result=auto,
    )
    assert view["river_source"] == "marked"
    by_name = {o["name"]: o for o in view["opponents"]}
    assert set(by_name) == {"下家", "对家", "上家"}
    assert by_name["下家"]["visible_tiles"] == ["9筒"] and by_name["下家"]["marked_count"] == 1
    assert by_name["下家"]["tenpai_hint"]
    assert by_name["下家"]["danger_tiles"]
    assert by_name["下家"]["tags"]
    # 自动识别、按轮转判定为上家打的那张：列在上家名下，但没有推演（推演只基于标记）
    assert by_name["上家"]["visible_tiles"] == ["白板"]
    assert by_name["上家"]["auto_count"] == 1 and by_name["上家"]["marked_count"] == 0
    assert view["state"]["discard_count"] == 3
    assert view["rivers"]["上家"]["auto"] == ["白板"]
    assert view["rivers"]["上家"]["ordered"][0]["tile"] == "白板"
    assert view["pending"] == []
    assert any("按记牌推演" in n for n in view["notes"])
    assert any("牌河与记牌 = 你标记的牌" in n for n in view["notes"])


def test_glasses_view_lists_uncertain_auto_tiles_as_pending():
    """归属拿不准的桌面牌：牌在桌上所以要计入记牌，但不进任何人的牌河，列在“待确认”里等用户点。"""
    doc, sess = _session_with_rules("hainan_mahjong")
    meta = _meta("hainan_mahjong", "海南麻将", 136)
    auto = {
        "ok": True, "t": 14.0, "status": "running", "hand": [], "hand_tiles": [], "hand_conf": 0.0,
        "table": [
            {"tile": "西风", "zone": "下家", "zone_uncertain": True, "conf": 0.7, "box": [0, 0, 10, 10],
             "track_id": 7, "first_t": 12.5},
            {"tile": "发财", "zone": "", "conf": 0.7, "box": [20, 0, 30, 10], "track_id": 8, "first_t": 13.0},
        ],
        "table_by_zone": {"待确认": ["西风", "发财"]}, "n_dets": 2,
        "turn": {"turn_certain": False, "tracks": 2, "pending_decision": 1},
    }
    view = build_glasses_view(
        doc, doc.effective_rules(), sess.analysis_at(14.0), [], 14.0, meta, auto_result=auto,
    )
    assert [(p["tile"], p["guess"], p["track_id"]) for p in view["pending"]] == [
        ("西风", "下家", 7), ("发财", "", 8),
    ]
    assert all(v["marked"] == [] and v["auto"] == [] and v["ordered"] == [] for v in view["rivers"].values())
    assert view["table_by_zone"]["待确认"] == ["西风", "发财"]
    remaining = {c["tile"]: c["remaining"] for c in view["tile_counter"]}
    assert remaining["西风"] == 3 and remaining["发财"] == 3
    assert view["state"]["discard_count"] == 0
    assert any("待确认" in n for n in view["notes"])


def test_glasses_view_does_not_count_opening_detections_before_hand():
    """开局前几秒（还没识别到本家手牌）被当成牌的筹码：不计数、不进牌河、不弹“待确认”。"""
    doc, sess = _session_with_rules("hainan_mahjong")
    meta = _meta("hainan_mahjong", "海南麻将", 136)
    auto = {
        "ok": True, "t": 3.0, "status": "running", "hand": [], "hand_tiles": [], "hand_conf": 0.0,
        "table": [{"tile": "9筒", "zone": "上家", "zone_uncertain": True, "conf": 0.85, "box": [0, 0, 10, 10],
                   "track_id": 1, "first_t": 2.0, "predeal": True}],
        "table_by_zone": {"上家": ["9筒"]}, "n_dets": 1,
        "turn": {"predeal": 1, "hand_seen": False, "tracks": 1, "turn_certain": False},
    }
    view = build_glasses_view(
        doc, doc.effective_rules(), sess.analysis_at(3.0), [], 3.0, meta, auto_result=auto,
    )
    assert view["pending"] == [] and view["rivers"]["上家"]["marked"] == [] and view["rivers"]["上家"]["auto"] == []
    assert {c["tile"]: c["remaining"] for c in view["tile_counter"]}["9筒"] == 4
    assert any("开局阶段" in n and "1 处检测先不记牌" in n for n in view["notes"])
    # 这一行仍然带着 predeal 标记：学习模式据此不画框、不自动暂停（见页面测试），记牌/待确认都不包含它
    assert view["table_tiles"][0]["predeal"] is True


def test_glasses_view_notes_things_already_on_the_table_when_the_deal_happened():
    """发牌之后仍然“开局就有”的筹码：单独给一句说明，不说还没发牌。"""
    doc, sess = _session_with_rules("hainan_mahjong")
    meta = _meta("hainan_mahjong", "海南麻将", 136)
    auto = {
        "ok": True, "t": 50.0, "status": "running", "hand": [], "hand_tiles": ["1万"], "hand_conf": 0.9,
        "table": [{"tile": "9筒", "zone": "", "zone_uncertain": False, "conf": 0.85, "box": [0, 0, 10, 10],
                   "track_id": 1, "first_t": 2.0, "predeal": True}],
        "table_by_zone": {}, "n_dets": 1,
        "turn": {"predeal": 1, "hand_seen": True, "tracks": 1, "turn_certain": False},
    }
    view = build_glasses_view(
        doc, doc.effective_rules(), sess.analysis_at(50.0), [], 50.0, meta, auto_result=auto,
    )
    assert view["pending"] == [] and {c["tile"]: c["remaining"] for c in view["tile_counter"]}["9筒"] == 4
    assert any("开局时就在桌上的 1 处东西" in n and "不算牌" in n for n in view["notes"])
    assert not any("开局阶段" in n for n in view["notes"])


def test_glasses_view_turn_notes_follow_table_memory():
    doc, sess = _session_with_rules("hainan_mahjong")
    meta = _meta("hainan_mahjong", "海南麻将", 136)
    auto = {
        "ok": True, "t": 14.0, "status": "running", "hand": [], "hand_tiles": [], "hand_conf": 0.0,
        "table": [{"tile": "北风", "zone": "下家", "conf": 0.7, "box": [0, 0, 10, 10], "track_id": 3, "first_t": 13.0}],
        "table_by_zone": {"下家": ["北风"]}, "n_dets": 1,
        "turn": {
            "turn_certain": True, "next_player": "对家", "last_player": "下家", "tracks": 1,
            "last_placed": {"player": "下家", "tile": "北风", "t": 13.0, "source": "turn", "certain": True},
            "auto_ignored": 2,
        },
        "auto_ignore": True,
        "table_rejected": {"oversize": 1, "back": 2, "face": 0, "hand": 3},
    }
    view = build_glasses_view(
        doc, doc.effective_rules(), sess.analysis_at(14.0), [], 14.0, meta, auto_result=auto,
    )
    assert view["turn"]["next_player"] == "对家"
    assert any("上一张 下家 打 北风（按逆时针轮转）→ 之后该 对家 出牌" in n for n in view["notes"])
    assert any("自动忽略" in n and "2 处" in n for n in view["notes"])
    assert any("非牌面过滤" in n and "过大 1、牌背 2、手牌区 3" in n for n in view["notes"])


def test_find_mark_issues_flags_duplicates_and_same_player_twice():
    from mahjong.glasses import find_mark_issues

    def ev(t, player, action, tile=None, **kw):
        e = Event(t, player, action, tile, confirmed=True, **kw)
        e.tiles = [tile] if tile else []
        return e

    dup = ev(10.02, "我", "discard", "西风")
    twice = ev(13.0, "下家", "discard", "北风")
    events = [
        ev(10.0, "我", "discard", "西风"), dup,
        ev(12.0, "下家", "discard", "北风"), twice,
        ev(14.0, "对家", "peng", "1万", tiles=["1万"] * 3, from_player="下家"),
        ev(15.0, "对家", "discard", "5筒"),       # 碰完接着出牌：和上一张弃牌的人可以相邻，不算连出
        ev(30.0, "我", "discard", "9万"),         # 新一局（中间 胡）之后重新从庄家开始
    ]
    events.insert(5, ev(20.0, "上家", "hu", "白板", tiles=["白板"]))
    issues = find_mark_issues(events)
    assert [(i["type"], i["event_id"], i["player"]) for i in issues] == [
        ("duplicate", dup.event_id, "我"), ("turn", twice.event_id, "下家"),
    ]
    assert issues[0]["prev_event_id"] == events[0].event_id and issues[1]["prev_event_id"] == events[2].event_id
    assert find_mark_issues([]) == []
    # 未确认的事件不参与检查
    pending = ev(40.0, "我", "discard", "9万")
    pending.confirmed = False
    assert find_mark_issues([events[0], pending]) == []


def test_glasses_view_flags_rule_breaking_marks():
    doc, sess = _session_with_rules("hainan_mahjong")
    meta = _meta("hainan_mahjong", "海南麻将", 136)
    first = Event(10.0, "我", "discard", "西风", tiles=["西风"], confirmed=True)
    dup = Event(10.02, "我", "discard", "西风", tiles=["西风"], confirmed=True)
    doc.add_event(first)
    doc.add_event(dup)
    view = build_glasses_view(doc, doc.effective_rules(), sess.analysis_at(11.0), [], 11.0, meta)
    assert [i["event_id"] for i in view["mark_issues"]] == [dup.event_id]
    flagged = [r for r in view["records"] if r.get("issue")]
    assert len(flagged) == 1 and flagged[0]["issue"] == "duplicate" and "重复记了两次" in flagged[0]["issue_text"]
    assert any("不符合规则" in n and "1 条重复标记" in n for n in view["notes"])


def test_glasses_view_flags_discard_marks_recorded_before_the_deal():
    """旧版本在发牌前就把筹码记成了“我打的”：牌桌记忆认出发牌之后，提示这些标记记在发牌之前。"""
    from mahjong.glasses import marks_before_deal

    doc, sess = _session_with_rules("hainan_mahjong")
    meta = _meta("hainan_mahjong", "海南麻将", 136, start=0.0, end=90.0)
    doc.add_event(Event(22.451, "我", "discard", "西风", tiles=["西风"], confirmed=True))
    doc.add_event(Event(53.0, "我", "discard", "西风", tiles=["西风"], confirmed=True))
    auto = {
        "ok": True, "t": 60.0, "status": "running", "hand": [], "hand_tiles": ["1万"], "hand_conf": 0.9,
        "table": [], "table_by_zone": {}, "n_dets": 0,
        "turn": {"hand_seen": True, "deal_t": 45.0, "predeal_sticky": 6.0, "tracks": 0, "turn_certain": False},
    }

    def build():
        return build_glasses_view(
            doc, doc.effective_rules(), sess.analysis_at(60.0), [], 60.0, meta, auto_result=auto,
        )

    note = [n for n in build()["notes"] if "记在发牌之前" in n]
    assert note and "1 条" in note[0] and "t=22.5s" in note[0] and "清空全部标记" in note[0]
    # 还没认出发牌时不下这个结论（没看到手牌不等于没发牌）
    auto["turn"] = dict(auto["turn"], deal_t=None, hand_seen=False)
    assert not any("记在发牌之前" in n for n in build()["notes"])

    turn = {"deal_t": 45.0, "predeal_sticky": 6.0}
    assert [e.timestamp for e in marks_before_deal(doc.events, turn, 0.0)] == [22.451]
    assert marks_before_deal(doc.events, turn, 30.0) == []      # 从 30 秒开始看的片段：这条标记在片段之前
    assert marks_before_deal(doc.events, {"deal_t": None}, 0.0) == []


def test_discard_conflict_detects_duplicates_and_same_player_twice():
    from mahjong.live_server import discard_conflict

    events = [Event(10.0, "我", "discard", "西风", tiles=["西风"])]
    assert discard_conflict(events, "我", "西风", 10.5)[0] == "duplicate"
    assert discard_conflict(events, "我", "东风", 11.0)[0] == "turn_violation"
    assert discard_conflict(events, "下家", "东风", 11.0) is None
    # 记在更早的时间点：按时间顺序看，10 秒前的“下家出牌”不违反轮转
    assert discard_conflict(events, "上家", "1万", 5.0) is None
    # 中间有吃/碰：吃碰的人接着出牌，可以和上一张弃牌的人相邻
    events.append(Event(11.0, "下家", "discard", "东风", tiles=["东风"]))
    events.append(Event(12.0, "下家", "peng", "1万", tiles=["1万"] * 3, from_player="对家"))
    assert discard_conflict(events, "下家", "5筒", 13.0) is None
    assert discard_conflict([], "我", "西风", 1.0) is None


def test_glasses_page_has_quick_record_bar_and_pending_bar():
    html = render_glasses_page("sid1", _meta())
    for token in (
        'id="quick-bar"', 'id="qb-pad"', 'id="suggest-bar"', 'id="qb-undo"', "renderSuggestions",
        "postEvent", "marks_dedupe", "marks_clear", "auto_ignore", "auto-ignore-toggle",
        "btn-marks-dedupe", "btn-marks-clear",
        "是谁打的", "不是牌",
    ):
        assert token in html
    # 旧的“采纳才记录”流程已经去掉：自动识别按轮转判定的牌直接计入牌河
    assert "采纳" not in html and "dismissedSugg" not in html


def test_glasses_page_learning_mode_ignores_predeal_detections():
    """视频刚打开时桌上的筹码（predeal）：学习模式不为它们暂停、不画框；纠错列表里标明“开局就有 · 不算牌”。"""
    html = render_glasses_page("sid1", _meta())
    learn_boxes = html[html.index("function renderLearnBoxes"):html.index("function maybeLearnPause")]
    assert "filter(function(r){ return !r.predeal; })" in learn_boxes
    assert "开局疑似误检" not in html
    pause = html[html.index("function maybeLearnPause"):html.index("function fillLearnSelect")]
    assert ".some(function(r){ return !r.predeal; })" in pause
    assert "开局就有（筹码、骰子盘之类）· 不算牌" in html


def test_glasses_page_learn_boxes_separate_tile_and_zone_uncertainty():
    """牌名确认后正常显示牌名；归属待确认只用 uncertain 弱样式和 title 提示，不在 label 拼“·待确认”。"""
    html = render_glasses_page("sid1", _meta())
    learn_boxes = html[html.index("function renderLearnBoxes"):html.index("function maybeLearnPause")]
    assert "'·' + esc(zoneTxt)" not in learn_boxes
    assert "·待确认" not in learn_boxes
    assert "' uncertain'" in learn_boxes
    assert "class=\"recog-box ' + kind + uncertain" in learn_boxes
    assert ".recog-box.uncertain" in html
    assert ".recog-box.uncertain .lbl" in html
    # toast / 待确认条仍保留“待确认”字样
    assert "待确认" in html


def test_pending_answer_anchors_table_memory_and_merges_counter(tmp_path, monkeypatch):
    monkeypatch.setenv("MAHJONG_USER_TIER", "intermediate")  # 阶段 1：归属展示属中级及以上权益
    """端到端：“待确认”里点一下是谁打的 → 这张牌绑上标记、成为轮转锚点；之后的牌自动归属；记牌不重复计。"""
    from mahjong.live_server import _sync_auto_from_memory, _sync_marks
    from mahjong.rules import get_tile_spec
    from mahjong.table_memory import TableMemory

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4", frames=200, fps=10.0)
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games")
    base = server.base_url

    def post(path, data):
        req = urllib.request.Request(
            base + path, data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def get(path):
        with urllib.request.urlopen(base + path, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))

    def det(tile, x, origin_zone=None):
        row = {"tile": tile, "conf": 0.9, "box": [x, 300.0, x + 80, 410.0], "zone": "对家"}
        if origin_zone:
            row.update(origin_zone=origin_zone, origin_conf=0.95)
        return row

    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=30.0, auto_enabled=False,
        )
        rec = server.get_session(sid)
        rec.owner_enabled = True  # 本用例断言“待确认归属/自动归属”，显式开启归属
        rec.auto_enabled = True
        rec.auto_status = "running"
        rules = rec.doc.effective_rules()
        spec = get_tile_spec(rules)
        mem = TableMemory({t: int(spec.copies.get(t, 4)) for t in spec.tiles})
        rec.table_memory = mem
        rec.auto_result = {"ok": True, "t": 0.0, "bucket": 0, "fast": False, "hand": [], "hand_tiles": [], "hand_conf": 0.0}

        hand = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]

        def feed(t, rows):
            """模拟识别线程：喂一帧给牌桌记忆（本家手牌已识别到），再把结果写回会话。"""
            mem.update(t, rows, hand_tiles=hand)
            _sync_marks(rec)
            with rec.auto_lock:
                rec.auto_result = dict(rec.auto_result, t=t, bucket=int(t))

        rows = [det("西风", 100)]
        feed(10.0, rows)
        feed(11.0, rows)
        _sync_auto_from_memory(rec)
        view = get(f"/api/glasses/{sid}?t=11.5")
        assert [(p["tile"], p["guess"], p["track_id"]) for p in view["pending"]] == [("西风", "对家", 1)]
        assert view["turn"]["turn_certain"] is False
        remaining = {c["tile"]: c["remaining"] for c in view["tile_counter"]}
        assert remaining["西风"] == 3            # 牌在桌上：即使归属待确认也计入记牌

        # 用户点“我”：记一条标记，同时把桌上这张牌锚定为“我打的”。
        # 事件时间是牌落地的时刻（10.0），早于当前画面（11.5）：URL 上带 ?t= 让视图仍按当前画面生成
        status, res = post(f"/api/glasses/{sid}/event?t=11.5", {
            "t": 10.0, "player": "我", "action": "discard", "tile": "西风",
            "source": "suggest", "track_id": 1,
        })
        assert status == 200, res
        view = res["view"]
        assert view["time"] == pytest.approx(11.5)
        assert view["pending"] == []
        assert view["rivers"]["我"]["marked"] == ["西风"] and view["rivers"]["我"]["auto"] == []
        assert view["table_tiles"][0]["marked"] is True and view["table_tiles"][0]["zone"] == "我"
        assert view["turn"]["next_player"] == "下家" and view["turn"]["turn_certain"] is True
        # 标记和识别指的是同一张牌：只算一次
        assert {c["tile"]: c["remaining"] for c in view["tile_counter"]}["西风"] == 3

        # 同一张牌再点一次 → 重复标记，拒绝（不会出现“我 已出 2 张 西风”）
        status, res = post(f"/api/glasses/{sid}/event", {
            "t": 10.0, "player": "我", "action": "discard", "tile": "西风",
            "source": "suggest", "track_id": 1,
        })
        assert status == 400 and res["code"] == "duplicate"

        # 之后上桌的牌：不用再点，按逆时针轮转自动归到下家
        rows = [det("西风", 100), det("北风", 700, origin_zone="下家")]
        feed(13.0, rows)
        feed(14.0, rows)
        _sync_auto_from_memory(rec)
        view = get(f"/api/glasses/{sid}?t=14.5")
        assert view["rivers"]["下家"]["marked"] == [] and view["rivers"]["下家"]["auto"] == ["北风"]
        assert view["rivers"]["我"]["marked"] == ["西风"] and view["rivers"]["我"]["auto"] == []
        assert view["pending"] == [] and view["turn"]["next_player"] == "对家"
        remaining = {c["tile"]: c["remaining"] for c in view["tile_counter"]}
        assert remaining["西风"] == 3 and remaining["北风"] == 3
        assert view["state"]["discard_count"] == 2
        assert view["mark_issues"] == []

        # 删除这条标记：那张牌恢复“待确认”，后面的牌跟着重排（不会留下错的归属）
        status, res = post(f"/api/glasses/{sid}/event_delete", {
            "t": 14.5, "timestamp": 10.0, "player": "我", "action": "discard", "tile": "西风",
        })
        assert status == 200, res
        assert res["view"]["records"] == []
        assert res["view"]["pending"] and res["view"]["pending"][0]["tile"] == "西风"
        # 撤销唯一的轮转锚点后，北风的手来向与默认轮转冲突，不应硬记到任何人的牌河
        assert res["view"]["rivers"]["下家"]["auto"] == []
        assert {c["tile"]: c["remaining"] for c in res["view"]["tile_counter"]}["西风"] == 3
    finally:
        server.stop()


def test_opening_chips_are_ignored_and_a_discard_mark_starts_the_count(tmp_path, monkeypatch):
    monkeypatch.setenv("MAHJONG_USER_TIER", "intermediate")  # 阶段 1：归属展示属中级及以上权益
    """端到端：视频刚打开时桌上的筹码（待多久都）不算牌、不进待确认、不推动轮转；手牌一直识别不到时，
    用户记一条出牌 = 已经发牌：之后上桌的牌照常自动归属，之前就在桌上的东西交给用户确认。"""
    from mahjong.live_server import _sync_auto_from_memory, _sync_marks
    from mahjong.rules import get_tile_spec
    from mahjong.table_memory import TableMemory

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4", frames=400, fps=10.0)
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games")
    base = server.base_url

    def post(path, data):
        req = urllib.request.Request(
            base + path, data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def get(path):
        with urllib.request.urlopen(base + path, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))

    def det(tile, x, origin_zone=None):
        row = {"tile": tile, "conf": 0.9, "box": [x, 300.0, x + 80, 410.0], "zone": "对家"}
        if origin_zone:
            row.update(origin_zone=origin_zone, origin_conf=0.95)
        return row

    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=40.0, auto_enabled=False,
        )
        rec = server.get_session(sid)
        rec.owner_enabled = True  # 本用例断言“自动归属/待确认”，显式开启归属
        rec.auto_enabled = True
        rec.auto_status = "running"
        spec = get_tile_spec(rec.doc.effective_rules())
        mem = TableMemory({t: int(spec.copies.get(t, 4)) for t in spec.tiles})
        rec.table_memory = mem
        rec.auto_result = {"ok": True, "t": 0.0, "bucket": 0, "fast": False, "hand": [], "hand_tiles": [], "hand_conf": 0.0}

        def feed(t, rows):
            """模拟识别线程：本家手牌一直没识别到（牌还扣着 / 手牌没拍全）。"""
            mem.update(t, rows, hand_tiles=[])
            _sync_marks(rec)
            with rec.auto_lock:
                rec.auto_result = dict(rec.auto_result, t=t, bucket=int(t))
            _sync_auto_from_memory(rec)

        chips = [det("9筒", 100), det("1筒", 500)]                  # 开局就在桌上的筹码，被认成了筒子
        for t in (2.0, 3.0, 20.0, 21.0):
            feed(t, chips)
        view = get(f"/api/glasses/{sid}?t=21.5")
        assert [r["predeal"] for r in view["table_tiles"]] == [True, True]
        assert view["pending"] == [] and view["turn"]["hand_seen"] is False
        assert view["turn"]["next_player"] is None                 # 轮转没被筹码推动
        remaining = {c["tile"]: c["remaining"] for c in view["tile_counter"]}
        assert remaining["9筒"] == 4 and remaining["1筒"] == 4      # 筹码待了 20 秒也没被记成牌
        assert any("开局阶段" in n and "2 处检测先不记牌" in n for n in view["notes"])

        # 第一张真牌上桌了，但手牌识别不到：用户用快速记牌条记“我 打 西风” = 已经发牌
        feed(23.0, chips + [det("西风", 900)])
        feed(24.0, chips + [det("西风", 900)])
        status, res = post(f"/api/glasses/{sid}/event?t=24.5", {
            "t": 23.0, "player": "我", "action": "discard", "tile": "西风",
        })
        assert status == 200, res
        view = res["view"]
        assert view["turn"]["hand_seen"] is True
        assert view["rivers"]["我"]["marked"] == ["西风"] and view["rivers"]["我"]["auto"] == []
        assert view["turn"]["next_player"] == "下家" and view["turn"]["turn_certain"] is True
        # 手牌识别不到时系统不替用户断定“桌上那两处是筹码”：它们进“待确认”，由用户点一下
        assert sorted(p["tile"] for p in view["pending"]) == ["1筒", "9筒"]

        # 用户点“✗ 不是牌”：筹码不再显示、不计数
        chip_rows = [r for r in view["table_tiles"] if r["tile"] in ("9筒", "1筒")]
        assert len(chip_rows) == 2
        status, res = post(f"/api/glasses/{sid}/correct?t=24.5", {
            "t": 24.5,
            "table": [
                {"box": r["box"], "prev_tile": r["tile"], "prev_zone": r["zone"],
                 "tile": r["tile"], "zone": "", "delete": True}
                for r in chip_rows
            ],
        })
        assert status == 200, res
        view = res["view"]
        assert view["pending"] == [] and [r["tile"] for r in view["table_tiles"]] == ["西风"]
        remaining = {c["tile"]: c["remaining"] for c in view["tile_counter"]}
        assert remaining["西风"] == 3 and remaining["9筒"] == 4 and remaining["1筒"] == 4

        # 之后的牌照常自动归属，不用再点
        feed(26.0, chips + [det("西风", 900), det("北风", 1200, origin_zone="下家")])
        feed(27.0, chips + [det("西风", 900), det("北风", 1200, origin_zone="下家")])
        view = get(f"/api/glasses/{sid}?t=27.5")
        assert view["rivers"]["下家"]["marked"] == [] and view["rivers"]["下家"]["auto"] == ["北风"] and view["pending"] == []
        assert view["state"]["discard_count"] == 2
    finally:
        server.stop()


def test_event_endpoint_rejects_rule_breaking_marks_and_dedupes(tmp_path, monkeypatch):
    monkeypatch.setenv("MAHJONG_ALLOW_HISTORY_PRELOAD", "1")
    monkeypatch.setenv("MAHJONG_REPLAY_HISTORY_MARKS", "1")
    """HTTP：同一个人连出两张/重复标记会被拦下并给出错误码；旧版本留下的重复标记可以一键删除。"""
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4", frames=600, fps=10.0)   # 60 秒：片段要覆盖到 t=30 的标记
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games")
    base = server.base_url

    def post(path, data):
        req = urllib.request.Request(
            base + path, data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=60.0, auto_enabled=False,
        )
        status, _ = post(f"/api/glasses/{sid}/event", {"t": 10.0, "player": "我", "action": "discard", "tile": "西风"})
        assert status == 200
        # 重复点击：同一个人 1 秒内又记了同一张牌
        status, res = post(f"/api/glasses/{sid}/event", {"t": 10.02, "player": "我", "action": "discard", "tile": "西风"})
        assert status == 400 and res["code"] == "duplicate"
        # 同一个人连着出了两张：不符合规则
        status, res = post(f"/api/glasses/{sid}/event", {"t": 11.0, "player": "我", "action": "discard", "tile": "东风"})
        assert status == 400 and res["code"] == "turn_violation" and "连出两张" in res["error"]
        # 用户确认后可以强制记录（比如中间的吃碰没标）
        status, res = post(f"/api/glasses/{sid}/event", {
            "t": 11.0, "player": "我", "action": "discard", "tile": "东风", "force": True,
        })
        assert status == 200 and len(res["view"]["records"]) == 2
        assert [i["type"] for i in res["view"]["mark_issues"]] == ["turn"]
        # 按顺序记下家、对家、上家：正常通过
        for t, player, tile in ((12.0, "下家", "北风"), (13.0, "对家", "白板"), (14.0, "上家", "1条")):
            status, res = post(f"/api/glasses/{sid}/event", {"t": t, "player": player, "action": "discard", "tile": tile})
            assert status == 200, res
        assert [i["type"] for i in res["view"]["mark_issues"]] == ["turn"]

        # 旧版本留下的脏数据：学习库里同一张牌记了两次 → 新会话回放后 HUD 报出重复，可一键删除
        from mahjong import learning

        learning.add_mark(uploads / "tiny.mp4", 20.0, "上家", "discard", tile="1万", learning_dir=tmp_path / "learning")
        learning.add_mark(uploads / "tiny.mp4", 20.03, "上家", "discard", tile="1万", learning_dir=tmp_path / "learning")
        sid2 = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=60.0, auto_enabled=False,
        )
        with urllib.request.urlopen(f"{base}/api/glasses/{sid2}?t=30", timeout=10) as response:
            view = json.loads(response.read().decode("utf-8"))
        # 重复的那条（上家 1万 记了两次）+ 两处同人连出（我 西风→东风；上家 1条→1万）
        kinds = sorted(i["type"] for i in view["mark_issues"])
        assert kinds == ["duplicate", "turn", "turn"]
        assert any("不符合规则" in n and "1 条重复标记、2 处同一个人连出两张" in n for n in view["notes"])
        status, res = post(f"/api/glasses/{sid2}/marks_dedupe", {"t": 30.0})
        assert status == 200 and "已删除 1 条重复标记" in res["message"]
        assert [i["type"] for i in res["view"]["mark_issues"]] == ["turn", "turn"]
        marks = [
            m for m in learning.list_marks(uploads / "tiny.mp4", learning_dir=tmp_path / "learning")
            if m["tile"] == "1万"
        ]
        assert len(marks) == 1
        status, res = post(f"/api/glasses/{sid2}/marks_dedupe", {"t": 30.0})
        assert status == 200 and "没有重复标记" in res["message"]

        # 旧版本留下的标记全是自动归属出错时记的：一键清空，重新来（纠正记录不动）
        status, res = post(f"/api/glasses/{sid2}/marks_clear", {"t": 30.0})
        assert status == 200 and "已清空本视频的 6 条标记" in res["message"]
        assert res["view"]["records"] == [] and res["view"]["mark_issues"] == []
        assert res["view"]["marked_rivers"] == {}
        assert learning.list_marks(uploads / "tiny.mp4", learning_dir=tmp_path / "learning") == []
        status, res = post(f"/api/glasses/{sid2}/marks_clear", {"t": 30.0})
        assert status == 200 and "本视频没有标记" in res["message"]
    finally:
        server.stop()


def test_auto_ignore_toggle_reports_in_view(tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4", frames=60, fps=10.0)
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games")
    base = server.base_url
    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=60.0, auto_enabled=False,
        )
        rec = server.get_session(sid)
        assert rec.auto_ignore is False  # 默认关闭历史误检外观过滤
        req = urllib.request.Request(
            f"{base}/api/glasses/{sid}/auto_ignore", data=json.dumps({"t": 1.0, "on": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            res = json.loads(response.read().decode("utf-8"))
        assert "已关闭自动忽略" in res["message"]
        assert rec.auto_ignore is False and res["view"]["auto_ignore"] is False
    finally:
        server.stop()


def test_owner_off_hides_meld_player_and_table_zone():
    """归属关闭（默认）：副露仍识别为碰/吃，但不显示是哪一家的；桌面牌行不带 zone，不落到任何玩家牌河。"""
    doc, sess = _session_with_rules("hainan_mahjong")
    meta = _meta("hainan_mahjong", "海南麻将", 136)
    auto = {
        "ok": True, "t": 20.0, "status": "running",
        "hand_tiles": ["1万"], "hand": [{"tile": "1万", "conf": 0.9, "box": [0, 0, 10, 10]}], "hand_conf": 0.9,
        "table": [
            {"tile": "白板", "zone": "上家", "zone_source": "meld", "zone_uncertain": False,
             "conf": 0.9, "box": [365, 337, 459, 436], "meld": True, "meld_id": 1, "first_t": 19.0},
            {"tile": "3万", "zone": "对家", "zone_source": "turn", "ev_turn": True,
             "conf": 0.9, "box": [700, 300, 800, 400], "first_t": 19.5},
        ],
        "table_by_zone": {"上家": ["白板"], "对家": ["3万"]},
        "melds": [{
            "id": 1, "player": "上家", "action": "peng", "tile": "白板",
            "tiles": ["白板", "白板", "白板"], "t": 19.0, "from_player": "我",
            "source": "meld_zone", "uncertain": False,
        }],
        "n_dets": 2, "frame_w": 1920, "frame_h": 1080,
    }
    view = build_glasses_view(
        doc, doc.effective_rules(), sess.analysis_at(20.0), [], 20.0, meta,
        auto_result=auto, owner_enabled=False,
    )
    assert view["owner_enabled"] is False
    assert len(view["melds"]) == 1
    meld = view["melds"][0]
    assert meld["action"] == "peng" and meld["tile"] == "白板"
    assert meld["player"] == "" and meld["from_player"] == ""
    assert meld["owner_hidden"] is True
    assert all(r["zone"] == "" and r["zone_source"] == "" for r in view["table_tiles"])
    for p in ("我", "下家", "对家", "上家"):
        assert view["rivers"][p]["auto"] == [] and view["rivers"][p]["ordered"] == []
    assert [x["tile"] for x in view["rivers"]["未归属"]["ordered"]] == ["3万"]
    assert all(o["discard_count"] == 0 for o in view["opponents"])
    assert view["pending"] == []
    assert not any("副露" in n and "上家" in n for n in view["notes"])


def test_owner_off_hides_meld_player_and_table_zone():
    """归属关闭（默认）：副露仍识别为碰/吃，但不显示是哪一家的；桌面牌行不带 zone，不落到任何玩家牌河。"""
    doc, sess = _session_with_rules("hainan_mahjong")
    meta = _meta("hainan_mahjong", "海南麻将", 136)
    auto = {
        "ok": True, "t": 20.0, "status": "running",
        "hand_tiles": ["1万"], "hand": [{"tile": "1万", "conf": 0.9, "box": [0, 0, 10, 10]}], "hand_conf": 0.9,
        "table": [
            {"tile": "白板", "zone": "上家", "zone_source": "meld", "zone_uncertain": False,
             "conf": 0.9, "box": [365, 337, 459, 436], "meld": True, "meld_id": 1, "first_t": 19.0},
            {"tile": "3万", "zone": "对家", "zone_source": "turn", "ev_turn": True,
             "conf": 0.9, "box": [700, 300, 800, 400], "first_t": 19.5},
        ],
        "table_by_zone": {"上家": ["白板"], "对家": ["3万"]},
        "melds": [{
            "id": 1, "player": "上家", "action": "peng", "tile": "白板",
            "tiles": ["白板", "白板", "白板"], "t": 19.0, "from_player": "我",
            "source": "meld_zone", "uncertain": False,
        }],
        "n_dets": 2, "frame_w": 1920, "frame_h": 1080,
    }
    view = build_glasses_view(
        doc, doc.effective_rules(), sess.analysis_at(20.0), [], 20.0, meta,
        auto_result=auto, owner_enabled=False,
    )
    assert view["owner_enabled"] is False
    assert len(view["melds"]) == 1
    meld = view["melds"][0]
    assert meld["action"] == "peng" and meld["tile"] == "白板"
    assert meld["player"] == "" and meld["from_player"] == ""
    assert meld["owner_hidden"] is True
    assert all(r["zone"] == "" and r["zone_source"] == "" for r in view["table_tiles"])
    for p in ("我", "下家", "对家", "上家"):
        assert view["rivers"][p]["auto"] == [] and view["rivers"][p]["ordered"] == []
    assert [x["tile"] for x in view["rivers"]["未归属"]["ordered"]] == ["3万"]
    assert all(o["discard_count"] == 0 for o in view["opponents"])
    assert view["pending"] == []
    assert not any("副露" in n and "上家" in n for n in view["notes"])


def test_pool_counter_meld_counts_actual_tracks_plus_claimed_discard():
    """R8-P13（C5 溯源 pool_over）：副露只有 2 个可见轨迹且未关联到被碰弃牌（from_track_id=None）时，
    牌池扣除按 2 张计，不按 action=peng 硬算 3 张；有 from_track_id 时才把被碰的那张补回计 1 张。"""
    doc, sess = _session_with_rules("hainan_mahjong")
    meta = _meta("hainan_mahjong", "海南麻将", 136)

    def run(track_ids, from_id):
        auto = {
            "ok": True, "t": 3.0, "status": "running",
            "hand_tiles": [], "hand": [], "hand_conf": 0.0,
            "table": [],   # 生产里 res["table"] 不含副露轨迹
            "table_tracks": [
                {"tile": "白板", "box": [100 + i * 120, 600, 180 + i * 120, 680], "track_id": tid, "meld": True}
                for i, tid in enumerate(track_ids)
            ],
            "table_history": [], "n_dets": 0, "frame_w": 1920, "frame_h": 1080,
            "melds": [{
                "id": 1, "action": "peng", "tile": "白板", "tiles": ["白板", "白板", "白板"],
                "track_ids": track_ids, "from_track_id": from_id,
            }],
        }
        view = build_glasses_view(
            doc, doc.effective_rules(), sess.analysis_at(3.0), [], 3.0, meta, auto_result=auto, owner_enabled=False,
        )
        rem = {c["tile"]: c["remaining"] for c in view["tile_counter"]}
        return 4 - rem["白板"]

    assert run([10, 11], None) == 2, "2 个可见轨迹的假碰不能虚增成 3 张"
    assert run([10, 11], 99) == 3, "有关联到被碰弃牌(from_track_id)时才补回那 1 张"
