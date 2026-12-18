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
        build_event_from_payload({"t": 1, "player": "我", "action": "draw", "tile": "1万"}, cfg)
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


def test_glasses_payload_shows_slightly_stale_auto_result(tmp_path):
    """播放时识别线程落后几秒仍展示最近一次结果（带滞后标记），而不是整块退回“等待识别”。"""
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


def test_learn_mode_correction_loop_applies_to_auto(tmp_path):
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
    """有顺序标记时：对手信息用标记出的牌河推演（危险牌/听牌风险/标签），不被自动桌面牌覆盖。"""
    doc, sess = _session_with_rules("hainan_mahjong")
    meta = _meta("hainan_mahjong", "海南麻将", 136)
    doc.add_event(Event(1.0, "下家", "discard", "9筒", confirmed=True))
    doc.add_event(Event(2.0, "对家", "discard", "红中", confirmed=True))
    auto = {
        "ok": True, "t": 3.0, "status": "running",
        "hand_tiles": ["1万"], "hand": [{"tile": "1万", "conf": 0.9, "box": [0, 0, 10, 10]}], "hand_conf": 0.9,
        "table": [{"tile": "白板", "zone": "上家", "conf": 0.6, "box": [0, 0, 10, 10]}],
        "table_by_zone": {"上家": ["白板"]}, "n_dets": 1, "frame_w": 1920, "frame_h": 1080,
    }
    view = build_glasses_view(
        doc, doc.effective_rules(), sess.analysis_at(3.0), [], 3.0, meta, auto_result=auto,
    )
    assert view["river_source"] == "marked"
    by_name = {o["name"]: o for o in view["opponents"]}
    assert set(by_name) == {"下家", "对家"}
    assert by_name["下家"]["visible_tiles"] == ["9筒"]
    assert by_name["下家"]["discard_count"] == 1
    assert by_name["下家"]["tenpai_hint"]
    assert by_name["下家"]["danger_tiles"]
    assert by_name["下家"]["tags"]
    assert view["state"]["discard_count"] == 2
    assert any("按记牌推演" in n for n in view["notes"])


def test_glasses_page_has_quick_record_bar_and_suggestions():
    html = render_glasses_page("sid1", _meta())
    for token in ('id="quick-bar"', 'id="qb-pad"', 'id="suggest-bar"', 'id="qb-undo"', "renderSuggestions"):
        assert token in html


def test_glasses_view_marked_mode_uses_river_inference():
    """有顺序标记时：对手信息用标记出的牌河推演（危险牌/听牌风险/标签），不被自动桌面牌覆盖。"""
    doc, sess = _session_with_rules("hainan_mahjong")
    meta = _meta("hainan_mahjong", "海南麻将", 136)
    doc.add_event(Event(1.0, "下家", "discard", "9筒", confirmed=True))
    doc.add_event(Event(2.0, "对家", "discard", "红中", confirmed=True))
    auto = {
        "ok": True, "t": 3.0, "status": "running",
        "hand_tiles": ["1万"], "hand": [{"tile": "1万", "conf": 0.9, "box": [0, 0, 10, 10]}], "hand_conf": 0.9,
        "table": [{"tile": "白板", "zone": "上家", "conf": 0.6, "box": [0, 0, 10, 10]}],
        "table_by_zone": {"上家": ["白板"]}, "n_dets": 1, "frame_w": 1920, "frame_h": 1080,
    }
    view = build_glasses_view(
        doc, doc.effective_rules(), sess.analysis_at(3.0), [], 3.0, meta, auto_result=auto,
    )
    assert view["river_source"] == "marked"
    by_name = {o["name"]: o for o in view["opponents"]}
    assert set(by_name) == {"下家", "对家"}
    assert by_name["下家"]["visible_tiles"] == ["9筒"]
    assert by_name["下家"]["discard_count"] == 1
    assert by_name["下家"]["tenpai_hint"]
    assert by_name["下家"]["danger_tiles"]
    assert by_name["下家"]["tags"]
    assert view["state"]["discard_count"] == 2
    assert any("按记牌推演" in n for n in view["notes"])


def test_glasses_page_has_quick_record_bar_and_suggestions():
    html = render_glasses_page("sid1", _meta())
    for token in ('id="quick-bar"', 'id="qb-pad"', 'id="suggest-bar"', 'id="qb-undo"', "renderSuggestions"):
        assert token in html
