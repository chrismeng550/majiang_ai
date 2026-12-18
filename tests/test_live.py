# -*- coding: utf-8 -*-
"""实时分析核心（模拟推演、四家出牌记录、启发式分析）与本地大屏服务测试。"""
import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from mahjong.events import Event
from mahjong.game_io import GameDocument
from mahjong.live import (
    DOC_MODE,
    SIM_EVENT_NOTE,
    SIM_MODE,
    LiveAnalysisSession,
    analyze_state,
    build_discard_records,
    build_replay_document,
    build_simulated_document,
    discard_records_csv_bytes,
    discard_records_json_bytes,
    generate_simulated_events,
)
from mahjong.live_page import render_live_page
from mahjong.live_server import LiveServer, shutdown_live_server

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def rules():
    from mahjong.rules import load_rules

    return load_rules(ROOT / "config" / "hainan_rules.json")


@pytest.fixture()
def sim_doc(rules):
    return build_simulated_document(rules, start_time=0.0, end_time=180.0, seed=20261217)


def _make_tiny_video(path: Path, frames: int = 90, fps: float = 15.0, size=(320, 180)) -> Path:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        pytest.skip("当前 OpenCV 无法写入测试视频")
    width, height = size
    for i in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :] = ((i * 5) % 255, 90, 150)
        cv2.putText(frame, str(i), (16, height // 2 + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    return path


# ---------------------------------------------------------------------------
# 模拟推演牌局
# ---------------------------------------------------------------------------

def test_simulated_events_cover_segment_and_conserve_tiles(rules):
    events = generate_simulated_events(rules, start_time=0.0, end_time=180.0, seed=12345)
    assert len(events) >= 30
    timestamps = [e.timestamp for e in events]
    assert timestamps == sorted(timestamps)
    assert len(set(timestamps)) == len(timestamps)
    assert min(timestamps) >= 0.0 and max(timestamps) <= 180.0
    # 时间轴铺满片段：第一条在开头附近，最后一条在后半段
    assert timestamps[0] < 5.0
    assert timestamps[-1] > 150.0
    assert {e.action for e in events} >= {"draw", "discard"}
    for event in events:
        assert event.confirmed is True
        assert event.note == SIM_EVENT_NOTE
        assert event.source == "imported"

    doc = build_simulated_document(rules, 0.0, 180.0, seed=12345)
    diag = doc.diagnostics()
    state = diag["state"]
    assert diag["conservation"]["ok"] is True
    assert not diag["errors"]
    assert len(state.applied_event_ids) == len(doc.events)
    assert state.skipped_events == []
    assert state.wall_remaining < 136
    # 四家都有出牌
    assert all(len(state.discards[p]) >= 5 for p in state.players)


def test_simulated_feed_is_deterministic_and_segment_scoped(rules):
    first = generate_simulated_events(rules, 10.0, 40.0, seed=99)
    second = generate_simulated_events(rules, 10.0, 40.0, seed=99)
    assert [(e.timestamp, e.player, e.action, e.tile) for e in first] == [
        (e.timestamp, e.player, e.action, e.tile) for e in second
    ]
    assert all(10.0 <= e.timestamp <= 40.0 for e in first)
    other = generate_simulated_events(rules, 10.0, 40.0, seed=100)
    assert [(e.player, e.action, e.tile) for e in other] != [
        (e.player, e.action, e.tile) for e in first
    ]
    with pytest.raises(ValueError):
        generate_simulated_events(rules, start_time=10, end_time=5)
    with pytest.raises(ValueError):
        generate_simulated_events(rules, start_time=-1, end_time=5)


def test_build_replay_document_modes(rules, sim_doc):
    sim_result, sim_mode = build_replay_document(sim_doc, 0.0, 60.0, mode=SIM_MODE, seed=7)
    assert sim_mode == SIM_MODE
    assert sim_result is not sim_doc
    assert sim_result.metadata.get("synthetic") is True
    assert all(0.0 <= e.timestamp <= 60.0 for e in sim_result.events)

    doc_result, doc_mode = build_replay_document(sim_doc, 0.0, 60.0, mode=DOC_MODE)
    assert doc_mode == DOC_MODE
    assert doc_result is sim_doc
    with pytest.raises(ValueError):
        build_replay_document(sim_doc, 0.0, 60.0, mode="unknown")


# ---------------------------------------------------------------------------
# 实时分析与出牌记录
# ---------------------------------------------------------------------------

def test_analysis_is_time_sliced_and_records_each_player(sim_doc):
    session = LiveAnalysisSession(sim_doc, 0.0, 180.0, mode=SIM_MODE, video_name="麻将素材1.mp4")
    early = session.analysis_at(2.0)
    late = session.analysis_at(90.0)
    assert early["events_visible"] < late["events_visible"]
    assert early["future_hidden"] > late["future_hidden"]
    assert len(early["records"]) <= len(late["records"])
    assert early["is_simulated"] is True
    assert early["video_name"] == "麻将素材1.mp4"
    assert early["analysis_notes"][0].startswith("演示模式")
    assert any("不是真实视频识牌结果" in note for note in early["analysis_notes"])

    players = late["state"]["players"]
    assert [p["name"] for p in players] == ["我", "下家", "对家", "上家"]
    river_total = sum(p["discard_count"] for p in players)
    # state.discard_count 统计历史全部出牌（含被鸣走的），牌河总数不超过它
    assert 0 < river_total <= late["state"]["discard_count"]
    for info in players:
        assert len(info["discards"]) == info["discard_count"]
        assert info["hand_count"] >= 0
        assert len(info["tags"]) >= 1
        assert info["tenpai_hint"] in ("低", "中", "高")
        if info["is_observer"]:
            assert info["danger_tiles"] == []
        else:
            assert 0 < len(info["danger_tiles"]) <= 3
            assert all(tile not in info["river_text"].split() for tile in info["danger_tiles"])

    # 记录只包含公开动作，不含摸牌
    assert late["records"]
    assert all(r["action"] != "draw" for r in late["records"])
    assert all(r["action"] in ("discard", "chi", "peng", "ming_gang", "an_gang", "bu_gang", "gang", "flower", "hu", "zimo", "dianpao") for r in late["records"])
    latest = late["latest_event"]
    assert latest is not None and latest["text"]
    # 缓存命中：同一时刻重复查询返回同一对象
    assert session.analysis_at(90.0) is late
    # 越界时间被夹到片段范围
    assert session.analysis_at(-10)["time"] == 0.0
    assert session.analysis_at(9999)["time"] == 180.0


def test_analysis_document_mode_uses_manual_events(rules):
    doc = GameDocument.create_new(rules)
    doc.add_event(Event(1.0, "我", "discard", "1万", confirmed=True))
    doc.add_event(Event(2.5, "下家", "peng", "1万", tiles=["1万", "1万", "1万"], from_player="我", confirmed=True))
    doc.add_event(Event(4.0, "下家", "discard", "9条", confirmed=True))
    doc.add_event(Event(9.0, "对家", "discard", "红中", confirmed=True))
    session = LiveAnalysisSession(doc, 0.0, 20.0, mode=DOC_MODE, video_name="manual.mp4")
    at_four = session.analysis_at(4.0)
    assert at_four["is_simulated"] is False
    assert not any("演示模式" in note for note in at_four["analysis_notes"])
    # 历史出牌 2 次（我 1万、下家 9条），其中 1万 被碰走后从牌河移除
    assert at_four["state"]["discard_count"] == 2
    by_name = {p["name"]: p for p in at_four["state"]["players"]}
    assert by_name["我"]["discard_count"] == 0  # 1万 被碰走，从牌河移除
    assert by_name["下家"]["discard_count"] == 1
    assert by_name["下家"]["melds"][0]["label"] == "碰"
    assert by_name["下家"]["river_text"] == "9条"
    # 未来事件（9.0s 对家出牌）必须隐藏
    assert at_four["future_hidden"] == 1
    assert all(r["timestamp"] <= 4.0 for r in at_four["records"])
    # 推进到 9 秒后才可见
    at_nine = session.analysis_at(9.0)
    assert at_nine["state"]["players"][2]["river_text"] == "红中"
    assert at_nine["future_hidden"] == 0


def test_analysis_state_helper_is_json_serializable(sim_doc):
    from mahjong.replay import ReplaySession

    session = LiveAnalysisSession(sim_doc, 0.0, 180.0, mode=SIM_MODE)
    data = session.analysis_at(45.0)
    json.dumps(data, ensure_ascii=False)
    replay = ReplaySession(sim_doc, 0.0, 180.0, current_time=45.0)
    state = replay.state_at_current()
    rebuilt = analyze_state(
        state, replay.events_up_to(), sim_doc.effective_rules(), 45.0,
        is_simulated=True, future_hidden=0,
    )
    assert rebuilt["state"]["wall_remaining"] == data["state"]["wall_remaining"]
    assert rebuilt["state"]["discard_count"] == data["state"]["discard_count"]


def test_discard_records_and_exports(sim_doc):
    rows = build_discard_records(sim_doc, 0.0, 180.0)
    assert len(rows) >= 20
    assert all(row["action"] != "draw" for row in rows)
    assert all(row["is_simulated"] for row in rows)
    assert {"timestamp", "player", "action_label", "tile", "tiles"} <= set(rows[0])
    subset = build_discard_records(sim_doc, 0.0, 20.0)
    assert all(row["timestamp"] <= 20.0 for row in subset)
    assert len(subset) < len(rows)
    with_draws = build_discard_records(sim_doc, 0.0, 20.0, include_draws=True)
    assert len(with_draws) > len(subset)

    csv_bytes = discard_records_csv_bytes(rows)
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    text = csv_bytes.decode("utf-8-sig")
    assert text.splitlines()[0].startswith("时间(s),玩家,动作")
    assert "是" in text
    json_bytes = discard_records_json_bytes(rows)
    parsed = json.loads(json_bytes.decode("utf-8"))
    assert len(parsed) == len(rows)


# ---------------------------------------------------------------------------
# 页面与本地服务
# ---------------------------------------------------------------------------

def test_live_page_renders_meta_and_controls():
    html = render_live_page(
        "abc123",
        {
            "session_id": "abc123",
            "video_name": "测试<视频>.mp4",
            "start_time": 0.0,
            "end_time": 180.0,
            "mode": "simulated",
            "is_simulated": True,
        },
    )
    assert "实时分析大屏" in html
    assert 'var SID = "abc123"' in html
    assert "/api/analysis/" in html
    assert "/stream/" in html
    assert "/export/" in html
    assert "导出出牌 CSV" in html
    assert "四家出牌" not in html or "players" in html
    assert "__SID__" not in html and "__META__" not in html
    assert "测试<视频>.mp4" in html


def test_live_server_endpoints_and_stream(tmp_path, rules):
    video = _make_tiny_video(tmp_path / "tiny.mp4", frames=90, fps=15.0)
    doc = build_simulated_document(rules, 0.0, 6.0, seed=7)
    server = LiveServer("127.0.0.1", 0)
    try:
        session_id = server.register_session(video, doc, 0.0, 6.0, mode=SIM_MODE, video_name="tiny.mp4")
        base = server.base_url

        def fetch(path, limit=None, timeout=10):
            with urllib.request.urlopen(base + path, timeout=timeout) as response:
                body = response.read(limit) if limit else response.read()
                return response.status, dict(response.headers), body

        status, _, body = fetch("/health")
        assert status == 200 and body.strip() == b"ok"

        status, _, body = fetch(f"/api/session/{session_id}")
        meta = json.loads(body.decode("utf-8"))
        assert meta["video_name"] == "tiny.mp4"
        assert meta["is_simulated"] is True
        assert meta["start_time"] == 0.0 and meta["end_time"] == 6.0

        status, _, body = fetch(f"/api/analysis/{session_id}?t=3.0")
        analysis = json.loads(body.decode("utf-8"))
        assert status == 200
        assert analysis["session_id"] == session_id
        assert analysis["is_simulated"] is True
        assert analysis["time"] == 3.0
        assert len(analysis["state"]["players"]) == 4
        assert analysis["records"]
        assert analysis["analysis_notes"]

        status, headers, body = fetch(f"/frame/{session_id}?t=1.0")
        assert status == 200
        assert headers.get("Content-Type") == "image/jpeg"
        assert body[:2] == b"\xff\xd8"

        status, headers, body = fetch(f"/live/{session_id}")
        html = body.decode("utf-8")
        assert status == 200
        assert "实时分析大屏" in html
        assert session_id in html

        # MJPEG 流：读第一段数据即可验证 multipart 边界与 JPEG 帧
        response = urllib.request.urlopen(base + f"/stream/{session_id}?start=0&speed=2", timeout=10)
        try:
            assert response.headers.get("Content-Type", "").startswith("multipart/x-mixed-replace")
            chunk = response.read(20000)
            assert b"--frame" in chunk
            assert b"Content-Type: image/jpeg" in chunk
            assert b"\xff\xd8" in chunk
        finally:
            response.close()

        status, headers, body = fetch(f"/export/{session_id}.csv")
        assert status == 200
        assert body.startswith(b"\xef\xbb\xbf")
        assert "时间(s),玩家,动作" in body.decode("utf-8-sig")
        assert "attachment" in headers.get("Content-Disposition", "")

        # MJPEG 已经取过帧后，再取单帧快照应快速返回，不能挤在推流线程里等待（否则画面会从视频卡住）
        import time as _time
        t0 = _time.monotonic()
        status, _, body = fetch(f"/frame/{session_id}?t=2.0")
        elapsed = _time.monotonic() - t0
        assert status == 200 and body[:2] == b"\xff\xd8"
        assert elapsed < 3.0, f"单帧快照等待了 {elapsed:.1f}s，可能被推流占住了读取锁"

        status, _, body = fetch(f"/export/{session_id}.json")
        payload = json.loads(body.decode("utf-8"))
        assert payload["meta"]["session_id"] == session_id
        assert len(payload["records"]) >= 1

        # 不存在的会话返回 404
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            fetch("/api/analysis/not-exist?t=1.0")
        assert excinfo.value.code == 404
    finally:
        server.stop()


def test_auto_worker_chases_latest_target_and_ignores_stale_results(tmp_path, rules):
    """拖动进度条后，识别线程应追到最新目标；已写入的更新结果不能被更早的结果覆盖。"""
    import threading
    import time as _time
    from mahjong.live import build_simulated_document
    from mahjong.live_server import LiveSessionRecord, _auto_worker

    video = _make_tiny_video(tmp_path / "chase.mp4", frames=120, fps=10.0, size=(160, 120))
    doc = build_simulated_document(rules, 0.0, 12.0, seed=3)
    results: list[float] = []

    class _FakeEngine:
        available = True

        def warmup(self):
            return True

        def analyze_frame(self, frame, rules_, fast=False):
            results.append(float(frame[0, 0, 0]))
            return {"hand": [], "hand_tiles": [], "hand_conf": 0.0, "table": [], "table_by_zone": {}, "n_dets": 0}

    record = LiveSessionRecord(
        session_id="chase01",
        video_path=str(video),
        start_time=0.0,
        end_time=12.0,
        doc=doc,
        mode=SIM_MODE,
        video_name="chase.mp4",
        analysis=None,  # type: ignore[arg-type]
        auto_enabled=True,
        auto_status="warming",
        target_t=1.0,
    )
    # 先放一个 t=9.0 的“更新”结果：被拖走的旧目标（1.0 秒附近）即使算完也不能覆盖它
    record.auto_result = {"ok": True, "t": 9.0, "hand_tiles": ["一筒"], "hand": [], "table": [], "table_by_zone": {}}

    import mahjong.vision_auto as vision_auto

    orig_get_engine = vision_auto.get_vision_engine
    vision_auto.get_vision_engine = lambda: _FakeEngine()  # type: ignore[assignment]
    try:
        worker = threading.Thread(target=_auto_worker, args=(record,), daemon=True)
        worker.start()
        _time.sleep(0.1)
        record.target_t = 4.2  # 模拟拖动进度条
        _time.sleep(1.2)
        record.auto_stop.set()
        worker.join(timeout=3.0)
    finally:
        vision_auto.get_vision_engine = orig_get_engine  # type: ignore[assignment]

    # 追到的是拖动后的目标（t≈4.x），而不是仍停在 1.0 秒
    assert results, "自动识别线程没有执行推理"
    assert max(results) >= 3.9, results
    # 写入保护：已有的 t=9.0 结果没有被旧目标结果覆盖
    assert record.auto_result is not None and float(record.auto_result["t"]) >= 9.0


def test_live_server_document_mode_and_index(tmp_path, rules):
    video = _make_tiny_video(tmp_path / "tiny2.mp4", frames=60, fps=10.0)
    doc = GameDocument.create_new(rules)
    doc.add_event(Event(1.0, "我", "discard", "3万", confirmed=True))
    doc.add_event(Event(2.0, "下家", "discard", "红中", confirmed=True))
    server = LiveServer("127.0.0.1", 0)
    try:
        session_id = server.register_session(video, doc, 0.0, 5.0, mode=DOC_MODE, video_name="tiny2.mp4")
        base = server.base_url
        with urllib.request.urlopen(base + f"/api/analysis/{session_id}?t=1.5", timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
        assert data["is_simulated"] is False
        assert data["records"][0]["tile"] == "3万"
        assert data["state"]["players"][0]["river_text"] == "3万"
        with urllib.request.urlopen(base + "/", timeout=10) as response:
            index_html = response.read().decode("utf-8")
        assert "实时分析大屏" in index_html
        assert session_id in index_html
        server.unregister_session(session_id)
        assert server.get_session(session_id) is None
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# 常开解码器
# ---------------------------------------------------------------------------

def test_video_frame_reader_seek_and_sequential(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from mahjong.video import VideoFrameReader

    video = _make_tiny_video(tmp_path / "reader.mp4", frames=30, fps=10.0, size=(160, 120))
    reader = VideoFrameReader(video)
    try:
        assert reader.is_open()
        frame = reader.read_at(1.0)
        assert frame.shape[:2] == (120, 160)
        frame2 = reader.read_at(2.0)
        assert frame2.shape[:2] == (120, 160)
        next_frame = reader.read_next()
        assert next_frame is not None and next_frame.shape[:2] == (120, 160)
        with pytest.raises(ValueError):
            reader.read_at(-1)
    finally:
        reader.close()
    assert not reader.is_open()
    with pytest.raises(RuntimeError):
        reader.read_at(0.0)


def test_shutdown_live_server_singleton_is_safe():
    # 未启动时关闭应安全无副作用
    shutdown_live_server()
    shutdown_live_server()
