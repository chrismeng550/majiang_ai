# -*- coding: utf-8 -*-
"""Streamlit 工作台冒烟测试（需要安装 streamlit，否则自动跳过）。"""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(ROOT / "app.py")


def _button(at, label):
    matches = [b for b in at.button if b.label == label]
    assert matches, f"未找到按钮：{label}"
    return matches[0]


def test_app_starts_without_exception():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception
    assert any("Mahjong AI" in t.value for t in at.title)
    assert len(at.tabs) == 5
    assert any("实时模拟" in tab.label for tab in at.tabs)


def test_app_load_demo_and_run_baseline():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    [b for b in at.sidebar.button if b.label == "载入合成示例牌局"][0].click()
    at.run()
    assert not at.exception
    doc = at.session_state["doc"]
    assert doc.game_id == "demo_game_001"
    assert len(doc.events) == 60
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["已应用事件"] == "60 / 60"
    assert metrics["牌墙剩余"] == "55"
    assert metrics["守恒校验"] == "通过"
    assert metrics["牌局状态"] == "已结束"

    _button(at, "运行概率基线").click()
    at.run()
    assert not at.exception
    prediction = at.session_state["prediction"]
    assert prediction is not None
    assert prediction.method == "uniform_monte_carlo_baseline"
    assert prediction.calibrated is False
    assert prediction.wall_remaining == 55
    assert not at.error


def test_app_add_event_then_undo():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    at.number_input(key="ev_timestamp").set_value(3.5)
    at.selectbox(key="ev_player").select("下家")
    at.selectbox(key="ev_action").select("discard")
    at.selectbox(key="ev_tile").select("1万")
    at.text_input(key="ev_note").set_value("界面测试事件")
    _button(at, "校验并添加事件").click()
    at.run()
    assert not at.exception
    doc = at.session_state["doc"]
    assert len(doc.events) == 1
    event = doc.events[0]
    assert event.timestamp == 3.5
    assert event.player == "下家"
    assert event.action == "discard"
    assert event.tile == "1万"
    assert event.note == "界面测试事件"
    assert event.confirmed is True

    _button(at, "撤销最近录入").click()
    at.run()
    assert not at.exception
    assert len(at.session_state["doc"].events) == 0


def test_app_add_unconfirmed_event_not_in_state():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    at.number_input(key="ev_timestamp").set_value(1.0)
    at.selectbox(key="ev_player").select("对家")
    at.selectbox(key="ev_action").select("discard")
    at.selectbox(key="ev_tile").select("9筒")
    at.checkbox(key="ev_confirmed").uncheck()
    _button(at, "校验并添加事件").click()
    at.run()
    assert not at.exception
    doc = at.session_state["doc"]
    assert len(doc.events) == 1
    assert doc.events[0].confirmed is False
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["已应用事件"] == "0 / 1"
    assert metrics["守恒校验"] == "通过"


def test_app_correct_event_and_log():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    [b for b in at.sidebar.button if b.label == "载入合成示例牌局"][0].click()
    at.run()
    doc = at.session_state["doc"]
    event = doc.events[0]
    at.selectbox(key=f"edit_tile_{event.event_id}").select("西风")
    at.text_input(key=f"edit_reason_{event.event_id}").set_value("画面看错，应为西风")
    _button(at, "保存纠错").click()
    at.run()
    assert not at.exception
    assert len(doc.corrections) == 1
    record = doc.corrections[0]
    assert record["before"]["tile"] == "东风"
    assert record["after"]["tile"] == "西风"
    assert record["reason"] == "画面看错，应为西风"
    assert doc.events[0].tile == "西风"
    assert any("已纠错并记入纠错日志" in s.value for s in at.success)


def test_app_realtime_simulation_with_tiny_video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    uploads = ROOT / "data" / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    video_name = "_pytest_realtime_tmp.mp4"
    video_path = uploads / video_name
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    if not writer.isOpened():
        pytest.skip("当前 OpenCV 无法写入测试视频")
    for i in range(30):
        frame = np.full((120, 160, 3), (i * 8) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    try:
        at = AppTest.from_file(APP_PATH, default_timeout=90)
        at.run()
        [b for b in at.sidebar.button if b.label == "载入合成示例牌局"][0].click()
        at.run()
        assert not at.exception
        # 选择测试视频（列表按文件名排序，可能不是第一个）
        at.selectbox(key="rt_video_name").select(video_name)
        at.run()
        assert not at.exception
        # 设置片段 0~10 秒并开始
        start_inputs = [w for w in at.number_input if w.label == "起始时间（秒）"]
        len_inputs = [w for w in at.number_input if w.label == "片段长度（秒）"]
        start_inputs[0].set_value(0.0)
        len_inputs[0].set_value(10.0)
        _button(at, "开始实时模拟").click()
        at.run()
        assert not at.exception
        replay = at.session_state["replay"]
        assert replay is not None
        # 测试视频只有 3 秒，片段终点会被夹到视频结尾
        assert replay.start_time == 0.0 and replay.end_time == 3.0
        assert replay.current_time == 0.0
        # 步进 1 秒
        _button(at, "前进 1s").click()
        at.run()
        assert not at.exception
        assert replay.current_time == 1.0
        # 把当前时间带入事件录入
        _button(at, "把当前时间带入事件录入").click()
        at.run()
        assert not at.exception
        assert at.number_input(key="ev_timestamp").value == 1.0
        # 对当前时点运行概率基线
        _button(at, "对当前时点运行概率基线").click()
        at.run()
        assert not at.exception
        rt_pred = at.session_state.get("rt_prediction")
        assert rt_pred is not None
        assert rt_pred[1].calibrated is False
        assert not at.error
    finally:
        if video_path.exists():
            try:
                video_path.unlink()
            except OSError:
                # 某些沙箱环境会拦截/拒绝删除回收站操作；测试临时视频在 data/uploads 下（已 gitignore），
                # 不影响其他测试（它们按文件名精确选择视频）
                pass
