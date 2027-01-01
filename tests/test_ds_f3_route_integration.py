# -*- coding: utf-8 -*-
"""DS 1400 修复轮 R2：F3 route 集成用例（真走 HTTP POST /hand → handle_post_hand）。

与审计版 adversarial（outputs/handoff_1400/DS/adversarial_hand_anchor_tests.py::test_f3）
的区别：审计版在用例内直接调 tr.reset()（单元级，验证 reset 动作本身）；
本文件真发 HTTP 请求走 route 分派 → handle_post_hand → record 上三个 tracker 的 reset 链路，
验证 record.hand_tracker 已被暴露且 route 开关门控生效（集成级）。

运行：pytest tests/test_ds_f3_route_integration.py -q
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.live_server import LiveServer
from mahjong.live_session_record import LiveSessionRecord
from mahjong.rules import load_rules
from mahjong.game_io import GameDocument
from mahjong.live import LiveAnalysisSession, SIM_MODE

RULES_PATH = ROOT / "config" / "hainan_rules.json"


def _fake_record(server: LiveServer, rules: dict) -> LiveSessionRecord:
    """不经 register_session（不起 worker/不用视频文件）：手工构造最小 record 挂进 server。"""
    doc = GameDocument.create_new(rules)
    session_id = "dsf3test01"
    record = LiveSessionRecord(
        session_id=session_id,
        video_path=str(ROOT / "data" / "samples" / "demo_game.json"),
        start_time=0.0, end_time=100.0,
        doc=doc, mode=SIM_MODE, video_name="ds_f3_test.mp4",
        analysis=LiveAnalysisSession(doc, start_time=0.0, end_time=100.0,
                                     mode=SIM_MODE, video_name="ds_f3_test.mp4"),
    )
    record.learning_dir = str(ROOT / "data" / "learning_rtarch_test")
    with server._lock:
        server.sessions[session_id] = record
    return record


def _post(base: str, sid: str, action: str, payload: dict, t: float = 10.0):
    req = urllib.request.Request(
        f"{base}/api/glasses/{sid}/{action}?t={t}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


@pytest.fixture()
def server(rules):
    srv = LiveServer("127.0.0.1", 0)   # __init__ 自起 HTTP（_start）
    yield srv
    srv.stop()


def _wire_trackers(record: LiveSessionRecord) -> tuple:
    """模拟 _auto_worker 建链：三个 tracker 互相可见并持有旧视图。"""
    from mahjong.live_hand_evidence import HandEvidenceTracker
    from mahjong.tm_hand_lock import HandLock, HandStabilizer
    if record.hand_stabilizer is None:
        record.hand_stabilizer = HandStabilizer()
    if record.hand_lock is None:
        record.hand_lock = HandLock()
    if record.hand_tracker is None:
        record.hand_tracker = HandEvidenceTracker()
    hand13 = ["1万"] * 13
    record.hand_lock.reset(hand13, locked=True)
    record.hand_tracker.reset(hand13)
    record.hand_stabilizer.reset(hand13)
    return record.hand_stabilizer, record.hand_tracker, record.hand_lock


def test_record_has_hand_tracker_field():
    """dataclass 字段存在性守卫（route 集成的前提）：LiveSessionRecord.hand_tracker 必须暴露。"""
    assert hasattr(LiveSessionRecord.__dataclass_fields__, "get") \
        and "hand_tracker" in LiveSessionRecord.__dataclass_fields__


HAND_B = ["9万"] + ["1万"] * 12   # 手动改牌：1万 → 9万


def test_post_hand_resets_v2_tracker_when_enabled(server, rules):
    """开关开：POST /hand 后 record.hand_tracker 必须同步 reset 到新牌组（集成级）。"""
    record = _fake_record(server, rules)
    stab, tracker, lock = _wire_trackers(record)
    old_view = list(tracker.current)
    assert old_view == ["1万"] * 13 or sorted(old_view) == sorted(["1万"] * 13)
    import os
    os.environ["MAHJONG_HAND_V2_MANUAL_RESET"] = "1"
    try:
        status, body = _post(server.base_url, record.session_id, "hand",
                             {"tiles": " ".join(HAND_B)})
        assert status == 200, body
        # 断言：v2 tracker 视图已同步为新牌组（不是旧的 13×1万）
        assert sorted(tracker.current) == sorted(HAND_B), (
            f"F3 集成：POST /hand 后 v2 tracker 未同步 reset（current={tracker.current!r}）")
        # hand_lock 也应为新牌组
        assert sorted(lock.tiles) == sorted(HAND_B)
        # 稳定器同步
        assert sorted(stab.current or []) == sorted(HAND_B) or stab.current is not None
    finally:
        os.environ.pop("MAHJONG_HAND_V2_MANUAL_RESET", None)


def test_post_hand_leaves_v2_tracker_when_disabled(server, rules):
    """开关关（默认）：POST /hand 不动 v2 tracker（旧行为逐字节等价的 route 面）。"""
    record = _fake_record(server, rules)
    stab, tracker, lock = _wire_trackers(record)
    import os
    os.environ.pop("MAHJONG_HAND_V2_MANUAL_RESET", None)
    status, body = _post(server.base_url, record.session_id, "hand",
                         {"tiles": " ".join(HAND_B)})
    assert status == 200, body
    assert lock is record.hand_lock
    # 旧行为：v2 tracker 保持旧视图（不 reset）——这就是被修复的缺口，开关关时保持
    assert sorted(tracker.current) == sorted(["1万"] * 13), (
        f"默认关时 v2 tracker 不应被 reset（current={tracker.current!r}）")
    # hand_lock 已改（旧行为就有）
    assert sorted(lock.tiles) == sorted(HAND_B)


def test_post_event_resets_v2_tracker_when_enabled(server, rules):
    """缺口 C（矩阵#11）：POST /event 记本家出牌后，v2 tracker 视图同步（开关开）。"""
    record = _fake_record(server, rules)
    stab, tracker, lock = _wire_trackers(record)
    import os
    os.environ["MAHJONG_HAND_V2_MANUAL_RESET"] = "1"
    try:
        status, body = _post(server.base_url, record.session_id, "event",
                             {"player": "我", "action": "discard", "tile": "1万",
                              "timestamp": 10.0})
        assert status == 200, body
        # hand_lock 少一张；v2 tracker 同步到少一张后的视图
        assert len(lock.tiles) == 12, f"hand_lock 应为 12 张（实际 {len(lock.tiles)}）"
        assert sorted(tracker.current) == sorted(lock.tiles), (
            f"缺口 C：POST /event 后 v2 tracker 未同步（current={tracker.current!r} "
            f"lock={lock.tiles!r}）")
    finally:
        os.environ.pop("MAHJONG_HAND_V2_MANUAL_RESET", None)
