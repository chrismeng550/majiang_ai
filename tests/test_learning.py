# -*- coding: utf-8 -*-
"""用户纠正与自我学习测试：纠正记忆、样本学习、动作标记与跨会话记住。"""
import json
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from mahjong import learning
from mahjong.glasses import build_event_from_payload, load_ruleset_config
from mahjong.live_server import LiveServer


def _make_tiny_video(path: Path, frames: int = 40, fps: float = 10.0, size=(320, 180)) -> Path:
    cv2 = pytest.importorskip("cv2")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        pytest.skip("当前 OpenCV 无法写入测试视频")
    for _ in range(frames):
        writer.write(np.full((size[1], size[0], 3), (40, 110, 60), dtype=np.uint8))
    writer.release()
    return path


def _make_tile(glyph: str = "N", size=(60, 100), bg: int = 235, fg=(20, 20, 200)):
    cv2 = pytest.importorskip("cv2")
    img = np.full((size[1], size[0], 3), 40, dtype=np.uint8)
    cv2.rectangle(img, (5, 5), (size[0] - 5, size[1] - 5), (bg, bg, bg), -1)
    cv2.putText(img, glyph, (12, size[1] - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.8, fg, 4)
    return img


def _put_tile(frame, tile, x: int, y: int) -> None:
    h, w = tile.shape[:2]
    frame[y:y + h, x:x + w] = tile


# ---------------------------------------------------------------------------
# 纠正记忆
# ---------------------------------------------------------------------------

def test_video_key_stable_for_same_file(tmp_path):
    v1 = tmp_path / "a.mp4"
    v1.write_bytes(b"x" * 100)
    v2 = tmp_path / "b.mp4"
    v2.write_bytes(b"x" * 100)
    assert learning.video_key(v1) == learning.video_key(v1)
    assert learning.video_key(v1) != learning.video_key(v2)


def test_hand_correction_applied_within_window_and_saved_as_samples(tmp_path):
    pytest.importorskip("cv2")
    rules = load_ruleset_config("hainan_mahjong")
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 100)
    frame = np.full((400, 600, 3), 30, dtype=np.uint8)
    frame[100:200, 40:100] = _make_tile("A")
    frame[100:200, 140:200] = _make_tile("B", fg=(20, 140, 20))
    boxes = [[40, 100, 100, 200], [140, 100, 200, 200]]
    saved = learning.record_hand_correction(
        video, 50.0, ["1万", "2万"], ["1万", "5万"], frame=frame, boxes=boxes,
        learning_dir=tmp_path / "learning",
    )
    assert saved["saved"] == 1 and saved["samples"] == 1
    summary = learning.learning_summary(video, learning_dir=tmp_path / "learning")
    assert summary["corrections"] == 1 and summary["samples"] == 1

    auto = {
        "ok": True, "t": 50.5,
        "hand": [{"tile": "1万", "conf": 0.9, "box": boxes[0]},
                 {"tile": "2万", "conf": 0.8, "box": boxes[1]}],
        "hand_tiles": ["1万", "2万"], "hand_conf": 0.85,
        "table": [], "table_by_zone": {}, "n_dets": 2,
    }
    out, info = learning.apply_corrections_to_auto(
        video, 50.5, auto, rules, learning_dir=tmp_path / "learning",
    )
    assert info["hand"] is True
    assert out["hand_tiles"] == ["1万", "5万"]
    assert out["hand"][1]["corrected"] is True
    assert auto["hand_tiles"] == ["1万", "2万"]  # 不修改入参

    # 时间窗之外不应用
    auto_far = dict(auto)
    auto_far["t"] = 80.0
    out_far, info_far = learning.apply_corrections_to_auto(
        video, 80.0, auto_far, rules, learning_dir=tmp_path / "learning",
    )
    assert info_far["applied"] == 0
    assert out_far["hand_tiles"] == ["1万", "2万"]


def test_table_correction_rename_zone_hide_and_append(tmp_path):
    pytest.importorskip("cv2")
    rules = load_ruleset_config("hainan_mahjong")
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 100)
    frame = np.full((400, 600, 3), 30, dtype=np.uint8)
    _put_tile(frame, _make_tile("N"), 50, 50)
    _put_tile(frame, _make_tile("X", fg=(120, 20, 20)), 220, 50)

    res = learning.record_table_correction(
        video, 90.0,
        [
            {"box": [50, 50, 110, 150], "predicted": "南风", "prev_zone": "对家",
             "tile": "北风", "zone": "上家"},
            {"box": [220, 50, 280, 150], "predicted": "红中", "prev_zone": "下家",
             "tile": "红中", "zone": "下家", "delete": True},
        ],
        frame=frame, learning_dir=tmp_path / "learning",
    )
    # 改牌名存一张正样本；忽略误检也存一张（负样本：以后长得像的检测自动忽略）
    assert res["saved"] == 2 and res["samples"] == 2

    auto = {
        "ok": True, "t": 90.0,
        "hand": [], "hand_tiles": [],
        "table": [
            {"tile": "南风", "zone": "对家", "conf": 0.8, "box": [50, 50, 110, 150]},
            {"tile": "红中", "zone": "下家", "conf": 0.7, "box": [220, 50, 280, 150]},
        ],
        "table_by_zone": {"对家": ["南风"], "下家": ["红中"]}, "n_dets": 2,
    }
    out, info = learning.apply_corrections_to_auto(
        video, 90.0, auto, rules, learning_dir=tmp_path / "learning",
    )
    assert info["table"] == 2
    assert len(out["table"]) == 1
    assert out["table"][0]["tile"] == "北风"
    assert out["table"][0]["zone"] == "上家"
    assert out["table"][0]["corrected"] is True
    assert out["table_by_zone"] == {"上家": ["北风"]}

    # 当前帧该位置没有检测到牌时，不再凭历史纠正补出“幽灵牌”（牌桌上没牌就不显示旧数据）
    auto_missing = {
        "ok": True, "t": 91.0, "hand": [], "hand_tiles": [],
        "table": [{"tile": "南风", "zone": "对家", "conf": 0.5, "box": [400, 200, 460, 300]}],
        "table_by_zone": {"对家": ["南风"]}, "n_dets": 1,
    }
    out2, info2 = learning.apply_corrections_to_auto(
        video, 91.0, auto_missing, rules, learning_dir=tmp_path / "learning",
    )
    assert not any(r.get("user_added") for r in out2["table"])
    assert not any(r["tile"] == "北风" for r in out2["table"])


# ---------------------------------------------------------------------------
# 样本学习
# ---------------------------------------------------------------------------

def test_exemplar_override_corrects_similar_tile_but_not_other_tile(tmp_path):
    cv2 = pytest.importorskip("cv2")
    rules = load_ruleset_config("hainan_mahjong")
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 100)
    ldir = tmp_path / "learning"
    north = _make_tile("N")
    frame1 = np.full((500, 700, 3), 30, dtype=np.uint8)
    _put_tile(frame1, north, 60, 60)
    learning.record_table_correction(
        video, 90.0,
        [{"box": [60, 60, 120, 160], "predicted": "南风", "prev_zone": "对家",
          "tile": "北风", "zone": "上家"}],
        frame=frame1, learning_dir=ldir,
    )
    learner = learning.TileLearner(ldir)
    assert learner.count() == 1 and learner.count("table") == 1

    # 后续帧：同样的北风牌面出现在别的位置，模型误判成南风 → 样本自动纠正回北风
    frame2 = np.full((500, 700, 3), 35, dtype=np.uint8)
    _put_tile(frame2, north, 420, 300)
    result = {
        "table": [{"tile": "南风", "zone": "对家", "conf": 0.7, "box": [420, 300, 480, 400]}],
        "table_by_zone": {"对家": ["南风"]}, "hand": [], "hand_tiles": [],
    }
    learning.apply_exemplar_overrides(result, frame2, rules=rules, learner=learner)
    assert result["table"][0]["tile"] == "北风"
    assert result["table"][0]["model_tile"] == "南风"
    assert result["table_by_zone"] == {"对家": ["北风"]}
    assert result["learned_applied"] == 1

    # 不同牌面（南风）不应该被错误覆盖
    frame3 = np.full((500, 700, 3), 35, dtype=np.uint8)
    _put_tile(frame3, _make_tile("S", fg=(20, 140, 20)), 420, 300)
    result3 = {
        "table": [{"tile": "南风", "zone": "对家", "conf": 0.9, "box": [420, 300, 480, 400]}],
        "table_by_zone": {"对家": ["南风"]}, "hand": [], "hand_tiles": [],
    }
    learning.apply_exemplar_overrides(result3, frame3, rules=rules, learner=learner)
    assert result3["table"][0]["tile"] == "南风"
    assert not result3.get("learned_applied")


# ---------------------------------------------------------------------------
# 动作标记（吃/碰/杠/出牌）
# ---------------------------------------------------------------------------

def test_build_event_from_payload_supports_chi():
    rules = load_ruleset_config("hainan_mahjong")
    event = build_event_from_payload(
        {"t": 12.5, "player": "下家", "action": "chi", "tiles": "3万 4万 5万"}, rules,
    )
    assert event.action == "chi" and event.action_label == "吃"
    assert event.tiles == ["3万", "4万", "5万"]
    assert event.tile == "4万"
    assert event.from_player == "上家"
    with pytest.raises(ValueError, match="三张牌"):
        build_event_from_payload({"t": 1.0, "player": "下家", "action": "chi", "tiles": "3万 4万"}, rules)


def test_marks_add_list_delete_and_reload_as_events(tmp_path):
    rules = load_ruleset_config("hainan_mahjong")
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 100)
    ldir = tmp_path / "learning"
    learning.add_mark(video, 10.0, "上家", "discard", "北风", ["北风"], None, learning_dir=ldir)
    learning.add_mark(video, 12.0, "下家", "chi", "4万", ["3万", "4万", "5万"], "上家", learning_dir=ldir)
    learning.add_mark(video, 15.0, "对家", "peng", "红中", ["红中", "红中", "红中"], "我", learning_dir=ldir)
    marks = learning.list_marks(video, learning_dir=ldir)
    assert [(m["player"], m["action"], m["tile"]) for m in marks] == [
        ("上家", "discard", "北风"), ("下家", "chi", "4万"), ("对家", "peng", "红中"),
    ]
    events = learning.load_mark_events(video, rules, learning_dir=ldir)
    assert len(events) == 3
    chi = [e for e in events if e.action == "chi"][0]
    assert chi.tiles == ["3万", "4万", "5万"] and chi.from_player == "上家"
    assert learning.delete_mark(video, 12.0, "下家", "chi", "4万", learning_dir=ldir) == 1
    assert len(learning.list_marks(video, learning_dir=ldir)) == 2


# ---------------------------------------------------------------------------
# HTTP 集成：纠正立即生效 + 新会话自动记住
# ---------------------------------------------------------------------------

def test_http_correction_learning_and_marks_persist_across_sessions(tmp_path, monkeypatch):
    monkeypatch.setenv("MAHJONG_USER_TIER", "intermediate")  # 阶段 1：归属展示属中级及以上权益
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4")
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games")
    base = server.base_url

    def post(path, payload):
        req = urllib.request.Request(
            base + path, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as response:
            return json.loads(response.read().decode("utf-8"))

    def get(path):
        with urllib.request.urlopen(base + path, timeout=20) as response:
            return json.loads(response.read().decode("utf-8"))

    def fake_auto(t, table_tile="南风", hand=("1万", "2万")):
        return {
            "ok": True, "t": t, "bucket": int(t), "fast": False, "n_dets": 2,
            "hand": [{"tile": hand[0], "conf": 0.9, "box": [10, 300, 60, 400]},
                     {"tile": hand[1], "conf": 0.8, "box": [70, 300, 120, 400]}],
            "hand_tiles": list(hand), "hand_conf": 0.85,
            "table": [{"tile": table_tile, "zone": "对家", "conf": 0.8, "box": [200, 80, 260, 180]}],
            "table_by_zone": {"对家": [table_tile]},
        }

    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=4.0, auto_enabled=False,
        )
        rec = server.get_session(sid)
        rec.auto_enabled = True
        rec.auto_status = "running"
        rec.auto_result = fake_auto(1.0)

        # 1) 桌面牌纠错：南风→北风、对家→上家，立即生效并写入学习库
        res = post(f"/api/glasses/{sid}/correct", {
            "t": 1.0,
            "table": [{"box": [200, 80, 260, 180], "prev_tile": "南风", "prev_zone": "对家",
                       "tile": "北风", "zone": "上家"}],
        })
        assert "已保存桌面牌纠正 1 条" in res["message"]
        view = res["view"]
        assert view["table_tiles"][0]["tile"] == "北风"
        assert view["table_tiles"][0]["zone"] == "上家"
        assert view["recognition"]["learning_total"] >= 1
        assert any("自我纠正学习" in n for n in view["notes"])

        # 2) 本家手牌纠错（勾选记住）：1万 2万 → 1万 5万
        res = post(f"/api/glasses/{sid}/hand", {
            "t": 1.0, "tiles": "1万 5万", "remember": True,
        })
        assert "学习库" in res["message"]
        assert res["view"]["own_hand"] == ["1万", "5万"]

        # 3) 标记动作：上家出牌 北风、下家吃 3万4万5万
        res = post(f"/api/glasses/{sid}/event", {
            "t": 1.2, "player": "上家", "action": "discard", "tile": "北风",
        })
        assert "已记录并记住" in res["message"]
        res = post(f"/api/glasses/{sid}/event", {
            "t": 1.5, "player": "下家", "action": "chi", "tiles": "3万 4万 5万", "from_player": "上家",
        })
        records = res["view"]["records"]
        assert any(r["action"] == "chi" and r["player"] == "下家" for r in records)
        assert any(r["player"] == "上家" and r["action"] == "discard" and r["tile"] == "北风" for r in records)

        # 4) 新会话（模拟重新打开同一视频）：纠正与标记自动恢复，无需重新标记
        monkeypatch.setenv("MAHJONG_ALLOW_HISTORY_PRELOAD", "1")
        monkeypatch.setenv("MAHJONG_LIVE_CORRECTIONS", "1")
        monkeypatch.setenv("MAHJONG_REPLAY_HISTORY_MARKS", "1")
        monkeypatch.setenv("MAHJONG_TRACK_FIX_MEMORY", "1")
        sid2 = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=4.0, auto_enabled=False,
        )
        rec2 = server.get_session(sid2)
        rec2.owner_enabled = True  # 本用例断言自动识别归属（上家）随视图返回，显式开启归属
        # 回放的标记已进入文档
        assert any(e.action == "chi" for e in rec2.doc.events)
        assert any(e.action == "discard" and e.tile == "北风" for e in rec2.doc.events)
        rec2.auto_enabled = True
        rec2.auto_status = "running"
        rec2.auto_result = fake_auto(1.0)  # 模型仍会把北风认成南风、手牌仍是旧的 1万 2万
        view2 = get(f"/api/glasses/{sid2}?t=2.0")
        assert view2["table_tiles"][0]["tile"] == "北风"
        assert view2["table_tiles"][0]["zone"] == "上家"
        # 手牌纠正只作用于自动识别；新会话里未手动覆盖 → 自动结果被纠正为 1万 5万
        assert view2["own_hand"] == ["1万", "5万"]
        assert view2["recognition"]["learning_total"] >= 2
        assert any(r["action"] == "chi" for r in view2["records"])
        assert any(r["action"] == "discard" and r["tile"] == "北风" for r in view2["records"])

        # 5) 删除指定标记（不是最近一条）：删掉“上家出牌北风”，保留“下家吃”
        res = post(f"/api/glasses/{sid}/event_delete", {
            "t": 1.5, "timestamp": 1.2, "player": "上家", "action": "discard", "tile": "北风",
        })
        assert "已删除标记" in res["message"]
        marks = learning.list_marks(uploads / "tiny.mp4", learning_dir=tmp_path / "learning")
        assert not any(m["action"] == "discard" for m in marks)
        assert any(m["action"] == "chi" for m in marks)
        assert not any(
            r["action"] == "discard" and r["tile"] == "北风" for r in res["view"]["records"]
        )

        # 6) 撤销当前会话最近一条事件（吃）→ 同步从学习库移除
        res = post(f"/api/glasses/{sid}/undo", {"t": 1.5})
        assert "已撤销" in res["message"]
        marks = learning.list_marks(uploads / "tiny.mp4", learning_dir=tmp_path / "learning")
        assert not any(m["action"] == "chi" for m in marks)
    finally:
        server.stop()


def test_marks_and_auto_attribution_merge_without_double_counting():
    """牌河与记牌 = 用户标记 + 自动识别按轮转判定的桌面牌；已被标记覆盖的那张不重复计；待确认的只计牌不计人。"""
    from mahjong.events import Event
    from mahjong.game_io import GameDocument
    from mahjong.glasses import build_glasses_view
    from mahjong.live import SYNC_MODE, LiveAnalysisSession

    cfg = load_ruleset_config("hainan_mahjong")
    doc = GameDocument.create_new(cfg, notes="marks + auto merge test")
    doc.add_event(Event(10.0, "我", "discard", "西风", tiles=["西风"], source="manual", confirmed=True))
    doc.add_event(Event(11.0, "下家", "discard", "西风", tiles=["西风"], source="manual", confirmed=True))
    doc.add_event(Event(12.0, "对家", "discard", "南风", tiles=["南风"], source="manual", confirmed=True))
    session = LiveAnalysisSession(doc, 0.0, 60.0, mode=SYNC_MODE, video_name="v.mp4")
    auto = {
        "ok": True, "t": 16.0,
        "hand": [{"tile": "1万", "conf": 0.9, "box": [0, 0, 10, 10]}],
        "hand_tiles": ["1万"], "hand_conf": 0.9,
        "table": [
            # 这两张已经被上面的标记覆盖（牌桌记忆里的 marked）：同一张物理牌，不能再算一次
            {"tile": "西风", "zone": "我", "conf": 0.8, "box": [1, 1, 9, 9], "marked": True},
            {"tile": "西风", "zone": "下家", "conf": 0.8, "box": [2, 2, 8, 8], "marked": True},
            # 自动识别、按轮转判定为上家打的
            {"tile": "红中", "zone": "上家", "zone_source": "origin", "ev_origin": True,
             "conf": 0.7, "box": [3, 3, 7, 7], "zone_uncertain": False},
            # 归属拿不准：待确认
            {"tile": "发财", "zone": "对家", "conf": 0.6, "box": [4, 4, 6, 6], "zone_uncertain": True,
             "track_id": 9, "first_t": 15.5},
        ],
        "table_by_zone": {}, "n_dets": 4,
    }
    view = build_glasses_view(
        doc, doc.effective_rules(), session.analysis_at(16.0), [], 16.0,
        {"session_id": "s", "video_name": "v.mp4", "start_time": 0.0, "end_time": 60.0,
         "mode": SYNC_MODE, "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136, "tiles": []}},
        auto_result=auto,
    )
    assert view["river_source"] == "marked"
    assert view["marked_rivers"]["我"]["discards"] == ["西风"]
    assert view["marked_rivers"]["下家"]["discards"] == ["西风"]
    assert view["marked_rivers"]["对家"]["discards"] == ["南风"]
    assert [r["player"] for r in view["records"]] == ["我", "下家", "对家"]
    assert view["rivers"]["我"]["marked"] == ["西风"] and view["rivers"]["我"]["auto"] == []
    assert view["rivers"]["下家"]["marked"] == ["西风"] and view["rivers"]["下家"]["auto"] == []
    assert view["rivers"]["对家"]["marked"] == ["南风"] and view["rivers"]["对家"]["auto"] == []
    assert view["rivers"]["上家"]["marked"] == [] and view["rivers"]["上家"]["auto"] == ["红中"]
    assert [(p["tile"], p["guess"], p["track_id"]) for p in view["pending"]] == [("发财", "对家", 9)]
    rem = {row["tile"]: row["remaining"] for row in view["tile_counter"]}
    # 两张西风、一张南风按标记计为已见（不因为桌上又识别到同样两张而变成 0）；红中/发财按自动识别计为已见
    assert rem["西风"] == 2 and rem["南风"] == 3 and rem["红中"] == 3 and rem["发财"] == 3
    assert view["state"]["discard_count"] == 4
    assert any("牌河与记牌 = 你标记的牌" in n for n in view["notes"])
    assert any("1 张牌还不确定是谁打的" in n for n in view["notes"])
    by_name = {o["name"]: o for o in view["opponents"]}
    assert by_name["上家"]["visible_tiles"] == ["红中"] and by_name["上家"]["auto_count"] == 1


def test_glasses_page_contains_correction_ui():
    from mahjong.glasses_page import render_glasses_page

    html = render_glasses_page("sid_x", {
        "session_id": "sid_x", "video_name": "v.mp4", "start_time": 0, "end_time": 60,
        "mode": "sync", "is_simulated": False,
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136,
                 "tile_set": "basic_136", "tiles": ["1万", "北风", "南风"]},
    })
    for text in (
        "桌面牌纠错", "记住这次纠正", "保存桌面牌纠错并学习", "牌河",
        "顺序标记", "corr-del-btn", "q-tile-pad", "删除", "btn-fullscreen",
        # 自动忽略误检的开关、删除重复标记、待确认条（直接点是谁打的）
        "auto-ignore-toggle", "btn-marks-dedupe", "marks-dedupe-btn", "suggest-bar", "是谁打的",
        # 已保存识别结果（不再重复识别）/ 清空保存 / 旧版学习数据清理
        "saved-mode-toggle", "btn-saved-clear", "btn-cm-purge-legacy", "谁打的未知",
    ):
        assert text in html
    # 纠正记录管理：查看 / 单条撤销 / 按类型清空（清除脏数据）
    for text in (
        "已保存的纠正记录", "cm-list", "btn-cm-clear-table", "btn-cm-clear-all",
        "loadCorrectionList", "correction_delete", "correction_clear",
    ):
        assert text in html


def test_http_correction_management_and_no_ghost_tile(tmp_path):
    """HTTP：列出/单条撤销/清空纠正；撤销后当前帧不再复活“幽灵牌”。"""
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4")
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games")
    base = server.base_url

    def post(path, payload):
        req = urllib.request.Request(
            base + path, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as response:
            return json.loads(response.read().decode("utf-8"))

    def get(path):
        with urllib.request.urlopen(base + path, timeout=20) as response:
            return json.loads(response.read().decode("utf-8"))

    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=6.0, auto_enabled=False,
        )
        rec = server.get_session(sid)
        rec.auto_enabled = True
        rec.auto_status = "running"
        rec.auto_result = {
            "ok": True, "t": 2.0, "bucket": 2, "fast": False, "n_dets": 1,
            "hand": [], "hand_tiles": [], "hand_conf": 0.0,
            "table": [{"tile": "南风", "zone": "对家", "conf": 0.8, "box": [200, 80, 260, 180]}],
            "table_by_zone": {"对家": ["南风"]},
        }

        # 纠正：南风→北风
        res = post(f"/api/glasses/{sid}/correct", {
            "t": 2.0,
            "table": [{"box": [200, 80, 260, 180], "prev_tile": "南风", "prev_zone": "对家",
                       "tile": "北风", "zone": "上家"}],
        })
        assert res["view"]["table_tiles"][0]["tile"] == "北风"

        # GET 列出纠正记录
        data = get(f"/api/glasses/{sid}/corrections")
        assert data["ok"] and len(data["corrections"]) == 1
        cid = data["corrections"][0]["id"]

        # 当前帧该位置还有牌 → 纠正生效（北风），且带 correction_id 供 HUD 直接撤销
        view = get(f"/api/glasses/{sid}?t=2.0")
        assert view["table_tiles"][0]["tile"] == "北风"
        assert view["table_tiles"][0].get("corrected") is True
        assert view["table_tiles"][0].get("correction_id") == cid

        # 当前帧该位置没牌（换成别的框）→ 不凭空补出北风（无幽灵牌）
        rec.auto_result = {
            "ok": True, "t": 2.5, "bucket": 2, "fast": False, "n_dets": 1,
            "hand": [], "hand_tiles": [], "hand_conf": 0.0,
            "table": [], "table_by_zone": {},
        }
        view2 = get(f"/api/glasses/{sid}?t=2.5")
        assert view2["table_tiles"] == [], view2["table_tiles"]

        # 单条撤销 → 纠正记录消失，后续不再应用；当前帧恢复原始识别（南风/对家）
        res = post(f"/api/glasses/{sid}/correction_delete", {"t": 2.0, "id": cid})
        assert "已撤销" in res["message"]
        data = get(f"/api/glasses/{sid}/corrections")
        assert data["corrections"] == []
        rec.auto_result = {
            "ok": True, "t": 2.0, "bucket": 2, "fast": False, "n_dets": 1,
            "hand": [], "hand_tiles": [], "hand_conf": 0.0,
            "table": [{"tile": "南风", "zone": "对家", "conf": 0.8, "box": [200, 80, 260, 180]}],
            "table_by_zone": {"对家": ["南风"]},
        }
        view3 = get(f"/api/glasses/{sid}?t=2.0")
        assert view3["table_tiles"][0]["tile"] == "南风"
        assert not view3["table_tiles"][0].get("corrected")

        # 再写两条桌面牌纠正，用 kinds 清空
        post(f"/api/glasses/{sid}/correct", {
            "t": 3.0, "table": [{"box": [200, 80, 260, 180], "prev_tile": "南风", "prev_zone": "对家",
                                 "tile": "北风", "zone": "上家"}],
        })
        post(f"/api/glasses/{sid}/correct", {
            "t": 3.5, "table": [{"box": [200, 80, 260, 180], "prev_tile": "南风", "prev_zone": "对家",
                                 "tile": "西风", "zone": "下家"}],
        })
        assert len(get(f"/api/glasses/{sid}/corrections")["corrections"]) == 2
        res = post(f"/api/glasses/{sid}/correction_clear", {"t": 3.5, "kinds": ["table", "table_hide"]})
        assert "已清空 2 条" in res["message"]
        assert get(f"/api/glasses/{sid}/corrections")["corrections"] == []
    finally:
        server.stop()


def test_correction_list_delete_and_clear(tmp_path):
    """纠正记录可查看、按 id 单条撤销、按类型清空（用于清除反复纠正的脏数据）。"""
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 100)
    ldir = tmp_path / "learning"

    # 写入 2 条桌面牌纠正 + 1 条手牌纠正
    learning.record_table_correction(
        video, 90.0,
        [
            {"box": [50, 50, 110, 150], "predicted": "南风", "prev_zone": "对家",
             "tile": "北风", "zone": "上家"},
            {"box": [220, 50, 280, 150], "predicted": "红中", "prev_zone": "下家",
             "tile": "红中", "zone": "下家", "delete": True},
        ],
        learning_dir=ldir,
    )
    learning.record_hand_correction(video, 90.0, ["1万"], ["2万"], learning_dir=ldir)

    rows = learning.list_corrections(video, learning_dir=ldir)
    assert len(rows) == 3
    assert all("kind_label" in r and "id" in r for r in rows)
    assert learning.learning_summary(video, learning_dir=ldir)["corrections"] == 3

    # 单条撤销
    first_id = rows[0]["id"]
    assert learning.delete_correction(first_id, learning_dir=ldir) == 1
    assert learning.delete_correction(first_id, learning_dir=ldir) == 0  # 幂等
    assert len(learning.list_corrections(video, learning_dir=ldir)) == 2

    # 只清桌面牌相关，保留手牌
    removed = learning.clear_corrections(video, learning_dir=ldir, kinds=("table", "table_hide"))
    assert removed == 1  # 上一条已单条删掉一张桌面牌
    left = learning.list_corrections(video, learning_dir=ldir)
    assert len(left) == 1 and left[0]["kind"] == "hand"

    # 清空全部
    assert learning.clear_corrections(video, learning_dir=ldir) == 1
    assert learning.list_corrections(video, learning_dir=ldir) == []
    assert learning.learning_summary(video, learning_dir=ldir)["corrections"] == 0


def _make_chip_stack() -> np.ndarray:
    """筹码堆的样子：红白蓝相间的竖条 + 上下两道横边（80 行 × 60 列，BGR）。"""
    h, w = 80, 60
    img = np.zeros((h, w, 3), dtype=np.uint8)
    stripes = [(30, 30, 210), (240, 240, 240), (210, 120, 30), (240, 240, 240)]
    for x in range(w):
        img[:, x] = stripes[(x // 10) % len(stripes)]
    img[:6, :] = (20, 20, 20)
    img[-6:, :] = (20, 20, 20)
    return img


def test_non_tile_exemplar_auto_ignores_similar_detections(tmp_path):
    """点过一次“忽略”的筹码堆：样子进学习库；以后长得像的检测自动忽略，真牌面不受影响。"""
    cv2 = pytest.importorskip("cv2")
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 100)
    ldir = tmp_path / "learning"
    chip = _make_chip_stack()

    frame = np.full((400, 640, 3), 30, dtype=np.uint8)
    frame[60:140, 60:120] = chip
    learning.record_table_correction(
        video, 10.0,
        [{"box": [60, 60, 120, 140], "predicted": "1万", "prev_zone": "对家",
          "tile": "", "zone": "我", "delete": True}],
        frame=frame, learning_dir=ldir,
    )
    learner = learning.TileLearner(ldir)
    assert learner.count("non_tile") == 1

    # 之后同一视频的另一处又出现同样的筹码堆 → 自动忽略；旁边的真牌面不受影响
    frame2 = np.full((400, 640, 3), 30, dtype=np.uint8)
    frame2[200:280, 400:460] = chip
    _put_tile(frame2, _make_tile("N"), 250, 200)
    res = {"table": [
        {"tile": "1万", "conf": 0.8, "box": [400, 200, 460, 280], "zone": "下家"},
        {"tile": "北风", "conf": 0.8, "box": [250, 200, 310, 300], "zone": "对家"},
    ]}
    assert learning.mark_non_tile_rows(res, frame2, video, learner=learner) == 1
    chip_row, tile_row = res["table"]
    assert chip_row["non_tile"] is True and chip_row["non_tile_from"] == pytest.approx(10.0)
    assert chip_row["non_tile_score"] >= learning.NON_TILE_MIN_SCORE
    assert "non_tile" not in tile_row

    # 阈值：同一视频 0.75；别的视频里的忽略记录要更像（0.85）才生效
    chip_crop = learning.crop_box(frame2, [400, 200, 460, 280])
    assert learner.match_non_tile(chip_crop, learning.video_key(video))["same_video"] is True
    other = learner.match_non_tile(chip_crop, "some-other-video")
    assert other is not None and other["same_video"] is False and other["score"] >= learning.NON_TILE_MIN_SCORE_OTHER
    assert learner.match_non_tile(learning.crop_box(frame2, [250, 200, 310, 300])) is None

    # 没有任何忽略记录时什么都不拦
    empty = learning.TileLearner(tmp_path / "empty")
    assert empty.match_non_tile(chip_crop, "x") is None
    assert learning.mark_non_tile_rows({"table": [dict(chip_row)]}, frame2, video, learner=empty) == 0


# ---------------------------------------------------------------------------
# 学习库版本隔离（旧数据不再无条件生效）与识别结果保存
# ---------------------------------------------------------------------------

def _insert_legacy(learning_dir: Path, video: Path, *, tile="5万", kind="table", corrected="6万"):
    """直接写一条旧版（version=1）记录，模拟升级前积累的脏数据。"""
    ldir = learning_dir
    vkey = learning.video_key(video)
    with learning.closing(learning.connect(str(ldir / learning.DB_NAME))) as conn:
        if kind in ("table", "table_hide"):
            conn.execute(
                "INSERT INTO corrections (created_at, video_key, video_name, t, kind, zone, prev_zone,"
                " bbox, predicted, corrected, crop_path, note, version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("2026-12-18T21:00:00", vkey, video.name, 58.0, kind, "下家", "对家",
                 json.dumps([100, 100, 180, 220]), tile, corrected, "", "旧版", 1),
            )
        elif kind == "hand":
            conn.execute(
                "INSERT INTO corrections (created_at, video_key, video_name, t, kind, zone, prev_zone,"
                " bbox, predicted, corrected, crop_path, note, version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("2026-12-18T21:00:00", vkey, video.name, 58.0, "hand", "", "", "",
                 "", corrected, "", "旧版手牌", 1),
            )
        elif kind == "mark":
            conn.execute(
                "INSERT INTO marks (created_at, video_key, video_name, t, player, action, tile, tiles,"
                " from_player, note, version) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                ("2026-12-18T21:00:00", vkey, video.name, 58.0, "我", "discard", tile,
                 json.dumps([tile]), "", "旧版标记", 1),
            )
        conn.commit()


def test_legacy_records_are_not_applied_automatically(tmp_path):
    """旧版（v1）纠正/忽略/标记不再自动套用，也不会盖掉新识别结果。"""
    pytest.importorskip("cv2")
    rules = load_ruleset_config("hainan_mahjong")
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 100)
    ldir = tmp_path / "learning"
    _insert_legacy(ldir, video, tile="5万", kind="table", corrected="6万")
    _insert_legacy(ldir, video, tile="7万", kind="table_hide", corrected="")
    _insert_legacy(ldir, video, tile="8万", kind="hand", corrected="9万 9万")
    _insert_legacy(ldir, video, tile="1万", kind="mark")

    box = [100, 100, 180, 220]
    auto = {
        "ok": True, "t": 58.0,
        "hand": [{"tile": "1万", "conf": 0.9, "box": box}, {"tile": "2万", "conf": 0.9, "box": box}],
        "hand_tiles": ["1万", "2万"], "hand_conf": 0.9,
        "table": [{"tile": "5万", "zone": "对家", "conf": 0.9, "box": box}],
        "table_by_zone": {"对家": ["5万"]},
    }
    out, info = learning.apply_corrections_to_auto(video, 58.0, auto, rules, learning_dir=ldir)
    assert info["applied"] == 0
    assert out["hand_tiles"] == ["1万", "2万"]
    assert out["table"][0]["tile"] == "5万"
    # 轨迹级恢复与标记回放同样跳过旧版
    assert learning.lookup_track_fix(video, 58.0, box, learning_dir=ldir) is None
    assert learning.load_mark_events(video, rules, learning_dir=ldir) == []
    # 但记录仍能在管理列表里看到，并标记为旧版
    listed = learning.list_corrections(video, learning_dir=ldir)
    assert len(listed) == 3 and all(item["legacy"] for item in listed)
    summary = learning.learning_summary(video, learning_dir=ldir)
    assert summary["corrections"] == 0 and summary["legacy_corrections"] == 3
    assert summary["marks"] == 0 and summary["legacy_marks"] == 1


def test_purge_legacy_backs_up_and_keeps_new_records(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 100)
    ldir = tmp_path / "learning"
    _insert_legacy(ldir, video, tile="5万", kind="table", corrected="6万")
    _insert_legacy(ldir, video, tile="1万", kind="mark")
    # 一条新版记录：应保留
    saved = learning.record_table_correction(
        video, 61.0,
        [{"box": [300, 100, 380, 220], "predicted": "西风", "prev_zone": "下家",
          "tile": "北风", "zone": "对家", "delete": False}],
        learning_dir=ldir,
    )
    assert saved["saved"] == 1
    legacy = learning.legacy_summary(video, learning_dir=ldir)
    assert legacy == {"corrections": 1, "marks": 1}
    result = learning.purge_legacy(video, learning_dir=ldir, backup=True)
    assert result["corrections"] == 1 and result["marks"] == 1
    assert result["backup"] and Path(result["backup"]).exists()
    assert learning.legacy_summary(video, learning_dir=ldir) == {"corrections": 0, "marks": 0}
    assert len(learning.list_corrections(video, learning_dir=ldir)) == 1
    assert learning.lookup_track_fix(video, 61.0, [300, 100, 380, 220], learning_dir=ldir)["tile"] == "北风"


def test_recognition_event_store_dedupes_and_upgrades_unknown_player(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 100)
    ldir = tmp_path / "learning"
    # 先看到牌、不知道谁打的 → 记 “?”
    rid = learning.save_recognition_event(
        video, 61.2, "北风", player="?", source="turn", confidence=0.7,
        box=[100, 100, 180, 220], frame_size=(1920, 1080), learning_dir=ldir,
    )
    assert rid > 0
    # 同一张牌之后由手来向确认是对家 → 更新同一条记录
    rid2 = learning.save_recognition_event(
        video, 61.25, "北风", player="对家", source="origin", confidence=0.8, learning_dir=ldir,
    )
    assert rid2 == rid
    events = learning.list_recognition_events(video, learning_dir=ldir)
    assert len(events) == 1 and events[0]["player"] == "对家" and events[0]["source"] == "origin"
    # 低优先级 / 未知归属不能覆盖已知归属
    learning.save_recognition_event(video, 61.3, "北风", player="?", source="auto", learning_dir=ldir)
    learning.save_recognition_event(video, 61.4, "北风", player="上家", source="turn", learning_dir=ldir)
    events = learning.list_recognition_events(video, learning_dir=ldir)
    assert len(events) == 1 and events[0]["player"] == "对家"
    # 另一张牌、不同时间分别保存；按时间切片读取
    learning.save_recognition_event(video, 56.0, "西风", player="下家", source="origin", learning_dir=ldir)
    learning.save_recognition_event(video, 70.0, "东风", player="我", source="hand", learning_dir=ldir)
    assert [e["tile"] for e in learning.list_recognition_events(video, t_max=62.0, learning_dir=ldir)] == ["西风", "北风"]
    summary = learning.recognition_summary(video, learning_dir=ldir)
    assert summary["events"] == 3 and summary["known"] == 3 and summary["unknown"] == 0
    assert learning.delete_recognition_event(rid, learning_dir=ldir) == 1
    assert learning.recognition_summary(video, learning_dir=ldir)["events"] == 2
    assert learning.clear_recognition_data(video, learning_dir=ldir)["events"] == 2


def test_hand_snapshot_saved_once_and_replayed(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 100)
    ldir = tmp_path / "learning"
    tiles = ["1筒", "2筒", "5筒", "5筒", "2万", "4万", "7万", "8万", "8万", "5条", "白板", "发财", "3万"]
    first = learning.save_hand_snapshot(video, 60.0, tiles, conf=0.82, learning_dir=ldir)
    assert first > 0
    # 同一手牌紧接着再存：去重
    assert learning.save_hand_snapshot(video, 61.0, tiles, conf=0.83, learning_dir=ldir) == 0
    # 摸牌后变化：存新快照
    changed = tiles + ["9条"]
    assert learning.save_hand_snapshot(video, 63.0, changed, conf=0.8, learning_dir=ldir) > 0
    snap = learning.latest_hand_snapshot(video, t_max=62.0, learning_dir=ldir)
    assert snap is not None and snap["tiles"] == tiles and snap["t"] == 60.0
    snap2 = learning.latest_hand_snapshot(video, t_max=65.0, max_age=2.5, learning_dir=ldir)
    assert snap2 is not None and snap2["t"] == 63.0
    assert learning.latest_hand_snapshot(video, t_max=70.0, max_age=1.0, learning_dir=ldir) is None
    assert learning.clear_recognition_data(video, learning_dir=ldir)["hand_snapshots"] == 2
