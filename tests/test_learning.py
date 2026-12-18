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
    assert res["saved"] == 2 and res["samples"] == 1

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

def test_http_correction_learning_and_marks_persist_across_sessions(tmp_path):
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
        sid2 = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=4.0, auto_enabled=False,
        )
        rec2 = server.get_session(sid2)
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


def test_ordered_marks_override_auto_table_and_counter():
    """用户按顺序标记后：牌河/记牌以标记为准，自动桌面牌不参与记牌（避免重复误检干扰）。"""
    from mahjong.events import Event
    from mahjong.game_io import GameDocument
    from mahjong.glasses import build_glasses_view
    from mahjong.live import SYNC_MODE, LiveAnalysisSession

    cfg = load_ruleset_config("hainan_mahjong")
    doc = GameDocument.create_new(cfg, notes="marks override test")
    doc.add_event(Event(10.0, "我", "discard", "西风", tiles=["西风"], source="manual", confirmed=True))
    doc.add_event(Event(11.0, "下家", "discard", "西风", tiles=["西风"], source="manual", confirmed=True))
    doc.add_event(Event(12.0, "对家", "discard", "南风", tiles=["南风"], source="manual", confirmed=True))
    session = LiveAnalysisSession(doc, 0.0, 60.0, mode=SYNC_MODE, video_name="v.mp4")
    auto = {
        "ok": True, "t": 12.0,
        "hand": [{"tile": "1万", "conf": 0.9, "box": [0, 0, 10, 10]}],
        "hand_tiles": ["1万"], "hand_conf": 0.9,
        "table": [
            {"tile": "西风", "zone": "下家", "conf": 0.8, "box": [1, 1, 9, 9]},
            {"tile": "西风", "zone": "我", "conf": 0.8, "box": [2, 2, 8, 8]},
            {"tile": "红中", "zone": "对家", "conf": 0.7, "box": [3, 3, 7, 7]},
        ],
        "table_by_zone": {"下家": ["西风"], "我": ["西风"], "对家": ["红中"]}, "n_dets": 3,
    }
    view = build_glasses_view(
        doc, doc.effective_rules(), session.analysis_at(12.0), [], 12.0,
        {"session_id": "s", "video_name": "v.mp4", "start_time": 0.0, "end_time": 60.0,
         "mode": SYNC_MODE, "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136, "tiles": []}},
        auto_result=auto,
    )
    assert view["river_source"] == "marked"
    assert view["marked_rivers"]["我"]["discards"] == ["西风"]
    assert view["marked_rivers"]["下家"]["discards"] == ["西风"]
    assert view["marked_rivers"]["对家"]["discards"] == ["南风"]
    assert [r["player"] for r in view["records"]] == ["我", "下家", "对家"]
    rem = {row["tile"]: row["remaining"] for row in view["tile_counter"]}
    # 两张西风、一张南风按标记计为已见；自动桌面里的“红中”不参与记牌（仍剩 4 张）
    assert rem["西风"] == 2 and rem["南风"] == 3 and rem["红中"] == 4
    assert any("已按你的顺序标记作为牌河与记牌依据" in n for n in view["notes"])


def test_glasses_page_contains_correction_ui():
    from mahjong.glasses_page import render_glasses_page

    html = render_glasses_page("sid_x", {
        "session_id": "sid_x", "video_name": "v.mp4", "start_time": 0, "end_time": 60,
        "mode": "sync", "is_simulated": False,
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136,
                 "tile_set": "basic_136", "tiles": ["1万", "北风", "南风"]},
    })
    for text in (
        "桌面牌纠错", "记住这次纠正", "保存桌面牌纠错并学习", "已标记动作",
        "顺序标记", "corr-del-btn", "q-tile-pad", "删除", "btn-fullscreen",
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
