# -*- coding: utf-8 -*-
"""端到端：已保存识别结果回放（不再实时识别）、问号待确认、旧版数据隔离、手牌锁定与区域提示。"""
import json
import urllib.error
import urllib.request

import pytest

from mahjong import learning
from mahjong.glasses import load_ruleset_config
from mahjong.live_server import LiveServer
from mahjong.table_memory import HandLock
from mahjong.table_regions import build_region_lock, save_region_lock

HAND = ["1筒", "2筒", "5筒", "5筒", "2万", "4万", "7万", "8万", "8万", "5条", "白板", "发财", "3万"]


def _make_tiny_video(path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    if not writer.isOpened():
        pytest.skip("当前 OpenCV 无法写入测试视频")
    for _ in range(900):
        writer.write(np.full((180, 320, 3), (40, 110, 60), dtype=np.uint8))
    writer.release()
    return path


def _server(tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    video = _make_tiny_video(uploads / "tiny.mp4")
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games")
    return server, video, tmp_path / "learning"


def _post(base, path, data):
    req = urllib.request.Request(
        base + path, data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _get(base, path):
    with urllib.request.urlopen(base + path, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def test_saved_mode_replays_without_realtime_recognition(tmp_path):
    server, video, ldir = _server(tmp_path)
    try:
        # 预置本视频已保存的识别结果：53.5 我 西风、56 下家 西风、61 对家 北风、70 归属未知 东风
        learning.save_recognition_event(video, 53.5, "西风", player="我", source="hand", confidence=0.9, learning_dir=ldir)
        learning.save_recognition_event(video, 56.0, "西风", player="下家", source="origin", confidence=0.88, learning_dir=ldir)
        learning.save_recognition_event(video, 61.0, "北风", player="对家", source="origin", confidence=0.86, learning_dir=ldir)
        unknown_id = learning.save_recognition_event(video, 70.0, "东风", player="?", source="turn", confidence=0.7, learning_dir=ldir)
        learning.save_hand_snapshot(video, 60.0, HAND, conf=0.84, learning_dir=ldir)

        # auto_enabled=False 也能用保存结果（不需要模型/不重新识别）
        sid = server.create_glasses_session("hainan_mahjong", video_name="tiny.mp4", start=50.0, end=80.0, auto_enabled=False)
        rec = server.get_session(sid)
        assert rec.saved_mode is True
        base = server.base_url

        view = _get(base, f"/api/glasses/{sid}?t=62.0")
        assert view["saved_mode"] is True and view["recognition"]["saved"] is True
        assert view["recognition"]["label"].startswith("已保存识别结果")
        assert view["own_hand"] == HAND and view["own_hand_locked"] is True
        assert view["rivers"]["我"]["auto"] == ["西风"]
        assert view["rivers"]["下家"]["auto"] == ["西风"]
        assert view["rivers"]["对家"]["auto"] == ["北风"]
        assert view["pending"] == []
        # 记牌器扣掉本家手牌与已保存的出牌
        remaining = {c["tile"]: c["remaining"] for c in view["tile_counter"]}
        assert remaining["西风"] == 2 and remaining["北风"] == 3
        assert any("已保存" in n or "保存" in n for n in view["notes"])
        # 70 秒那张归属未知：标 “?” 待确认，不硬猜
        view2 = _get(base, f"/api/glasses/{sid}?t=75.0")
        assert len(view2["pending"]) == 1
        p = view2["pending"][0]
        assert p["tile"] == "东风" and p["guess"] == "" and p["unknown"] is True
        assert p["track_id"] == f"saved-{unknown_id}"
        assert view2["rivers"]["上家"]["auto"] == []   # 没确认前不进任何人的牌河

        # 点一下“上家”：写回保存的识别记录，之后直接回放就是上家打的
        status, res = _post(base, f"/api/glasses/{sid}/event?t=75.0", {
            "t": 70.0, "player": "上家", "action": "discard", "tile": "东风",
            "source": "suggest", "track_id": f"saved-{unknown_id}",
        })
        assert status == 200, res
        assert res["view"]["pending"] == []
        assert res["view"]["rivers"]["上家"]["auto"] == ["东风"]
        saved = learning.list_recognition_events(video, learning_dir=ldir)
        assert [e["player"] for e in saved if e["tile"] == "东风"] == ["上家"]

        # 关闭“使用已保存结果”再打开：开关状态持久在会话上
        status, res = _post(base, f"/api/glasses/{sid}/saved_mode", {"t": 62.0, "on": False})
        assert status == 200 and res["view"]["saved_mode_enabled"] is False
        status, res = _post(base, f"/api/glasses/{sid}/saved_mode", {"t": 62.0, "on": True})
        assert status == 200 and res["view"]["saved_mode"] is True

        # 清空保存的识别结果：回到未保存状态
        status, res = _post(base, f"/api/glasses/{sid}/saved_clear", {"t": 62.0})
        assert status == 200 and "清空" in res["message"]
        assert learning.recognition_summary(video, learning_dir=ldir)["events"] == 0
        assert learning.recognition_summary(video, learning_dir=ldir)["hand_snapshots"] == 0
    finally:
        server.stop()


def test_saved_mode_correction_renames_and_deletes_saved_event(tmp_path):
    server, video, ldir = _server(tmp_path)
    try:
        eid = learning.save_recognition_event(video, 61.0, "西风", player="对家", source="origin", confidence=0.8, learning_dir=ldir)
        sid = server.create_glasses_session("hainan_mahjong", video_name="tiny.mp4", start=55.0, end=70.0, auto_enabled=False)
        base = server.base_url
        # 改牌名：西风 → 北风
        status, res = _post(base, f"/api/glasses/{sid}/correct", {
            "t": 62.0,
            "table": [{"box": None, "prev_tile": "西风", "prev_zone": "对家", "tile": "北风", "zone": ""}],
        })
        assert status == 200, res
        evs = learning.list_recognition_events(video, learning_dir=ldir)
        assert len(evs) == 1 and evs[0]["tile"] == "北风" and evs[0]["id"] == eid
        assert res["view"]["rivers"]["对家"]["auto"] == ["北风"]
        # 忽略误检（删除保存的记录）
        status, res = _post(base, f"/api/glasses/{sid}/correct", {
            "t": 62.0,
            "table": [{"box": None, "prev_tile": "北风", "prev_zone": "对家", "tile": "北风", "zone": "", "delete": True}],
        })
        assert status == 200, res
        assert learning.list_recognition_events(video, learning_dir=ldir) == []
    finally:
        server.stop()


def test_legacy_learning_data_is_ignored_and_can_be_purged(tmp_path):
    server, video, ldir = _server(tmp_path)
    try:
        # 插入旧版（v1）手牌纠正 + 旧版标记，模拟升级前积累的脏数据
        vkey = learning.video_key(video)
        with learning.closing(learning.connect(str(ldir / learning.DB_NAME))) as conn:
            conn.execute(
                "INSERT INTO corrections (created_at, video_key, video_name, t, kind, zone, prev_zone,"
                " bbox, predicted, corrected, crop_path, note, version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("2026-12-18T21:00:00", vkey, video.name, 58.0, "hand", "", "", "", "", "1万 1万 1万", "", "旧版", 1),
            )
            conn.execute(
                "INSERT INTO marks (created_at, video_key, video_name, t, player, action, tile, tiles,"
                " from_player, note, version) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                ("2026-12-18T21:00:00", vkey, video.name, 52.0, "我", "discard", "西风",
                 json.dumps(["西风"]), "", "旧版", 1),
            )
            conn.commit()
        sid = server.create_glasses_session("hainan_mahjong", video_name="tiny.mp4", start=50.0, end=65.0, auto_enabled=False)
        rec = server.get_session(sid)
        # 旧版标记不会回放成事件
        assert rec.doc.events == []
        base = server.base_url
        view = _get(base, f"/api/glasses/{sid}?t=55.0")
        assert view["legacy_learning"]["corrections"] == 1 and view["legacy_learning"]["marks"] == 1
        # 清理旧版数据（先备份）
        status, res = _post(base, f"/api/glasses/{sid}/legacy_purge", {"t": 55.0})
        assert status == 200 and "旧版" in res["message"]
        assert learning.legacy_summary(video, learning_dir=ldir) == {"corrections": 0, "marks": 0}
        backups = list((ldir / "backups").glob("corrections_backup_*.db"))
        assert backups
    finally:
        server.stop()


def test_region_lock_and_hand_lock_show_up_in_view(tmp_path):
    server, video, ldir = _server(tmp_path)
    try:
        # 保存区域锁定（上=对家、左=上家、右=下家、下=我）
        frame = __import__("numpy").zeros((360, 640, 3), dtype=__import__("numpy").uint8)
        lock = build_region_lock(frame, t=0.0, manual_quad=[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]])
        save_region_lock(video, lock, learning_dir=ldir)
        sid = server.create_glasses_session("hainan_mahjong", video_name="tiny.mp4", start=0.0, end=20.0, auto_enabled=False)
        rec = server.get_session(sid)
        rec.hand_lock = HandLock()
        rec.hand_lock.reset(HAND)
        base = server.base_url
        view = _get(base, f"/api/glasses/{sid}?t=1.0")
        assert view["region"]["locked"] is True and view["recognition"]["region_locked"] is True
        # 本家出牌：锁定手牌减一张
        status, res = _post(base, f"/api/glasses/{sid}/event", {
            "t": 2.0, "player": "我", "action": "discard", "tile": "发财",
        })
        assert status == 200, res
        assert "发财" not in rec.hand_lock.tiles and len(rec.hand_lock.tiles) == 12
        # 本家摸牌：加一张（不知道摸到什么可记 ?）
        status, res = _post(base, f"/api/glasses/{sid}/event", {
            "t": 3.0, "player": "我", "action": "draw", "tile": "9条",
        })
        assert status == 200, res
        assert rec.hand_lock.tiles[-1] == "9条" and len(rec.hand_lock.tiles) == 13
    finally:
        server.stop()
