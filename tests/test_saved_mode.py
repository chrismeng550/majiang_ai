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


@pytest.fixture(autouse=True)
def _opt_in_saved_mode_replay(monkeypatch):
    """saved_mode 离线回放功能在默认实时模式下关闭；本文件专门测该显式开启的回放功能。"""
    monkeypatch.setenv("MAHJONG_ALLOW_HISTORY_PRELOAD", "1")
    monkeypatch.setenv("MAHJONG_SAVED_MODE", "1")


@pytest.fixture(autouse=True)
def _owner_on_for_saved_mode(monkeypatch):
    """本文件用例断言“按玩家归属后的牌河”；归属开关默认关闭，这里显式打开。
    归属默认关闭的行为由 tests/test_owner_mode.py 单独覆盖。"""
    monkeypatch.setenv("MAHJONG_OWNER_ENABLED", "1")
    monkeypatch.setenv("MAHJONG_USER_TIER", "intermediate")  # 阶段 1：归属展示属中级及以上权益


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
        # 默认不自动开启回放：即使库里有保存记录，也保持实时识别
        assert rec.saved_mode is False
        base = server.base_url
        # 用户手动开启“使用已保存的识别结果”后，才在保存记录附近时段回放
        status, res = _post(base, f"/api/glasses/{sid}/saved_mode", {"t": 62.0, "on": True})
        assert status == 200 and res["view"]["saved_mode_enabled"] is True
        assert rec.saved_mode is True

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
        status, res = _post(base, f"/api/glasses/{sid}/saved_mode", {"t": 62.0, "on": True})
        assert status == 200 and res["view"]["saved_mode"] is True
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


# ---------------------------------------------------------------------------
# 按时段混合：默认实时；手动开启 saved_mode 后只在保存记录附近回放，其余实时；worker 不停转
# ---------------------------------------------------------------------------

def _realtime_auto(t, table=None, hand=None, hand_rows=None):
    hand = list(hand or [])
    return {
        "ok": True, "t": float(t), "bucket": int(t), "fast": False,
        "status": "running", "stale_s": 0.0, "fresh": True,
        "hand_tiles": hand, "hand": list(hand_rows or []),
        "hand_conf": 0.9 if hand else 0.0,
        "hand_locked": bool(hand), "hand_lock": {"locked": bool(hand), "tiles": hand, "locked_t": float(t),
                                                 "conf": 0.9, "melds": [], "warnings": []},
        "hand_lock_t": float(t) if hand else None,
        "table": list(table or []), "table_by_zone": {}, "n_dets": len(table or []),
        "frame_w": 320, "frame_h": 180, "auto_fixes": [], "melds": [],
        "turn": {"saved": False, "tracks": len(table or []), "locked": len(table or []), "next_player": None,
                 "turn_certain": False, "last_placed": None, "hand_seen": bool(hand), "deal_seen": bool(hand),
                 "auto_ignored": 0, "auto_ignores": [], "predeal": 0, "hidden_restored": 0},
    }


def test_new_session_with_saved_records_defaults_to_realtime(tmp_path):
    """库里有保存记录，新会话默认仍实时识别（不再自动切成纯回放）。"""
    server, video, ldir = _server(tmp_path)
    try:
        learning.save_recognition_event(
            video, 61.0, "西风", player="对家", source="origin", confidence=0.9,
            box=[50.0, 50.0, 120.0, 120.0], frame_size=(640, 360), learning_dir=ldir,
        )
        sid = server.create_glasses_session("hainan_mahjong", video_name="tiny.mp4", start=55.0, end=70.0, auto_enabled=False)
        rec = server.get_session(sid)
        assert rec.saved_mode is False
        rec.auto_enabled = True
        rec.auto_status = "running"
        rec.auto_result = _realtime_auto(
            61.0,
            table=[{"tile": "9万", "zone": "我", "zone_source": "origin", "ev_origin": True,
                    "conf": 0.85, "box": [10.0, 20.0, 90.0, 120.0]}],
            hand=["1筒", "2筒"],
            hand_rows=[{"tile": "1筒", "conf": 0.9, "box": [0.0, 150.0, 40.0, 180.0]},
                       {"tile": "2筒", "conf": 0.9, "box": [42.0, 150.0, 82.0, 180.0]}],
        )
        view = _get(server.base_url, f"/api/glasses/{sid}?t=61.2")
        assert view["saved_mode"] is False and view["saved_mode_enabled"] is False
        assert view["recognition"]["saved"] is False
        assert view["own_hand"] == ["1筒", "2筒"]
        assert view["rivers"]["我"]["auto"] == ["9万"]
        assert "西风" not in view["rivers"]["对家"]["auto"]
    finally:
        server.stop()


def test_saved_mode_hybrid_near_saved_replays_elsewhere_realtime(tmp_path):
    """手动开 saved_mode：记录附近时段回放（有 frame_w/frame_h 能画框），其余时段实时；关掉立即恢复实时。"""
    server, video, ldir = _server(tmp_path)
    try:
        e1 = learning.save_recognition_event(
            video, 60.0, "西风", player="对家", source="origin", confidence=0.9,
            box=[50.0, 50.0, 120.0, 120.0], frame_size=(640, 360), learning_dir=ldir,
        )
        learning.save_recognition_event(
            video, 70.0, "北风", player="我", source="origin", confidence=0.9,
            box=[200.0, 50.0, 270.0, 120.0], frame_size=(640, 360), learning_dir=ldir,
        )
        learning.save_hand_snapshot(video, 60.0, HAND, conf=0.84, learning_dir=ldir)

        sid = server.create_glasses_session("hainan_mahjong", video_name="tiny.mp4", start=50.0, end=90.0, auto_enabled=False)
        rec = server.get_session(sid)
        base = server.base_url
        status, res = _post(base, f"/api/glasses/{sid}/saved_mode", {"t": 61.0, "on": True})
        assert status == 200 and res["view"]["saved_mode_enabled"] is True

        # 记录附近（±5s）→ 回放保存的框
        view = _get(base, f"/api/glasses/{sid}?t=61.0")
        assert view["saved_mode"] is True and view["recognition"]["saved"] is True
        assert view["recognition"]["frame_w"] == 640 and view["recognition"]["frame_h"] == 360
        assert view["own_hand"] == HAND
        row = view["table_tiles"][0]
        assert row["tile"] == "西风" and row["box"] == [50.0, 50.0, 120.0, 120.0]
        assert row["saved_id"] == e1
        assert view["rivers"]["对家"]["auto"] == ["西风"]

        # 只有未来记录（t=57，60 秒的记录还在 3 秒后）→ 当前时点之前没有保存数据，仍走实时
        rec.auto_result = _realtime_auto(
            57.0, table=[{"tile": "3条", "zone": "下家", "zone_source": "origin", "ev_origin": True,
                         "conf": 0.8, "box": [20.0, 20.0, 80.0, 100.0]}],
            hand=["5万"],
        )
        early = _get(base, f"/api/glasses/{sid}?t=57.0")
        assert early["saved_mode"] is False and early["recognition"]["saved"] is False
        assert early["rivers"]["下家"]["auto"] == ["3条"]

        # 远离保存记录（t=85，离 70 有 15 秒）→ 实时识别出框和手牌，不显示回放的旧牌
        rec.auto_result = _realtime_auto(
            85.0, table=[{"tile": "红中", "zone": "下家", "zone_source": "origin", "ev_origin": True,
                         "conf": 0.82, "box": [30.0, 40.0, 90.0, 110.0]}],
            hand=["2条", "6条"],
            hand_rows=[{"tile": "2条", "conf": 0.9, "box": [0.0, 150.0, 40.0, 180.0]},
                       {"tile": "6条", "conf": 0.9, "box": [42.0, 150.0, 82.0, 180.0]}],
        )
        far = _get(base, f"/api/glasses/{sid}?t=85.0")
        assert far["saved_mode"] is False and far["recognition"]["saved"] is False
        assert far["recognition"]["frame_w"] == 320 and far["recognition"]["frame_h"] == 180
        assert far["own_hand"] == ["2条", "6条"]
        assert far["rivers"]["下家"]["auto"] == ["红中"]
        assert far["rivers"]["我"]["auto"] == [] and far["rivers"]["对家"]["auto"] == []

        # 边界：t=74.5 离 70 有 4.5 秒 → 回放；t=76 离 70 有 6 秒 → 实时
        near2 = _get(base, f"/api/glasses/{sid}?t=74.5")
        assert near2["saved_mode"] is True
        rec.auto_result = _realtime_auto(76.0, hand=["7万"])
        after = _get(base, f"/api/glasses/{sid}?t=76.0")
        assert after["saved_mode"] is False and after["own_hand"] == ["7万"]

        # 关掉 saved_mode → 立即恢复实时（不再回放 t=61 附近的保存记录）
        status, res = _post(base, f"/api/glasses/{sid}/saved_mode", {"t": 61.0, "on": False})
        assert status == 200 and res["view"]["saved_mode_enabled"] is False
        rec.auto_result = _realtime_auto(
            61.0, table=[{"tile": "发财", "zone": "上家", "zone_source": "origin", "ev_origin": True,
                         "conf": 0.88, "box": [100.0, 40.0, 160.0, 110.0]}],
            hand=["8万"],
        )
        live = _get(base, f"/api/glasses/{sid}?t=61.0")
        assert live["saved_mode"] is False and live["recognition"]["saved"] is False
        assert live["rivers"]["上家"]["auto"] == ["发财"]
        assert live["rivers"]["对家"]["auto"] == []
        assert live["own_hand"] == ["8万"]
    finally:
        server.stop()


def test_saved_rows_have_frame_size_and_learn_correction_writes_back(tmp_path):
    """回放行带 frame_w/frame_h（学习模式能画框）；点框纠正按 saved_id 走 update_recognition_event 写回。"""
    server, video, ldir = _server(tmp_path)
    try:
        eid = learning.save_recognition_event(
            video, 61.0, "西风", player="对家", source="origin", confidence=0.9,
            box=[50.0, 50.0, 120.0, 120.0], frame_size=(640, 360), learning_dir=ldir,
        )
        sid = server.create_glasses_session("hainan_mahjong", video_name="tiny.mp4", start=55.0, end=70.0, auto_enabled=False)
        base = server.base_url
        _post(base, f"/api/glasses/{sid}/saved_mode", {"t": 62.0, "on": True})
        view = _get(base, f"/api/glasses/{sid}?t=62.0")
        assert view["recognition"]["auto"] is True
        assert view["recognition"]["frame_w"] == 640 and view["recognition"]["frame_h"] == 360
        row = view["table_tiles"][0]
        assert row["box"] == [50.0, 50.0, 120.0, 120.0] and row["saved_id"] == eid

        # HUD 学习卡片点框：带 predicted/prev_tile/saved_id（框没变，只改牌名）
        status, res = _post(base, f"/api/glasses/{sid}/correct", {
            "t": 62.0,
            "table": [{
                "box": [50.0, 50.0, 120.0, 120.0], "predicted": "西风", "prev_tile": "西风",
                "prev_zone": "对家", "saved_id": eid, "tile": "北风", "zone": "",
            }],
        })
        assert status == 200, res
        evs = learning.list_recognition_events(video, learning_dir=ldir)
        assert len(evs) == 1 and evs[0]["id"] == eid and evs[0]["tile"] == "北风"
        assert evs[0]["source"] == "user"
        assert res["view"]["rivers"]["对家"]["auto"] == ["北风"]
        assert res["view"]["table_tiles"][0]["tile"] == "北风"

        # 只带 predicted（没有 prev_tile、没有 saved_id）也能按位置+牌名写回
        status, res = _post(base, f"/api/glasses/{sid}/correct", {
            "t": 62.0,
            "table": [{"box": [50.0, 50.0, 120.0, 120.0], "predicted": "北风", "tile": "南风"}],
        })
        assert status == 200, res
        evs = learning.list_recognition_events(video, learning_dir=ldir)
        assert evs[0]["tile"] == "南风"
    finally:
        server.stop()


def test_saved_auto_frame_size_falls_back_to_video_size(tmp_path):
    server, video, ldir = _server(tmp_path)
    try:
        learning.save_recognition_event(
            video, 61.0, "西风", player="对家", source="origin", confidence=0.9,
            box=[50.0, 50.0, 120.0, 120.0], learning_dir=ldir,   # 没带 frame_size
        )
        sid = server.create_glasses_session("hainan_mahjong", video_name="tiny.mp4", start=55.0, end=70.0, auto_enabled=False)
        base = server.base_url
        _post(base, f"/api/glasses/{sid}/saved_mode", {"t": 62.0, "on": True})
        view = _get(base, f"/api/glasses/{sid}?t=62.0")
        assert view["saved_mode"] is True
        assert view["recognition"]["frame_w"] == 320 and view["recognition"]["frame_h"] == 180
        assert view["table_tiles"][0]["box"] == [50.0, 50.0, 120.0, 120.0]
    finally:
        server.stop()


def test_saved_mode_hand_falls_back_to_realtime_when_no_snapshot(tmp_path):
    """回放取 t_max 最近一条手牌快照；没有快照时退回实时识别手牌；有快照时用快照。"""
    server, video, ldir = _server(tmp_path)
    try:
        learning.save_recognition_event(
            video, 61.0, "西风", player="对家", source="origin", confidence=0.9,
            box=[50.0, 50.0, 120.0, 120.0], frame_size=(640, 360), learning_dir=ldir,
        )
        sid = server.create_glasses_session("hainan_mahjong", video_name="tiny.mp4", start=55.0, end=70.0, auto_enabled=False)
        rec = server.get_session(sid)
        rec.auto_result = _realtime_auto(61.0, hand=["1万", "2万"])
        base = server.base_url
        _post(base, f"/api/glasses/{sid}/saved_mode", {"t": 61.2, "on": True})
        view = _get(base, f"/api/glasses/{sid}?t=61.2")
        assert view["saved_mode"] is True
        assert view["rivers"]["对家"]["auto"] == ["西风"]
        assert view["own_hand"] == ["1万", "2万"]     # 没有快照 → 退回实时识别手牌
        assert any("没有保存的手牌快照" in n for n in view["notes"])
    finally:
        server.stop()

    # 有快照时优先用快照
    (tmp_path / "second").mkdir()
    server2, video2, ldir2 = _server(tmp_path / "second")
    try:
        learning.save_recognition_event(
            video2, 61.0, "西风", player="对家", source="origin", confidence=0.9,
            box=[50.0, 50.0, 120.0, 120.0], frame_size=(640, 360), learning_dir=ldir2,
        )
        learning.save_hand_snapshot(video2, 60.0, HAND, conf=0.84, learning_dir=ldir2)
        sid2 = server2.create_glasses_session("hainan_mahjong", video_name="tiny.mp4", start=55.0, end=70.0, auto_enabled=False)
        rec2 = server2.get_session(sid2)
        rec2.auto_result = _realtime_auto(61.0, hand=["1万", "2万"])
        _post(server2.base_url, f"/api/glasses/{sid2}/saved_mode", {"t": 61.2, "on": True})
        view2 = _get(server2.base_url, f"/api/glasses/{sid2}?t=61.2")
        assert view2["saved_mode"] is True
        assert view2["own_hand"] == HAND
    finally:
        server2.stop()


def test_hand_snapshot_dedupes_same_signature_within_60s(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 10)
    ldir = tmp_path / "learning"
    tiles = ["1万", "2万", "3万"]
    assert learning.save_hand_snapshot(video, 60.0, tiles, learning_dir=ldir) > 0
    assert learning.save_hand_snapshot(video, 61.0, tiles, learning_dir=ldir) == 0
    assert learning.save_hand_snapshot(video, 100.0, tiles, learning_dir=ldir) == 0     # 40 秒内同签名去重
    assert learning.save_hand_snapshot(video, 121.0, tiles, learning_dir=ldir) > 0     # 超过 60 秒再存一条
    changed = tiles + ["4万"]
    assert learning.save_hand_snapshot(video, 122.0, changed, learning_dir=ldir) > 0   # 手牌变化立即保存
    assert learning.latest_hand_snapshot(video, t_max=121.5, learning_dir=ldir)["tiles"] == tiles
    assert learning.latest_hand_snapshot(video, t_max=125.0, learning_dir=ldir)["tiles"] == changed


def test_auto_worker_hybrid_keeps_running_and_resumes_realtime(tmp_path):
    """saved_mode 开启时 worker 不停转：保存记录附近桶走回放（不跑模型），其余桶实时识别；关掉立即实时。"""
    import threading
    import time as _time

    import mahjong.vision_auto as vision_auto
    from mahjong.live_server import _auto_worker

    server, video, ldir = _server(tmp_path)
    results: list[float] = []

    class _FakeEngine:
        available = True

        def warmup(self):
            return True

        def analyze_frame(self, frame, rules_, fast=False):
            results.append(float(frame[0, 0, 0]))
            return {"hand": [], "hand_tiles": [], "hand_conf": 0.0, "table": [], "table_by_zone": {}, "n_dets": 0}

    def _wait_for(cond, timeout, message):
        """条件轮询（替代硬编码 sleep，消除时序抖动；断言本身不放宽）。"""
        deadline = _time.monotonic() + timeout
        while _time.monotonic() < deadline:
            if cond():
                return True
            _time.sleep(0.05)
        return False

    orig_get_engine = vision_auto.get_vision_engine
    vision_auto.get_vision_engine = lambda: _FakeEngine()  # type: ignore[assignment]
    worker = None
    try:
        # 保存记录在 t=52（片段 50~70 内）
        learning.save_recognition_event(
            video, 52.0, "西风", player="对家", source="origin", confidence=0.9,
            box=[50.0, 50.0, 120.0, 120.0], frame_size=(320, 180), learning_dir=ldir,
        )
        sid = server.create_glasses_session("hainan_mahjong", video_name="tiny.mp4", start=50.0, end=70.0, auto_enabled=False)
        rec = server.get_session(sid)
        rec.saved_mode = True
        rec.saved_cutoff_ids = (-1, -1)
        rec.target_t = 52.0
        worker = threading.Thread(target=_auto_worker, args=(rec,), daemon=True)
        worker.start()
        assert _wait_for(lambda: rec.auto_status == "running", 8.0, "worker 未进入 running"), \
            f"识别线程状态未到 running：{rec.auto_status}"
        assert worker.is_alive(), "saved_mode 开启时识别线程不应退出"
        # 回放段：给足时间让「如果误跑模型」必然暴露（负断言只能等固定窗口，但状态类断言不依赖它）
        _time.sleep(1.2)
        assert results == [], f"保存记录附近桶不应重复跑模型：{results}"
        assert rec.auto_result is None

        # 换到远离保存记录的时段（65s）→ 恢复实时识别
        rec.target_t = 65.0
        assert _wait_for(lambda: bool(results), 8.0, "离开保存记录时段后应恢复实时识别"), \
            "离开保存记录时段后仍无模型调用"
        assert _wait_for(lambda: rec.auto_result is not None and float(rec.auto_result.get("t", -1)) >= 64.0,
                         4.0, "auto_result 应落到 65s 时段"), \
            f"auto_result 未落到新时段：{rec.auto_result}"
        assert worker.is_alive()

        # 回到保存记录附近、关掉 saved_mode → 立即实时识别该时段
        n_before = len(results)
        rec.target_t = 52.0
        _time.sleep(0.6)
        assert len(results) == n_before, "saved_mode 开启时保存记录附近仍走回放"
        rec.saved_mode = False
        assert _wait_for(lambda: len(results) > n_before, 8.0, "关掉 saved_mode 后应立即恢复实时识别"), \
            "关掉 saved_mode 后模型调用未恢复"
        assert _wait_for(lambda: rec.auto_result is not None and 50.0 <= float(rec.auto_result.get("t", -1)) <= 53.0,
                         4.0, "auto_result 应落回 52s 时段"), \
            f"auto_result 未落回保存时段：{rec.auto_result}"
    finally:
        if worker is not None:
            rec.auto_stop.set()
            worker.join(timeout=3.0)
        vision_auto.get_vision_engine = orig_get_engine  # type: ignore[assignment]
        server.stop()


def test_glasses_page_has_resume_live_button_and_saved_row_fields():
    from mahjong.glasses_page import render_glasses_page

    html = render_glasses_page("sid1", {
        "session_id": "sid1", "video_name": "x.mp4", "start_time": 0, "end_time": 60,
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tiles": ["1万", "2万"]},
    })
    for token in ("btn-resume-live", "恢复实时识别", "saved_id: row.saved_id", 'id="saved-mode-toggle"'):
        assert token in html
    # 默认不勾选“使用已保存的识别结果”
    assert 'id="saved-mode-toggle" checked' not in html
