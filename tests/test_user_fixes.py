# -*- coding: utf-8 -*-
"""用户反馈问题的回归测试（2026-12-20）：

1. 诊断面板点开后不能被下一次轮询自动关掉；
2. “待确认”的牌选归属时，即使选的正好等于隐藏的区域猜测也必须生效；
3. 手动保存手牌只作用于保存时刻附近，不能把整段视频的手牌都锁成同一组；
4. 手牌锁定后，连续稳定且清晰的新手牌（张数不同/多张不同）可以重新锁定；
5. 三张相同/连续的牌同时出现并紧挨着 → 完整可见的副露（碰/吃/杠），不强制要求有刚消失的弃牌；
   但三家先后打出、相隔较久的相邻弃牌不能误认成吃；
6. 桌面挤牌：中心落在另一个尺寸相近的框内的错位框按同一张牌去重。
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

import pytest

from mahjong.glasses_page import render_glasses_page
from mahjong.live_server import LiveServer
from mahjong.table_memory import HandLock, TableMemory
from mahjong.tiles import BASIC_TILE_NAMES
from mahjong.vision_auto import _dedupe_rows

COPIES = {tile: 4 for tile in BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]
WHITE = "白板"


def _det(tile, x, y=300, zone="我", conf=0.9, w=80, h=110, **extra):
    row = {"tile": tile, "conf": conf, "box": [x, y, x + w, y + h], "zone": zone}
    row.update(extra)
    return row


def _mem():
    return TableMemory(COPIES, turn_order=("我", "下家", "对家", "上家"), start_player="我")


def _make_tiny_video(path, frames=320, fps=10.0):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 180))
    if not writer.isOpened():
        pytest.skip("当前 OpenCV 无法写入测试视频")
    for _ in range(frames):
        writer.write(np.full((180, 320, 3), (40, 110, 60), dtype=np.uint8))
    writer.release()
    return path


class _Client:
    def __init__(self, base):
        self.base = base

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))

    def post(self, path, data):
        req = urllib.request.Request(
            self.base + path, data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))


@pytest.fixture()
def glasses_server(tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4")
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games")
    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=30.0, auto_enabled=False,
        )
        yield server, _Client(server.base_url), sid
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# 1) 诊断面板
# ---------------------------------------------------------------------------

def test_diag_panel_is_not_closed_by_polling_render():
    """setDiagUi 在每次轮询 render() 里都会调用：不能无条件把 diagPanelOpen 置 false。"""
    html = render_glasses_page("sid_test", {
        "session_id": "sid_test", "video_name": "tiny.mp4", "start_time": 0.0, "end_time": 60.0,
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136, "tiles": []},
    })
    m = re.search(r"function setDiagUi\(on\)\{(.*?)\n  \}", html, re.S)
    assert m, "页面里找不到 setDiagUi"
    body = m.group(1)
    # 只在 !diagMode 分支里收起；开启（或保持开启）时不再重置
    first_reset = body.find("diagPanelOpen = false")
    off_branch = body.find("if (!diagMode)")
    assert off_branch >= 0 and first_reset > off_branch
    assert "if (on && !was) diagPanelOpen = true" in body
    # 自动识别的副露要在牌河区域显示出来，而不是只写在分析提示里
    assert "autoMeldChip" in html and "自动副露" in html
    # 学习模式只让左下角记牌器不拦截点击；眼镜提示面板必须保持可点/可拖/可拉伸
    assert "body.learn-mode #counter-panel{pointer-events:none;opacity:.42}" in html
    assert "body.learn-mode #hud-panel{pointer-events:none}" not in html
    assert "body.learn-mode #hud-panel{pointer-events:auto}" in html
    assert "learn-hand-toggle" in html


def test_learn_card_sends_uncertain_zone_as_empty_prev_zone():
    html = render_glasses_page("sid_test", {
        "session_id": "sid_test", "video_name": "tiny.mp4", "start_time": 0.0, "end_time": 60.0,
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136, "tiles": []},
    })
    assert "prev_zone: row.zone_uncertain ? '' : (row.zone || '')" in html
    assert "prev_zone_uncertain: !!row.zone_uncertain" in html


# ---------------------------------------------------------------------------
# 2) 待确认的牌确认归属：隐藏区域猜测等于所选归属也要生效
# ---------------------------------------------------------------------------

def _feed_uncertain_tile(server, sid):
    rec = server.get_session(sid)
    rec.auto_enabled = True
    rec.auto_status = "running"
    memory = _mem()
    rec.table_memory = memory
    rows = [_det("红中", 900, 300, zone="我", origin_zone="", origin_conf=0.0)]
    memory.update(1.0, rows, hand_tiles=HAND)
    memory.update(1.5, rows, hand_tiles=HAND)
    visible = memory.rows()
    assert visible and visible[0]["tile"] == "红中"
    assert visible[0]["zone"] == "我" and visible[0]["zone_uncertain"] is True
    rec.auto_result = {
        "ok": True, "t": 1.5, "status": "running",
        "hand_tiles": HAND, "hand": [], "hand_conf": 0.8, "hand_locked": True, "hand_lock_t": 1.0,
        "table": visible, "table_tracks": visible, "table_by_zone": {},
        "melds": [], "turn": memory.summary(), "frame_w": 1920, "frame_h": 1080,
    }
    return visible[0]


def test_confirm_zone_equal_to_hidden_region_guess_is_applied(glasses_server):
    server, client, sid = glasses_server
    row = _feed_uncertain_tile(server, sid)
    # 旧前端：prev_zone 直接带上了内部区域猜测“我”，用户选“我”确认归属
    status, res = client.post(f"/api/glasses/{sid}/correct", {"t": 1.5, "table": [{
        "box": row["box"], "predicted": "红中", "prev_tile": "红中", "prev_zone": "我",
        "tile": "红中", "zone": "我", "delete": False,
    }]})
    assert status == 200, res
    assert "没有改动" not in res["message"], res["message"]
    tile = next(t for t in res["view"]["table_tiles"] if t["tile"] == "红中")
    assert tile["zone"] == "我" and tile["zone_uncertain"] is False and tile["corrected"] is True
    # 再确认一次同样的归属 = 真的没有改动
    status, res2 = client.post(f"/api/glasses/{sid}/correct", {"t": 1.5, "table": [{
        "box": row["box"], "predicted": "红中", "prev_tile": "红中", "prev_zone": "我",
        "tile": "红中", "zone": "我", "delete": False,
    }]})
    assert status == 200 and "没有改动" in res2["message"]


def test_confirm_zone_from_new_frontend_flag(glasses_server):
    """新前端：待确认牌 prev_zone 为空并带 prev_zone_uncertain，只选归属也要生效。"""
    server, client, sid = glasses_server
    row = _feed_uncertain_tile(server, sid)
    status, res = client.post(f"/api/glasses/{sid}/correct", {"t": 1.5, "table": [{
        "box": row["box"], "predicted": "红中", "prev_tile": "红中", "prev_zone": "",
        "prev_zone_uncertain": True, "tile": "红中", "zone": "我", "delete": False,
    }]})
    assert status == 200 and "没有改动" not in res["message"], res
    tile = next(t for t in res["view"]["table_tiles"] if t["tile"] == "红中")
    assert tile["zone"] == "我" and tile["zone_uncertain"] is False


# ---------------------------------------------------------------------------
# 3) 手动手牌纠正只在保存时刻附近生效
# ---------------------------------------------------------------------------

def test_manual_hand_override_is_time_scoped(glasses_server):
    server, client, sid = glasses_server
    rec = server.get_session(sid)
    rec.auto_enabled = True
    rec.auto_status = "running"
    rec.auto_result = {
        "ok": True, "t": 2.0, "status": "running",
        "hand_tiles": ["1万"], "hand": [{"tile": "1万", "conf": 0.7, "box": [0, 0, 1, 1]}],
        "hand_conf": 0.7, "hand_locked": True, "hand_lock_t": 2.0,
        "table": [], "table_tracks": [], "table_by_zone": {}, "melds": [], "turn": {},
        "frame_w": 1920, "frame_h": 1080,
    }
    bad_hand = "7万 西风 2筒 8万 5条 白板 2万 8万 1筒 2万"
    status, res = client.post(f"/api/glasses/{sid}/hand", {"t": 2.0, "tiles": bad_hand, "remember": False})
    assert status == 200, res
    assert "±3 秒" in res["message"]
    assert res["view"]["own_hand"] == bad_hand.split()
    # 手动纠正后不再显示“平均置信度 0.00 / 已锁定 t=0.0s”
    assert res["view"]["recognition"]["hand_conf"] == 1.0
    assert res["view"]["recognition"]["hand_lock_t"] == 2.0
    notes = " ".join(res["view"]["notes"])
    assert "平均置信度 1.00" in notes and "平均置信度 0.00" not in notes, notes
    assert "已锁定（t=2.0s" in notes, notes

    # 保存时刻附近：手动结果生效
    near = client.get(f"/api/glasses/{sid}?t=2.0")
    assert near["own_hand"] == bad_hand.split()
    # 离开窗口（同一会话的 6.5 秒处）：手动结果不再生效，显示的是自动识别的 1 张手牌
    far = client.get(f"/api/glasses/{sid}?t=6.5")
    assert far["own_hand"] == ["1万"], far["own_hand"]
    # 20 秒处有锁定的 13 张自动手牌：不能被 2 秒处保存的 10 张覆盖
    rec.auto_result = {
        "ok": True, "t": 20.0, "status": "running",
        "hand_tiles": HAND, "hand": [{"tile": t, "conf": 0.8, "box": [0, 0, 1, 1]} for t in HAND],
        "hand_conf": 0.8, "hand_locked": True, "hand_lock_t": 20.0,
        "table": [], "table_tracks": [], "table_by_zone": {}, "melds": [], "turn": {},
        "frame_w": 1920, "frame_h": 1080,
    }
    later = client.get(f"/api/glasses/{sid}?t=20.0")
    assert later["own_hand"] == HAND
    assert later["own_hand_locked"] is True


def test_manual_hand_save_sets_lock_time_not_zero(glasses_server):
    server, client, sid = glasses_server
    rec = server.get_session(sid)
    rec.hand_lock = HandLock()
    status, res = client.post(f"/api/glasses/{sid}/hand", {
        "t": 4.0, "tiles": "1筒 2筒 3筒 4筒 5筒 6筒 7筒 8筒 9筒 1万 2万 3万 红中", "remember": False,
    })
    assert status == 200, res
    assert rec.hand_lock.locked is True and rec.hand_lock.locked_t == 4.0
    assert rec.manual_override_t == 4.0


# ---------------------------------------------------------------------------
# 4) 手牌锁定后的重锁
# ---------------------------------------------------------------------------

def _hand_rows(tiles, conf=0.85):
    return [{"tile": t, "conf": conf, "box": [40 + 70 * i, 500, 100 + 70 * i, 620]}
            for i, t in enumerate(tiles)]


def test_hand_lock_relocks_when_clear_hand_contradicts_for_several_frames():
    lock = HandLock(lock_frames=2, min_tiles=10, min_conf=0.55)
    ten = HAND[:10]
    lock.update(50.0, _hand_rows(ten, 0.8))
    assert lock.update(51.0, _hand_rows(ten, 0.8))["locked"] is True
    assert lock.tiles == ten
    # 连续两帧看到完整 13 张且很清晰：还不动（防单帧抖动）
    r1 = lock.update(60.0, _hand_rows(HAND, 0.8))
    r2 = lock.update(61.0, _hand_rows(HAND, 0.8))
    assert r1["locked"] and not r1.get("relocked") and lock.tiles == ten
    assert r2["locked"] and not r2.get("relocked") and lock.tiles == ten
    # 第三帧仍一致 → 重新锁定为 13 张
    r3 = lock.update(62.0, _hand_rows(HAND, 0.8))
    assert r3["relocked"] is True and r3["just_locked"] is True
    assert r3["tiles"] == HAND and lock.tiles == HAND and lock.locked_t == 62.0
    # 之后又回到逐帧噪声状态：仍保持 13 张
    r4 = lock.update(63.0, _hand_rows(HAND[:10], 0.3))
    assert r4["tiles"] == HAND and not r4.get("relocked")


def test_hand_lock_does_not_relock_on_single_noisy_frame_or_when_disabled():
    lock = HandLock(lock_frames=2, min_tiles=10, min_conf=0.55)
    lock.reset(HAND, locked_t=10.0)
    other = HAND[:12] + ["9筒"]
    for i in range(2):
        r = lock.update(20.0 + i, _hand_rows(other, 0.8))
        assert r["tiles"] == HAND and not r.get("relocked")
    # 中间夹一帧旧手牌：计数清零，不重锁
    lock.update(22.0, _hand_rows(HAND, 0.8))
    r = lock.update(23.0, _hand_rows(other, 0.8))
    assert r["tiles"] == HAND and not r.get("relocked")
    # 手动纠正/回放锁定时禁止自动重锁
    lock.reset(["1万", "2万", "3万"], locked_t=5.0)
    for i in range(5):
        r = lock.update(30.0 + i, _hand_rows(HAND, 0.9), allow_relock=False)
        assert r["tiles"] == ["1万", "2万", "3万"] and not r.get("relocked")


# ---------------------------------------------------------------------------
# 5) 副露识别
# ---------------------------------------------------------------------------

def test_fully_visible_peng_is_detected_without_missing_discard():
    mem = _mem()
    mem.update(1.0, [], hand_tiles=HAND)   # 已发牌
    trio = [
        _det(WHITE, 500, 100, zone="上家"),
        _det(WHITE, 585, 100, zone="上家"),
        _det(WHITE, 670, 100, zone="上家"),
    ]
    for t in (2.0, 2.5, 3.0, 3.5):
        mem.update(t, trio, hand_tiles=HAND)
    assert len(mem.melds) == 1, mem.melds
    meld = mem.melds[0]
    assert meld["action"] == "peng" and meld["tiles"] == [WHITE, WHITE, WHITE]
    assert meld["from_track_id"] is None and meld["from_player"] == ""
    # 没有手来向证据：归属只是按画面区域猜的，必须标待确认
    assert meld["player"] == "上家" and meld["uncertain"] is True
    assert meld["source"] == "meld_visual"
    assert all(mem.get(tid).meld_id == meld["id"] for tid in meld["track_ids"])
    summary = mem.summary()
    assert summary["next_player"] == "上家" and summary["turn_certain"] is False


def test_fully_visible_chi_with_origin_evidence_is_certain():
    mem = _mem()
    mem.update(1.0, [], hand_tiles=HAND)
    seq = [
        _det("3万", 500, 100, zone="下家", origin_zone="下家", origin_conf=0.9),
        _det("4万", 585, 100, zone="下家", origin_zone="下家", origin_conf=0.9),
        _det("5万", 670, 100, zone="下家", origin_zone="下家", origin_conf=0.9),
    ]
    for t in (2.0, 2.5, 3.0, 3.5):
        mem.update(t, seq, hand_tiles=HAND)
    assert len(mem.melds) == 1, mem.melds
    meld = mem.melds[0]
    assert meld["action"] == "chi" and meld["tile"] == "3万" and meld["tiles"] == ["3万", "4万", "5万"]
    assert meld["player"] == "下家" and meld["uncertain"] is False and meld["source"] == "origin"


def test_adjacent_discards_played_at_different_times_are_not_a_meld():
    """三家先后打出的 3万/4万/5万 落在相邻位置：不是同一时刻出现，不能误认成吃。"""
    mem = _mem()
    mem.update(1.0, [], hand_tiles=HAND)
    t3 = _det("3万", 500, 100, zone="对家")
    t4 = _det("4万", 585, 100, zone="上家")
    t5 = _det("5万", 670, 100, zone="我")
    frames = [
        (2.0, [t3]), (2.5, [t3]),
        (3.0, [t3, t4]), (3.5, [t3, t4]),
        (4.0, [t3, t4, t5]), (4.5, [t3, t4, t5]), (5.0, [t3, t4, t5]),
    ]
    for t, rows in frames:
        mem.update(t, rows, hand_tiles=HAND)
    assert mem.melds == []


# ---------------------------------------------------------------------------
# 6) 桌面挤牌去重
# ---------------------------------------------------------------------------

def test_dedupe_rows_drops_contained_overlapping_box():
    rows = [
        {"tile": "9万", "conf": 0.476, "box": [775.0, 353.0, 877.0, 439.0]},
        {"tile": "6筒", "conf": 0.450, "box": [831.0, 325.0, 930.0, 389.0]},   # 中心落在 9万 框内
        {"tile": "9万", "conf": 0.267, "box": [719.0, 328.0, 825.0, 386.0]},   # 中心也落在 9万 框内
        {"tile": "3筒", "conf": 0.270, "box": [1190.0, 349.0, 1309.0, 429.0]},  # 旁边的另一张牌
    ]
    kept = _dedupe_rows(rows, 0.45)
    assert [r["tile"] for r in kept] == ["9万", "3筒"]


def test_dedupe_rows_keeps_tiles_with_very_different_sizes():
    """大小差太多（>1.8 倍）的框不按包含关系合并，避免把远处大牌和近处小牌并掉。"""
    rows = [
        {"tile": "1条", "conf": 0.60, "box": [1060.0, 298.0, 1172.0, 350.0]},
        {"tile": "9筒", "conf": 0.50, "box": [982.0, 315.0, 1117.0, 400.0]},
    ]
    kept = _dedupe_rows(rows, 0.45)
    assert len(kept) == 2
