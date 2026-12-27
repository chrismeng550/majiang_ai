# -*- coding: utf-8 -*-
"""跨帧牌名多数投票（mahjong.tile_vote.TileVoter）与牌桌记忆锁定门槛的单元测试。"""
from __future__ import annotations

from pathlib import Path

import pytest

from mahjong.table_memory import TableMemory
from mahjong.tile_vote import TileVoter
from mahjong.tiles import BASIC_TILE_NAMES

COPIES = {tile: 4 for tile in BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]


def _row(tile, x=300, y=300, conf=0.9, w=80, h=110):
    return {"box": [x, y, x + w, y + h], "tile": tile, "conf": conf}


def test_single_observation_passes_through():
    voter = TileVoter()
    rows = [_row("南风")]
    voter.vote(10.0, rows)
    assert rows[0]["tile"] == "南风"
    assert rows[0]["vote_n"] == 1
    assert "tile_raw" not in rows[0]


def test_majority_vote_across_three_frames():
    """第 1 帧南风、第 2/3 帧西风 → 多数票西风；改判时原牌名记在 tile_raw。"""
    voter = TileVoter()
    r1 = [_row("南风")]
    voter.vote(10.0, r1)
    assert r1[0]["tile"] == "南风"
    r2 = [_row("西风")]
    voter.vote(10.25, r2)
    assert r2[0]["tile"] == "西风"          # 平票：保留当前帧牌名
    assert r2[0]["vote_n"] == 2
    r3 = [_row("西风")]
    voter.vote(10.5, r3)
    assert r3[0]["tile"] == "西风"
    assert r3[0]["vote_n"] == 3 and r3[0]["vote_share"] == pytest.approx(0.667, abs=0.002)
    # 另一组：南风、南风、西风 → 多数仍是南风，第 3 帧被改回南风
    v2 = TileVoter()
    for t, tile in ((20.0, "南风"), (20.25, "南风")):
        v2.vote(t, [_row(tile)])
    r = [_row("西风")]
    v2.vote(20.5, r)
    assert r[0]["tile"] == "南风" and r[0]["tile_raw"] == "西风" and r[0]["vote_n"] == 3


def test_tie_breaks_by_conf_sum():
    """两帧各一票（平票）时取 conf 总和更高者，而不是看当前帧。"""
    voter = TileVoter()
    voter.vote(10.0, [_row("西风", conf=0.9)])
    r = [_row("南风", conf=0.4)]
    voter.vote(10.25, r)
    assert r[0]["tile"] == "西风" and r[0]["tile_raw"] == "南风"


def test_same_frame_close_rows_do_not_merge_votes():
    """同一帧里挨得近的两行（中心距 20px < 45px）不能互相串票；下一帧仍各自记各自的票。"""
    voter = TileVoter()
    f1 = [_row("1万", x=300), _row("9万", x=320)]     # 中心 340 / 360，相距 20px
    voter.vote(10.0, f1)
    assert [r["tile"] for r in f1] == ["1万", "9万"]
    f2 = [_row("1万", x=300), _row("9万", x=320)]
    voter.vote(10.25, f2)
    assert [r["tile"] for r in f2] == ["1万", "9万"]
    f3 = [_row("1万", x=300), _row("9万", x=320)]
    voter.vote(10.5, f3)
    assert [r["tile"] for r in f3] == ["1万", "9万"]
    assert voter.slot_count() == 2


def test_window_expiry_starts_new_slot():
    voter = TileVoter(window_s=1.0)
    voter.vote(10.0, [_row("南风")])
    r = [_row("西风")]
    voter.vote(12.0, r)        # 超过窗口：旧 slot 过期，重新开始计票
    assert r[0]["tile"] == "西风" and r[0]["vote_n"] == 1


def test_reset_clears_votes():
    voter = TileVoter()
    voter.vote(10.0, [_row("南风")])
    voter.vote(10.25, [_row("南风")])
    assert voter.slot_count() == 1
    voter.reset()
    assert voter.slot_count() == 0
    r = [_row("西风")]
    voter.vote(10.5, r)
    assert r[0]["tile"] == "西风" and r[0]["vote_n"] == 1


def test_slot_tile_returns_settled_majority():
    voter = TileVoter()
    ids = voter.vote(10.0, [_row("南风")])
    sid = ids[0]
    voter.vote(10.25, [_row("西风")])
    voter.vote(10.5, [_row("西风")])
    assert voter.slot_tile(sid, "南风") == "西风"


# ---------------------------------------------------------------------------
# 牌桌记忆：锁定牌名至少看 lock_min_hits 帧（跨帧票数），2 帧不再直接定死
# ---------------------------------------------------------------------------

def _det(tile, x=100, y=300, w=80, h=110, zone="对家", conf=0.9):
    return {"tile": tile, "conf": conf, "box": [x, y, x + w, y + h], "zone": zone}


def _upd(mem, t, rows, **kw):
    kw.setdefault("hand_tiles", HAND)
    return mem.update(t, rows, **kw)


def test_lock_waits_for_lock_min_hits_frames():
    mem = TableMemory(COPIES, turn_order=("我", "下家", "对家", "上家"), start_player="我", lock_min_hits=3)
    rows = [_det("9万", 100)]
    _upd(mem, 1.0, rows)
    _upd(mem, 1.25, rows)
    tr = [t for t in mem._live() if t.label or t.votes][0]
    assert tr.label is None, "2 帧不应锁定牌名（lock_min_hits=3）"
    _upd(mem, 1.5, rows)
    tr = [t for t in mem._live() if t.label or t.votes][0]
    assert tr.label == "9万", "看够 3 帧后按多数票锁定"


def test_lock_min_hits_configurable():
    mem = TableMemory(COPIES, turn_order=("我", "下家", "对家", "上家"), start_player="我", lock_min_hits=2)
    rows = [_det("9万", 100)]
    _upd(mem, 1.0, rows)
    _upd(mem, 1.25, rows)
    tr = [t for t in mem._live() if t.label or t.votes][0]
    assert tr.label == "9万", "显式 lock_min_hits=2 时保持旧行为（2 帧锁定）"


def test_out_of_order_probe_frames_accumulate():
    """暂停补帧的时间戳可能回看（1.0 → 0.65 → 1.35）：回看帧应并入同一个 slot，不另起炉灶。"""
    voter = TileVoter()
    a = [_row("南风")]
    voter.vote(1.0, a)
    b = [_row("西风")]
    voter.vote(0.65, b)
    c = [_row("西风")]
    voter.vote(1.35, c)
    assert voter.slot_count() == 1
    assert c[0]["vote_n"] == 3 and c[0]["tile"] == "西风"
    assert b[0]["tile"] == "西风"        # 平票：conf 相同保留当前帧牌名


# ---------------------------------------------------------------------------
# 集成：识别线程 _auto_worker 里手牌行经过 TileVoter 多数票
# ---------------------------------------------------------------------------

def _make_frame_video(path, frames=120, fps=10.0, size=(160, 120)):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        pytest.skip("当前 OpenCV 无法写入测试视频")
    w, h = size
    for i in range(frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = (i % 256, 90, 150)     # 像素值 = 帧号，供假引擎识别“第几帧”
        writer.write(frame)
    writer.release()
    return path


def test_auto_worker_hand_rows_go_through_tile_voter(tmp_path):
    """第 10 帧（t=1.0）手牌认成南风，前后补帧（第 6/13 帧）认成西风 → 多数票西风。"""
    import threading
    import time as _time

    from mahjong.live import build_simulated_document
    from mahjong.live_server import LiveSessionRecord, _auto_worker
    from mahjong.rules import load_rules

    rules = load_rules(Path(__file__).resolve().parents[1] / "config" / "hainan_rules.json")
    video = _make_frame_video(tmp_path / "vote.mp4", frames=120, fps=10.0, size=(160, 120))
    doc = build_simulated_document(rules, 0.0, 12.0, seed=3)

    class _FakeEngine:
        available = True

        def warmup(self):
            return True

        def analyze_frame(self, frame, rules_, fast=False, **kw):
            idx = int(frame[0, 0, 0])
            tile = "南风" if idx == 10 else "西风"
            row = {"tile": tile, "conf": 0.9, "box": [20.0, 20.0, 100.0, 110.0]}
            return {"hand": [row], "hand_tiles": [tile], "hand_conf": 0.9,
                    "table": [], "table_by_zone": {}, "n_dets": 0}

    record = LiveSessionRecord(
        session_id="vote01",
        video_path=str(video),
        start_time=0.0,
        end_time=12.0,
        doc=doc,
        mode="sim",
        video_name="vote.mp4",
        analysis=None,  # type: ignore[arg-type]
        auto_enabled=True,
        auto_status="warming",
        target_t=1.0,
        learning_dir=str(tmp_path / "learning"),   # 不碰用户 data/learning
    )

    import mahjong.vision_auto as vision_auto

    orig_get_engine = vision_auto.get_vision_engine
    vision_auto.get_vision_engine = lambda: _FakeEngine()  # type: ignore[assignment]
    try:
        worker = threading.Thread(target=_auto_worker, args=(record,), daemon=True)
        worker.start()
        # 2026-12-27 新铁律（禁读未来探针帧、禁 input_t≠t）：按真实播放顺序推进 target_t，
        # 依次处理过去帧 0.65(idx 6→西风)、当前帧 1.0(idx 10→南风)、过去帧 1.2(idx 12→西风)，
        # 三张都是 <= 当前播放时刻的因果帧，由 TileVoter 跨帧多数票压掉单帧“南风”。
        _deadline = _time.monotonic() + 12.0
        for step_t in (0.65, 1.0, 1.2):
            record.target_t = step_t
            while _time.monotonic() < _deadline:
                with record.auto_lock:
                    _r = record.auto_result
                if _r is not None and float(_r.get("t", -1.0)) >= step_t - 1e-3 and not _r.get("fast"):
                    break
                _time.sleep(0.05)
        _deadline2 = _time.monotonic() + 4.0
        while _time.monotonic() < _deadline2:
            with record.auto_lock:
                _r = record.auto_result
            if (_r is not None and _r.get("input_t") == 1.2
                    and _r.get("hand_tiles") == ["西风"]):
                break
            _time.sleep(0.05)
        record.auto_stop.set()
        worker.join(timeout=3.0)
    finally:
        vision_auto.get_vision_engine = orig_get_engine  # type: ignore[assignment]

    assert record.auto_result is not None
    # 因果帧多数票（西风 2 : 南风 1）进入手牌稳定器 → 锁定手牌为西风
    assert record.auto_result["hand_tiles"] == ["西风"], record.auto_result.get("hand_tiles")
    # 严禁未来帧冒充当前画面：t 与 input_t 必须一致且等于当前显示帧时刻
    assert record.auto_result["t"] == 1.2
    assert record.auto_result.get("input_t") == 1.2, record.auto_result.get("input_t")
    assert record.tile_voter is not None and record.tile_voter.slot_count() >= 1
