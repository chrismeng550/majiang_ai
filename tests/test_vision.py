# -*- coding: utf-8 -*-
"""视觉识别接口与多帧稳定器测试。"""
import json

import pytest

from mahjong.events import Event
from mahjong.state import GameState
from mahjong.vision import (
    BBox,
    Detection,
    FrameObservation,
    NullVisionRecognizer,
    RecognitionCandidate,
    TemporalEventStabilizer,
    VisionRecognizer,
    load_observations_jsonl,
    save_observations_jsonl,
)


def make_det(tile="1万", conf=0.9, frame=0, ts=0.0, player="下家", action="discard",
             x=0.0, y=0.0, w=10.0, h=10.0):
    return Detection(tile=tile, confidence=conf, bbox=BBox(x, y, w, h),
                     frame_index=frame, timestamp=ts, player=player, action_hint=action)


def make_obs(frame=0, ts=0.0, detections=None, path=""):
    return FrameObservation(frame_index=frame, timestamp=ts, detections=detections or [], frame_path=path)


# ---------------------------------------------------------------------------
# BBox / Detection / FrameObservation
# ---------------------------------------------------------------------------

def test_bbox_geometry():
    box = BBox(0, 0, 10, 10)
    assert box.area == 100
    assert box.center == (5.0, 5.0)
    assert box.iou(box) == 1.0
    assert box.iou(BBox(20, 20, 10, 10)) == 0.0
    assert box.iou(BBox(5, 0, 10, 10)) == pytest.approx(50 / 150)
    assert BBox.from_list([1, 2, 3, 4]).to_list() == [1.0, 2.0, 3.0, 4.0]
    with pytest.raises(ValueError):
        BBox(0, 0, -1, 10)
    with pytest.raises(ValueError):
        BBox(float("nan"), 0, 10, 10)
    with pytest.raises(ValueError):
        BBox.from_list([1, 2, 3])


def test_detection_validation_and_roundtrip():
    det = make_det(tile="一万", conf=0.85, frame=3, ts=0.5, player="对家")
    assert det.tile == "1万"
    data = det.to_dict()
    assert data["player"] == "对家"
    restored = Detection.from_dict(data)
    assert restored.to_dict() == data
    json.dumps(data, ensure_ascii=False)
    with pytest.raises(ValueError):
        make_det(conf=1.2)
    with pytest.raises(ValueError):
        make_det(player="旁家")
    with pytest.raises(ValueError):
        make_det(action="fly")
    with pytest.raises(ValueError):
        make_det(frame=-1)
    with pytest.raises(ValueError):
        make_det(ts=-1)
    with pytest.raises(ValueError):
        Detection("1万", 0.9, "not bbox", 0, 0)  # type: ignore[arg-type]


def test_frame_observation_validation_and_roundtrip():
    det = make_det(frame=2, ts=0.2)
    obs = make_obs(frame=2, ts=0.2, detections=[det], path="a.jpg")
    data = obs.to_dict()
    restored = FrameObservation.from_dict(data)
    assert restored.to_dict() == data
    with pytest.raises(ValueError, match="frame_index"):
        make_obs(frame=1, ts=0.2, detections=[det])
    with pytest.raises(ValueError, match="timestamp"):
        make_obs(frame=2, ts=0.3, detections=[det])
    with pytest.raises(TypeError):
        make_obs(frame=2, ts=0.2, detections=["bad"])  # type: ignore[list-item]


def test_null_recognizer_raises():
    recognizer = NullVisionRecognizer()
    assert isinstance(recognizer, VisionRecognizer)
    with pytest.raises(NotImplementedError, match="尚未训练"):
        recognizer.recognize(None, 0, 0.0)


# ---------------------------------------------------------------------------
# 多帧稳定器
# ---------------------------------------------------------------------------

def test_stabilizer_requires_min_hits():
    stab = TemporalEventStabilizer(min_hits=3, max_gap_seconds=1.5, min_confidence=0.75)
    emitted = []
    for i in range(3):
        obs = make_obs(i, i * 0.2, [make_det(conf=[0.9, 0.8, 1.0][i], frame=i, ts=i * 0.2)])
        emitted.extend(stab.update(obs))
        if i < 2:
            assert emitted == []
    assert len(emitted) == 1
    cand = emitted[0]
    assert cand.tile == "1万" and cand.player == "下家"
    assert cand.hits == 3
    assert cand.confidence == pytest.approx(0.9)
    assert cand.frame_indices == [0, 1, 2]
    assert cand.first_timestamp == 0.0 and cand.last_timestamp == pytest.approx(0.4)
    assert cand.status == "pending_review"
    assert stab.pending_candidates() == [cand]
    # 已输出的轨迹不会重复输出
    emitted.extend(stab.update(make_obs(3, 0.6, [make_det(conf=0.95, frame=3, ts=0.6)])))
    assert len(stab.candidates) == 1


def test_stabilizer_min_hits_one_emits_immediately():
    stab = TemporalEventStabilizer(min_hits=1)
    emitted = stab.update(make_obs(0, 0.0, [make_det(conf=0.8)]))
    assert len(emitted) == 1
    assert emitted[0].hits == 1


def test_stabilizer_does_not_count_duplicate_detections_in_same_frame():
    stab = TemporalEventStabilizer(min_hits=2, iou_threshold=0.3)
    # 同一帧里同一位置出现两次重复检测，不能算作 2 次多帧命中
    dup = [make_det(conf=0.9, frame=0, ts=0.0), make_det(conf=0.85, frame=0, ts=0.0, x=1.0)]
    assert stab.update(make_obs(0, 0.0, dup)) == []
    assert stab.candidates == []
    # 下一帧再次检测到同一目标，才形成候选
    emitted = stab.update(make_obs(1, 0.2, [make_det(conf=0.9, frame=1, ts=0.2)]))
    assert len(emitted) == 1
    assert emitted[0].hits == 2
    assert emitted[0].frame_indices == [0, 1]


def test_stabilizer_ignores_low_confidence():
    stab = TemporalEventStabilizer(min_hits=2, min_confidence=0.75)
    for i in range(10):
        emitted = stab.update(make_obs(i, i * 0.2, [make_det(conf=0.74, frame=i, ts=i * 0.2)]))
        assert emitted == []
    assert stab.candidates == []
    assert len(stab.low_confidence_detections) == 10
    assert all("低于阈值" in item["reason"] for item in stab.low_confidence_detections)


def test_stabilizer_separates_tracks_by_position_tile_player_action():
    stab = TemporalEventStabilizer(min_hits=2, iou_threshold=0.3)
    emitted = []
    for frame in range(2):
        ts = frame * 0.5
        dets = [
            make_det(tile="1万", frame=frame, ts=ts, x=0, y=0),
            make_det(tile="1万", frame=frame, ts=ts, x=100, y=0),      # 不同位置
            make_det(tile="1万", frame=frame, ts=ts, player="对家", x=0, y=0),  # 不同玩家
            make_det(tile="1万", frame=frame, ts=ts, action="draw", x=0, y=0),  # 不同动作
            make_det(tile="2万", frame=frame, ts=ts, x=0, y=0),        # 不同牌
        ]
        emitted.extend(stab.update(make_obs(frame, ts, dets)))
    assert len(emitted) == 5
    keys = {(c.tile, c.player, c.action_hint, round(c.bbox.x)) for c in emitted}
    assert len(keys) == 5


def test_stabilizer_expires_old_tracks():
    stab = TemporalEventStabilizer(min_hits=2, max_gap_seconds=1.0)
    assert stab.update(make_obs(0, 0.0, [make_det(frame=0, ts=0.0)])) == []
    # 间隔 3 秒，旧轨迹过期，不能与第一次命中合并
    assert stab.update(make_obs(30, 3.0, [make_det(frame=30, ts=3.0)])) == []
    # 紧接着再命中一次才形成候选
    emitted = stab.update(make_obs(31, 3.5, [make_det(frame=31, ts=3.5)]))
    assert len(emitted) == 1
    assert emitted[0].hits == 2
    assert emitted[0].frame_indices == [30, 31]


def test_stabilizer_invalid_config():
    with pytest.raises(ValueError):
        TemporalEventStabilizer(min_hits=0)
    with pytest.raises(ValueError):
        TemporalEventStabilizer(max_gap_seconds=0)
    with pytest.raises(ValueError):
        TemporalEventStabilizer(min_confidence=1.5)
    with pytest.raises(ValueError):
        TemporalEventStabilizer(iou_threshold=-0.1)
    with pytest.raises(TypeError):
        TemporalEventStabilizer().update("not observation")  # type: ignore[arg-type]


def test_confirm_candidate_creates_confirmed_event():
    stab = TemporalEventStabilizer(min_hits=2)
    for i in range(2):
        stab.update(make_obs(i, i * 0.5, [make_det(conf=0.88, frame=i, ts=i * 0.5)], path="frames/a.jpg"))
    cand = stab.candidates[0]
    event = stab.confirm(cand, reviewer_note="人工核对通过")
    assert isinstance(event, Event)
    assert event.confirmed is True
    assert event.source == "vision"
    assert event.action == "discard"
    assert event.tile == "1万" and event.player == "下家"
    assert event.frame_index == 1
    assert event.frame_path == "frames/a.jpg"
    assert event.bbox == [0.0, 0.0, 10.0, 10.0]
    assert "人工核对通过" in event.note
    assert cand.status == "confirmed"
    assert stab.pending_candidates() == []
    with pytest.raises(ValueError, match="不能重复确认"):
        stab.confirm(cand)
    with pytest.raises(ValueError, match="不能拒绝"):
        stab.reject(cand)


def test_reject_candidate():
    stab = TemporalEventStabilizer(min_hits=1)
    stab.update(make_obs(0, 0.0, [make_det()]))
    cand = stab.candidates[0]
    stab.reject(cand)
    assert cand.status == "rejected"
    assert stab.pending_candidates() == []
    with pytest.raises(ValueError):
        stab.confirm(cand)


def test_candidate_without_player_cannot_create_event():
    cand = RecognitionCandidate(
        tile="1万", player=None, action_hint="discard", confidence=0.9, hits=2,
        first_timestamp=0.0, last_timestamp=0.5, frame_indices=[0, 1], bbox=BBox(0, 0, 10, 10),
    )
    with pytest.raises(ValueError, match="缺少玩家"):
        cand.to_event()


def test_candidate_with_full_meld_tiles():
    cand = RecognitionCandidate(
        tile="9条", player="对家", action_hint="peng", confidence=0.95, hits=2,
        first_timestamp=0.0, last_timestamp=0.5, frame_indices=[0, 1], bbox=BBox(0, 0, 10, 10),
        tiles=["9条", "9条", "9条"],
    )
    event = cand.to_event(confirmed=True)
    assert event.tiles == ["9条"] * 3
    assert event.action == "peng"


def test_unconfirmed_candidate_event_does_not_pollute_state(rules):
    stab = TemporalEventStabilizer(min_hits=1)
    stab.update(make_obs(0, 0.0, [make_det(tile="1万", player="下家", action="discard", frame=0, ts=0.0)]))
    cand = stab.candidates[0]
    pending_event = cand.to_event(confirmed=False)
    assert pending_event.confirmed is False
    state = GameState(rules)
    state.apply_event(pending_event)
    assert state.discards["下家"] == []
    assert state.skipped_unconfirmed == 1
    confirmed_event = stab.confirm(cand)
    state.apply_event(confirmed_event)
    assert state.discards["下家"] == ["1万"]
    assert state.conservation_report()["ok"] is True


def test_stabilizer_reset():
    stab = TemporalEventStabilizer(min_hits=1)
    stab.update(make_obs(0, 0.0, [make_det()]))
    stab.reset()
    assert stab.candidates == [] and stab.low_confidence_detections == []
    assert stab.update(make_obs(0, 0.0, [make_det()]))  # 重置后重新输出


# ---------------------------------------------------------------------------
# 观测 JSONL
# ---------------------------------------------------------------------------

def test_observations_jsonl_roundtrip(tmp_path):
    obs = [
        make_obs(0, 0.0, [make_det(frame=0, ts=0.0)], path="a.jpg"),
        make_obs(1, 0.5, [make_det(frame=1, ts=0.5, conf=0.8)], path="b.jpg"),
    ]
    path = tmp_path / "obs.jsonl"
    save_observations_jsonl(obs, path)
    restored = load_observations_jsonl(path)
    assert [o.to_dict() for o in restored] == [o.to_dict() for o in obs]
    with pytest.raises(FileNotFoundError):
        load_observations_jsonl(tmp_path / "missing.jsonl")
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"frame_index": 0}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="第 1 行"):
        load_observations_jsonl(bad)
    with pytest.raises(TypeError):
        save_observations_jsonl(["bad"], tmp_path / "x.jsonl")  # type: ignore[list-item]
