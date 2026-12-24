# -*- coding: utf-8 -*-
"""识别诊断模式专项测试（v1.5）：

1. 诊断记录器：JSONL 独立目录写入、15 个诊断字段、状态变化差分；
2. 归属置信度 / 事件状态 / 归属依据推导；
3. 引擎 debug 输出：分类 Top3、检测原值、过滤原因（不改变识别结果）；
4. 牌桌记忆行携带 det_id / class_top3 / association_score / owner_conf / event_status；
5. 事件层诊断：新建 / 已绑定 / 跳过原因；
6. 逆时针轮转顺序校验：连出两张、跳人、各家张数失衡（如 我2/下家4/对家1/上家0）；
7. 服务端 /diag 开关：独立诊断目录、不写学习库、视图附带诊断、HUD 含诊断按钮；
8. 诊断关闭时不产生任何诊断数据。
"""
from __future__ import annotations

import json
import types
import urllib.error
import urllib.request

import numpy as np
import pytest

from mahjong import learning
from mahjong.diagnostics import (
    DiagnosticsRecorder,
    event_status_of,
    load_jsonl,
    owner_confidence,
    owner_source_label,
    target_from_row,
)
from mahjong.events import Event
from mahjong.glasses import build_glasses_view, build_rivers, load_ruleset_config
from mahjong.live import SYNC_MODE, LiveAnalysisSession
from mahjong.live_server import LiveServer, _record_diag_frame, _sync_track_events
from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES
from mahjong.turn_order import order_check_from_view, validate_discard_order
from mahjong.vision_auto import CLS_ORDER, GlassesVision, _top3_probs, class_to_tile

COPIES = {tile: 4 for tile in BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]
ALL_TILES = {class_to_tile(name) for name in CLS_ORDER}


def _det(tile, x, y=300, w=80, h=110, zone="对家", conf=0.9, **extra):
    row = {"tile": tile, "conf": conf, "box": [x, y, x + w, y + h], "zone": zone}
    row.update(extra)
    return row


def _mem(**kwargs):
    kwargs.setdefault("turn_order", ("我", "下家", "对家", "上家"))
    kwargs.setdefault("start_player", "我")
    return TableMemory(COPIES, **kwargs)


def _upd(mem, t, rows, **kw):
    kw.setdefault("hand_tiles", HAND)
    return mem.update(t, rows, **kw)


def _make_tiny_video(path):
    cv2 = pytest.importorskip("cv2")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    if not writer.isOpened():
        pytest.skip("当前 OpenCV 无法写入测试视频")
    for _ in range(60):
        writer.write(np.full((180, 320, 3), (40, 110, 60), dtype=np.uint8))
    writer.release()
    return path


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


# ---------------------------------------------------------------------------
# 1) 诊断记录器：JSONL + 字段 + 状态差分
# ---------------------------------------------------------------------------

DIAG_FIELDS = (
    "det_id", "track_id", "bbox", "quad", "class_top3", "class_conf", "motion_state",
    "association_candidates", "association_score", "owner", "owner_source", "owner_conf",
    "event_id", "event_status",
)


def test_recorder_writes_jsonl_with_required_fields_and_transitions(tmp_path):
    ldir = tmp_path / "learning"
    path = ldir / "diagnostics" / "v_sess.jsonl"
    rec = DiagnosticsRecorder(path, video_name="v.mp4", session_id="sess")
    assert path.parent.exists() and path.parent.name == "diagnostics"

    row1 = {
        "track_id": 1, "det_id": 0, "box": [100, 300, 180, 410], "zone": "对家",
        "tile": "西风", "conf": 0.61, "zone_source": "turn", "zone_uncertain": False,
        "owner_unknown": False, "zone_conf": 0.85, "locked": True, "confirmed": True,
        "confirmed": True, "class_top3": [{"tile": "西风", "p": 0.61}, {"tile": "北风", "p": 0.21}],
        "class_conf": 0.61, "det_conf": 0.72, "det_tile": "西风", "track_state": "confirmed",
        "assoc_score": 0.83, "event_id": None,
    }
    f1 = rec.log_frame(
        71.0, 1920, 1080, [row1],
        raw_dets=[{"det_id": 0, "box": [100, 300, 180, 410], "tile": "西风", "conf": 0.72, "status": "kept"}],
        turn={"last_player": "下家", "next_player": "对家"},
    )
    assert f1["frame"] == 1 and f1["t"] == 71.0
    t1 = f1["targets"][0]
    for key in DIAG_FIELDS:
        assert key in t1, key
    assert t1["owner"] == "对家" and t1["owner_source"] == "轮转推断"
    assert t1["owner_conf"] == 0.85 and t1["event_status"] == "pending"
    assert t1["class_top3"][0] == {"tile": "西风", "p": 0.61}
    assert f1["raw_dets"][0]["det_id"] == 0 and f1["raw_dets"][0]["track_id"] == 1
    assert any(x["type"] == "new_track" and x["track_id"] == 1 for x in f1["transitions"])

    # 第二帧：归属变成未知（碰撞）、牌名变化、事件绑定、新轨迹出现
    row2 = dict(row1)
    row2.update({
        "zone": "", "zone_uncertain": True, "owner_unknown": True, "zone_source": "collision",
        "collision": True, "tile": "北风", "track_state": "collision", "event_id": 77, "event_zone": "?",
    })
    row3 = {
        "track_id": 2, "det_id": 3, "box": [300, 300, 380, 410], "zone": "", "tile": "?",
        "conf": 0.4, "zone_uncertain": True, "owner_unknown": True, "zone_source": "det",
        "track_state": "unknown", "confirmed": False,
    }
    f2 = rec.log_frame(71.5, 1920, 1080, [row2, row3], raw_dets=[])
    types_ = {x["type"] for x in f2["transitions"]}
    assert "collision" in types_
    assert "owner_changed" in types_
    assert "tile_changed" in types_
    assert "event_bound" in types_
    assert any(x["type"] == "new_track" and x["track_id"] == 2 for x in f2["transitions"])
    assert f2["targets"][0]["owner"] == "unknown" and f2["targets"][0]["owner_conf"] == 0.0
    assert f2["targets"][0]["event_status"] == "pending"
    assert f2["targets"][1]["owner_source"] == "未知"

    # 第三帧：轨迹 1 消失
    f3 = rec.log_frame(72.0, 1920, 1080, [row3], raw_dets=[])
    assert any(x["type"] == "removed_track" and x["track_id"] == 1 for x in f3["transitions"])

    rec.close()
    lines = load_jsonl(path)
    assert len(lines) == 3 and lines[0]["frame"] == 1 and lines[2]["t"] == 72.0
    assert rec.summary()["frames"] == 3 and rec.summary()["path"] == str(path)
    assert rec.recent(1)[0]["t"] == 72.0


def test_recorder_isolated_from_learning_db(tmp_path):
    ldir = tmp_path / "learning"
    rec = DiagnosticsRecorder(ldir / "diagnostics" / "x.jsonl")
    rec.log_frame(1.0, 640, 360, [])
    rec.close()
    assert not (ldir / "corrections.db").exists()
    assert (ldir / "diagnostics" / "x.jsonl").exists()


# ---------------------------------------------------------------------------
# 2) 归属置信度 / 事件状态 / 归属依据
# ---------------------------------------------------------------------------

def test_owner_confidence_and_event_status_mapping():
    user_row = {"zone": "我", "zone_source": "user", "user_fixed": True, "event_id": 5,
                "event_zone": "我", "confirmed": True, "locked": True}
    assert owner_confidence(user_row) == 1.0
    assert event_status_of(user_row) == "confirmed"
    assert owner_source_label(user_row) == "人工确认"

    turn_row = {"zone": "下家", "zone_source": "turn", "zone_conf": 0.85, "confirmed": True,
                "locked": True, "event_id": None}
    assert owner_confidence(turn_row) == 0.85
    assert event_status_of(turn_row) == "pending"
    assert owner_source_label(turn_row) == "轮转推断"

    hand_uncertain = {"zone": "我", "zone_source": "hand", "zone_uncertain": True,
                      "owner_unknown": True, "zone_conf": 0.5, "confirmed": True, "locked": True}
    assert owner_confidence(hand_uncertain) == 0.0
    assert event_status_of(hand_uncertain) == "pending"
    assert owner_source_label(hand_uncertain) == "手部轨迹（本家手牌少一张）"

    collision = {"zone": "对家", "zone_source": "collision", "collision": True,
                 "zone_uncertain": True, "owner_unknown": True, "confirmed": True, "locked": True}
    assert owner_confidence(collision) == 0.0
    assert event_status_of(collision) == "candidate"
    assert owner_source_label(collision) == "碰撞隔离"

    retracted = {"zone": "我", "zone_source": "turn", "retracted": True, "event_id": 3,
                 "event_zone": "我"}
    assert event_status_of(retracted) == "revoked"

    target = target_from_row({"track_id": 9, "det_id": 2, "box": [1, 2, 30, 40], "zone": "",
                              "tile": "9万", "conf": 0.5, "zone_source": "det",
                              "zone_uncertain": True, "owner_unknown": True})
    assert target["owner"] == "unknown" and target["owner_conf"] == 0.0
    assert target["bbox"] == [1.0, 2.0, 30.0, 40.0]
    assert target["motion_state"] == "unknown"


# ---------------------------------------------------------------------------
# 3) 引擎 debug：分类 Top3 / 检测原值 / 过滤原因，且不改变识别结果
# ---------------------------------------------------------------------------

def _fake_engine(probs):
    engine = GlassesVision.__new__(GlassesVision)
    engine._classify_tensors = lambda tensors, batch_size=4: [np.asarray(probs, dtype=np.float32) for _ in tensors]
    return engine


def _probs_for(tile, p=0.61, second="北风", p2=0.21):
    arr = np.zeros(len(CLS_ORDER), dtype=np.float32)
    arr[CLS_ORDER.index("Character 5" if tile == "5万" else "West" if tile == "西风" else "North")] = p
    arr[CLS_ORDER.index("North" if second == "北风" else "West")] = p2
    return arr


def test_top3_probs_and_refine_debug_does_not_change_trusted_row():
    probs = _probs_for("西风")
    top3 = _top3_probs(probs, ALL_TILES)
    assert top3[0]["tile"] == "西风" and abs(top3[0]["p"] - 0.61) < 1e-3
    assert len(top3) == 3 and all(x["tile"] in ALL_TILES for x in top3)

    frame = np.full((240, 320, 3), 210, dtype=np.uint8)
    engine = _fake_engine(probs)
    trusted = {"tile": "7万", "conf": 0.9, "det_conf": 0.9, "det_tile": "7万", "box": [40, 40, 110, 150]}
    low = {"tile": "7万", "conf": 0.3, "det_conf": 0.3, "det_tile": "7万", "box": [150, 40, 220, 150]}
    rows = [dict(trusted), dict(low)]
    engine._refine_table_rows(frame, rows, ALL_TILES, debug=True)
    assert rows[0]["tile"] == "7万" and rows[0]["conf"] == 0.9   # 信任检测标签：诊断不改变结果
    assert rows[0]["class_top3"][0]["tile"] == "西风" and rows[0]["cls_conf"] == 0.61
    assert rows[1]["tile"] == "西风" and rows[1]["conf"] == 0.61
    assert rows[1]["class_top3"][0]["tile"] == "西风"

    # 关闭 debug：高置信检测标签不被分类结果改写（tile/conf 不变）；
    # 自 R8-P15 起 class_top3 默认输出（供记忆层 Top3 接口），仅作旁路记录。
    rows2 = [dict(trusted), dict(low)]
    engine._refine_table_rows(frame, rows2, ALL_TILES, debug=False)
    assert rows2[0]["tile"] == "7万" and rows2[0]["conf"] == 0.9
    assert rows2[1]["tile"] == "西风"


# ---------------------------------------------------------------------------
# 4) 牌桌记忆行携带诊断字段
# ---------------------------------------------------------------------------

def test_memory_rows_expose_diag_fields_and_owner_conf(tmp_path):
    mem = _mem()
    det = _det(
        "西风", 100, origin_zone="对家", origin_conf=0.9, det_id=3, det_conf=0.8,
        det_tile="西风", class_top3=[{"tile": "西风", "p": 0.61}, {"tile": "北风", "p": 0.2}],
        class_conf=0.61,
    )
    _upd(mem, 1.0, [det])
    out = _upd(mem, 1.5, [det])
    row = out[0]
    assert row["det_id"] == 3
    assert row["det_conf"] == 0.8 and row["det_tile"] == "西风"
    assert row["class_top3"][0]["tile"] == "西风" and row["class_conf"] == 0.61
    assert row["association_score"] is not None
    assert row["motion_state"] == row["track_state"]
    assert row["owner_conf"] > 0.5 and row["event_status"] in ("pending", "candidate")

    # 用户确认后：归属置信度 1.0，事件绑定后状态 confirmed
    info = mem.confirm(row["track_id"], tile="西风", zone="下家")
    row2 = mem.rows()[0]
    assert row2["owner_conf"] == 1.0 and row2["zone_source"] == "user"
    assert row2["event_status"] == "pending"
    mem.bind_event(row2["track_id"], 42, "西风", "下家", 2.0)
    row3 = mem.rows()[0]
    assert row3["event_status"] == "confirmed" and row3["event_id"] == 42
    assert info is not None


def test_origin_conflict_does_not_assign_wrong_player_or_skip_turn():
    """下家打完后画面说是上家（跳过对家）→ 不能显示“上家打的”，标 unknown 且不推进轮转。"""
    mem = _mem()
    first = _det("5万", 100, origin_zone="下家", origin_conf=0.95)
    out = _upd(mem, 1.0, [first])
    out = _upd(mem, 1.5, [first])
    assert out[0]["zone"] == "下家"

    second = _det("9条", 260, origin_zone="上家", origin_conf=0.95)
    out = _upd(mem, 2.0, [first, second])
    out = _upd(mem, 2.5, [first, second])
    row = max(out, key=lambda r: r["seq"])
    assert row["zone"] == "" and row["owner_unknown"] is True
    assert row["zone_source"] == "origin_conflict"
    assert target_from_row(row)["owner_source"] == "手来向与轮转冲突（待确认）"
    # 轮转链没有推进到错误的上家：下一位仍应是下家的下家（对家）
    assert mem.summary()["next_player"] == "对家"


def test_annotate_force_new_does_not_overwrite_overlapped_old_tile():
    """新打的牌被旧框盖住时：force_new 新建轨迹，旧牌的牌名/归属不变。"""
    mem = _mem()
    det = _det("西风", 100, origin_zone="对家", origin_conf=0.9)
    _upd(mem, 1.0, [det])
    out = _upd(mem, 1.5, [det])
    old = out[0]
    assert old["tile"] == "西风"

    # 用户框住“红中”（和旧框重叠）：默认会覆盖旧轨迹，force_new 必须新建
    row = mem.annotate_tile(2.0, [110, 310, 180, 415], tile="红中", zone="下家", force_new=True)
    rows = mem.rows()
    assert len(rows) == 2
    assert any(r["tile"] == "红中" and r["zone"] == "下家" for r in rows)
    assert any(r["track_id"] == old["track_id"] and r["tile"] == "西风" for r in rows)
    assert row is not None and row["tile"] == "红中"


def test_hand_evidence_conflicting_with_rotation_is_not_confirmed():
    """上一张归属未知/不确定时，本家手牌少一张却与轮转冲突：标待确认，不硬判“我”出牌。"""
    mem = _mem()
    # 第一张：对家（手来向强证据），第二张：本家手牌少一张 → 轮转上应该是“上家”，不是“我”
    _upd(mem, 1.0, [_det("5万", 100, origin_zone="对家", origin_conf=0.95)])
    out = _upd(mem, 1.5, [_det("5万", 100, origin_zone="对家", origin_conf=0.95)])
    assert out[0]["zone"] == "对家"
    # 对家确定后，下一张手牌少一张、画面出现一张新牌 → 与轮转（上家）冲突
    rows = [_det("5万", 100, origin_zone="对家", origin_conf=0.95),
            _det("9条", 260, origin_zone="", origin_conf=0.0)]
    out = _upd(mem, 2.0, rows, hand_discard="9条")
    out = _upd(mem, 2.5, rows, hand_discard="9条")
    second = [r for r in out if r["tile"] == "9条" or r["track_id"] == out[-1]["track_id"]]
    row = max(out, key=lambda r: r["seq"])
    assert row["zone"] != "我" or row["zone_uncertain"] or row["owner_unknown"]


# ---------------------------------------------------------------------------
# 5) 事件层诊断：新建 / 跳过原因 / 已绑定
# ---------------------------------------------------------------------------

def test_sync_track_events_records_diag_reasons(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 16)
    ldir = tmp_path / "learning"
    rec = types.SimpleNamespace(video_path=str(video), learning_dir=str(ldir))
    mem = _mem()
    saved: set[tuple] = set()

    # 第一帧：只看到一次 → tentative，跳过原因 tentative
    out = _upd(mem, 1.0, [_det("5万", 100, origin_zone="我", origin_conf=0.9)])
    diag = {"created": [], "updated": [], "skipped": []}
    assert _sync_track_events(rec, mem, out, 1.0, 1920, 1080, saved, diag=diag) == 0
    assert diag["skipped"] and diag["skipped"][0]["reason"] == "tentative"

    # 第二帧：已确认但牌名未锁定 → label_not_locked（或已锁定）；第三帧后锁定 → created
    for i in range(6):
        diag = {"created": [], "updated": [], "skipped": []}
        out = _upd(mem, 1.5 + i, [_det("5万", 100, origin_zone="我", origin_conf=0.9)])
        _sync_track_events(rec, mem, out, 1.5 + i, 1920, 1080, saved, diag=diag)
    events = learning.list_recognition_events(video, learning_dir=ldir)
    assert len(events) == 1
    assert out[0]["event_id"] == events[0]["id"]
    diag = {"created": [], "updated": [], "skipped": []}
    _sync_track_events(rec, mem, out, 8.0, 1920, 1080, saved, diag=diag)
    assert diag["created"] == [] and any(s["reason"] == "already_bound" for s in diag["skipped"])


def test_same_event_id_is_not_bound_to_two_tracks(tmp_path):
    """学习库按同牌+0.9秒去重：两条轨迹拿到同一个事件 id 时只能绑定一条（否则重复记牌）。"""
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 16)
    rec = types.SimpleNamespace(video_path=str(video), learning_dir=str(tmp_path / "learning"))
    mem = _mem()
    rows = [
        _det("西风", 100, origin_zone="对家", origin_conf=0.9),
        _det("西风", 320, origin_zone="对家", origin_conf=0.9),
    ]
    out = []
    for i in range(7):
        out = _upd(mem, 1.0 + i, rows)
    assert len(out) == 2
    # 明确模拟来自已验证出牌动作的可靠来源证据，测试事件 ID 去重而非归属推断。
    for row in out:
        row.update(zone="对家", zone_source="origin", zone_uncertain=False,
                   owner_unknown=False, ev_origin=True)
    diag = {"created": [], "updated": [], "skipped": []}
    saved: set[tuple] = set()
    bound = _sync_track_events(rec, mem, out, 8.0, 1920, 1080, saved, diag=diag)
    event_ids = [r["event_id"] for r in mem.rows() if r.get("event_id")]
    assert bound >= 1
    assert len(event_ids) == len(set(event_ids)), event_ids
    assert len(event_ids) <= 2
    assert any(s["reason"] in ("event_id_already_bound", "already_saved") for s in diag["skipped"])


# ---------------------------------------------------------------------------
# 6) 逆时针轮转顺序校验
# ---------------------------------------------------------------------------

def _seq(*pairs):
    return [{"player": p, "tile": t, "t": float(i)} for i, (p, t) in enumerate(pairs)]


def test_turn_order_valid_rotation_passes():
    items = _seq(("我", "西风"), ("下家", "1条"), ("对家", "9万"), ("上家", "3筒"), ("我", "发财"))
    res = validate_discard_order(items)
    assert res["ok"] is True and res["counts"] == {"我": 2, "下家": 1, "对家": 1, "上家": 1}
    assert res["violations"] == []
    assert "符合逆时针轮转" in res["summary"]


def test_turn_order_flags_same_player_twice_and_skip():
    items = _seq(("我", "西风"), ("下家", "西风"), ("下家", "1条"), ("上家", "3筒"))
    res = validate_discard_order(items)
    types_ = [v["type"] for v in res["violations"]]
    assert res["ok"] is False
    assert "same_player_twice" in types_
    assert any(v["type"] == "skipped_player" and v["expected"] == "对家" for v in res["violations"])
    assert "连出两张" in res["summary"]


def test_turn_order_flags_impossible_counts_like_user_screenshot():
    """用户截图：我 2 张、下家 4 张、对家 1 张、上家 0 张 —— 逆时针轮转下不可能。"""
    items = _seq(
        ("我", "西风"), ("下家", "西风"), ("下家", "1条"), ("下家", "西风"), ("下家", "西风"),
        ("对家", "9万"), ("我", "发财"),
    )
    res = validate_discard_order(items)
    assert res["ok"] is False
    assert res["counts"] == {"我": 2, "下家": 4, "对家": 1, "上家": 0}
    imbalance = [v for v in res["violations"] if v["type"] == "count_imbalance"]
    assert imbalance and imbalance[0]["spread"] == 4
    assert "相差 4 张" in imbalance[0]["text"] and "至少一条归属记错了" in imbalance[0]["text"]


def test_turn_order_unknown_owner_breaks_chain_instead_of_false_alarm():
    items = _seq(("我", "西风"), ("下家", "1条"), ("?", "9万"), ("上家", "3筒"))
    res = validate_discard_order(items)
    assert res["ok"] is True and res["unknown"] == 1
    # 未知条目之后的归属不按断链前的上家去误报：从“对家”重新开始，下家→...→对家→上家 合法
    items2 = _seq(("我", "西风"), ("下家", "1条"), ("?", "9万"), ("对家", "9万"), ("上家", "3筒"))
    res2 = validate_discard_order(items2)
    assert res2["ok"] is True
    assert not any(v["type"] == "skipped_player" for v in res2["violations"])


def test_order_check_from_view_and_glasses_view_warning():
    doc = _build_doc()
    sess = LiveAnalysisSession(doc, 0.0, 60.0, mode=SYNC_MODE, video_name="tiny.mp4")
    rows = []
    seq_pairs = [("我", "西风"), ("下家", "西风"), ("下家", "1条"), ("下家", "西风"),
                 ("下家", "西风"), ("对家", "9万"), ("我", "发财")]
    for i, (zone, tile) in enumerate(seq_pairs):
        rows.append({
            "tile": tile, "conf": 0.9, "share": 1.0, "uncertain": False,
            "box": [100 + 60 * i, 300, 170 + 60 * i, 410], "zone": zone, "zone_source": "turn",
            "zone_uncertain": False, "owner_unknown": False, "confirmed": True, "marked": False,
            "predeal": False, "claimed": False, "meld": False, "meld_id": None,
            "first_t": 1.0 + i, "seq": i + 1, "track_id": i + 1, "locked": True, "settled": True,
            "tentative": False, "occluded": False, "user": False, "corrected": False,
            "event_id": None, "owner_conf": 0.85, "event_status": "pending",
        })
    auto = {
        "ok": True, "hand_tiles": HAND, "hand": [], "hand_conf": 0.9, "hand_locked": True,
        "table": rows, "table_by_zone": {}, "turn": {}, "melds": [], "auto_fixes": [],
        "n_dets": 7, "frame_w": 1920, "frame_h": 1080,
    }
    meta = {
        "session_id": "sid_test", "video_name": "tiny.mp4", "start_time": 0.0, "end_time": 60.0,
        "mode": SYNC_MODE, "is_simulated": False,
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136, "tile_set": "basic_136",
                 "tiles": list(load_ruleset_config("hainan_mahjong").get("tiles") or [])},
    }
    view = build_glasses_view(doc, doc.effective_rules(), sess.analysis_at(10.0), [], 10.0, meta, auto_result=auto)
    oc = view["order_check"]
    assert oc["ok"] is False and oc["counts"] == {"我": 2, "下家": 4, "对家": 1, "上家": 0}
    assert any(v["type"] == "count_imbalance" for v in oc["violations"])
    assert any("出牌顺序校验未通过" in n for n in view["notes"])


def _build_doc():
    from mahjong.game_io import GameDocument

    return GameDocument.create_new(load_ruleset_config("hainan_mahjong"))


# ---------------------------------------------------------------------------
# 7) 服务端 /diag 开关 + HUD
# ---------------------------------------------------------------------------

def test_diag_toggle_api_uses_separate_dir_and_keeps_learning_data_untouched(tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4")
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games")
    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=6.0, auto_enabled=False,
        )
        rec = server.get_session(sid)
        ldir = tmp_path / "learning"
        base = server.base_url

        # 默认关闭：视图不带诊断数据
        view = _get(base, f"/api/glasses/{sid}?t=1.0")
        assert view.get("diag_enabled") is False and "diagnostics" not in view

        status, res = _post(base, f"/api/glasses/{sid}/diag", {"t": 1.0, "on": True})
        assert status == 200 and res["ok"] is True, res
        assert rec.diag_enabled is True and rec.diag_recorder is not None
        # 暂停在已识别过的一秒上开启诊断：要求识别线程强制重跑一次，否则面板会一直“尚未产生诊断帧”
        assert rec.force_reanalyze is True
        log_path = tmp_path / "learning" / "diagnostics"
        assert rec.diag_log_path and str(log_path) in rec.diag_log_path
        assert rec.diag_log_path.endswith(".jsonl")
        assert res["view"]["diag_enabled"] is True
        assert "diagnostics" in res["view"]
        assert res["view"]["diagnostics"]["targets"] == []

        # GET /diag：返回开关、路径、摘要
        info = _get(base, f"/api/glasses/{sid}/diag?n=3")
        assert info["enabled"] is True and info["log_path"] == rec.diag_log_path
        assert info["summary"]["frames"] == 0 and info["frames"] == []

        # 关闭：记录器关闭、日志保留，视图不再带诊断
        status, res = _post(base, f"/api/glasses/{sid}/diag", {"t": 1.0, "on": False})
        assert status == 200 and rec.diag_enabled is False and rec.diag_recorder is None
        assert res["view"]["diag_enabled"] is False and "diagnostics" not in res["view"]
        # 诊断开关不写学习库（不产生 corrections.db）
        assert not (ldir / "corrections.db").exists()
    finally:
        server.stop()


def test_diag_worker_helper_writes_frame_and_skips_when_disabled(tmp_path):
    path = tmp_path / "learning" / "diagnostics" / "v_s.jsonl"
    recorder = DiagnosticsRecorder(path, video_name="v.mp4", session_id="s")
    rec = types.SimpleNamespace(diag_enabled=True, diag_recorder=recorder, diag_log_path=str(path))
    mem = types.SimpleNamespace(summary=lambda: {
        "last_player": "下家", "next_player": "对家", "turn_certain": True,
        "conflict": 0, "collision": 0, "moving": 0, "pending_association": 0,
        "owner_unknown": 0, "pending_decision": 0, "deal_seen": True, "events_bound": 0,
    })
    rows = [{
        "track_id": 4, "seq": 1, "box": [100, 300, 180, 410], "zone": "对家", "tile": "西风",
        "conf": 0.61, "zone_source": "turn", "zone_uncertain": False, "owner_unknown": False,
        "zone_conf": 0.85, "locked": True, "confirmed": True, "det_id": 1, "det_conf": 0.7,
        "det_tile": "西风", "class_top3": [{"tile": "西风", "p": 0.61}], "class_conf": 0.61,
        "track_state": "stable", "settled": True,
    }]
    res = {
        "fast": False, "n_dets": 2, "hand_tiles": HAND, "hand_locked": True,
        "table_rejected": {"oversize": 0}, "table_by_zone": {"对家": ["西风"]},
        "det_diag": [{"det_id": 1, "box": [100, 300, 180, 410], "tile": "西风", "conf": 0.7,
                      "status": "kept", "reject_reason": ""}],
    }
    events = {"created": [], "updated": [], "skipped": [{"track_id": 4, "reason": "pending"}]}
    frame = _record_diag_frame(rec, mem, res, rows, 71.4, 1920, 1080, events)
    assert frame is not None and frame["t"] == 71.4 and frame["frame_w"] == 1920
    assert frame["targets"][0]["track_id"] == 4 and frame["targets"][0]["owner"] == "对家"
    assert frame["raw_dets"][0]["det_id"] == 1 and frame["raw_dets"][0]["track_id"] == 4
    assert frame["turn"]["next_player"] == "对家"
    assert frame["events"]["skipped"][0]["reason"] == "pending"
    recorder.close()
    lines = load_jsonl(path)
    assert len(lines) == 1 and lines[0]["targets"][0]["class_top3"][0]["tile"] == "西风"

    # 关闭诊断（没有记录器）→ 不写任何东西
    rec_off = types.SimpleNamespace(diag_enabled=False, diag_recorder=None, diag_log_path=None)
    assert _record_diag_frame(rec_off, mem, res, rows, 72.0, 1920, 1080, events) is None
    assert len(load_jsonl(path)) == 1


def test_hud_page_contains_diag_controls_and_order_warning():
    from mahjong.glasses_page import render_glasses_page

    html = render_glasses_page("sid_diag", {
        "session_id": "sid_diag", "video_name": "v.mp4", "start_time": 0.0, "end_time": 10.0,
        "rule": {"name": "海南麻将", "tile_count": 136, "tiles": ["1万"]},
        "players": ["我", "下家", "对家", "上家"],
    })
    for token in (
        'id="btn-diag"', 'id="diag-layer"', 'id="diag-panel"', "function renderDiag(",
        "function renderDiagPanel(", "toggleDiag", "/diag'", "order_check",
        "出牌顺序不符合逆时针轮转", "识别诊断：", "id=\"lc-new\"", "框选新牌（漏检）",
        "diag-fix-box", "mahjong_diag_panel_v1", 'id="btn-range"', 'id="range-start"',
        'id="range-end"', 'id="range-copy"', 'id="player-rivers"', 'function parseTime(',
        'function renderPlayerRivers(', "display:none;position:absolute;left:2px;top:2px",
    ):
        assert token in html, token
    # 诊断叠加层不拦截普通 HUD 点击（pointer-events:none，只有诊断框可点）
    assert "#diag-layer{position:absolute;inset:0;pointer-events:none" in html


def test_build_rivers_exposes_interleaved_chronological_order():
    events = [
        Event(timestamp=2.0, player="我", action="discard", tile="5万", seq=3),
        Event(timestamp=1.0, player="我", action="discard", tile="1筒", seq=1),
    ]
    auto = [{
        "tile": "7筒", "zone": "我", "zone_source": "origin", "zone_uncertain": False,
        "ev_origin": True, "first_t": 1.5, "track_id": 9, "seq": 2,
    }]
    rivers, pending = build_rivers(events, auto)
    assert pending == []
    assert [(x["t"], x["tile"], x["source"]) for x in rivers["我"]["ordered"]] == [
        (1.0, "1筒", "marked"), (1.5, "7筒", "auto"), (2.0, "5万", "marked")
    ]
    # 只有轮转推断、没有动作见证的静态牌不得归进任何一家的自动牌河。
    rivers2, pending2 = build_rivers([], [{
        "tile": "西风", "zone": "下家", "zone_source": "turn",
        "zone_uncertain": False, "first_t": 3.0,
    }])
    assert rivers2["下家"]["auto"] == []
    assert pending2[0]["reason"] == "action_unverified"
