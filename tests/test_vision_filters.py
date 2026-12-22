# -*- coding: utf-8 -*-
"""桌面牌检测的“非牌面过滤”测试：骰子盘、空桌垫、手、牌背不该进牌桌（开局空桌时不再冒出一堆“牌”）。"""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from mahjong.glasses import load_ruleset_config  # noqa: E402
from mahjong.vision_auto import (  # noqa: E402
    TABLE_FACE_MIN,
    GlassesVision,
    _hand_band,
    _in_hand_band,
    _looks_like_tile_back,
    _looks_like_tile_face,
    tile_face_fraction,
)


def _tile_face(frame, box, bg=(205, 238, 248), glyph=(40, 40, 120)):
    """在 ``box`` 里画一张正面朝上的牌：米白底 + 居中的一块深色刻字（约占牌面 4 成，四周留白）。"""
    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = x2 - x1, y2 - y1
    frame[y1:y2, x1:x2] = bg
    gx1, gx2 = x1 + int(w * 0.27), x2 - int(w * 0.27)
    gy1, gy2 = y1 + int(h * 0.30), y2 - int(h * 0.30)
    frame[gy1:gy2, gx1:gx2] = glyph


def test_tile_face_fraction_separates_tiles_from_other_things():
    frame = np.full((720, 1280, 3), 30, dtype=np.uint8)      # 深色桌面
    _tile_face(frame, [100, 100, 200, 240])
    assert tile_face_fraction(frame, [100, 100, 200, 240]) >= TABLE_FACE_MIN
    assert _looks_like_tile_face(frame, [100, 100, 200, 240]) is True

    # 骰子盘：深色底上散着浅色小格点，连不成一大片
    frame[300:420, 300:440] = (25, 25, 35)
    for x in range(310, 430, 20):
        for y in range(310, 410, 20):
            frame[y:y + 6, x:x + 6] = (230, 230, 230)
    frame[300:420, 600:740] = (60, 110, 150)                  # 空桌垫：灰褐
    frame[300:420, 900:1040] = (120, 150, 215)                # 手：肤色偏饱和
    for box in ([300, 300, 440, 420], [600, 300, 740, 420], [900, 300, 1040, 420]):
        assert tile_face_fraction(frame, box) < TABLE_FACE_MIN
        assert _looks_like_tile_face(frame, box) is False


def test_tile_back_is_filtered():
    frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
    frame[100:240, 100:200] = (60, 160, 40)                   # 饱和绿色牌背 / 牌墙
    assert _looks_like_tile_back(frame, [100, 100, 200, 240]) is True
    _tile_face(frame, [300, 100, 400, 240])
    assert _looks_like_tile_back(frame, [300, 100, 400, 240]) is False


def test_hand_band_only_covers_the_hand_area():
    hand_rows = [
        {"box": [400, 600, 470, 760]}, {"box": [480, 604, 550, 762]},
        {"box": [560, 598, 630, 758]}, {"box": [640, 600, 710, 760]},
    ]
    band = _hand_band(hand_rows)
    assert band is not None
    top, bottom, left, right = band
    # 上下各外扩 0.6 张手牌的高度（160 × 0.6 = 96）：手里举高一点的牌也算手牌区
    assert top == pytest.approx(598 - 96, abs=1.0)
    assert bottom == pytest.approx(762 + 96, abs=1.0)
    assert left == pytest.approx(400 - 96, abs=1.0) and right == pytest.approx(710 + 96, abs=1.0)
    assert _in_hand_band([500, 560, 560, 640], band) is True      # 手里举高的牌
    assert _in_hand_band([500, 640, 560, 740], band) is True
    assert _in_hand_band([500, 300, 560, 380], band) is False     # 对家打出的牌：在手牌上方远处
    assert _in_hand_band([50, 600, 110, 700], band) is False      # 横向远离手牌
    assert _hand_band(hand_rows[:2]) is None                      # 手牌不足 3 张：不建横带
    assert _in_hand_band([500, 600, 560, 700], None) is False


def test_analyze_frame_rejects_dice_tray_mat_and_tile_back(monkeypatch):
    """整帧检测把骰子盘/桌垫/牌背框成“牌”时：全部在进牌桌之前拦掉，并计数给 HUD 看。"""
    rules = load_ruleset_config("hainan_mahjong")
    engine = GlassesVision()
    dets = [
        {"tile": "9筒", "raw_name": "Circle 9", "conf": 0.9, "box": [1400.0, 300.0, 1500.0, 360.0]},  # 真牌面
        {"tile": "5万", "raw_name": "Character 5", "conf": 0.9, "box": [300.0, 200.0, 860.0, 560.0]},  # 骰子盘：太大
        {"tile": "1条", "raw_name": "Bamboo 1", "conf": 0.9, "box": [100.0, 300.0, 200.0, 440.0]},     # 牌背
        {"tile": "2条", "raw_name": "Bamboo 2", "conf": 0.9, "box": [700.0, 300.0, 800.0, 440.0]},     # 空桌垫
    ]
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _tile_face(frame, dets[0]["box"])
    frame[300:440, 100:200] = (60, 160, 40)
    frame[300:440, 700:800] = (60, 110, 150)
    monkeypatch.setattr(engine, "_detect", lambda frame: list(dets))
    monkeypatch.setattr(engine, "_detect_hand_yolo", lambda frame: [])

    res = engine.analyze_frame(frame, rules)
    assert [r["tile"] for r in res["table"]] == ["9筒"]
    assert res["table_by_zone"] == {res["table"][0]["zone"]: ["9筒"]}
    assert res["table_rejected"] == {"oversize": 1, "back": 1, "face": 1, "hand": 0}


def test_analyze_frame_reports_empty_table_when_nothing_looks_like_a_tile(monkeypatch):
    """开局前几秒：桌面上只有筹码/骰子盘被检测成牌 → 过滤后桌面为空，HUD 不会显示一堆假牌。"""
    rules = load_ruleset_config("hainan_mahjong")
    engine = GlassesVision()
    dets = [
        {"tile": "5万", "raw_name": "Character 5", "conf": 0.9, "box": [300.0, 200.0, 860.0, 560.0]},
        {"tile": "6万", "raw_name": "Character 6", "conf": 0.9, "box": [950.0, 620.0, 1010.0, 700.0]},
        {"tile": "7万", "raw_name": "Character 7", "conf": 0.9, "box": [1030.0, 622.0, 1090.0, 702.0]},
    ]
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for d, color in zip(dets[1:], ((200, 60, 40), (40, 60, 200))):   # 两摞筹码：彩色牌身 + 细白边线
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        frame[y1:y2, x1:x2] = color
        frame[y1 + 3:y2 - 3:8, x1:x2] = (240, 240, 240)
    monkeypatch.setattr(engine, "_detect", lambda frame: list(dets))
    monkeypatch.setattr(engine, "_detect_hand_yolo", lambda frame: [])

    res = engine.analyze_frame(frame, rules)
    assert res["table"] == [] and res["table_by_zone"] == {}
    assert res["table_rejected"]["oversize"] == 1 and res["table_rejected"]["face"] == 2


def test_muted_stdout_only_silences_the_calling_thread():
    """推理时静音进度输出，只静音识别线程自己：别的线程（HTTP 接口、日志、测试）的输出不能被吞掉。"""
    import contextlib
    import io
    import sys
    import threading

    from mahjong import vision_auto

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        vision_auto.install_thread_muted_stdout()      # 代理套在 buf 上
        try:
            def other_thread():
                print("from-other-thread")

            with vision_auto._muted_stdout():
                print("muted-in-this-thread")
                t = threading.Thread(target=other_thread)
                t.start()
                t.join()
            print("after")
        finally:
            sys.stdout = buf
    out = buf.getvalue()
    assert "muted-in-this-thread" not in out
    assert "from-other-thread" in out and "after" in out


# ---------------------------------------------------------------------------
# 手牌合并框拆分 / 缺口补漏
# ---------------------------------------------------------------------------

def _probs_for(tile_name):
    """构造只对某个牌名有高置信度的 34 维分类概率向量。"""
    from mahjong.vision_auto import CLS_ORDER, class_to_tile

    vec = np.full(len(CLS_ORDER), 0.01, dtype=np.float32)
    for i, name in enumerate(CLS_ORDER):
        if class_to_tile(name) == tile_name:
            vec[i] = 0.93
            return vec
    raise AssertionError(f"未知牌名：{tile_name}")


def test_repair_hand_rows_fills_missing_gap_tile(monkeypatch):
    """13 张手牌中间漏认了一张（相邻中心距约 2 倍）→ 在缺口处补出漏掉的牌。"""
    from mahjong.vision_auto import HAND_GAP_MIN

    rules = load_ruleset_config("hainan_mahjong")
    engine = GlassesVision()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # 8 张牌等宽等距排列，其中第 3、4 张之间空出一个牌位（少认了一张 2万）
    xs = [100, 170, 240, 380, 450, 520, 590, 660]
    rows = [{"tile": "1筒", "conf": 0.9, "box": [x, 520, x + 60, 620]} for x in xs]
    monkeypatch.setattr(engine, "_classify_probs", lambda crops, mode="letter": [_probs_for("2万") for _ in crops])
    repaired, n = engine._repair_hand_rows(frame, rows, {"2万"})
    assert n == 1 and len(repaired) == 9
    added = [r for r in repaired if r.get("repaired") == "gap"]
    assert len(added) == 1 and added[0]["tile"] == "2万"
    assert added[0]["conf"] >= HAND_GAP_MIN
    assert 240 < added[0]["box"][0] < 380


def test_repair_hand_rows_splits_merged_wide_box(monkeypatch):
    """两张牌被框成一个宽框 → 按等宽拆成两个子框并分别分类。"""
    rules = load_ruleset_config("hainan_mahjong")
    engine = GlassesVision()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rows = [{"tile": "1筒", "conf": 0.9, "box": [x, 520, x + 60, 620]} for x in (100, 170, 240, 310, 380)]
    # 末尾一个 120 宽的合并框（两张牌挤在一起）
    rows.append({"tile": "5条", "conf": 0.8, "box": [450, 520, 570, 620]})
    calls = []

    def fake_probs(crops, mode="letter"):
        calls.extend(crops)
        return [_probs_for("5条"), _probs_for("白板")]

    monkeypatch.setattr(engine, "_classify_probs", fake_probs)
    repaired, n = engine._repair_hand_rows(frame, rows, {"1筒", "5条", "白板"})
    assert n == 1 and len(repaired) == 7
    split = [r for r in repaired if r.get("repaired") == "split"]
    assert [r["tile"] for r in split] == ["5条", "白板"]
    assert split[0]["box"][2] == pytest.approx(510, abs=1.0) and split[1]["box"][0] == pytest.approx(510, abs=1.0)


def test_repair_hand_rows_leaves_uncertain_gap_empty(monkeypatch):
    """缺口补漏置信度不够时不硬补（宁缺毋滥，避免补出错牌）。"""
    rules = load_ruleset_config("hainan_mahjong")
    engine = GlassesVision()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    xs = [100, 170, 240, 380, 450, 520, 590]
    rows = [{"tile": "1筒", "conf": 0.9, "box": [x, 520, x + 60, 620]} for x in xs]
    low = np.full(34, 0.01, dtype=np.float32)
    low[0] = 0.20   # 最高才 0.20，低于 HAND_GAP_MIN
    monkeypatch.setattr(engine, "_classify_probs", lambda crops, mode="letter": [low for _ in crops])
    repaired, n = engine._repair_hand_rows(frame, rows, {"1万", "1筒"})
    assert n == 0 and len(repaired) == len(rows)


# ---------------------------------------------------------------------------
# 手牌带上方被桌面牌 oversize 拒掉的手牌回收（_rescue_hand_oversize）
# ---------------------------------------------------------------------------

def test_rescue_hand_oversize_splits_merged_box(monkeypatch):
    """手牌带上方、面积超过桌面牌上限的合并框 → 按手牌回收，宽框等宽拆成 2 张分别分类。"""
    engine = GlassesVision()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rows = [{"tile": "1筒", "conf": 0.9, "box": [x, 560, x + 60, 660]} for x in (100, 170, 240, 310, 380)]
    dets = [{"tile": "5条", "conf": 0.5, "box": [440, 430, 580, 540]}]
    monkeypatch.setattr(
        engine, "_classify_boxes_single",
        lambda frame_, boxes, allowed: [("5条", 0.9), ("白板", 0.88)][: len(boxes)],
    )
    rescued, ids = engine._rescue_hand_oversize(frame, dets, rows, {"5条", "白板"})
    assert ids == {0}
    assert [r["tile"] for r in rescued] == ["5条", "白板"]
    assert all(r["repaired"] == "oversize" and r["model_tile"] == "5条" for r in rescued)
    assert rescued[0]["box"][2] == pytest.approx(510, abs=1.0)
    assert rescued[1]["box"][0] == pytest.approx(510, abs=1.0)


def test_rescue_hand_oversize_ignores_flat_meld_box():
    """横放的副露/桌面牌是扁平宽框（宽 > 2×高）→ 不按手牌回收。"""
    engine = GlassesVision()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rows = [{"tile": "1筒", "conf": 0.9, "box": [x, 560, x + 60, 660]} for x in (100, 170, 240, 310, 380)]
    dets = [{"tile": "2万", "conf": 0.6, "box": [300, 400, 500, 480]}]
    rescued, ids = engine._rescue_hand_oversize(frame, dets, rows, {"2万"})
    assert rescued == [] and ids == set()


def test_rescue_hand_oversize_skips_box_already_in_hand_rows():
    """同一张牌已经在手牌结果里（中心落在已识别手牌框内）→ 不再回收，避免重复输出。"""
    engine = GlassesVision()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    merged = [100, 420, 240, 540]           # 140×120 = 16800 > 1.2% 画面面积
    rows = [{"tile": "1筒", "conf": 0.9, "box": [x, 560, x + 60, 660]} for x in (300, 370, 440, 510, 580)]
    rows.append({"tile": "8万", "conf": 0.98, "box": merged})
    dets = [{"tile": "8万", "conf": 0.7, "box": merged}]
    rescued, ids = engine._rescue_hand_oversize(frame, dets, rows, {"8万"})
    assert rescued == [] and ids == set()


def test_rescue_hand_oversize_drops_uncertain_split(monkeypatch):
    """拆开后任一子框分类置信度低于 HAND_SPLIT_MIN → 整框不回收（宁缺毋滥）。"""
    from mahjong.vision_auto import HAND_SPLIT_MIN

    engine = GlassesVision()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rows = [{"tile": "1筒", "conf": 0.9, "box": [x, 560, x + 60, 660]} for x in (100, 170, 240, 310, 380)]
    dets = [{"tile": "5条", "conf": 0.5, "box": [440, 430, 580, 540]}]
    monkeypatch.setattr(
        engine, "_classify_boxes_single",
        lambda frame_, boxes, allowed: [("5条", 0.9), ("白板", HAND_SPLIT_MIN - 0.05)],
    )
    rescued, ids = engine._rescue_hand_oversize(frame, dets, rows, {"5条", "白板"})
    assert rescued == [] and ids == set()


def test_analyze_frame_skip_hand_skips_hand_branch_and_uses_hint_band(monkeypatch):
    """手牌锁定后的快速帧：skip_hand 连 YOLO 手牌检测也不跑，但仍用上一帧手牌框做横带过滤，
    手拿得高（中心略高于 HAND_ZONE_Y）的手牌不会被当成桌面牌。"""
    rules = load_ruleset_config("hainan_mahjong")
    engine = GlassesVision()
    table_box = [900.0, 350.0, 960.0, 470.0]       # 桌面中央的牌：正常保留
    raised_hand_box = [800.0, 640.0, 860.0, 760.0]  # 手拿高的手牌：cy=700 < 0.67*1080，单看区域不算手牌区
    dets = [
        {"tile": "9筒", "raw_name": "Circle 9", "conf": 0.9, "box": table_box},
        {"tile": "西风", "raw_name": "Wind 3", "conf": 0.9, "box": raised_hand_box},
    ]
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _tile_face(frame, table_box)
    _tile_face(frame, raised_hand_box)
    hint = [[760.0, 620.0, 880.0, 780.0], [890.0, 620.0, 1010.0, 780.0], [1020.0, 620.0, 1140.0, 780.0]]
    called = {"yolo": False}

    def _yolo(_frame):
        called["yolo"] = True
        return []

    monkeypatch.setattr(engine, "_detect", lambda frame: list(dets))
    monkeypatch.setattr(engine, "_detect_hand_yolo", _yolo)

    res = engine.analyze_frame(frame, rules, skip_hand=True, hand_boxes_hint=hint)
    assert res["hand_skipped"] is True
    assert res["hand"] == [] and res["hand_tiles"] == []
    assert called["yolo"] is False, "skip_hand 时不应再跑 YOLO 手牌检测"
    assert [r["tile"] for r in res["table"]] == ["9筒"]
    assert res["table_rejected"]["hand"] == 1
