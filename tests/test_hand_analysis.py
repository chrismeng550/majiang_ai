# -*- coding: utf-8 -*-
"""手牌分析（向听/进张/推荐）、暗牌推断与自动识别结果合并测试。"""
import numpy as np
import pytest

from mahjong.events import Event
from mahjong.game_io import GameDocument
from mahjong.glasses import (
    PLAYING,
    WAITING,
    build_glasses_view,
    load_ruleset_config,
)
from mahjong.hand_analysis import (
    analyze_hand,
    effective_tiles,
    infer_hidden_tiles,
    presence_probability,
    shanten,
)
from mahjong.live import SYNC_MODE, LiveAnalysisSession
from mahjong.rules import get_tile_spec
from mahjong.vision_auto import GlassesVision, class_to_tile, zone_of_box, _same_tile


def _t(text: str) -> list[str]:
    return text.split()


@pytest.fixture(scope="module")
def hainan_rules():
    return load_ruleset_config("hainan_mahjong")


@pytest.fixture(scope="module")
def qiqihar_rules():
    return load_ruleset_config("qiqihar_mahjong")


def _remaining(rules, hand=()):
    spec = get_tile_spec(rules)
    rem = {t: int(spec.copies[t]) for t in spec.tiles}
    for tile in hand:
        rem[tile] = max(0, rem[tile] - 1)
    return rem


# ---------------------------------------------------------------------------
# 向听数 / 进张 / 推荐
# ---------------------------------------------------------------------------

def test_shanten_standard_and_seven_pairs(hainan_rules):
    win = _t("1万 2万 3万 4万 5万 6万 7万 8万 9万 1筒 2筒 3筒 5筒 5筒")
    assert shanten(win, hainan_rules) == -1
    tenpai = _t("1万 2万 3万 4万 5万 6万 7万 8万 9万 1筒 2筒 3筒 5筒")
    assert shanten(tenpai, hainan_rules) == 0
    chiitoi_tenpai = _t("1万 1万 2万 2万 3筒 3筒 4筒 4筒 5条 5条 6条 6条 9万")
    assert shanten(chiitoi_tenpai, hainan_rules) == 0
    chiitoi_win = chiitoi_tenpai + ["9万"]
    assert shanten(chiitoi_win, hainan_rules) == -1
    scattered = _t("1万 4万 7万 2筒 5筒 8筒 3条 6条 9条 东风 南风 西风 北风 红中")
    assert shanten(scattered, hainan_rules) >= 4


def test_effective_tiles_and_analyze_hand(hainan_rules):
    hand13 = _t("1万 2万 3万 4万 5万 6万 7万 8万 9万 1筒 2筒 3筒 5筒")
    rem = _remaining(hainan_rules, hand13)
    base, waits = effective_tiles(hand13, rem, hainan_rules)
    assert base == 0
    assert waits == [{"tile": "5筒", "remaining": 3}]

    res13 = analyze_hand(hand13, rem, hainan_rules)
    assert res13["available"] is True
    assert res13["shanten"] == 0 and res13["shanten_label"] == "听牌"
    assert res13["waits_total"] == 3

    hand14 = hand13 + ["5筒"]
    rem14 = _remaining(hainan_rules, hand14)
    res14 = analyze_hand(hand14, rem14, hainan_rules)
    assert res14["available"] is True
    assert res14["recommendations"]
    top = res14["recommendations"][0]
    assert top["shanten"] == 0 and top["waits_total"] > 0
    assert top["discard"] in hand14
    # 推荐按 (向听升序, 进张降序) 排序
    keys = [(r["shanten"], -r["waits_total"]) for r in res14["recommendations"]]
    assert keys == sorted(keys)

    partial = analyze_hand(_t("1万 2万 3万"), rem, hainan_rules)
    assert partial["available"] is False

    # 带副露的手牌：按张数推断副露数（7 张 = 2 组副露，11 张 = 1 组副露）
    hand7 = _t("5筒 5筒 7万 8万 8万 7条 6条")
    res7 = analyze_hand(hand7, _remaining(hainan_rules, hand7), hainan_rules)
    assert res7["available"] is True and res7["melds"] == 2
    assert res7["shanten"] >= 0 and res7["waits"]
    hand11 = _t("红中 6筒 8筒 南风 3万 3万 7万 9万 7条 东风 2条")
    res11 = analyze_hand(hand11, _remaining(hainan_rules, hand11), hainan_rules)
    assert res11["available"] is True and res11["melds"] == 1


def test_qiqihar_shanten_uses_112_pool(qiqihar_rules):
    hand = _t("1万 2万 3万 4万 5万 6万 7万 8万 9万 1筒 2筒 3筒 红中")
    assert shanten(hand, qiqihar_rules) == 0
    res = analyze_hand(hand, _remaining(qiqihar_rules, hand), qiqihar_rules)
    assert res["available"] and res["waits"]


# ---------------------------------------------------------------------------
# 暗牌推断
# ---------------------------------------------------------------------------

def test_presence_probability_and_inference():
    # 池 8 张（各 4），抽 1 张：每张牌出现概率 0.5
    assert presence_probability(8, 4, 1) == pytest.approx(0.5)
    # 抽 2 张：至少一张的概率 = 1 - C(4,2)/C(8,2) = 1 - 6/28
    assert presence_probability(8, 4, 2) == pytest.approx(1 - 6 / 28)
    assert presence_probability(0, 4, 2) == 0.0
    assert presence_probability(4, 4, 2) == 1.0

    rem = {"1万": 4, "2万": 4, "3万": 0}
    inf = infer_hidden_tiles(rem, hand_size=1, top_n=5)
    assert inf["unseen_total"] == 8
    assert {r["tile"] for r in inf["top"]} == {"1万", "2万"}
    assert all(r["prob"] == pytest.approx(0.5) for r in inf["top"])
    assert inf["method"] == "uniform_hypergeometric_baseline"
    assert "未结合出牌行为" in inf["note"]


# ---------------------------------------------------------------------------
# 自动识别结果合并到 HUD 视图
# ---------------------------------------------------------------------------

def _auto_result(hand, table=None, t=90.0):
    table = table or []
    by_zone = {}
    for row in table:
        by_zone.setdefault(row["zone"], []).append(row["tile"])
    return {
        "ok": True,
        "t": t,
        "hand_tiles": list(hand),
        "hand": [{"tile": tile, "conf": 0.8, "box": [0, 0, 1, 1]} for tile in hand],
        "hand_conf": 0.8,
        "table": table,
        "table_by_zone": by_zone,
        "n_dets": len(hand) + len(table),
    }


def test_glasses_view_with_auto_result(hainan_rules):
    doc = GameDocument.create_new(hainan_rules)
    sess = LiveAnalysisSession(doc, 0.0, 300.0, mode=SYNC_MODE, video_name="v.mp4")
    meta = {
        "session_id": "s1", "video_name": "v.mp4", "start_time": 0.0, "end_time": 300.0,
        "mode": SYNC_MODE, "is_simulated": False,
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136,
                 "tile_set": "basic_136", "tiles": []},
    }
    hand14 = _t("1万 2万 3万 4万 5万 6万 7万 8万 9万 1筒 2筒 3筒 5筒 5筒")
    table = [
        {"tile": "9条", "zone": "下家", "zone_source": "origin", "ev_origin": True, "conf": 0.9, "box": [0, 0, 1, 1]},
        {"tile": "东风", "zone": "对家", "zone_source": "origin", "ev_origin": True, "conf": 0.8, "box": [0, 0, 1, 1]},
        {"tile": "红中", "zone": "上家", "zone_source": "origin", "ev_origin": True, "conf": 0.7, "box": [0, 0, 1, 1]},
    ]
    auto = _auto_result(hand14, table, t=90.0)
    view = build_glasses_view(doc, hainan_rules, sess.analysis_at(90.0), [], 90.0, meta, auto_result=auto)

    assert view["phase"] == PLAYING
    assert view["recognition"]["auto"] is True
    assert view["own_hand"] == hand14
    assert view["recognition"]["hand_source"] == "auto"
    assert view["hand_analysis"]["available"] is True
    assert view["hand_analysis"]["recommendations"]
    remaining = {c["tile"]: c["remaining"] for c in view["tile_counter"]}
    assert remaining["9条"] == 3 and remaining["东风"] == 3 and remaining["红中"] == 3
    assert remaining["1万"] == 3
    assert view["state"]["unseen_total"] == 136 - 14 - 3
    assert set(view["hidden_inference"]["by_player"]) == {"下家", "对家", "上家"}
    assert view["hidden_inference"]["unseen_total"] == 136 - 14 - 3
    assert view["table_by_zone"]["下家"] == ["9条"]
    assert view["opponents"][0]["visible_tiles"] == ["9条"]
    assert any("自动识别" in n for n in view["notes"])


def test_glasses_view_auto_hand_missing_falls_back_to_manual(qiqihar_rules):
    doc = GameDocument.create_new(qiqihar_rules)
    sess = LiveAnalysisSession(doc, 0.0, 60.0, mode=SYNC_MODE, video_name="v.mp4")
    meta = {
        "session_id": "s2", "video_name": "v.mp4", "start_time": 0.0, "end_time": 60.0,
        "mode": SYNC_MODE, "is_simulated": False,
        "rule": {"id": "qiqihar_mahjong", "name": "齐齐哈尔麻将", "tile_count": 112,
                 "tile_set": "basic_108_plus_zhong_112", "tiles": []},
    }
    # 自动识别没识别到手牌（被遮挡），但有桌面牌；手动录入了本家手牌
    auto = _auto_result([], [{"tile": "5万", "zone": "下家", "conf": 0.8, "box": [0, 0, 1, 1]}], t=10.0)
    manual = _t("1万 2万 3万 4万 5万 6万 7万 红中 红中 1筒 2筒 3筒 9筒")
    view = build_glasses_view(doc, qiqihar_rules, sess.analysis_at(10.0), manual, 10.0, meta, auto_result=auto)
    assert view["own_hand"] == manual
    assert view["recognition"]["hand_source"] == "manual"
    assert view["phase"] == PLAYING
    names = [c["name"] for c in view["checks"]]
    assert any("开门" in n for n in names)
    remaining = {c["tile"]: c["remaining"] for c in view["tile_counter"]}
    assert remaining["5万"] == 2 and remaining["红中"] == 2  # 5万：手牌 1 + 桌面 1


def test_glasses_view_auto_waiting_state(qiqihar_rules):
    doc = GameDocument.create_new(qiqihar_rules)
    sess = LiveAnalysisSession(doc, 0.0, 60.0, mode=SYNC_MODE, video_name="v.mp4")
    meta = {
        "session_id": "s3", "video_name": "v.mp4", "start_time": 0.0, "end_time": 60.0,
        "mode": SYNC_MODE, "is_simulated": False,
        "rule": {"id": "qiqihar_mahjong", "name": "齐齐哈尔麻将", "tile_count": 112,
                 "tile_set": "basic_108_plus_zhong_112", "tiles": []},
    }
    view = build_glasses_view(
        doc, qiqihar_rules, sess.analysis_at(0.0), [], 0.0, meta,
        auto_result={"ok": False, "status": "warming", "warming": True, "t": None},
    )
    assert view["phase"] == WAITING
    assert view["recognition"]["warming"] is True
    assert view["own_hand"] == []
    assert any("预热" in n for n in view["notes"])


# ---------------------------------------------------------------------------
# 自动识别辅助函数
# ---------------------------------------------------------------------------

def test_vision_auto_helpers():
    assert class_to_tile("Circle 5") == "5筒"
    assert class_to_tile("Character 2") == "2万"
    assert class_to_tile("Bamboo 9") == "9条"
    assert class_to_tile("East") == "东风"
    assert class_to_tile("Red") == "红中"
    assert class_to_tile("Green") == "发财"
    assert class_to_tile("White") == "白板"
    assert class_to_tile("North") == "北风"
    assert class_to_tile("Unknown") is None

    assert zone_of_box(960, 800, 1920, 1080) == "hand"
    assert zone_of_box(100, 400, 1920, 1080) == "上家"
    assert zone_of_box(1800, 400, 1920, 1080) == "下家"
    assert zone_of_box(960, 350, 1920, 1080) == "对家"
    assert zone_of_box(960, 610, 1920, 1080) == "我"

    assert _same_tile([100, 700, 250, 850], [110, 705, 245, 840]) is True
    assert _same_tile([100, 700, 250, 850], [400, 700, 550, 850]) is False


def _cls_probs(tile_name: str, prob: float = 0.95):
    """构造分类器输出：指定类别为 prob，其余概率均分。"""
    from mahjong.vision_auto import CLS_ORDER

    vec = np.full(len(CLS_ORDER), (1.0 - prob) / (len(CLS_ORDER) - 1), dtype=np.float32)
    vec[CLS_ORDER.index(tile_name)] = prob
    return vec


def test_vision_auto_analyze_frame_with_mocked_models(monkeypatch, hainan_rules):
    engine = GlassesVision()
    dets = [
        {"tile": "5万", "raw_name": "Character 5", "conf": 0.9, "box": [100.0, 700.0, 250.0, 850.0]},
        {"tile": "9筒", "raw_name": "Circle 9", "conf": 0.8, "box": [1400.0, 300.0, 1500.0, 360.0]},
        {"tile": "东风", "raw_name": "East", "conf": 0.3, "box": [900.0, 300.0, 960.0, 340.0]},  # 低置信度 → 分类复核
        {"tile": "东风", "raw_name": "East", "conf": 0.1, "box": [200.0, 300.0, 260.0, 340.0]},  # 低于桌面牌阈值被过滤
    ]
    calls = {"n": 0}

    def fake_classify(tensors):
        calls["n"] += len(tensors)
        return [_cls_probs("Character 5") for _ in tensors]

    import mahjong.vision_auto as VA
    monkeypatch.setattr(engine, "_detect", lambda frame: list(dets))
    monkeypatch.setattr(engine, "_detect_hand_yolo", lambda frame: [])
    monkeypatch.setattr(engine, "_classify_tensors", fake_classify)
    # mock 分类器对每张裁剪都给 5万(0.95)：把强分类改判阈值抬到 0.99，隔离验证“高置信检测标签不被未达门槛的分类覆盖”
    # （该用例按设计时的信任阈值 0.65 固定，det 0.8 行才算高置信检测标签；生产默认已调到 0.90）
    monkeypatch.setattr(VA, "TABLE_TRUST_CONF", 0.65)
    monkeypatch.setattr(VA, "TABLE_CLS_STRONG", 0.99)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # 桌面牌要先过“非牌面过滤”：框里得有一大片米白牌面（米白底 + 中间一块深色刻字）
    for d, glyph in ((dets[1], (40, 60, 150)), (dets[2], (30, 30, 120))):
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        w, h = int(x2 - x1), int(y2 - y1)
        frame[y1:y2, x1:x2] = (205, 238, 248)
        frame[y1 + int(h * 0.30):y2 - int(h * 0.30), x1 + int(w * 0.27):x2 - int(w * 0.27)] = glyph
    res = engine.analyze_frame(frame, hainan_rules)
    assert res["frame_w"] == 1920 and res["frame_h"] == 1080
    assert res["hand_tiles"] == ["5万"]
    assert res["hand_conf"] == pytest.approx(0.95, abs=0.01)
    # class_top3 默认输出后，桌面所有行都跑一次多方向分类记录 Top3（高置信行只记录不改写牌名）：
    from mahjong.vision_auto import TABLE_CLS_ROTATIONS
    assert calls["n"] == 1 + 2 * len(TABLE_CLS_ROTATIONS)
    tiles = {row["tile"]: row for row in res["table"]}
    assert set(tiles) == {"9筒", "5万"}
    assert tiles["9筒"]["zone"] == "下家" and tiles["9筒"]["conf"] == pytest.approx(0.8)

    # fast=True 且关闭“fast 新牌单方向复核”时：跳过桌面牌分类，只做手牌识别
    monkeypatch.setattr(VA, "_fast_new_cls_enabled", lambda: False)
    calls["n"] = 0
    fast = engine.analyze_frame(frame, hainan_rules, fast=True)
    assert fast["hand_tiles"] == ["5万"]
    assert calls["n"] == 1
    fast_tiles = {row["tile"]: row for row in fast["table"]}
    assert fast_tiles["东风"]["conf"] == pytest.approx(0.3)  # 未复核，保留检测标签


def test_vision_auto_fast_new_cls_refinement(monkeypatch, hainan_rules):
    """9edc4a0 新增：fast 帧新牌做 1 方向分类复核（cls_fast1），高置信时改判、低置信保留检测标签。"""
    engine = GlassesVision()
    dets = [{"tile": "东风", "raw_name": "East", "conf": 0.3, "box": [900.0, 300.0, 960.0, 340.0]}]
    calls = {"n": 0}

    def fake_classify(tensors):
        calls["n"] += len(tensors)
        return [_cls_probs("Character 5") for _ in tensors]

    monkeypatch.setattr(engine, "_detect", lambda frame: list(dets))
    monkeypatch.setattr(engine, "_detect_hand_yolo", lambda frame: [])
    monkeypatch.setattr(engine, "_classify_tensors", fake_classify)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    x1, y1, x2, y2 = (int(v) for v in dets[0]["box"])
    w, h = int(x2 - x1), int(y2 - y1)
    frame[y1:y2, x1:x2] = (205, 238, 248)
    frame[y1 + int(h * 0.30):y2 - int(h * 0.30), x1 + int(w * 0.27):x2 - int(w * 0.27)] = (30, 30, 120)
    fast = engine.analyze_frame(frame, hainan_rules, fast=True, skip_hand=True)
    assert fast["table"][0]["tile"] == "5万"
    assert fast["table"][0].get("cls_source") == "cls_fast1"
    assert calls["n"] == 1  # 新牌只跑 1 个方向


def test_vision_auto_rejects_merged_hand_boxes():
    """D-FINE 把相邻多张手牌框成一张时（宽高比 > 1.1）应被剔除，只保留单张框。"""
    engine = GlassesVision()
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    dets = [
        {"tile": "9条", "conf": 0.9, "box": [1236.0, 659.0, 1579.0, 846.0]},   # 合并框：3 张牌宽 343 / 高 187
        {"tile": "5筒", "conf": 0.6, "box": [683.0, 655.0, 819.0, 846.0]},     # 单张：宽 136 / 高 191
        {"tile": "9条", "conf": 0.7, "box": [919.0, 658.0, 1166.0, 842.0]},    # 合并框
    ]
    cands = engine._hand_candidates(frame, dets, {"5筒", "9条"})
    assert [c["box"] for c in cands] == [[683.0, 655.0, 819.0, 846.0]]


def test_vision_auto_cluster_and_nms():
    engine = GlassesVision()
    cands = [
        {"tile": "8万", "conf": 0.6, "box": [1194.0, 662.0, 1329.0, 842.0], "src": "det"},
        {"tile": "5万", "conf": 0.8, "box": [1204.0, 710.0, 1321.0, 833.0], "src": "yolo"},
        {"tile": "2万", "conf": 0.5, "box": [250.0, 660.0, 380.0, 840.0], "src": "det"},
    ]
    clusters = engine._cluster_candidates(cands)
    assert len(clusters) == 2
    assert {c["src"] for c in clusters[0]} == {"det", "yolo"}

    from mahjong.vision_auto import _nms_rows

    rows = [
        {"tile": "3筒", "conf": 0.8, "box": [100.0, 100.0, 200.0, 160.0]},
        {"tile": "3筒", "conf": 0.4, "box": [105.0, 102.0, 205.0, 162.0]},  # 与上一条重叠，应被去掉
        {"tile": "红中", "conf": 0.6, "box": [400.0, 100.0, 500.0, 160.0]},
    ]
    kept = _nms_rows(rows, 0.45)
    assert [r["conf"] for r in kept] == [0.8, 0.6]


def test_vision_eval_scoring():
    from mahjong.vision_eval import score_hand, score_table

    s = score_hand(["1筒", "2筒", "3万"], ["1筒", "3万", "5条"])
    assert s["exact"] is False and s["hit"] == 2
    assert s["recall"] == pytest.approx(2 / 3, abs=1e-3)
    assert s["precision"] == pytest.approx(2 / 3, abs=1e-3)
    assert score_hand(["1筒", "2筒"], ["2筒", "1筒"])["exact"] is True

    t = score_table(["红中", "3筒", "3筒"], [{"tile": "红中"}, {"tile": "3筒"}, {"tile": "9万"}])
    assert t["hit"] == 2 and t["recall"] == pytest.approx(2 / 3, abs=1e-3)
    assert score_table(None, [{"tile": "红中"}]) is None


def test_dedupe_rows_merges_rotated_duplicate_boxes():
    """同一张牌被检出多个不同角度的框（中心几乎重合）时应只保留置信度最高的一个。"""
    from mahjong.vision_auto import _dedupe_rows

    rows = [
        {"tile": "白板", "conf": 0.92, "box": [361.0, 337.0, 463.0, 441.0]},
        {"tile": "白板", "conf": 0.79, "box": [407.0, 302.0, 537.0, 392.0]},  # 同一张牌的另一角度框
        {"tile": "3筒", "conf": 0.60, "box": [900.0, 100.0, 1010.0, 160.0]},
    ]
    kept = _dedupe_rows(rows)
    assert [r["tile"] for r in kept] == ["白板", "3筒"]
    assert kept[0]["conf"] == 0.92


def test_looks_like_tile_back_filters_green_wall():
    np = pytest.importorskip("numpy")
    from mahjong.vision_auto import _looks_like_tile_back

    green = np.zeros((100, 100, 3), dtype=np.uint8)
    green[:, :] = (60, 170, 70)  # BGR：饱和绿牌背
    face = np.full((100, 100, 3), 225, dtype=np.uint8)
    face[30:70, 30:70] = (30, 30, 200)  # 牌面：米白底 + 红色图案
    assert _looks_like_tile_back(green, [0, 0, 100, 100]) is True
    assert _looks_like_tile_back(face, [0, 0, 100, 100]) is False


def test_dedupe_rows_merges_rotated_duplicate_boxes():
    """同一张牌被检出多个不同角度的框（中心几乎重合）时应只保留置信度最高的一个。"""
    from mahjong.vision_auto import _dedupe_rows

    rows = [
        {"tile": "白板", "conf": 0.92, "box": [361.0, 337.0, 463.0, 441.0]},
        {"tile": "白板", "conf": 0.79, "box": [407.0, 302.0, 537.0, 392.0]},  # 同一张牌的另一角度框
        {"tile": "3筒", "conf": 0.60, "box": [900.0, 100.0, 1010.0, 160.0]},
    ]
    kept = _dedupe_rows(rows)
    assert [r["tile"] for r in kept] == ["白板", "3筒"]
    assert kept[0]["conf"] == 0.92


def test_looks_like_tile_back_filters_green_wall():
    np = pytest.importorskip("numpy")
    from mahjong.vision_auto import _looks_like_tile_back

    green = np.zeros((100, 100, 3), dtype=np.uint8)
    green[:, :] = (60, 170, 70)  # BGR：饱和绿牌背
    face = np.full((100, 100, 3), 225, dtype=np.uint8)
    face[30:70, 30:70] = (30, 30, 200)  # 牌面：米白底 + 红色图案
    assert _looks_like_tile_back(green, [0, 0, 100, 100]) is True
    assert _looks_like_tile_back(face, [0, 0, 100, 100]) is False
