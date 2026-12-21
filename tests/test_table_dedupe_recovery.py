# -*- coding: utf-8 -*-
"""桌面牌去重口径与手牌横带副露回收的回归测试。

背景（2026-12-21）：
- 旧的 ``_dedupe_rows`` 几何包含规则在牌挤在一起时会把相邻的不同牌当重复框删掉，
  59 帧评测里 24 条标注因此变成漏检（如 f0302 的东风、f0303 的 8筒/9万/1条）。
- ``_in_hand_band`` 整条横带一刀切，把摆在本家手牌前的副露（碰 2万×3、3/4/5条）
  和漏检手牌也丢掉了（59 帧里 11~13 条）。
"""
from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from mahjong.glasses import load_ruleset_config  # noqa: E402
from mahjong.vision_auto import (  # noqa: E402
    CLS_ORDER,
    HAND_BAND_OVERLAP,
    GlassesVision,
    _dedupe_rows,
    _hand_band,
    _hand_band_overlap,
)


# ---------------------------------------------------------------------------
# 去重：生产口径（geometric=False）
# ---------------------------------------------------------------------------

def test_production_dedupe_keeps_adjacent_overlapping_tiles():
    """f0302 实拍：东风框偏大，包住了旁边 7条 框的中心；旧规则会删掉东风，生产口径应保留。"""
    rows = [
        {"tile": "7条", "conf": 0.856, "box": [702.0, 294.0, 796.0, 362.0]},
        {"tile": "东风", "conf": 0.675, "box": [752.0, 325.0, 864.0, 382.0]},
    ]
    legacy = _dedupe_rows(rows, 0.45)
    assert [r["tile"] for r in legacy] == ["7条"]          # 旧行为：东风被当重复框删掉
    kept = _dedupe_rows(rows, 0.45, same_iou=0.30, geometric=False)
    assert [r["tile"] for r in kept] == ["7条", "东风"]    # 生产：两张相邻牌都保留


def test_production_dedupe_merges_same_label_overlap_only():
    """同牌名中等重叠（IoU 0.35，介于 same_iou 0.30 与 iou 0.45 之间）合并；不同牌名不合并。"""
    a = {"tile": "9筒", "conf": 0.90, "box": [0.0, 0.0, 100.0, 100.0]}
    b_same = {"tile": "9筒", "conf": 0.60, "box": [48.0, 0.0, 148.0, 100.0]}
    kept = _dedupe_rows([a, b_same], 0.45, same_iou=0.30, geometric=False)
    assert [r["conf"] for r in kept] == [0.90]

    b_other = {"tile": "8筒", "conf": 0.60, "box": [48.0, 0.0, 148.0, 100.0]}
    kept2 = _dedupe_rows([a, b_other], 0.45, same_iou=0.30, geometric=False)
    assert [r["tile"] for r in kept2] == ["9筒", "8筒"]


def test_production_dedupe_still_merges_high_iou_duplicates():
    rows = [
        {"tile": "白板", "conf": 0.92, "box": [100.0, 100.0, 200.0, 200.0]},
        {"tile": "白板", "conf": 0.70, "box": [110.0, 105.0, 205.0, 198.0]},
    ]
    kept = _dedupe_rows(rows, 0.45, same_iou=0.30, geometric=False)
    assert [r["conf"] for r in kept] == [0.92]


# ---------------------------------------------------------------------------
# 手牌横带：副露/漏检手牌保留，真正重复的手牌框仍丢弃
# ---------------------------------------------------------------------------

def test_hand_band_overlap_separates_meld_from_hand_box():
    hand_rows = [{"box": [100.0, 700.0, 250.0, 850.0]}, {"box": [260.0, 700.0, 410.0, 850.0]}]
    assert _hand_band_overlap([100.0, 615.0, 230.0, 680.0], hand_rows) == 0.0   # 摆在前面的副露
    overlap = _hand_band_overlap([100.0, 640.0, 250.0, 800.0], hand_rows)
    assert overlap >= HAND_BAND_OVERLAP                                     # 同一张手牌的另一框


def _cls_probs(tile_name: str, prob: float = 0.95):
    vec = np.full(len(CLS_ORDER), (1.0 - prob) / (len(CLS_ORDER) - 1), dtype=np.float32)
    vec[CLS_ORDER.index(tile_name)] = prob
    return vec


def _draw_tile_face(frame, box, glyph=(40, 60, 150)):
    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = int(x2 - x1), int(y2 - y1)
    frame[y1:y2, x1:x2] = (205, 238, 248)          # BGR 米白牌面
    frame[y1 + int(h * 0.30):y2 - int(h * 0.30),
          x1 + int(w * 0.27):x2 - int(w * 0.27)] = glyph


def test_analyze_frame_keeps_meld_in_hand_band(monkeypatch):
    """手牌横带里、与已识别手牌框不重叠的检测（副露）应保留为桌面牌；重复手牌框仍丢弃。"""
    rules = load_ruleset_config("hainan_mahjong")
    engine = GlassesVision()
    hand_boxes = [[100.0, 700.0, 250.0, 850.0], [260.0, 700.0, 410.0, 850.0],
                  [420.0, 700.0, 570.0, 850.0], [580.0, 700.0, 730.0, 850.0],
                  [740.0, 700.0, 890.0, 850.0]]
    meld_box = [700.0, 615.0, 830.0, 680.0]          # 摆在前面的碰/吃（y 在横带内、与手牌框不重叠）
    dup_box = [580.0, 640.0, 730.0, 800.0]           # 与第 4 张手牌框重叠 0.48 的重复框
    dets = [{"tile": "5万", "raw_name": "Character 5", "conf": 0.9, "box": b} for b in hand_boxes]
    dets += [
        {"tile": "5万", "raw_name": "Character 5", "conf": 0.72, "box": meld_box},
        {"tile": "5万", "raw_name": "Character 5", "conf": 0.60, "box": dup_box},
    ]
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for d in dets[5:]:
        _draw_tile_face(frame, d["box"])
    monkeypatch.setattr(engine, "_detect", lambda frame: list(dets))
    monkeypatch.setattr(engine, "_detect_hand_yolo", lambda frame: [])
    monkeypatch.setattr(engine, "_classify_tensors", lambda ts: [_cls_probs("Character 5") for _ in ts])

    res = engine.analyze_frame(frame, rules)
    assert res["hand_tiles"] == ["5万"] * 5
    # 副露框保留（在横带内但与手牌框 IoU=0）；重复手牌框被拒
    assert any([round(v) for v in row["box"]] == [round(v) for v in meld_box] for row in res["table"])
    assert not any([round(v) for v in row["box"]] == [round(v) for v in dup_box] for row in res["table"])
    assert res["table_rejected"]["hand"] == 1
    assert _hand_band([{"box": b} for b in hand_boxes]) is not None
