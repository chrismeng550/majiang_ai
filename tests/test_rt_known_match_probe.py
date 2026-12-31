# -*- coding: utf-8 -*-
"""RT 1500 轮：MAHJONG_KNOWN_MATCH_PROBE（known 匹配探针）单测。

覆盖口径：
  1. 开关 0：install 未安装、_stage_table_refine 逐字透传（零额外行为）；
  2. probe_known_match 纯函数：prod_hit / tolerance_miss / truly_new / no_known 四例；
  3. 开关 1：探针只记数据不改判定——todo 集合、cls_skipped 标记、返回值与未装探针完全一致；
  4. stats 计数正确（rows_all/rows_hit/tolerance_miss/truly_new）+ 每帧明细进环形缓冲。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.rt_known_match_probe import (  # noqa: E402
    install_known_match_probe, probe_enabled, probe_known_match,
)


class _FakeEngine:
    """最小 engine 替身：_stage_table_refine 原样打 todo 快照（判定透传对照用）。"""

    def __init__(self):
        self.calls = []

    def _stage_table_refine(self, frame, table_rows, allowed, known_boxes,
                            debug=False, fast=False, cluster_duplicates=False,
                            cls_cascade=False, use_perspective_crop=False):
        # 生产语义（缩样）：命中行标 cls_skipped，todo=其余
        from mahjong.vision_features import _box_in_known
        known = [list(b[:4]) for b in (known_boxes or ()) if b is not None and len(b) >= 4]
        for r in table_rows:
            if _box_in_known(r["box"], known):
                r["cls_skipped"] = True
        self.calls.append([r.get("tile") for r in table_rows if not r.get("cls_skipped")])
        return None


def test_probe_disabled_is_noop():
    assert not probe_enabled({"MAHJONG_KNOWN_MATCH_PROBE": "0"})
    eng = _FakeEngine()
    stats = install_known_match_probe(eng, enabled=False)
    assert stats == {"enabled": False, "installed": False, "frames": 0,
                     "rows_all": 0, "rows_hit": 0, "tolerance_miss": 0, "truly_new": 0}
    assert not hasattr(eng, "_known_match_probe_installed")


def test_probe_enabled_flag_parsing():
    assert probe_enabled({"MAHJONG_KNOWN_MATCH_PROBE": "1"})
    import os
    old = os.environ.get("MAHJONG_KNOWN_MATCH_PROBE")
    try:
        os.environ.pop("MAHJONG_KNOWN_MATCH_PROBE", None)
        assert not probe_enabled()   # 缺省读 os.environ（默认 0）
        os.environ["MAHJONG_KNOWN_MATCH_PROBE"] = "1"
        assert probe_enabled()
    finally:
        if old is not None:
            os.environ["MAHJONG_KNOWN_MATCH_PROBE"] = old
        else:
            os.environ.pop("MAHJONG_KNOWN_MATCH_PROBE", None)


def test_verdict_prod_hit_iou():
    # IoU=1 的同框 → prod_hit
    out = probe_known_match([100, 100, 140, 130], [[100, 100, 140, 130]])
    assert out["verdict"] == "prod_hit"


def test_verdict_prod_hit_center():
    # 中心几乎重合 + 尺寸相近 → prod_hit（中心距 0.1 <= 0.25，ratio 1.0）
    out = probe_known_match([100, 100, 140, 130], [[104, 103, 144, 133]])
    assert out["verdict"] == "prod_hit"


def test_verdict_tolerance_miss():
    # IoU ~0.18（部分重叠但低于 0.30）、中心距超 0.25 → 生产不中，放宽（0.15/0.45）中
    box = [100.0, 100.0, 140.0, 130.0]
    known = [122.0, 118.0, 162.0, 148.0]  # 偏移 (22,18)：dx=22/40=0.55? 见下——调到带宽内
    # dx = |110-142|/40 = 0.8 太远；改用重叠框
    known = [115.0, 105.0, 155.0, 135.0]  # 与 box IoU: 交 25*25=625 / 并 2*40*30-625=1775 → 0.35?
    # 精确构造 IoU≈0.2：x 方向偏 25/40
    known = [125.0, 102.0, 165.0, 132.0]  # 交 x:[125,140]=15 y:[102,130]=28 → 420; 并=1200+1200-420=1980; iou=0.212
    out = probe_known_match(box, [known])
    assert out["verdict"] == "tolerance_miss", out
    assert out["best_iou"] == pytest.approx(420 / 1980, abs=1e-3)


def test_verdict_truly_new():
    # 无重叠且远离 → truly_new
    out = probe_known_match([100, 100, 140, 130], [[400, 400, 440, 430]])
    assert out["verdict"] == "truly_new"


def test_verdict_no_known():
    out = probe_known_match([100, 100, 140, 130], [])
    assert out["verdict"] == "no_known"


def _run_once(eng, known_boxes):
    rows = [
        {"tile": "5万", "box": [100.0, 100.0, 140.0, 130.0]},    # 命中（同框）
        {"tile": "6万", "box": [300.0, 300.0, 340.0, 330.0]},    # truly_new
        {"tile": "7万", "box": [125.0, 102.0, 165.0, 132.0]},    # tolerance_miss（构造如上）
    ]
    known = [[100.0, 100.0, 140.0, 130.0]]
    eng._stage_table_refine(None, rows, {"5万"}, known_boxes or known)
    return rows


def test_probe_installed_records_without_changing_behavior():
    eng = _FakeEngine()
    stats = install_known_match_probe(eng, enabled=True)
    assert stats["installed"] is True
    rows = _run_once(eng, None)
    # 判定透传：同框行被标 cls_skipped，todo 只有 6万/7万——与未装探针的 _FakeEngine 一致
    skipped = [r["tile"] for r in rows if r.get("cls_skipped")]
    assert skipped == ["5万"]
    assert eng.calls[-1] == ["6万", "7万"]
    # stats：rows_all=3, hit=1, tolerance_miss=1, truly_new=1
    assert stats["frames"] == 1
    assert stats["rows_all"] == 3
    assert stats["rows_hit"] == 1
    assert stats["tolerance_miss"] == 1
    assert stats["truly_new"] == 1
    per = list(stats["_per_frame"])
    assert len(per) == 1
    assert per[0]["rows_all"] == 3 and per[0]["known_n"] == 1 and per[0]["rows_hit"] == 1
    verdicts = {r["verdict"] for r in per[0]["rows"]}
    assert verdicts == {"tolerance_miss", "truly_new"}


def test_probe_idempotent_and_passthrough_when_known_empty():
    eng = _FakeEngine()
    install_known_match_probe(eng, enabled=True)
    install_known_match_probe(eng, enabled=True)  # 幂等：不二次包装
    rows = [{"tile": "5万", "box": [100.0, 100.0, 140.0, 130.0]}]
    eng._stage_table_refine(None, rows, {"5万"}, [])  # 无 known：全走原路径
    assert eng.calls[-1] == ["5万"]                    # 未命中（no known）→ 原样进 todo
    st = eng._known_match_probe_stats
    # no_known 不计 tolerance_miss/truly_new，但行数与未命中照记
    assert st["rows_all"] == 1 and st["rows_hit"] == 0
    assert st["tolerance_miss"] == 0 and st["truly_new"] == 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))
