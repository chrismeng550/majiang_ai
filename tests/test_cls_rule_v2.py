# -*- coding: utf-8 -*-
"""mahjong.cls_rule_v2 单测（纯函数，不依赖模型/视频）。"""
from __future__ import annotations

from mahjong.cls_rule_v2 import apply_v2_row, apply_v2_rows, replace_near_duplicate_rows
from mahjong.tile_cls_enhance import enhance_table_rows


def _row(tile, det, det_conf, top3, conf=None):
    t3 = [{"tile": t, "p": p} for t, p in top3]
    return {"tile": tile, "det_tile": det, "det_conf": det_conf,
            "conf": conf if conf is not None else det_conf,
            "cls_tile": t3[0]["tile"] if t3 else "",
            "cls_conf": t3[0]["p"] if t3 else 0.0,
            "class_top3": t3, "box": [100.0, 100.0, 200.0, 160.0]}


def test_beifeng_to_xifeng_confusion_is_corrected():
    # det 给西风(0.20)，分类 Top1 北风(0.78) 且边际大 → 采信北风
    r = _row("西风", "西风", 0.20, [("北风", 0.78), ("西风", 0.15), ("3筒", 0.05)])
    out, rule = apply_v2_row(r)
    assert rule == "v2_honor_pair_dual_gate"
    assert out["tile"] == "北风" and out["conf"] == 0.78
    assert r["tile"] == "西风"  # 入参未改


def test_correct_rows_are_never_changed():
    good = [
        _row("北风", "西风", 0.20, [("北风", 0.90), ("西风", 0.08), ("3筒", 0.02)]),
        _row("西风", "南风", 0.79, [("西风", 0.99), ("北风", 0.005), ("8筒", 0.002)]),
        _row("红中", "红中", 0.86, [("红中", 0.99), ("发财", 0.005)]),
        _row("8万", "8万", 0.80, [("8万", 0.99), ("9万", 0.005)]),
    ]
    for r in good:
        out, rule = apply_v2_row(r)
        assert rule == "" and out["tile"] == r["tile"]


def test_baiban_facai_dual_gate_boundaries():
    # 通过：低 det_conf + 足够边际
    r = _row("白板", "白板", 0.30, [("发财", 0.62), ("白板", 0.40), ("3筒", 0.02)])
    out, rule = apply_v2_row(r)
    assert rule == "v2_honor_pair_dual_gate" and out["tile"] == "发财"
    # det_conf 越过 0.35 门 → 不改
    r2 = _row("白板", "白板", 0.36, [("发财", 0.62), ("白板", 0.40)])
    assert apply_v2_row(r2)[1] == "" and apply_v2_row(r2)[0]["tile"] == "白板"
    # 边际不足 0.15 → 不改
    r3 = _row("白板", "白板", 0.30, [("发财", 0.55), ("白板", 0.42)])
    assert apply_v2_row(r3)[1] == "" and apply_v2_row(r3)[0]["tile"] == "白板"
    # 高 det_conf + 极小边际 → 保留 det（无变更）
    r4 = _row("发财", "白板", 0.60, [("白板", 0.50), ("发财", 0.45)])
    out4, rule4 = apply_v2_row(r4)
    assert rule4 == "" and out4["tile"] == "发财"


def test_empty_and_missing_fields_are_safe():
    assert apply_v2_row({}) == ({}, "")
    assert apply_v2_rows([]) == ([], [])
    r = {"tile": "西风", "det_tile": "西风", "box": [0, 0, 10, 10]}
    out, rule = apply_v2_row(r)
    assert rule == "" and out["tile"] == "西风"


def test_top3_shorter_than_three_is_safe():
    # 只有 1 个 Top3 候选：无 Top2 边际证据 → 保守不改、不崩溃
    one = _row("西风", "西风", 0.20, [("北风", 0.80)])
    out, rule = apply_v2_row(one)
    assert rule == "" and out["tile"] == "西风"
    # 2 个候选：边际 = 0.70 - 0.30 = 0.40 足够 → 纠正
    two = _row("白板", "白板", 0.20, [("发财", 0.70), ("白板", 0.30)])
    out2, rule2 = apply_v2_row(two)
    assert rule2 == "v2_honor_pair_dual_gate" and out2["tile"] == "发财"


def test_experimental_rules_off_by_default():
    wind_row = _row("东风", "东风", 0.479, [("西风", 0.413), ("北风", 0.344), ("8筒", 0.044)])
    assert apply_v2_row(wind_row)[1] == ""
    out, rule = apply_v2_row(wind_row, enable_experimental=True)
    assert rule == "v2_wind_top2_ambiguous" and out["tile"] == "北风"
    suit_row = _row("9万", "9万", 0.274, [("8万", 0.305), ("9万", 0.288), ("5万", 0.130)])
    assert apply_v2_row(suit_row)[1] == ""
    out2, rule2 = apply_v2_row(suit_row, enable_experimental=True)
    assert rule2 == "v2_same_group_low_cls_margin" and out2["tile"] == "8万"


def test_stack_order_with_hy4_enhance_no_damage():
    # 先 enhance 再 v2，与只用 enhance 对正确行结果一致
    good = [
        _row("西风", "9万", 0.168, [("西风", 0.386), ("北风", 0.29), ("3筒", 0.075)]),
        _row("北风", "东风", 0.664, [("北风", 0.771), ("南风", 0.135), ("东风", 0.014)]),
    ]
    enh, _ = enhance_table_rows(good)
    both, ch = apply_v2_rows(enh)
    assert ch == []
    assert [r["tile"] for r in both] == ["西风", "北风"]


def test_near_duplicate_second_best_replacement():
    a = _row("8条", "8条", 0.80, [("8条", 0.80), ("发财", 0.15), ("3筒", 0.05)])
    b = _row("8条", "8条", 0.40, [("8条", 0.45), ("发财", 0.40), ("3筒", 0.10)])
    b["box"] = [130.0, 102.0, 230.0, 162.0]
    out, changes = replace_near_duplicate_rows([a, b])
    assert len(changes) == 1 and out[1]["tile"] == "发财" and out[0]["tile"] == "8条"
    # 距离远则不替换
    b["box"] = [900.0, 500.0, 1000.0, 560.0]
    out2, changes2 = replace_near_duplicate_rows([a, b])
    assert changes2 == [] and out2[1]["tile"] == "8条"
