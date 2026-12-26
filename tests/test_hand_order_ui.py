# -*- coding: utf-8 -*-
"""A_hud_r2：HUD 手牌顺序对齐（以画面从左到右为准）单元测试。"""
from collections import Counter
import random

from mahjong.glasses import order_own_hand_for_display


def _rows_in_physical_order(physical_tiles, x_start=100, gap=120, shuffle_seed=0):
    """构造 hand_rows：行里的 tile 顺序故意打乱（模拟锁定/观测顺序与框位置无关），box 按物理位置摆放。"""
    rows = []
    for i, t in enumerate(physical_tiles):
        x = x_start + i * gap
        rows.append({"tile": t, "box": [x, 700.0, x + 90.0, 900.0], "conf": 0.9})
    # 打乱列表元素顺序（只改列表位置，不改每行自身 box），检验是否真正按 box x 排序
    rng = random.Random(shuffle_seed)
    rng.shuffle(rows)
    return rows


def test_order_aligns_to_box_x_left_to_right():
    physical = ["1万", "3万", "5万", "7筒", "9筒", "2条", "东风", "红中", "白板"]
    shuffled_own = ["白板", "东风", "5万", "1万", "红中", "7筒", "9筒", "2条", "3万"]
    out = order_own_hand_for_display(shuffled_own, _rows_in_physical_order(physical))
    assert out == physical
    assert Counter(out) == Counter(shuffled_own)


def test_duplicate_tiles_stable_and_partial_row_name_mismatch():
    # 两张 5筒、两张 8万 同名；其中第 3 个框被误认成 '?' / 3条（不在 own 多重集里），
    # 已匹配的槽位仍严格按 box x 对齐，误认槽位用剩余多重集补齐，不丢牌不重牌。
    own = ["1万", "5筒", "5筒", "8万", "8万", "9万"]
    rows = [
        {"tile": "8万", "box": [500, 0, 580, 100]},
        {"tile": "1万", "box": [100, 0, 180, 100]},
        {"tile": "9万", "box": [700, 0, 780, 100]},
        {"tile": "3条", "box": [300, 0, 380, 100]},   # 多重集中没有 3条 → 空槽
        {"tile": "5筒", "box": [200, 0, 280, 100]},
        {"tile": "5筒", "box": [400, 0, 480, 100]},
    ]
    out = order_own_hand_for_display(own, rows)
    # box x 从左到右为：1万(100) / 5筒(200) / 3条误认(300) / 5筒(400) / 8万(500) / 9万(700)
    # 空槽 300 由 pool 剩余的一张 8万 补齐 → ['1万','5筒','8万','5筒','8万','9万']
    assert out[0] == "1万" and out[1] == "5筒" and out[3] == "5筒"
    assert out[4] == "8万" and out[5] == "9万"
    assert Counter(out) == Counter(own)
    assert len(out) == len(own)


def test_no_box_rows_keeps_previous_display_order_no_jump():
    physical = ["2万", "4万", "6万", "8条", "红中"]
    first = order_own_hand_for_display(list(reversed(physical)), _rows_in_physical_order(physical), prev_order=[])
    assert first == physical
    # 接下来 5 帧 rows 被清空（遮挡/skip_hand），own 退回锁定的 suit/历史顺序——仍保持上一次显示的物理顺序
    messy_own = ["红中", "6万", "2万", "8条", "4万"]
    cur = first
    for _ in range(5):
        cur = order_own_hand_for_display(messy_own, [], prev_order=cur)
        assert cur == physical
    # 行数张数一致但部分行缺 box 也视为无可靠框，保持上一帧顺序
    bad_rows = _rows_in_physical_order(physical)
    bad_rows[2]["box"] = None
    cur = order_own_hand_for_display(messy_own, bad_rows, prev_order=cur)
    assert cur == physical


def test_count_mismatch_keeps_previous_relative_order():
    physical = ["1筒", "2筒", "3筒", "5万", "7万", "9万"]
    cur = order_own_hand_for_display(list(reversed(physical)), _rows_in_physical_order(physical), [])
    assert cur == physical
    # 少认 1 张（框 5 个、手牌 6 张）→ 张数不一致，保持上一帧相对顺序，不乱排
    rows_short = _rows_in_physical_order(physical[:-1])
    cur = order_own_hand_for_display(physical, rows_short, prev_order=cur)
    assert cur == physical
    # 多认出 1 张杂框（框 7 个、手牌 6 张）→ 同样保持上一帧显示顺序
    rows_long = _rows_in_physical_order(physical + ["白板"])
    cur = order_own_hand_for_display(physical, rows_long, prev_order=cur)
    assert cur == physical


def test_draw_discard_meld_lifecycle_order():
    base = ["1万", "2万", "3万", "5筒", "6筒", "7筒", "8条", "东风", "西风", "红中"]
    # 初始锁定 13 张（略去为 10 张测试）锁定列表顺序乱
    own0 = ["东风", "1万", "红中", "5筒", "3万", "8条", "7筒", "2万", "6筒", "西风"]
    cur = order_own_hand_for_display(own0, _rows_in_physical_order(base), [])
    assert cur == base

    # 摸牌：物理画面里新摸的牌插到了左侧第 2 张位置（玩家把牌插进了手牌中间），
    # HandLock.apply_draw 只会把新牌 append 在末尾 → 修复后必须按框位置放在第 2 位而非末尾。
    physical_after_draw = ["1万", "发财", "2万", "3万", "5筒", "6筒", "7筒", "8条", "东风", "西风", "红中"]
    own_after_draw_append = base + ["发财"]   # apply_draw 末尾追加
    cur = order_own_hand_for_display(own_after_draw_append, _rows_in_physical_order(physical_after_draw), prev_order=cur)
    assert cur == physical_after_draw
    assert cur.index("发财") == 1   # 不在末尾！

    # 摸牌后遇到一帧无框（手抬起来遮挡）：保持上一次顺序，发财不丢也不跳回末尾
    cur_no_rows = order_own_hand_for_display(own_after_draw_append, [], prev_order=cur)
    assert cur_no_rows == physical_after_draw

    # 打出 1 张 5筒：剩 10 张，有框对齐 → 左→右顺序紧凑、5筒消失
    after_discard = [t for t in physical_after_draw if t != "5筒"]
    own_after_discard = [t for t in own_after_draw_append if t != "5筒"]
    cur = order_own_hand_for_display(own_after_discard, _rows_in_physical_order(after_discard), prev_order=cur)
    assert cur == after_discard
    assert "5筒" not in cur and Counter(cur) == Counter(own_after_discard)

    # 碰一对西风（apply_meld 移除 2 张）：顺序仍按画面左→右、多重集一致
    physical_after_meld = [t for t in after_discard if t != "西风"]
    own_after_meld = [t for t in own_after_discard if t != "西风"]
    cur = order_own_hand_for_display(own_after_meld, _rows_in_physical_order(physical_after_meld), prev_order=cur)
    assert cur == physical_after_meld and Counter(cur) == Counter(own_after_meld)


def test_manual_or_empty_prev_order_fallback():
    own = ["9万", "1万", "红中"]
    assert order_own_hand_for_display(own, [], prev_order=[]) == own
    assert order_own_hand_for_display(own, None, prev_order=None) == own
    assert order_own_hand_for_display([], [{"tile": "1万", "box": [1, 2, 3, 4]}], prev_order=["1万"]) == []
    assert order_own_hand_for_display(own, None, prev_order=["红中", "9万", "1万"]) == ["红中", "9万", "1万"]


def test_property_multiset_and_exact_order_when_multiset_equal():
    rng = random.Random(42)
    tiles_pool = ["1万", "2万", "3万", "5筒", "8条", "东风", "红中", "白板"]
    for _ in range(200):
        k = rng.randint(1, 14)
        own = [rng.choice(tiles_pool) for _ in range(k)]
        physical = list(own)
        rng.shuffle(physical)
        rows = _rows_in_physical_order(physical, shuffle_seed=rng.randint(0, 999))
        out = order_own_hand_for_display(own, rows, prev_order=own)
        assert Counter(out) == Counter(own)
        assert out == physical   # 多重集一致时严格等于 box x 从左到右顺序
