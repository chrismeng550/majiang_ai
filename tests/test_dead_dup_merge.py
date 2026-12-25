# -*- coding: utf-8 -*-
"""dead_dup_merge 纯合成框单测（不加载 ONNX、不回放缓存）。

默认参数 = 离线稠密+稀疏网格选出的推荐配置（min_miss_gap=2、same_event_states=reappeared/moved、
双健康态不合并）；针对特定规则的测试显式传入对应参数以隔离验证该规则本身。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.dead_dup_merge import merge_duplicate_dead_rows  # noqa: E402


def _row(tile, cx, cy, *, w=100.0, h=60.0, tid=1, seq=1, first_t=10.0,
         state="stable", hits=8, share=0.95, misses=0, **kw):
    d = {
        "tile": tile, "box": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
        "track_id": tid, "seq": seq, "first_t": first_t, "track_state": state,
        "hits": hits, "share": share, "misses": misses,
    }
    d.update(kw)
    return d


# 让「旧外推幽灵」显式满足推荐配置的 min_miss_gap=2 与事件态
_GHOST = dict(state="reappeared", misses=3, first_t=12.0)


def test_01_enabled_false_is_passthrough_copy():
    rows = [_row("发财", 900, 450), _row("发财", 940, 450, **_GHOST)]
    out = merge_duplicate_dead_rows(rows, enabled=False)
    assert out == rows and out is not rows and out[0] is not rows[0]


def test_02_no_input_mutation():
    rows = [_row("发财", 900, 450, tid=1, seq=1), _row("发财", 940, 450, tid=2, seq=2, **_GHOST)]
    snap = [{k: (list(v) if isinstance(v, list) else v) for k, v in r.items()} for r in rows]
    out = merge_duplicate_dead_rows(rows)
    assert rows == snap
    assert len(out) == 1


def test_03_same_tile_reappeared_duplicate_merged_keeps_stable():
    a = _row("发财", 900, 450, tid=1, seq=1, state="stable", first_t=10.0)
    b = _row("发财", 940, 450, tid=2, seq=2, **_GHOST)
    out = merge_duplicate_dead_rows([a, b])
    assert len(out) == 1 and out[0]["tile"] == "发财" and out[0]["track_id"] == 1


def test_04_normal_adjacent_same_tile_true_tiles_not_merged():
    # 相邻两张同名真牌：中心距 1.1 牌宽、都 stable、无先后事件 → 绝不合并
    a = _row("5万", 900, 450, tid=1, seq=1, state="stable", first_t=10.0)
    b = _row("5万", 1010, 450, tid=2, seq=2, state="stable", first_t=10.0)
    assert len(merge_duplicate_dead_rows([a, b])) == 2
    # 恰好 0.95 牌宽、都 stable、无事件同样不合并
    c = _row("5万", 995, 450, tid=3, seq=3, state="stable", first_t=10.0)
    assert len(merge_duplicate_dead_rows([a, c])) == 2


def test_05_user_row_never_dropped():
    a = _row("发财", 900, 450, tid=1, seq=1, state="stable", user=True)
    b = _row("西风", 905, 452, tid=2, seq=2, state="collision", misses=4, user=False)
    out = merge_duplicate_dead_rows([a, b], diff_tile_ratio=0.5, diff_tile_require_event=False, min_miss_gap=0)
    # 用户行永不作为被删除方（可吸并掉非用户重复行，但自身一定保留）
    assert len(out) >= 1 and out[0].get("user") is True and out[0]["track_id"] == 1
    # 用户行优先级最高，作为保留方合并掉非用户重复行
    c = _row("发财", 902, 450, tid=3, seq=3, **_GHOST)
    out2 = merge_duplicate_dead_rows([a, c])
    assert len(out2) == 1 and out2[0].get("user") is True


def test_06_relative_order_preserved():
    rows = [
        _row("东风", 700, 450, tid=1, seq=1, state="stable", first_t=10.0),
        _row("发财", 900, 450, tid=2, seq=2, state="stable", first_t=10.0),
        _row("发财", 940, 450, tid=3, seq=3, **_GHOST),
        _row("北风", 1200, 450, tid=4, seq=4, state="stable", first_t=10.0),
    ]
    out = merge_duplicate_dead_rows(rows)
    assert [r["track_id"] for r in out] == [1, 2, 4]


def test_07_diff_tile_near_coincident_keeps_high_priority():
    a = _row("发财", 900, 450, tid=1, seq=1, state="stable", share=0.98, hits=10)
    b = _row("白板", 905, 452, tid=2, seq=2, state="collision", share=0.55, hits=2, misses=4)
    out = merge_duplicate_dead_rows([a, b], diff_tile_ratio=0.4, diff_tile_require_event=False, min_miss_gap=0)
    assert len(out) == 1 and out[0]["tile"] == "发财" and out[0]["track_id"] == 1


def test_08_one_to_one_only_two_into_one():
    rows = [
        _row("发财", 900, 450, tid=1, seq=1, state="stable", first_t=10.0),
        _row("发财", 930, 450, tid=2, seq=2, **_GHOST),
        _row("发财", 935, 452, tid=3, seq=3, state="reappeared", misses=4, first_t=12.5),
    ]
    out = merge_duplicate_dead_rows(rows)
    assert len(out) == 2  # 只吸收一条（一对一），不会一次删两条


def test_09_empty_and_short_input():
    assert merge_duplicate_dead_rows([]) == []
    one = [_row("发财", 900, 450)]
    assert merge_duplicate_dead_rows(one) == one


def test_10_unnamed_and_meld_rows_never_merged():
    a = _row("发财", 900, 450, tid=1, seq=1, state="stable", first_t=10.0)
    q = _row("?", 905, 452, tid=2, seq=2, **_GHOST)
    meld = _row("白板", 905, 452, tid=3, seq=3, state="collision", first_t=12.0, meld=True)
    assert len(merge_duplicate_dead_rows([a, q, meld])) == 3


def test_11_min_iou_gate():
    a = _row("发财", 900, 450, tid=1, seq=1, state="stable", first_t=10.0)
    b = _row("发财", 990, 450, tid=2, seq=2, state="reappeared", misses=3, first_t=12.0)
    assert len(merge_duplicate_dead_rows([a, b], same_tile_ratio=1.2, same_tile_max_px=120, min_iou=0.5)) == 2
    assert len(merge_duplicate_dead_rows([a, b], same_tile_ratio=1.2, same_tile_max_px=120, min_iou=0.0)) == 1


def test_12_min_miss_gap_protects_active_tiles():
    # 两条同名、都非 stable 但 misses 差 < min_miss_gap → 不合并（保护活跃真牌）
    a = _row("北风", 900, 450, tid=1, seq=1, state="collision", first_t=10.0, misses=1)
    b = _row("北风", 940, 450, tid=2, seq=2, state="reappeared", first_t=12.0, misses=2)
    assert len(merge_duplicate_dead_rows([a, b], same_event_states=("collision", "reappeared"))) == 2
    b2 = _row("北风", 940, 450, tid=2, seq=2, state="reappeared", first_t=12.0, misses=5)
    assert len(merge_duplicate_dead_rows([a, b2], same_event_states=("collision", "reappeared"))) == 1
