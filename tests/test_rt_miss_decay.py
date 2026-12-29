# -*- coding: utf-8 -*-
"""RT churn 抖动候选单测：OCCLUDED 漏检计数封顶（MAHJONG_MISS_DECAY，默认关）。

- 开关关：install 返回 enabled=False，不包装 update，misses 无界累加（旧行为）。
- 开关开：OCCLUDED 轨迹 misses 封顶 cap；ACTIVE 轨迹不受影响；label/seq/first_t 不变。
- 封顶后 _drop_stale_occluded_history(max_misses=8) 不再剔除该轨迹（churn 抖动消除）。
"""
from mahjong.table_memory import TableMemory
from mahjong.rt_miss_decay_cand import install_miss_decay, miss_decay_enabled
from mahjong.live_helpers import _drop_stale_occluded_history

HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]


def _det(tile, x, y=300, w=80, h=100, conf=0.95):
    return {"box": [x, y, x + w, y + h], "tile": tile, "conf": conf, "zone": "下家"}


def _upd(mem, t, dets, **kw):
    kw.setdefault("hand_tiles", HAND)
    return mem.update(t, dets, **kw)


def _mem(**kw):
    kw.setdefault("live_tracking", True)
    kw.setdefault("ownership", False)
    kw.setdefault("lock_min_hits", 1)
    kw.setdefault("occlude_after", 2)
    kw.setdefault("remove_locked_after", 45)
    return TableMemory(**kw)


def test_disabled_is_noop():
    mem = _mem()
    stats = install_miss_decay(mem, enabled=False)
    assert stats["enabled"] is False and stats["installed"] is False
    assert not getattr(mem, "_miss_decay_installed", False)
    assert miss_decay_enabled({}) is False
    assert miss_decay_enabled({"MAHJONG_MISS_DECAY": "1"}) is True


def test_occluded_misses_capped():
    """开关开：连续漏检时 OCCLUDED 轨迹 misses 封顶在 cap；身份字段不变。"""
    mem = _mem()
    for k in range(4):
        _upd(mem, 1.0 + k * 0.5, [_det("西风", 400, conf=0.95)])
    tr = next(t for t in mem._tracks.values() if t.label == "西风")
    h0 = {"seq": tr.seq, "first_t": tr.first_t, "label": tr.label}
    stats = install_miss_decay(mem, enabled=True, cap=8)
    assert stats["installed"] is True
    for k in range(20):  # 漏检 20 帧
        _upd(mem, 3.0 + k * 0.5, [])
    tr = mem._tracks.get(h0["seq"] and tr.track_id)
    assert tr is not None, "封顶后轨迹仍在 _tracks（未被 remove_locked_after 提前转走）"
    assert tr.state == "occluded"
    assert tr.misses <= 8
    assert tr.seq == h0["seq"] and tr.first_t == h0["first_t"] and tr.label == h0["label"]


def test_capped_track_not_dropped_by_stale_filter():
    """封顶后 _drop_stale_occluded_history(max_misses=8) 不剔除该行（抖动消除）。"""
    mem = _mem()
    for k in range(4):
        _upd(mem, 1.0 + k * 0.5, [_det("西风", 400, conf=0.95)])
    install_miss_decay(mem, enabled=True, cap=8)
    for k in range(12):
        _upd(mem, 3.0 + k * 0.5, [])
    h = mem.history_rows()
    assert len(h) == 1, "漏检 12 帧后历史行仍在"
    kept = _drop_stale_occluded_history(h, list(mem._tracks.values()) + list(mem._gone), max_misses=8)
    assert len(kept) == 1, "misses 封顶后不应被 stale 过滤剔除"


def test_without_decay_stale_filter_drops():
    """对照：开关关时 misses>8 → _drop_stale_occluded_history 剔除（旧 churn 抖动）。"""
    mem = _mem()
    for k in range(4):
        _upd(mem, 1.0 + k * 0.5, [_det("西风", 400, conf=0.95)])
    for k in range(12):
        _upd(mem, 3.0 + k * 0.5, [])
    h = mem.history_rows()
    assert len(h) == 1
    kept = _drop_stale_occluded_history(h, list(mem._tracks.values()) + list(mem._gone), max_misses=8)
    assert len(kept) == 0, "无封顶时 misses>8 应被剔除（复现 churn 抖动）"
