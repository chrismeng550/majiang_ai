# -*- coding: utf-8 -*-
"""ML R14 候选：reid 票池时间卫生 —— 纯合成单测（不加载模型/视频/缓存/锁）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.ml_r14_reid_pool_hygiene_cand import (
    REID_POOL_HYGIENE_CONFIG, install_ml_r14_reid_pool_hygiene, is_protected,
    jump_tiles, seed_log, update_reid_log, windowed_reid_votes,
)


class T:
    def __init__(self, tid, box=(100, 100, 160, 160), **kw):
        self.track_id = tid
        self.reid_votes = {}
        self.box = list(box)
        self.user_fixed = kw.get("user_fixed", False)
        self.event_frozen = kw.get("event_frozen", False)
        self.mark_key = kw.get("mark_key")
        self.claimed = kw.get("claimed", False)
        self.meld_id = kw.get("meld_id")


class M:
    """假 memory：update 把 inject 里的票加到指定轨迹 reid_votes（模拟生产累加）。"""

    def __init__(self):
        self._tracks = {}
        self.inject = {}  # tid -> {tile: w}
        self.move = {}    # tid -> new box（模拟换绑）

    def update(self, t, rows=None, motion=None, *a, **kw):
        for tid, add in (self.inject or {}).items():
            tr = self._tracks.get(tid)
            if tr is None:
                continue
            for tile, w in add.items():
                tr.reid_votes[tile] = tr.reid_votes.get(tile, 0.0) + w
        for tid, box in (self.move or {}).items():
            if tid in self._tracks:
                self._tracks[tid].box = list(box)
        return []


# 1) enabled=False 严格空操作（不包装 update、不建状态、老票不被剪）
def test_disabled_is_noop():
    m = M()
    m._tracks[1] = T(1)
    st = install_ml_r14_reid_pool_hygiene(m, enabled=False)
    assert st["installed"] is False
    assert getattr(m, "_ml_r14_pool_state", None) is None
    m.inject = {1: {"9条": 1.0}}
    m.update(0.0)
    m.inject = {1: {"9条": 1.0}}
    m.update(9.0)   # 若被包装，9条 早超窗会被剪；空操作应原样累积
    assert m._tracks[1].reid_votes == {"9条": 2.0}


# 2) 票龄截断：超过 T_s 的票被丢弃
def test_windowed_drops_old_votes():
    log = {"9条": [(0.0, 1.0)], "8条": [(4.0, 0.5)]}
    w = windowed_reid_votes(log, now_t=6.0, T_s=3.0)
    assert "9条" not in w and w.get("8条") == 0.5  # 9条 已 6s>3s，8条 2s≤3s


# 2b) T_s<=0 → 空池（等价关闭票池贡献）
def test_windowed_nonpositive_window():
    assert windowed_reid_votes({"a": [(0, 1.0)]}, 5.0, 0.0) == {}


# 3) update_reid_log：新增记一笔、不变保留、减少/消失清空
def test_update_log_increment_and_reset():
    log = {"x": [(0.0, 1.0)]}
    # 同票增加
    l2 = update_reid_log(log, {"x": 1.0}, {"x": 1.5}, 1.0)
    assert l2["x"] == [(0.0, 1.0), (1.0, 0.5)]
    # 不变
    l3 = update_reid_log(log, {"x": 1.0}, {"x": 1.0}, 2.0)
    assert l3["x"] == [(0.0, 1.0)]
    # 生产重置该票 → 账本清空
    l4 = update_reid_log(log, {"x": 1.0}, {"x": 0.3}, 3.0)
    assert l4["x"] == []
    # 键消失 → 清空
    l5 = update_reid_log(log, {"x": 1.0}, {}, 4.0)
    assert l5["x"] == []


# 4) seed_log：首见把现有票按新鲜播种
def test_seed_log_marks_fresh():
    s = seed_log({"a": 1.0, "b": 0.0}, 10.0)
    assert s == {"a": [(10.0, 1.0)]}


# 5) jump_tiles：同框0、近邻≈1、远跳大
def test_jump_tiles():
    assert jump_tiles([100, 100, 160, 160], [100, 100, 160, 160]) == 0.0
    near = jump_tiles([100, 100, 160, 160], [160, 100, 220, 160])  # 中心差60/牌宽60=1.0
    assert 0.9 < near < 1.1
    far = jump_tiles([100, 100, 160, 160], [400, 400, 460, 460])
    assert far > 3.0


# 6) 端到端：老票(T_s 外)被剪、新票保留
def test_e2e_prunes_stale_keeps_fresh():
    m = M()
    m._tracks[1] = T(1)
    install_ml_r14_reid_pool_hygiene(m, enabled=True, config={"reid_window_s": 3.0, "clear_on_rebind_jump": False})
    m.inject = {1: {"9条": 1.0}}
    m.update(0.0)          # 首见播种 → reid_votes {"9条":1.0}
    assert m._tracks[1].reid_votes == {"9条": 1.0}
    m.inject = {}
    m.update(5.0)          # 9条 已 5s>3s → 剪掉
    assert m._tracks[1].reid_votes == {}


# 7) 端到端：换绑大跳清空继承票池
def test_e2e_clear_on_jump():
    m = M()
    m._tracks[1] = T(1, box=(100, 100, 160, 160))
    install_ml_r14_reid_pool_hygiene(m, enabled=True,
                                     config={"reid_window_s": 8.0, "clear_on_rebind_jump": True, "jump_tiles": 0.9})
    m.inject = {1: {"9条": 1.0}}
    m.update(0.0)
    assert m._tracks[1].reid_votes.get("9条") == 1.0
    # 下一帧 box 远跳（换绑）→ 票池清空
    m.inject = {}
    m.move = {1: [500, 500, 560, 560]}
    m.update(1.0)
    assert m._tracks[1].reid_votes == {}


# 8) 保护名单轨迹的票池不被动
def test_protected_not_touched():
    m = M()
    tr = T(1, user_fixed=True)
    tr.reid_votes = {"9条": 5.0}
    m._tracks[1] = tr
    install_ml_r14_reid_pool_hygiene(m, enabled=True, config={"reid_window_s": 1.0})
    m.inject = {1: {"9条": 1.0}}
    m.update(10.0)   # 票龄远超窗口，但保护名单跳过
    assert tr.reid_votes == {"9条": 6.0}


# 9) 卫生关闭端到端 == 生产现状（reid_votes 不被改写）
def test_off_matches_production():
    m1, m2 = M(), M()
    m1._tracks[1] = T(1)
    m2._tracks[1] = T(1)
    install_ml_r14_reid_pool_hygiene(m1, enabled=False)
    # m2 不装卫生
    for mm in (m1, m2):
        mm.inject = {1: {"9条": 1.0}}
        mm.update(0.0)
        mm.inject = {1: {"9条": 1.0}}
        mm.update(9.0)   # 生产侧老票累积
    assert m1._tracks[1].reid_votes == m2._tracks[1].reid_votes == {"9条": 2.0}


# 10) is_protected 覆盖各保护字段
def test_is_protected_fields():
    assert is_protected(T(1, claimed=True))
    assert is_protected(T(1, meld_id=3))
    assert is_protected(T(1, mark_key="k"))
    assert is_protected(T(1, event_frozen=True))
    assert not is_protected(T(1))


# 11) 不新增票：窗口内没有的牌不会被凭空塞进票池
def test_no_invention():
    m = M()
    m._tracks[1] = T(1)
    install_ml_r14_reid_pool_hygiene(m, enabled=True, config={"reid_window_s": 5.0, "clear_on_rebind_jump": False})
    m.inject = {1: {"A": 1.0}}
    m.update(0.0)
    m.inject = {1: {"B": 1.0}}
    m.update(1.0)
    # 两票都新鲜 → 都在；且值不超过生产累积
    assert set(m._tracks[1].reid_votes) == {"A", "B"}
    assert m._tracks[1].reid_votes["A"] <= 1.0 and m._tracks[1].reid_votes["B"] <= 1.0


# 12) 确定性 / 无未来信息：相同注入序列 → 相同票池
def test_determinism():
    def run():
        m = M()
        m._tracks[1] = T(1)
        install_ml_r14_reid_pool_hygiene(m, enabled=True, config={"reid_window_s": 4.0, "clear_on_rebind_jump": False})
        for t, add in ((0.0, {"9条": 1.0}), (2.0, {"9条": 0.5}), (6.0, {})):
            m.inject = {1: add}
            m.update(t)
        return dict(m._tracks[1].reid_votes)
    assert run() == run()
