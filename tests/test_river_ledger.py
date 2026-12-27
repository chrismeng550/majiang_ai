# -*- coding: utf-8 -*-
"""mahjong/river_ledger.py 单元测试：顺序不变量、桥接与墓碑回原槽、生命周期不复活、4 张上限、内碗门。"""
from __future__ import annotations

import numpy as np
import pytest

from mahjong import flags
from mahjong.river_ledger import BowlViewGate, RiverHistoryStabilizer


def _row(tid: int, tile: str, box=(100, 300, 180, 350), *, locked=True, t=0.0, **kw):
    r = {
        "track_id": tid, "seq": tid, "tile": tile, "box": list(box), "first_t": t,
        "locked": locked, "confirmed": True, "tentative": False,
        "meld": False, "predeal": False, "claimed": False,
    }
    r.update(kw)
    return r


def _tr(tid: int, **kw):
    d = {"track_id": tid, "removed": False, "hidden": False, "retracted": False,
         "claimed": False, "meld_id": None, "misses": 0}
    d.update(kw)
    return d


# ---------------------------------------------------------------------------
# RiverHistoryStabilizer
# ---------------------------------------------------------------------------


def test_relative_order_never_changes_even_with_reinsertion():
    st = RiverHistoryStabilizer(exit_grace_s=1.0, tomb_ttl_s=20.0)
    out1 = st.update([
        _row(10, "1万", (100, 300, 180, 350)),
        _row(20, "2万", (300, 300, 380, 350)),
        _row(30, "3万", (500, 300, 580, 350)),
    ], t=1.0)
    ids1 = [r["track_id"] for r in out1]
    assert len(ids1) == 3 and len(set(ids1)) == 3

    # 输入行乱序：共同存在的槽位顺序绝不变（按内部 slot_id 升序）
    out2 = st.update([
        _row(30, "3万", (500, 300, 580, 350)),
        _row(20, "2万", (300, 300, 380, 350)),
        _row(10, "1万", (100, 300, 180, 350)),
        _row(40, "4万", (700, 300, 780, 350)),
    ], t=1.2)
    ids2 = [r["track_id"] for r in out2]
    assert ids2[:3] == ids1 and len(ids2) == 4

    # 中间的 20 超桥接期消失（不进墓碑复活当输入缺失），稍后 10 号附近重现老位置 20 的牌 → 回原槽，顺序仍不变
    st.update([_row(10, "1万", (100, 300, 180, 350)), _row(30, "3万", (500, 300, 580, 350))], t=2.8)
    # t=2.8 时 20 最后观测 1.2，差 1.6 > exit_grace 1.0 → 已入墓碑
    assert st.dead_count == 2
    out4 = st.update([
        _row(20, "2万", (302, 302, 382, 352), t=1.2),  # 老位置 20 在 (340,325) 附近重现
        _row(30, "3万", (500, 300, 580, 350)),
        _row(10, "1万", (100, 300, 180, 350)),
    ], t=3.2)
    ids4 = [r["track_id"] for r in out4]
    # 老槽 20 的 disp_id 复活并回到 ids1[1] 的位置（排在 30 之前，而不是排到队尾）
    assert ids4 == [ids1[0], ids1[1], ids1[2]]
    assert st.revive_count >= 1


def test_occlusion_grace_keeps_and_revive_reuses_key_but_reset_issues_fresh_key():
    st = RiverHistoryStabilizer(exit_grace_s=1.8, tomb_ttl_s=20.0)
    out1 = st.update([_row(5, "东风", (100, 300, 180, 350))], t=10.0)
    key1 = out1[0]["track_id"]
    # 桥接期内（距最后观测 1.2s < 1.8s）原位保留，牌名冻结不被改
    out2 = st.update([], t=11.2, tracks=[_tr(5, misses=2)])
    assert len(out2) == 1 and out2[0]["tile"] == "东风" and out2[0]["track_id"] == key1
    # 超桥接期（12.5 - 10.0 = 2.5s > 1.8s）未重现 → 从列表摘除（进墓碑）
    out3 = st.update([], t=12.5, tracks=[_tr(5, misses=6)])
    assert out3 == []
    # 墓碑有效期内同位置重现 → 复活回原槽，沿用 key1（配合前端 everSeen 不再播报“新增”）
    out4 = st.update([_row(55, "东风", (105, 302, 185, 352), t=10.0)], t=13.0)
    assert out4[0]["track_id"] == key1
    # reset 后全新 key，不复用旧 key
    st.reset()
    assert st.dead_count == 0 and st.epoch >= 2
    out5 = st.update([_row(6, "南风")], t=14.0)
    assert out5[0]["track_id"] != key1


def test_lifecycle_hard_death_never_revives():
    for flag_kw in ({"hidden": True}, {"retracted": True}, {"claimed": True}, {"meld_id": 7}):
        st = RiverHistoryStabilizer(exit_grace_s=10.0, tomb_ttl_s=30.0)
        st.update([_row(5, "东风")], t=10.0)
        # 立即摘除（不等 grace）
        out = st.update([], t=10.1, tracks=[_tr(5, **flag_kw)])
        assert out == [], f"{flag_kw} 应立即摘除"
        # 即使之后标志消失/来了新轨迹在原位置，也不能从墓碑复活（硬移除不进墓碑）
        out2 = st.update([_row(77, "东风", (102, 301, 182, 351))], t=10.5, tracks=[_tr(77)])
        assert st.revive_count == 0
        assert out2[0]["track_id"] != 5


def test_removed_timeout_goes_through_bridge_not_instant_hard_kill():
    """removed=True（漏检超时判离场）不等同副露认领：先桥接保留，超 bridge 期后才转墓碑。"""
    st = RiverHistoryStabilizer(exit_grace_s=2.0, tomb_ttl_s=20.0)
    st.update([_row(5, "东风", (100, 300, 180, 350))], t=10.0)
    out = st.update([], t=10.5, tracks=[_tr(5, removed=True, misses=20)])
    assert len(out) == 1  # 未被硬杀，仍在桥接期


def test_tile_frozen_once_in_river_while_position_updates():
    st = RiverHistoryStabilizer()
    st.update([_row(5, "1筒", (100, 300, 180, 350))], t=1.0)
    # 2026-12-27 新契约：入列即冻结牌名（打过的牌不每次重认改名）；位置作为缓存跟随当前观测更新
    out = st.update([_row(5, "红中", (120, 310, 200, 360))], t=1.2)
    assert out[0]["tile"] == "1筒"
    assert out[0]["box"][0] == pytest.approx(120.0)
    # 桥接（无输入观测）→ 牌名不变，位置随缓存保留
    out2 = st.update([], t=1.6, tracks=[_tr(5, misses=1)])
    assert out2[0]["tile"] == "1筒"


def test_copies_cap_never_exceeds_limit():
    st = RiverHistoryStabilizer(exit_grace_s=10.0)
    boxes = [(100 + i * 100, 300, 180 + i * 100, 350) for i in range(5)]
    for i in range(5):
        cur_rows = [_row(j + 1, "西风", boxes[j], t=1.0 + j) for j in range(i + 1)]
        st.update(cur_rows, t=1.0 + i * 0.1, copies={"西风": 4})
    rows = st.dead_rows()
    assert sum(r["tile"] == "西风" for r in rows) == 4
    out2 = st.update([_row(50, "西风", (900, 300, 980, 350), t=2.0)], t=2.0, copies={"西风": 4})
    assert sum(r["tile"] == "西风" for r in out2) == 4


def test_disabled_passthrough():
    st = RiverHistoryStabilizer(enabled=False)
    rows = [_row(1, "东风"), _row(2, "南风")]
    assert st.update(rows, t=1.0) == rows


# ---------------------------------------------------------------------------
# BowlViewGate
# ---------------------------------------------------------------------------


def _synth_frame_with_patch(dst_xy=(802, 364), cover=False):
    rng = np.random.default_rng(7)
    gray = rng.integers(60, 120, size=(1080, 1920), dtype=np.uint8)
    patch = np.zeros((58, 90), dtype=np.uint8) + 150
    import cv2
    cv2.circle(patch, (45, 29), 24, 60, 3)
    cv2.circle(patch, (38, 25), 4, 220, -1)
    cv2.circle(patch, (53, 34), 4, 220, -1)
    if cover:
        patch = rng.integers(0, 255, size=(58, 90), dtype=np.uint8)
    x, y = dst_xy
    gray[y:y + 58, x:x + 90] = patch
    return gray


def test_bowl_gate_localizes_across_camera_shift_and_auto_disables_when_covered():
    gate = BowlViewGate()
    f1 = _synth_frame_with_patch((802, 364))
    box1 = gate.locate(f1)
    assert box1 is not None and abs((box1[0] + box1[2]) / 2 - 847) < 3

    f2 = _synth_frame_with_patch((960, 430))
    box2 = gate.locate(f2)
    assert box2 is not None and abs((box2[0] + box2[2]) / 2 - (960 + 45)) < 4

    inside_row = _row(1, "1筒", (960, 425, 1050, 485))
    outside_row = _row(2, "9万", (1200, 430, 1280, 480))
    filtered = gate.filter_rows([inside_row, outside_row], box2)
    assert [r["tile"] for r in filtered] == ["9万"]

    f3 = _synth_frame_with_patch((960, 430), cover=True)
    box3 = gate.locate(f3)
    assert box3 is None
    assert gate.filter_rows([inside_row, outside_row], box3) == [inside_row, outside_row]


def test_new_flags_defaults_on():
    assert flags.FLAG_DEFAULTS["MAHJONG_RIVER_STABILIZER"] == "1"
    assert flags.FLAG_DEFAULTS["MAHJONG_BOWL_VIEW_GATE"] == "1"


def test_frontend_track_unowned_new_everseen_and_epoch_via_node():
    import re
    import shutil
    import subprocess

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node 不可用，跳过 JS 逻辑实跑")
    from mahjong.templates import glasses_js as GJ

    # 从真实模板源码中抽取函数与相关变量，用 Node 执行验证真实 JS 行为（非字符串断言）
    src = "".join(getattr(GJ, n) for n in (
        "hud_js_core", "hud_js_unowned", "hud_js_learn", "hud_js_overlay", "hud_js_diag", "hud_js_poll",
    ))
    m = re.search(r"var _unOwnedEverSeen = \{\};\s*var _unOwnedEverEpoch = null;.*?function trackUnownedNew\(unOrd, riverEpoch\)\{.*?\n  \}", src, re.S)
    assert m, "未能在模板中定位 trackUnownedNew 完整实现"
    snippet = (
        "var _unNewSerial = 0; var _unNewestAdded = null;\n"
        + m.group(0)
        + "\n"
        + """
function ids(out) { return out ? [out.serial, out.tile] : null; }
// 1) 首次渲染：存量不播报
var r1 = trackUnownedNew([{track_id:1, tile:'5万'}], 1);
// 2) 真正新牌出现 -> serial 1
var r2 = trackUnownedNew([{track_id:1, tile:'5万'}, {track_id:2, tile:'9筒'}], 1);
// 3) 旧牌 track_id=2 掉出 -> 只有 1 号，不播报，serial 不变
var r3 = trackUnownedNew([{track_id:1, tile:'5万'}], 1);
// 4) 旧牌 track_id=2 回来 -> everSeen 已有，不播报，serial 不变
var r4 = trackUnownedNew([{track_id:1, tile:'5万'}, {track_id:2, tile:'9筒'}], 1);
// 5) 第三张真新牌 -> serial 2
var r5 = trackUnownedNew([{track_id:1, tile:'5万'}, {track_id:2, tile:'9筒'}, {track_id:3, tile:'东风'}], 1);
// 6) epoch 切换（重置/跳段）-> 存量记为基线，serial 不变
var r6 = trackUnownedNew([{track_id:10, tile:'白板'}], 2);
// 7) 新 epoch 下新 key -> serial 3
var r7 = trackUnownedNew([{track_id:10, tile:'白板'}, {track_id:11, tile:'红中'}], 2);
console.log(JSON.stringify([ids(r1), ids(r2), ids(r3), ids(r4), ids(r5), ids(r6), ids(r7)]));
"""
    )
    proc = subprocess.run([node_bin, "-e", snippet], capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, proc.stderr
    import json
    got = json.loads(proc.stdout.strip())
    assert got == [
        None,              # 首次存量不播报
        [1, "9筒"],         # 第 1 次真新增
        [1, "9筒"],         # 掉出不变 serial
        [1, "9筒"],         # 旧牌回来 everSeen 拦截，serial 不变
        [2, "东风"],        # 第 2 次真新增
        [2, "东风"],        # epoch 切换清基线，不新增
        [3, "红中"],        # 新 epoch 下新牌正常播报
    ]
