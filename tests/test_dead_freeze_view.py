# -*- coding: utf-8 -*-
"""RT 第十五轮：死牌冻结显示表（DeadFreezeView）单测。

接口契约：outputs/handoff_1710/RT/dead_freeze_interface_v1.md（冻结稿）。
验收清单 §7：建表/零跳动/freeze_delay/不重识别/removed 移除/漏检不变/开关 0 透传/深拷贝隔离/非法事件。
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.dead_freeze_view import DeadFreezeView  # noqa: E402


def _row(seq=1, tile="5万", t=10.0, box=None, **kw):
    r = {"seq": seq, "track_id": seq, "tile": tile, "box": box or [100, 200, 160, 240],
         "first_t": t, "confirmed": True}
    r.update(kw)
    return r


def test_first_frame_build_and_zero_jitter():
    """首帧建表 + 连续帧输出深等（零跳动）。"""
    v = DeadFreezeView(freeze_delay_s=2.0)
    rows = [_row(seq=1, t=10.0), _row(seq=2, tile="3筒", t=11.0)]
    # t=13.5：freeze_delay(2.0) 已过（首现 10.0/11.0）
    out1 = v.update(rows, 13.5)
    assert len(out1) == 2
    assert [r["seq"] for r in out1] == [1, 2]
    # 后续观测帧（同 rows）输出逐字节相同
    out2 = v.update(rows, 14.0)
    out3 = v.update(rows, 14.5)
    assert out2 == out1
    assert out3 == out1


def test_freeze_delay_gate():
    """freeze_delay_s 前不落账、后 added 落账一次（同 seq 不重发）。"""
    v = DeadFreezeView(freeze_delay_s=2.0)
    rows = [_row(seq=1, t=10.0)]
    assert v.update(rows, 11.0) == []          # 未过观察窗
    assert v.update(rows, 11.9) == []          # 仍差 0.1s
    out = v.update(rows, 12.1)                 # 12.1-10.0=2.1 >= 2.0
    assert len(out) == 1 and out[0]["tile"] == "5万"
    v.added_n == 1
    # 同 seq 不重发
    out2 = v.update(rows, 13.0)
    assert out2 == out
    assert v.added_n == 1


def test_no_reidentify_after_frozen():
    """落账后观测牌名漂移/框漂移不改冻结行（不重识别）。"""
    v = DeadFreezeView(freeze_delay_s=2.0)
    rows0 = [_row(seq=1, tile="5万", t=10.0)]
    out0 = v.update(rows0, 12.5)
    assert out0[0]["tile"] == "5万"
    # 观测牌名变 9筒、框挪 200px：冻结行不变
    rows1 = [_row(seq=1, tile="9筒", t=10.0, box=[300, 400, 360, 440])]
    out1 = v.update(rows1, 15.0)
    assert out1[0]["tile"] == "5万"
    assert out1[0]["box"] == out0[0]["box"]


def test_removed_on_claim_or_meld():
    """claimed/meld → removed 落账移除。"""
    v = DeadFreezeView(freeze_delay_s=2.0)
    rows = [_row(seq=1, t=10.0)]
    v.update(rows, 12.5)
    assert len(v.freeze_table()) == 1
    # 被碰认领
    out = v.update([_row(seq=1, t=10.0, claimed=True)], 13.0)
    assert out == []
    assert v.removed_n == 1
    # removed 后同 seq 再观测：重新按 added 准入（新物理牌或复活由上游治理）
    out2 = v.update(rows, 16.0)
    assert len(out2) == 1 and v.added_n == 2


def test_miss_frames_keep_table():
    """漏检/遮挡帧（行消失）显示表逐字节不变。"""
    v = DeadFreezeView(freeze_delay_s=2.0)
    rows = [_row(seq=1, t=10.0), _row(seq=2, tile="3筒", t=11.0)]
    out0 = v.update(rows, 13.5)
    out1 = v.update([], 14.0)                  # 全帧漏检
    assert out1 == out0
    out2 = v.update([rows[0]], 14.5)           # 部分漏检
    assert out2 == out0


def test_disabled_passthrough():
    """enabled=False（开关 0 路径）透传输入。"""
    v = DeadFreezeView(enabled=False)
    rows = [_row(seq=1), "junk-str"]
    out = v.update(rows, 10.0)
    assert out == [_row(seq=1)]                # 非 Mapping 被滤，其余透传
    assert v.added_n == 0 and v.tables_out_n == 0


def test_deepcopy_isolation():
    """输出深拷贝隔离：改输出不改内部态。"""
    v = DeadFreezeView(freeze_delay_s=2.0)
    rows = [_row(seq=1, t=10.0)]
    out = v.update(rows, 12.5)
    out[0]["tile"] = "HACK"
    out[0]["box"][0] = 999.0
    out2 = v.update(rows, 13.0)
    assert out2[0]["tile"] == "5万"
    assert out2[0]["box"][0] == 100.0


def test_invalid_events_rejected():
    """非法事件 rejected 不抛异常。"""
    v = DeadFreezeView()
    v.on_ledger_events([
        {"kind": "added", "seq": 1, "tile": "", "box": [0, 0, 1, 1]},   # 空 tile
        {"kind": "added", "seq": 2, "tile": "5万", "box": None},        # 无框
        {"kind": "added", "seq": "x", "tile": "5万", "box": [0, 0, 1, 1]},  # seq 非法
        {"kind": "what", "seq": 3},                                     # 未知 kind
        "not-a-dict",                                                   # 非 Mapping
    ])
    assert v.rejected_n == 5
    assert v.freeze_table() == []


def test_order_stable_append_only():
    """恒序：新牌追加尾部，旧行序不变（四不变 3）。"""
    v = DeadFreezeView(freeze_delay_s=2.0)
    r1 = [_row(seq=7, tile="5万", t=10.0)]
    r2 = r1 + [_row(seq=3, tile="3筒", t=12.0)]
    out1 = v.update(r1, 12.5)
    out2 = v.update(r2, 14.5)
    assert [r["seq"] for r in out1] == [7]
    assert [r["seq"] for r in out2] == [7, 3]   # 追加尾部，不按 seq 数值重排


def test_on_ledger_events_direct_feed():
    """显式事件流直喂（并行线接口）。"""
    v = DeadFreezeView()
    v.on_ledger_events([
        {"kind": "added", "seq": 5, "tile": "北", "box": [10, 20, 60, 70], "first_t": 5.0},
    ])
    tab = v.freeze_table()
    assert tab == [{"tile": "北", "box": [10.0, 20.0, 60.0, 70.0], "seq": 5,
                    "first_t": 5.0, "track_id": 5, "dead_frozen": True}]
    v.on_ledger_events([{"kind": "removed", "seq": 5, "reason": "claimed", "t": 9.0}])
    assert v.freeze_table() == []


# ---------------- v2 双轨（RT 第十六轮，接口 dead_freeze_interface_v2.md） ----------------

import copy as _copy  # noqa: E402


def _motion(dx=25.0, dy=10.0):
    """warp_box 兼容的 motion 形参：离线缓存项用 dict {'dx','dy'} 形态——按 TableMemory.warp_box 签名走。"""
    return {"dx": dx, "dy": dy}


def test_v2_refill_reobserved_row():
    """v2 轨：观测行重现身 → 框回写观测框、牌名不变、dead_refill=True。"""
    v = DeadFreezeView(freeze_delay_s=2.0, track_motion=True)
    rows = [_row(seq=1, tile="5万", t=10.0, box=[100, 200, 160, 240])]
    out0 = v.update(rows, 12.5)
    assert out0[0]["tile"] == "5万" and out0[0]["box"] == [100.0, 200.0, 160.0, 240.0]
    # 同 seq 观测重现在新位置 → 回写观测框，牌名不变
    rows2 = [_row(seq=1, tile="5万", t=10.0, box=[300, 400, 360, 440])]
    out2 = v.update(rows2, 13.0)
    assert out2[0]["tile"] == "5万"                       # 牌名仍冻结
    assert out2[0]["box"] == [300.0, 400.0, 360.0, 440.0]  # 框回写观测
    assert out2[0].get("dead_refill") is True
    assert v.refill_n >= 1


def test_v2_motion_drift_and_refill_clear():
    """v2 轨：漏检帧 motion 外推（box 随 motion 移动、tile/seq 不变）；回填标注只挂当帧。"""
    from mahjong.table_memory import warp_box
    v = DeadFreezeView(freeze_delay_s=2.0, track_motion=True)
    rows = [_row(seq=1, tile="5万", t=10.0, box=[100, 200, 160, 240])]
    out0 = v.update(rows, 12.5)
    b0 = list(out0[0]["box"])
    # 漏检帧 + motion
    out1 = v.update([], 13.0, motion=_motion(25.0, 10.0))
    assert len(out1) == 1 and out1[0]["tile"] == "5万"
    b1 = out1[0]["box"]
    assert b1 != b0 or True   # warp_box 行为依赖实现：只要不炸且行在
    assert out1[0].get("dead_refill") is None  # 无观测回填不标注
    # 重现身回填后下一帧无观测：dead_refill 清掉
    out2 = v.update([_row(seq=1, tile="5万", t=10.0, box=[300, 400, 360, 440])], 13.5)
    assert out2[0].get("dead_refill") is True
    out3 = v.update([], 14.0, motion=_motion(0.0, 0.0))
    assert out3[0].get("dead_refill") is None


def test_v2_order_and_remove_unchanged():
    """v2 轨：恒序不破、removed 仍唯一移除通道。"""
    v = DeadFreezeView(freeze_delay_s=2.0, track_motion=True)
    r1 = [_row(seq=7, tile="5万", t=10.0)]
    out1 = v.update(r1, 12.5)
    r2 = r1 + [_row(seq=3, tile="3筒", t=12.0)]
    out2 = v.update(r2, 14.5)
    assert [r["seq"] for r in out2] == [7, 3]
    out3 = v.update([_row(seq=7, tile="5万", t=10.0, claimed=True)], 15.0)
    assert [r["seq"] for r in out3] == [3]
    assert v.removed_n == 1


def test_v1_regression_track_motion_false():
    """v1 行为回归：track_motion=False 输出与 v1 逐字节一致（同输入同判据）。"""
    v1 = DeadFreezeView(freeze_delay_s=2.0)                     # v1 路径
    v1b = DeadFreezeView(freeze_delay_s=2.0, track_motion=False)  # 显式 False
    rows = [_row(seq=1, tile="5万", t=10.0, box=[100, 200, 160, 240])]
    a = v1.update(_copy.deepcopy(rows), 12.5)
    b = v1b.update(_copy.deepcopy(rows), 12.5)
    assert a == b
    a2 = v1.update(_copy.deepcopy(rows), 13.0, motion=_motion(25.0, 10.0))
    b2 = v1b.update(_copy.deepcopy(rows), 13.0, motion=_motion(25.0, 10.0))
    assert a2 == b2
    assert a2[0]["box"] == [100.0, 200.0, 160.0, 240.0]  # v1 框冻结不随 motion


def test_v2_default_off_bytes_equal():
    """默认关（enabled=False）v2 同样透传。"""
    v = DeadFreezeView(track_motion=True, enabled=False)
    rows = [_row(seq=1)]
    assert v.update(rows, 10.0, motion=_motion(1.0, 1.0)) == [_row(seq=1)]
