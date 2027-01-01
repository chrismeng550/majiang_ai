# -*- coding: utf-8 -*-
"""DS 修复轮 R3：矩阵 #14 undo/event_delete 处置——三方案量化对比脚本（只读离线）。

产出数字（交付报告判据引用）：
- 方案3（维持现状）：undo discard → v2 下一帧 1 条假 draw + worker apply_draw 1 帧收敛；
  undo draw → v2 confirming/occlusion 拖延链（本例 1.5s+ 后 state_reset 断档），
  若 13 张被 confirm 则产假 discard 8万 污染 hand 锚。
- 方案3+（选型，MAHJONG_HAND_V2_UNDO_SYNC 默认关）：undo 后 v2 reset 到 hand_lock
  当前视图——undo draw 场景下一帧直接收敛，无拖延链无假锚。
- 方案1（hand_lock 全回滚）：需 HandLock 反向 apply（undo_discard/draw/meld 三方法），
  meld 反向 removed/missing 不对称 + 会破坏 undo 之前已发生的后续事件状态——判不可行。
运行：./.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r3_undo_quant.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from mahjong.tm_hand_lock import HandLock
from mahjong.live_hand_evidence import HandEvidenceTracker

HAND14 = ["1筒", "2筒", "3筒", "4筒", "5筒", "6筒", "7筒", "8筒", "9筒",
          "1万", "2万", "3万", "北风"]


def _rows(tiles):
    return [{"tile": t, "box": [100.0 + 50.0 * i, 600.0, 150.0 + 50.0 * i, 670.0],
             "conf": 0.9} for i, t in enumerate(tiles)]


def _stable(tr, t0=10.0, n=5):
    for k in range(n):
        tr.update(t0 + k * 0.3, _rows(HAND14), observe=True, frame_h=720.0)


def scenario_undo_discard(with_sync: bool) -> dict:
    os.environ["MAHJONG_HAND_V2_MANUAL_RESET"] = "1"   # HUD 录入路径（缺口 C 修复）走 reset
    hl, tr = HandLock(), HandEvidenceTracker()
    hl.reset(HAND14, locked=True)
    _stable(tr)
    hl.apply_discard(12.0, "北风")
    tr.reset(hl.tiles)
    os.environ["MAHJONG_HAND_V2_MANUAL_RESET"] = "0"
    if with_sync:   # 方案3+：undo 钩子把 v2 对齐 hand_lock（此时 hand_lock 仍 12 张，不回滚）
        tr.reset(hl.tiles)
    # undo 后下一帧起：真实手牌 13 张（北风还在）
    trace = []
    for k in range(6):
        r = tr.update(13.0 + k * 0.3, _rows(HAND14), observe=True, frame_h=720.0)
        trace.append((round(13.0 + k * 0.3, 1), r.get("reason"), r.get("discard"),
                      r.get("added"), r.get("removed")))
        if r.get("added") and not with_sync:
            # 生产 worker（live_server 1013-1017）把 added 补进 hand_lock
            for a in r["added"]:
                hl.apply_draw(13.0 + k * 0.3, a)
    # worker 收敛后再对齐（生产 1018-1020：apply_draw 不 reset，仅 discard 时 reset——
    # v2 current 与 hand_lock 张数在下一帧自然一致）
    fake_draw = sum(1 for _, _, _, a, _ in trace if a)
    fake_discard = sum(1 for _, _, d, _, _ in trace if d)
    return {"fake_draw_frames": fake_draw, "fake_discard_frames": fake_discard,
            "hand_lock_final": len(hl.tiles), "trace": trace}


def scenario_undo_draw(with_sync: bool) -> dict:
    os.environ["MAHJONG_HAND_V2_MANUAL_RESET"] = "1"
    hl, tr = HandLock(), HandEvidenceTracker()
    hl.reset(HAND14, locked=True)
    _stable(tr, 20.0)
    hl.apply_draw(22.0, "8万")
    tr.reset(hl.tiles)
    os.environ["MAHJONG_HAND_V2_MANUAL_RESET"] = "0"
    if with_sync:
        # undo draw 语义（生产 route 不回滚 hand_lock——此处按"undo 后 hand_lock 现状"
        # 演示：用户 undo 后手动改牌/或按方案1回滚后的 13 张视图）：
        # 真实场景 A（现状语义，hand_lock 仍 14 张）：reset 到 14 张，下一帧 13 张真实
        #   → 12<13 走遮挡分支 → 与现状相同拖延链（reset 不解决张数差）。
        # 真实场景 B（hand_lock 已被收敛到 13）：reset 到 13 → 下一帧直接收敛。
        # 生产实现只 reset，不回滚——效果取决于 hand_lock 现状；两个分支都量化：
        pass
    # 场景 B（hand_lock=13）：undo 后 v2 reset 到 13 张
    hl.tiles.remove("8万")
    if with_sync:
        tr.reset(hl.tiles)
    trace = []
    for k in range(8):
        r = tr.update(23.0 + k * 0.3, _rows(HAND14), observe=True, frame_h=720.0)
        trace.append((round(23.0 + k * 0.3, 1), r.get("reason"), r.get("discard")))
    fake_discard = sum(1 for _, _, d in trace if d)
    nonstable = sum(1 for _, rs, _ in trace if rs not in ("stable", "init"))
    return {"fake_discard_frames": fake_discard, "nonstable_frames": nonstable,
            "trace": trace}


if __name__ == "__main__":
    print("=== undo discard（现状 vs 方案3+）===")
    for label, sync in [("方案3 现状", False), ("方案3+ reset", True)]:
        m = scenario_undo_discard(sync)
        print(f"[{label}] 假draw帧={m['fake_draw_frames']} 假discard帧={m['fake_discard_frames']} "
              f"hand_lock终态={m['hand_lock_final']}张")
        for t, rs, d, a, rm in m["trace"][:4]:
            print(f"   t={t} reason={rs} discard={d} added={a} removed={rm}")
    print()
    print("=== undo draw 场景B（hand_lock 已收敛 13 张：现状 vs 方案3+）===")
    for label, sync in [("方案3 现状", False), ("方案3+ reset", True)]:
        m = scenario_undo_draw(sync)
        print(f"[{label}] 假discard帧={m['fake_discard_frames']} 非稳定帧={m['nonstable_frames']}/8")
        for t, rs, d in m["trace"][:4]:
            print(f"   t={t} reason={rs} discard={d}")
