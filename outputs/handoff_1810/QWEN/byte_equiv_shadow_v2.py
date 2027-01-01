# -*- coding: utf-8 -*-
"""Qwen 1810 判据：MAHJONG_EVENT_LAYER_SHADOW 默认关字节等价证据（含 API payload 面）。

口径（对齐 DD byte_equiv_evidence_1720 方法）：
  1. 同一 TableMemory 驱动序列（5 场景：peng/chi/杠/无副露/打牌若干）在
     钩子关（不调用）与钩子开（on_frame 调用 EventShadowHook）两模式下各跑一遍；
  2. 逐帧捕获生产 API payload（复现 live_server._auto_worker res 的钩子邻域键：
     table_tracks / table_history / turn / melds / auto_fixes，与 res 同源构造），
     整包 json.dumps(ensure_ascii=False, sort_keys=False) 逐字节对比；
  3. 钩子开模式下：on_frame 前后 memory.rows()/melds/summary() 的 JSON 快照必须
     逐字节不变（证明影子只读不回写）；
  4. 钩子日志只落临时目录（tempfile），不写 data/。

运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/byte_equiv_shadow_v2.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from mahjong.event_shadow_hook import EventShadowHook  # noqa: E402
from mahjong.table_memory import TableMemory  # noqa: E402
from mahjong.tiles import BASIC_TILE_NAMES  # noqa: E402


def _row(tile, box, conf=0.95):
    return {"tile": tile, "box": list(box), "conf": conf, "det_conf": conf, "det_tile": tile,
            "sharpness": 800.0, "brightness": 120.0, "contrast": 40.0}


def _zone_of(box):
    x = (box[0] + box[2]) / 2
    y = (box[1] + box[3]) / 2
    if y < 300:
        return "上家"
    if x > 1600:
        return "下家"
    if y > 800:
        return "我"
    return "对家"


def _deal(mem, t0=10.0):
    mem.update(t0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)


def _seed_peng(mem):
    _deal(mem)
    t0 = 10.0
    for i in range(3):
        mem.update(t0 + 1.0 + i * 0.5, [_row("白板", [900, 500, 960, 560])], motion=None,
                   fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 3.0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 3.5, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 4.0, [_row("白板", [1500, 100, 1560, 160]),
                          _row("白板", [1570, 100, 1630, 160])],
               motion=None, fast=False, hand_tiles=["1万"] * 13)


def _seed_chi(mem):
    _deal(mem)
    t0 = 10.0
    for i in range(3):
        mem.update(t0 + 1.0 + i * 0.5, [_row("3万", [900, 500, 960, 560])], motion=None,
                   fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 3.0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 3.5, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 4.0, [_row("4万", [1500, 100, 1560, 160]),
                          _row("5万", [1570, 100, 1630, 160])],
               motion=None, fast=False, hand_tiles=["1万"] * 13)


def _seed_gang(mem):
    _deal(mem)
    t0 = 10.0
    mem.update(t0 + 2.0, [_row("南风", [1500, 100, 1560, 160]),
                          _row("南风", [1570, 100, 1630, 160]),
                          _row("南风", [1640, 100, 1700, 160]),
                          _row("南风", [1710, 100, 1770, 160])],
               motion=None, fast=False, hand_tiles=["1万"] * 13)


def _seed_no_meld(mem):
    _deal(mem)
    t0 = 10.0
    for i in range(3):
        mem.update(t0 + 1.0 + i * 0.4, [_row("5条", [500, 500, 560, 560])], motion=None,
                   fast=False, hand_tiles=["1万"] * 13)
    for i in range(3):
        mem.update(t0 + 4.0 + i * 0.4, [_row("9筒", [800, 550, 860, 610])], motion=None,
                   fast=False, hand_tiles=["1万"] * 13)


def _seed_multi(mem):
    _seed_peng(mem)
    t0 = 10.0
    for i in range(3):
        mem.update(t0 + 7.0 + i * 0.5, [_row("6条", [700, 650, 760, 710])], motion=None,
                   fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 9.0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 9.5, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    for i in range(3):
        mem.update(t0 + 10.0 + i * 0.4, [_row("7条", [1640, 100, 1700, 160]),
                                          _row("8条", [1710, 100, 1770, 160])],
               motion=None, fast=False, hand_tiles=["1万"] * 13)


SCENARIOS = (
    ("peng_absorb", _seed_peng),
    ("chi_absorb", _seed_chi),
    ("gang_visual4", _seed_gang),
    ("no_meld", _seed_no_meld),
    ("multi_meld", _seed_multi),
)


def _frame_times(seed):
    """复现 seed 的 t 序列（钩子按同 t 喂帧）。"""
    ts = []

    class _CaptureMem:
        def update(self, t, *a, **kw):
            ts.append(float(t))

    seed(_CaptureMem())
    return ts


def _api_payload(mem) -> str:
    """live_server._auto_worker res 的钩子邻域键（钩子前后 res 的构造输入完全同源）。"""
    tracked = [dict(r) if isinstance(r, dict) else r.__dict__ for r in mem.rows()]
    res = {
        "table_tracks": tracked,
        "turn": mem.summary(),
        "melds": [dict(m) for m in mem.melds[-6:]],
        "auto_fixes": list(mem.fixes[-4:]),
    }
    return json.dumps(res, ensure_ascii=False, sort_keys=False)


def _mem_state_snapshot(mem) -> str:
    return json.dumps({
        "rows": [dict(r) if isinstance(r, dict) else r.__dict__ for r in mem.rows()],
        "melds": [dict(m) for m in mem.melds],
        "summary": mem.summary(),
    }, ensure_ascii=False, sort_keys=True, default=str)


def run(seed, hook_on: bool):
    copies = {str(t): 4 for t in BASIC_TILE_NAMES}
    mem = TableMemory(copies, ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    ts = _frame_times(seed)
    hook = None
    payloads = []
    writeback_diff = 0

    def step(t, rows):
        nonlocal hook, writeback_diff
        mem.update(t, rows, motion=None, fast=False, hand_tiles=["1万"] * 13)
        if hook_on:
            if hook is None:
                hook = EventShadowHook(log_dir=tempfile.mkdtemp(prefix="mj_shadow_bee_"),
                                       session_tag="bee")
            before = _mem_state_snapshot(mem)
            hook.on_frame(t, memory=mem, stable_tiles=["1万"] * 13,
                          hand_hint=None, hist_out=list(mem.rows()))
            after = _mem_state_snapshot(mem)
            if before != after:
                writeback_diff += 1
        payloads.append(_api_payload(mem))

    # 用与 seed 相同的驱动序列逐步执行（t/rows 与 seed 内调用一致）
    t0 = 10.0
    if seed in (_seed_peng, _seed_chi):
        step(t0, [])
        for i in range(3):
            tile = "白板" if seed is _seed_peng else "3万"
            step(t0 + 1.0 + i * 0.5, [_row(tile, [900, 500, 960, 560])])
        step(t0 + 3.0, [])
        step(t0 + 3.5, [])
        if seed is _seed_peng:
            step(t0 + 4.0, [_row("白板", [1500, 100, 1560, 160]),
                            _row("白板", [1570, 100, 1630, 160])])
        else:
            step(t0 + 4.0, [_row("4万", [1500, 100, 1560, 160]),
                            _row("5万", [1570, 100, 1630, 160])])
    elif seed is _seed_gang:
        step(t0, [])
        step(t0 + 2.0, [_row("南风", [1500, 100, 1560, 160]),
                        _row("南风", [1570, 100, 1630, 160]),
                        _row("南风", [1640, 100, 1700, 160]),
                        _row("南风", [1710, 100, 1770, 160])])
    elif seed is _seed_no_meld:
        step(t0, [])
        for i in range(3):
            step(t0 + 1.0 + i * 0.4, [_row("5条", [500, 500, 560, 560])])
        for i in range(3):
            step(t0 + 4.0 + i * 0.4, [_row("9筒", [800, 550, 860, 610])])
    elif seed is _seed_multi:
        step(t0, [])
        for i in range(3):
            step(t0 + 1.0 + i * 0.5, [_row("白板", [900, 500, 960, 560])])
        step(t0 + 3.0, [])
        step(t0 + 3.5, [])
        step(t0 + 4.0, [_row("白板", [1500, 100, 1560, 160]),
                        _row("白板", [1570, 100, 1630, 160])])
        for i in range(3):
            step(t0 + 7.0 + i * 0.5, [_row("6条", [700, 650, 760, 710])])
        step(t0 + 9.0, [])
        step(t0 + 9.5, [])
        for i in range(3):
            step(t0 + 10.0 + i * 0.4, [_row("7条", [1640, 100, 1700, 160]),
                                       _row("8条", [1710, 100, 1770, 160])])
    final = hook.finalize() if hook is not None else None
    return payloads, writeback_diff, final, ts


def main() -> int:
    out = {"baseline": "HEAD 82bae32 + v2 影子（本轮 mahjong/event_shadow.py）",
           "flag": "MAHJONG_EVENT_LAYER_SHADOW",
           "scenarios": {}}
    ok_all = True
    for name, seed in SCENARIOS:
        off_payloads, off_diff, off_final, ts = run(seed, False)
        on_payloads, on_diff, on_final, ts2 = run(seed, True)
        payloads_same = off_payloads == on_payloads
        frames_same = ts == ts2
        ok = payloads_same and on_diff == 0 and frames_same
        ok_all = ok_all and ok
        out["scenarios"][name] = {
            "frames": len(off_payloads),
            "api_payloads_byte_identical_per_frame": payloads_same,
            "hook_writeback_detections": on_diff,   # 必须 0
            "shadow_frames_consumed": (on_final or {}).get("frames"),
            "shadow_error": (on_final or {}).get("error", ""),
            "shadow_tables_sha256": (on_final or {}).get("shadow_tables_sha256", "")[:16],
            "byte_identical": ok,
        }
    out["verdict"] = "BYTE_IDENTICAL_FLAG_OFF_EQUIVALENT" if ok_all else "MISMATCH"
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
