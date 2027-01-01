# -*- coding: utf-8 -*-
"""DS 修复轮探针：F5/F6 场景中 _hand_hint 的完整生命周期追踪。

不改生产代码：monkeypatch 包一层日志。回答两个问题：
1. F5（turn_certain=True）：B1 的 _decide 走哪条路？hint 为何未清？
2. F6（meld override）：B1 的 _decide 走哪条路？hint 为何未清？
"""
from __future__ import annotations

import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES

_KW = dict(
    lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
    quality_weighting=True, live_turn_recovery=True, turn_recover_streak=2,
    occlude_after=4, live_meld_turn=True, live_ambiguity_pass=True,
    live_flag_release_hits=3, origin_strong_conf=0.80, origin_weak_mode=True,
    live_recovery_require_anchor=True, live_rotation_counting=True,
    live_tracking=True, assoc_margin=0.20, row_box_mode="current",
    ownership=True,
)
_B0 = [300.0, 300.0, 380.0, 350.0]
_B1 = [420.0, 300.0, 500.0, 350.0]
_B2 = [540.0, 300.0, 620.0, 350.0]
_HAND13 = ["1万"] * 13


def _mem(**kw):
    return TableMemory({str(t): 4 for t in BASIC_TILE_NAMES},
                       turn_order=("我", "下家", "对家", "上家"),
                       start_player="我", **{**_KW, **kw})


def _det(box, tile, conf=0.95, det_id="d"):
    return {"box": list(box), "tile": tile, "conf": conf, "det_conf": conf,
            "cls_tile": tile, "cls_conf": conf, "det_tile": tile, "cls_skipped": False,
            "det_id": det_id, "zone": "我"}


def _seed(mem, *, t0=40.0):
    for i in range(4):
        mem.update(t0 + i * 0.5, [_det(_B0, "西风", det_id="d0")],
                   fast=False, hand_tiles=_HAND13)


def _instrument(mem, log):
    orig_decide = TableMemory._decide

    def spy_decide(self_mem, tr, prev, t, *, replay):
        hand_before = self_mem._hand_hint
        zone_before, src_before = tr.zone, tr.zone_source
        ha = bool(hand_before) and (t - hand_before[1]) <= self_mem.hand_window
        log.append(
            f"  _decide ENTRY tr={tr.track_id} t={t} first_t={tr.first_t} "
            f"hint_active={ha} turn_certain={self_mem._turn_certain} "
            f"last_player={self_mem._last_player!r} next_turn={self_mem._next_turn!r} "
            f"meld_ovr={self_mem._meld_override!r} next_ovr={self_mem._next_override!r} "
            f"anchored={self_mem._anchored}")
        TableMemory._decide(self_mem, tr, prev, t, replay=replay)
        log.append(
            f"  _decide EXIT  tr={tr.track_id} [{zone_before}/{src_before}] -> "
            f"[{tr.zone}/{tr.zone_source}] unc={tr.zone_uncertain} conflict={tr.conflict} "
            f"ev_hand={tr.ev_hand} hint {hand_before!r} -> {self_mem._hand_hint!r}")

    mem._decide = spy_decide.__get__(mem)  # type: ignore[method-assign]

    orig_update = TableMemory.update

    def spy_update(self_mem, t, rows=None, **kw):
        log.append(f"update t={t} kw={sorted(kw)} hint_in={self_mem._hand_hint!r}")
        return orig_update(self_mem, t, rows or [], **kw)

    mem.update = spy_update.__get__(mem)  # type: ignore[method-assign]


def run_case(name: str, setup) -> None:
    log: list[str] = []
    mem = _mem()
    _instrument(mem, log)
    setup(mem)
    print(f"===== {name} =====")
    for line in log:
        print(line)
    print(f"FINAL hint={mem._hand_hint!r}\n")


def setup_f5(mem):
    _seed(mem)
    mem._turn_certain = True
    mem._next_turn = "下家"
    mem._last_player = "我"
    mem.update(44.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13, hand_discard="1万")
    mem.update(44.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13)
    mem.update(45.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                      _det(_B2, "2万", det_id="d2")], fast=False, hand_tiles=_HAND13)
    mem.update(45.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                      _det(_B2, "2万", det_id="d2")], fast=False, hand_tiles=_HAND13)


def setup_f6(mem):
    _seed(mem)
    mem._set_meld_override("下家")
    mem._last_player = "下家"
    mem.update(44.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13, hand_discard="1万")
    mem.update(44.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13)
    mem.update(45.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                      _det(_B2, "2万", det_id="d2")], fast=False, hand_tiles=_HAND13)
    mem.update(45.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                      _det(_B2, "2万", det_id="d2")], fast=False, hand_tiles=_HAND13)


if __name__ == "__main__":
    run_case("F5 turn_certain override", setup_f5)
    run_case("F6 meld override same frame", setup_f6)
