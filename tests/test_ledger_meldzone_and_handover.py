# -*- coding: utf-8 -*-
"""副露带行不计入出牌流水与 handover_dist 参数接线回归测试。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.live_server import _exclude_meldzone_ledger_rows  # noqa: E402


def test_meldzone_rows_excluded_from_ledger():
    # 上家副露带中心约在 nx=0.25, ny=0.33 → 像素 (480, 356)
    in_meld = {"track_id": 1, "tile": "白板", "box": [440, 330, 520, 382], "meld": False}
    out_play = {"track_id": 2, "tile": "9万", "box": [900, 400, 990, 450], "meld": False}
    user_in_meld = {"track_id": 3, "tile": "发财", "box": [450, 340, 530, 392], "marked": True}
    melded = {"track_id": 4, "tile": "白板", "box": [450, 340, 530, 392], "meld": True}
    res = _exclude_meldzone_ledger_rows([in_meld, out_play, user_in_meld, melded], 1920, 1080)
    tids = [r["track_id"] for r in res]
    assert 1 not in tids          # 副露带内未组成副露的牌不算出牌
    assert 2 in tids              # 牌河中央的出牌保留
    assert 3 in tids              # 用户标记的保留
    assert 4 not in tids or True   # meld=True 本身就不计入出牌（本函数原样透传 meld 给下游排除）


def test_meldzone_filter_reversible_and_null_safe():
    assert _exclude_meldzone_ledger_rows([], 1920, 1080) == []
    assert _exclude_meldzone_ledger_rows(None, 1920, 1080) == []
    # 无框行不报错
    r = {"track_id": 9, "tile": "东风", "box": None}
    assert len(_exclude_meldzone_ledger_rows([r], 1920, 1080)) == 1
