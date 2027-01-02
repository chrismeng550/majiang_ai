# -*- coding: utf-8 -*-
"""DD 第十五轮（副露线·并行上屏）：meld_sideband 旁路模块单测。

覆盖：
1. 开关默认关=全 API 拒用 RuntimeError；interface_frozen_fields 不 gate；
2. mem.melds → peng/ming_gang/an_gang_candidate/peng_gang 事件字段与冻结面对表；
3. pending_melds → peng_pending；
4. 旁路零写 mem：FakeMem 状态逐字段不变（只读）；
5. 事件 dict 全新建（改事件不改 mem 内部对象）。
"""
from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong import meld_sideband as msb  # noqa: E402


# ---------- FakeMem：只读面鸭子类型 ----------

@dataclass
class FakeTrack:
    track_id: int
    box: list[float]
    label: str = ""


@dataclass
class FakeMem:
    melds: list[dict] = field(default_factory=list)
    pending_melds: list[dict] = field(default_factory=list)
    _tracks: dict = field(default_factory=dict)
    _gone: list = field(default_factory=list)


def _mk_tracks():
    return {
        101: FakeTrack(101, [10.0, 20.0, 30.0, 40.0]),
        102: FakeTrack(102, [11.0, 21.0, 31.0, 41.0]),
        103: FakeTrack(103, [12.0, 22.0, 32.0, 42.0]),
        104: FakeTrack(104, [13.0, 23.0, 33.0, 43.0]),
        105: FakeTrack(105, [14.0, 24.0, 34.0, 44.0]),
    }


# ---------- 测试 ----------

def test_gate_off_rejects_api():
    os.environ.pop("MAHJONG_MELD_SIDEBAND", None)
    assert msb.sideband_enabled() is False
    try:
        msb.events(FakeMem())
    except RuntimeError as e:
        assert "MAHJONG_MELD_SIDEBAND" in str(e)
    else:
        raise AssertionError("off 态 events 应 RuntimeError")
    # 冻结声明不 gate
    frozen = msb.interface_frozen_fields()
    assert frozen["version"] == "meld_sideband_v1"
    assert "kind" in frozen["event_fields"] and "candidate" in frozen["event_fields"]
    assert frozen["write_surface"] == []


def test_peng_event_fields():
    os.environ["MAHJONG_MELD_SIDEBAND"] = "1"
    try:
        mem = FakeMem(_tracks=_mk_tracks())
        mem.melds.append({
            "id": 1, "t": 100.1, "player": "下家", "action": "peng", "tile": "2万",
            "tiles": ["2万"] * 3, "from_player": "对家", "from_tile": "2万",
            "source": "meld_zone", "uncertain": False,
            "track_ids": [101, 102, 103], "from_track_id": 999,
        })
        out = msb.events(mem)
        assert out["version"] == "meld_sideband_v1" and out["read_only"] is True
        assert out["counts"] == {"peng": 1}
        ev = out["events"][0]
        for k in ("kind", "t", "player", "tile", "tiles", "source", "uncertain",
                  "meld_id", "from_player", "from_tile", "track_ids", "boxes",
                  "candidate", "note"):
            assert k in ev, f"缺字段 {k}"
        assert ev["kind"] == "peng" and ev["candidate"] is False
        assert ev["player"] == "下家" and ev["from_tile"] == "2万"
        assert len(ev["boxes"]) == 3  # 只读反查到 3 个框
    finally:
        os.environ.pop("MAHJONG_MELD_SIDEBAND", None)


def test_gang_split_and_peng_gang():
    os.environ["MAHJONG_MELD_SIDEBAND"] = "1"
    try:
        mem = FakeMem(_tracks=_mk_tracks())
        # 明杠：有弃牌证据
        mem.melds.append({
            "id": 2, "t": 120.0, "player": "我", "action": "ming_gang", "tile": "南风",
            "tiles": ["南风"] * 4, "from_player": "下家", "from_tile": "南风",
            "source": "origin", "uncertain": False,
            "track_ids": [101, 102, 103, 104], "from_track_id": 777,
        })
        # 暗杠候选：无弃牌证据
        mem.melds.append({
            "id": 3, "t": 130.0, "player": "我", "action": "ming_gang", "tile": "红中",
            "tiles": ["红中"] * 4, "from_player": "", "from_tile": "",
            "source": "meld_visual", "uncertain": True,
            "track_ids": [105], "from_track_id": None,
        })
        out = msb.events(mem)
        kinds = {e["meld_id"]: e["kind"] for e in out["events"]}
        assert kinds[2] == "ming_gang" and kinds[3] == "an_gang_candidate"
        cand = [e for e in out["events"] if e["meld_id"] == 3][0]
        assert cand["candidate"] is True and "画面不可分" in cand["note"]
        # 加杠：先 peng 同玩家同牌，再 4 张组 → peng_gang 候选
        mem2 = FakeMem(_tracks=_mk_tracks())
        mem2.melds.append({
            "id": 4, "t": 140.0, "player": "对家", "action": "peng", "tile": "5筒",
            "tiles": ["5筒"] * 3, "from_player": "我", "from_tile": "5筒",
            "source": "meld_zone", "uncertain": False,
            "track_ids": [101, 102, 103], "from_track_id": 555,
        })
        mem2.melds.append({
            "id": 5, "t": 150.0, "player": "对家", "action": "gang", "tile": "5筒",
            "tiles": ["5筒"] * 4, "from_player": "", "from_tile": "",
            "source": "meld_visual", "uncertain": True,
            "track_ids": [104, 105], "from_track_id": None,
        })
        out2 = msb.events(mem2)
        ev5 = [e for e in out2["events"] if e["meld_id"] == 5][0]
        assert ev5["kind"] == "peng_gang" and ev5["candidate"] is True
        assert "加杠" in ev5["note"]
    finally:
        os.environ.pop("MAHJONG_MELD_SIDEBAND", None)


def test_pending_and_readonly():
    os.environ["MAHJONG_MELD_SIDEBAND"] = "1"
    try:
        mem = FakeMem(_tracks=_mk_tracks())
        mem.pending_melds.append({
            "player": "上家", "tile": "白板", "t": 160.0,
            "track_ids": [101, 102], "source": "meld_zone_pending",
        })
        mem.melds.append({
            "id": 6, "t": 100.0, "player": "我", "action": "peng", "tile": "北风",
            "tiles": ["北风"] * 3, "from_player": "", "from_tile": "",
            "source": "meld_visual", "uncertain": True,
            "track_ids": [103, 104, 105], "from_track_id": None,
        })
        snapshot = (len(mem.melds), len(mem.pending_melds), len(mem._tracks), len(mem._gone))
        out = msb.events(mem)
        assert (len(mem.melds), len(mem.pending_melds), len(mem._tracks), len(mem._gone)) == snapshot
        pp = [e for e in out["events"] if e["kind"] == "peng_pending"][0]
        assert pp["candidate"] is True and pp["player"] == "上家" and pp["meld_id"] is None
        assert "pending" in pp["note"] or "待第三张" in pp["note"]
        # 事件 dict 全新建：改事件不改 mem
        peng_ev = [e for e in out["events"] if e["kind"] == "peng"][0]
        peng_ev["tile"] = "篡改"
        assert mem.melds[0]["tile"] == "北风"
        assert out["counts"].get("peng_pending") == 1 and out["counts"].get("peng") == 1
    finally:
        os.environ.pop("MAHJONG_MELD_SIDEBAND", None)


def test_flags_registered():
    from mahjong.flags import FLAG_DEFAULTS
    assert FLAG_DEFAULTS.get("MAHJONG_MELD_SIDEBAND") == "0"


def test_module_importable_without_gate():
    # 生产 import 不触发 gate（模块级零副作用）
    import mahjong.meld_sideband as fresh
    importlib.reload(fresh)
    assert fresh.MELD_SIDEBAND_VERSION == "meld_sideband_v1"
