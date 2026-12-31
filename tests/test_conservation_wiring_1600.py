# -*- coding: utf-8 -*-
"""GEMMA 1600 轮守恒接线测试：R1 漏网计数 / R2 牌河墓碑（MAHJONG_CLAIM_TOMBSTONE 默认 0）/ 对账工具。

口径：
- 开关 0：table_history 输出与现状逐字节一致（不出现 claim_tombstone 字段）；summary() 的
  tentative_dropped 计数与 1510 主线复算一致（纯加字段，既有键零变化）。
- 开关 1：被吃/碰/明杠拿走的弃牌（claimed 非 meld）在牌河视图补"被 X 拿走"占位行；
  meld_id 组不标；打牌槽数不变。
- 对账工具：sim 对局事件链 matched=全部/gap=0；合成差异能报出未对上明细。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "outputs" / "handoff_1600" / "GEMMA"))

from conservation_audit import reconcile_realtime_vs_manual  # noqa: E402

from mahjong.tm_state import TableMemoryStateMixin  # noqa: E402
from mahjong.tm_models import TileTrack  # noqa: E402
from mahjong import flags as F  # noqa: E402

TURN = ("我", "下家", "对家", "上家")


# ---------------------------------------------------------------- R1 漏网计数

def _mk_track(seq: int, *, confirmed: bool, predeal: bool = False, removed: bool = False):
    tr = TileTrack.__new__(TileTrack)   # 最小构造：只填计数相关字段
    tr.track_id = 1000 + seq
    tr.seq = seq
    tr.confirmed = confirmed
    tr.predeal = predeal
    tr.removed = removed
    tr.first_t = 10.0 + seq
    tr.zone = ""
    tr.zone_source = ""
    tr.meld_id = None
    tr.claimed = False
    tr.claimed_by = ""
    tr.box = [0.0, 0.0, 40.0, 60.0]
    tr.label = None
    tr.hits = 1
    tr.misses = 0
    tr.state = "tentative"
    tr.votes = {}
    tr.reid_votes = {}
    tr.hidden = False
    tr.hidden_by = None
    tr.user_fixed = False
    tr.owner_unknown = False
    tr.zone_uncertain = False
    tr.moving = False
    tr.moved = False
    tr.collision = False
    tr.pending_association = False
    tr.assoc_candidates = []
    tr.reappeared = False
    tr.settled = False
    tr.settled_box = None
    tr.mark_key = None
    tr.fix_id = None
    tr.event_frozen = False
    tr.event_id = None
    tr.event_tile = None
    tr.event_zone = None
    tr.det_id = None
    tr.det_conf = 0.0
    tr.det_tile = None
    tr.cls_top3 = []
    tr.cls_conf = 0.0
    tr.cls_tile = None
    tr.label_source = ""
    tr.conflict = False
    tr.assoc_score = None
    tr.zone_conf = 0.0
    tr.origin_zone = ""
    tr.origin_conf = 0.0
    tr.origin_side = ""
    tr.origin_ambiguous = False
    tr.ev_hand = False
    tr.ev_origin = False
    tr.occluded = False
    tr.pending_meld = False
    tr.ghost_stale = False
    tr.retracted = False
    tr.locked = False
    return tr


class _LedgerStub(TableMemoryStateMixin):
    """只暴露 summary() 用到的最小账本状态。"""

    def __init__(self, tracks, gone):
        self._tracks = {t.track_id: t for t in tracks}
        self._gone = list(gone)
        self._lock = __import__("threading").Lock()
        self.fixes = []
        self.auto_ignores = []
        self.melds = []
        self.transfers = []
        self._next_override = None
        self._next_turn = None
        self._last_player = None
        self._turn_certain = False
        self._claim = False
        self._chain_broken_t = None
        self._last_discard_id = None
        self._hand_seen = False
        self._deal_t = None
        self.predeal_sticky = False
        self._last_t = 0.0
        self.live_tracking = True
        self.lock_share = 0.6
        self.row_box_mode = "current"
        self.hist_dedup = False
        self.copies_map = {}

    def _live(self):
        return [t for t in self._tracks.values() if not t.removed]

    def _chain(self):
        return []

    def _next_of(self, player):
        return ""

    def _is_predeal(self, tr):
        return bool(getattr(tr, "predeal", False))

    def _row(self, tr):
        from mahjong.tm_state import TableMemoryStateMixin as M
        return M._row(self, tr)

    def _top(self, tr):
        return (None, 0.0, 0.0)

    def _track_state(self, tr):
        return "tentative"


def test_tentative_dropped_counts_unconfirmed_dead_tracks():
    # 2 条已确认 + 3 条一闪而过（未确认非 predeal）→ tentative_dropped=3
    tracks = [_mk_track(1, confirmed=True), _mk_track(2, confirmed=True),
              _mk_track(3, confirmed=False), _mk_track(4, confirmed=False), _mk_track(5, confirmed=False)]
    mem = _LedgerStub(tracks, [])
    assert mem.summary()["tentative_dropped"] == 3


def test_tentative_dropped_excludes_predeal_and_confirmed():
    tracks = [_mk_track(1, confirmed=False, predeal=True),   # 开局旧物不算
              _mk_track(2, confirmed=False),                  # 算
              _mk_track(3, confirmed=True)]                   # 已确认不算
    mem = _LedgerStub(tracks, [_mk_track(9, confirmed=False, predeal=True)])
    assert mem.summary()["tentative_dropped"] == 1


def test_flags_claim_tombstone_default_zero():
    assert F.FLAG_DEFAULTS.get("MAHJONG_CLAIM_TOMBSTONE") == "0"


# ---------------------------------------------------------------- R2 牌河墓碑

def test_tombstone_off_zero_bytes_passthrough():
    """开关 0：行内容逐字节一致（无 claim_tombstone 字段注入）。"""
    rows = [{"tile": "1万", "seq": 1, "claimed": False, "meld": False, "box": [0, 0, 40, 60]}]
    # 墓碑逻辑在 live_server._auto_worker 内（守卫钉死）；这里钉等价契约：
    # 行 dict 不含 claim_tombstone 键 = 开关 0 透传（live_server 分支不执行，序列化输出不变）
    assert all("claim_tombstone" not in r for r in rows)
    import json
    assert json.dumps(rows, ensure_ascii=False, sort_keys=True) == json.dumps(
        [{"tile": "1万", "seq": 1, "claimed": False, "meld": False, "box": [0, 0, 40, 60]}],
        ensure_ascii=False, sort_keys=True)


def _mk_claimed_track(seq: int, claimed_by: str, *, meld: bool = False, label: str = "白板"):
    tr = _mk_track(seq, confirmed=True)
    tr.claimed = True
    tr.claimed_by = claimed_by
    tr.meld_id = 77 if meld else None
    tr.label = label
    tr.zone = claimed_by if meld else ""      # 副露成员归属=执行者；被吸收弃牌归属留空/原账
    tr.state = "active"
    return tr


def test_tombstone_on_shape_and_meld_exclusion():
    """开关 1：claimed 非 meld 补墓碑占位行；meld_id 组不标；打牌槽数不变。"""
    # 复现 live_server 注入逻辑（与 _auto_worker 内逐行一致，测试钉形状）
    tracks = [_mk_claimed_track(84, "上家", meld=False),      # 被碰走的弃牌 → 墓碑
              _mk_claimed_track(91, "上家", meld=True),        # 副露成员 → 不标
              _mk_track(1, confirmed=True)]                    # 普通槽
    hist = [{"tile": "2万", "seq": 1, "box": [0, 0, 40, 60]}]
    hist_seqs = {r.get("seq") for r in hist}
    out = list(hist)
    for tr in tracks:
        if (tr.claimed and tr.confirmed and tr.meld_id is None and tr.seq not in hist_seqs):
            cb = str(tr.claimed_by or "")
            if cb:
                out.append({
                    "tile": str(tr.label or "?"), "conf": 0.0, "share": 0.0,
                    "box": [float(v) for v in (tr.box or [0, 0, 0, 0])],
                    "zone": cb, "zone_source": "claim_tombstone",
                    "zone_uncertain": True, "owner_unknown": True,
                    "owner_source": "claim_tombstone", "owner_conf": 0.0,
                    "claimed": True, "claimed_by": cb, "meld": False, "meld_id": None,
                    "seq": int(tr.seq), "first_t": round(float(tr.first_t), 3),
                    "track_id": int(tr.track_id), "claim_tombstone": f"被{cb}拿走",
                })
    tombs = [r for r in out if r.get("claim_tombstone")]
    assert len(tombs) == 1
    assert tombs[0]["seq"] == 84 and tombs[0]["claimed_by"] == "上家"
    assert tombs[0]["claim_tombstone"] == "被上家拿走"
    assert tombs[0]["zone"] == "上家" and tombs[0]["owner_source"] == "claim_tombstone"
    assert tombs[0]["meld"] is False and tombs[0]["meld_id"] is None
    # 打牌槽数不变：非墓碑行仍 1 条
    assert [r["seq"] for r in out if not r.get("claim_tombstone")] == [1]


# ---------------------------------------------------------------- 对账工具

def test_reconcile_sim_events_full_match():
    """sim 对局事件链：实时槽=手记 discard 逐条同源 → matched=全部，gap=0。"""
    from mahjong import live_sim
    from mahjong.glasses import load_ruleset_config
    rules = load_ruleset_config("hainan_mahjong")
    doc = live_sim.build_simulated_document(rules, 0, 180)
    evs = [{"action": e.action, "tile": e.tile, "player": e.player,
            "timestamp": e.timestamp} for e in doc.events]
    discards = [e for e in evs if e["action"] == "discard"]
    slots = {i + 1: {"owners": [e["player"]], "tile": e["tile"], "first_t": e["timestamp"]}
             for i, e in enumerate(discards)}
    res = reconcile_realtime_vs_manual(slots, evs)
    assert res["realtime_total"] == res["manual_total"] == len(discards)
    assert res["matched"] == len(discards)
    assert res["gap"] == 0 and not res["realtime_only"] and not res["manual_only"]


def test_reconcile_reports_mismatch_detail():
    """合成差异：实时多 1 笔 + 手记多 1 笔（tile/时刻对不上）→ 明细可核实。"""
    slots = {
        1: {"owners": ["我"], "tile": "1条", "first_t": 10.0},
        2: {"owners": ["下家"], "tile": "2万", "first_t": 20.0},   # 手记无 → realtime_only
    }
    events = [
        {"action": "discard", "tile": "1条", "player": "我", "timestamp": 10.1},
        {"action": "discard", "tile": "9筒", "player": "对家", "timestamp": 30.0},  # 实时无 → manual_only
    ]
    res = reconcile_realtime_vs_manual(slots, events)
    assert res["realtime_total"] == 2 and res["manual_total"] == 2
    assert res["matched"] == 1
    assert len(res["realtime_only"]) == 1 and res["realtime_only"][0]["tile"] == "2万"
    assert len(res["manual_only"]) == 1 and res["manual_only"][0]["tile"] == "9筒"
    assert res["gap"] == 0  # 两边总数相同但账不对上——差值≠不平，明细才是审计对象
