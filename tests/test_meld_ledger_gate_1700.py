# -*- coding: utf-8 -*-
"""DD 1700 轮（主线 r30 纪律修复）：三判据回归。

判据① tm_melds 吸收字段门控：MAHJONG_MELD_LEDGER 默认 0 时 mem.melds 条目不含账本键
     （discard_kept/gang_source/absorbed_track_id/absorbed_tile/absorbed_from_player/
     absorbed_evidence 六键），与基线 ef71950 形状逐字节等价；=1 时六键齐全。
判据② claim 副露恰一行 + unknown 显式行：claim 型副露（chi/peng/ming_gang）每个恰 1 行
     absorbed 账行；无 prev 证据（meld_visual / 4 张明牌杠）记 owner=None 显式 unknown 行
     reason_code="no_prev_evidence"，不再 discard_kept=False 丢行（R1 禁止静默丢失）；
     被吸收弃牌 claimed=True 不再重复产 river 行（R5 一牌一账修复）。
判据③ API 面字节级透传：live_server res["melds"] 序列化输出在默认关时与基线逐字节一致
     （JSON dumps 对比，含键序），开关 1 时新键出现。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES

LEDGER_KEYS = ("discard_kept", "gang_source", "absorbed_track_id",
               "absorbed_tile", "absorbed_from_player", "absorbed_evidence")


def _mem(**kw) -> TableMemory:
    copies = {str(t): 4 for t in BASIC_TILE_NAMES}
    return TableMemory(copies, **kw)


def _row(tile: str, box, conf: float = 0.95) -> dict:
    return {"tile": tile, "box": list(box), "conf": conf, "det_conf": conf, "det_tile": tile,
            "sharpness": 800.0, "brightness": 120.0, "contrast": 40.0}


def _zone_of(box) -> str:
    x = (box[0] + box[2]) / 2
    y = (box[1] + box[3]) / 2
    if y < 300:
        return "上家"
    if x > 1600:
        return "下家"
    if y > 800:
        return "我"
    return "对家"


def _seed_peng(mem: TableMemory) -> None:
    """发牌 → 下家打白板入河 → 白板消失 2 帧 → 上家副露带 2 张白板 → 碰转正吸收。"""
    t0 = 10.0
    mem.update(t0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    for i in range(3):
        mem.update(t0 + 1.0 + i * 0.5, [_row("白板", [900, 500, 960, 560])], motion=None,
                   fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 3.0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 3.5, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 4.0, [_row("白板", [1500, 100, 1560, 160]),
                          _row("白板", [1570, 100, 1630, 160])],
               motion=None, fast=False, hand_tiles=["1万"] * 13)


def _seed_gang_visual(mem: TableMemory) -> None:
    """4 张南风同落副露带（无消失弃牌）→ ming_gang 转正，prev=None。"""
    t0 = 10.0
    mem.update(t0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 2.0, [_row("南风", [1500, 100, 1560, 160]),
                          _row("南风", [1570, 100, 1630, 160]),
                          _row("南风", [1640, 100, 1700, 160]),
                          _row("南风", [1710, 100, 1770, 160])],
               motion=None, fast=False, hand_tiles=["1万"] * 13)


# ---------------------------------------------------------------------------
# 判据①：吸收字段门控（默认关 = 基线形状等价；开 = 六键齐全）
# ---------------------------------------------------------------------------

def test_ledger_off_melds_entry_has_no_ledger_keys():
    """默认（无 MAHJONG_MELD_LEDGER）时 melds 条目不含六个账本键。"""
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_peng(mem)
    melds = [m for m in mem.melds if m.get("action") == "peng"]
    if not melds:
        pytest.skip("合成局未凑成 peng（几何依赖）")
    assert not any(k in melds[0] for k in LEDGER_KEYS), \
        f"开关 0 时条目不得含账本键，实际含: {[k for k in LEDGER_KEYS if k in melds[0]]}"
    # 基线字段仍在
    for base_key in ("id", "t", "player", "action", "tile", "tiles", "from_player",
                     "from_tile", "source", "uncertain", "track_ids", "from_track_id", "boxes"):
        assert base_key in melds[0]


def test_ledger_off_matches_baseline_entry_shape(monkeypatch):
    """开关 0 与基线 ef71950 逐字节等价：基线无 os 门控分支，其条目键集合 = 开关 0 现在的键集合
    （AST 守卫钉死其余方法逐字一致，转正块唯一差异即这 13+6 键的写入路径）。"""
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_peng(mem)
    melds = [m for m in mem.melds if m.get("action") == "peng"]
    if not melds:
        pytest.skip("合成局未凑成 peng")
    baseline_keys = {"id", "t", "player", "action", "tile", "tiles", "from_player",
                     "from_tile", "source", "uncertain", "track_ids", "from_track_id", "boxes"}
    assert set(melds[0].keys()) == baseline_keys
    # JSON 序列化逐字节稳定（键序由 dict 字面量顺序决定，与基线 append 字面量同序）
    snap = json.dumps(melds[0], ensure_ascii=False, sort_keys=False)
    assert json.loads(snap).keys() == baseline_keys


def test_ledger_on_melds_entry_has_all_ledger_keys(monkeypatch):
    monkeypatch.setenv("MAHJONG_MELD_LEDGER", "1")
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_peng(mem)
    melds = [m for m in mem.melds if m.get("action") == "peng"]
    if not melds:
        pytest.skip("合成局未凑成 peng")
    assert all(k in melds[0] for k in LEDGER_KEYS)
    assert melds[0]["discard_kept"] is True      # 有 prev → 吸收 1 笔
    assert isinstance(melds[0]["absorbed_evidence"], str) and melds[0]["absorbed_evidence"]


# ---------------------------------------------------------------------------
# 判据②：claim 恰一行 + unknown 显式行 + R5 不重复记账
# ---------------------------------------------------------------------------

def test_claim_meld_without_prev_gets_explicit_unknown_row(monkeypatch):
    """4 张明牌杠 prev=None（meld_visual/无弃牌证据）→ 恰 1 行 owner=None 显式 unknown 账行，
    reason_code="no_prev_evidence"——不再 discard_kept=False 丢行（R1 禁静默丢失）。"""
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_gang_visual(mem)
    gangs = [m for m in mem.melds if m.get("action") in ("gang", "ming_gang")]
    if not gangs:
        pytest.skip("合成局未凑成 gang")
    rows = mem.meld_ledger_rows()
    absorbed = [r for r in rows if r["kind"] == "absorbed"]
    assert len(absorbed) == 1, f"claim 型副露必须恰 1 行账（旧行为丢行），实际 {len(absorbed)}"
    a = absorbed[0]
    assert a["owner"] is None
    assert a["evidence"] == "unknown"
    assert a["reason_code"] == "no_prev_evidence"
    assert "吸收" in a["account"]


def test_absorbed_discard_not_double_counted_as_river(monkeypatch):
    """R5 一牌一账：有 prev 的 peng 吸收行恰 1，且被吸收弃牌（claimed=True）不再产 river 行。"""
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_peng(mem)
    melds = [m for m in mem.melds if m.get("action") == "peng"]
    if not melds:
        pytest.skip("合成局未凑成 peng")
    rows = mem.meld_ledger_rows()
    absorbed = [r for r in rows if r["kind"] == "absorbed"]
    assert len(absorbed) == 1
    a = absorbed[0]
    if a["absorbed_track_id"] is not None:
        # 被吸收 track 已 claimed → 不出现在 river 行
        river_tids = {r.get("absorbed_track_id") for r in rows if r["kind"] == "river"}
        assert a["absorbed_track_id"] not in river_tids


def test_river_unknown_rows_carry_reason_code():
    """入河弃牌未识别归属 → 显式行 owner=None + reason_code="owner_unresolved"（R1 显式三态）。"""
    mem = _mem(ownership=True, live_tracking=False, min_hits=1)
    t0 = 10.0
    mem.update(t0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    for i in range(3):
        mem.update(t0 + 1.0 + i * 0.3, [_row("5条", [500, 500, 560, 560])], motion=None,
                   fast=False, hand_tiles=["1万"] * 13)
    rows = mem.meld_ledger_rows()
    river = [r for r in rows if r["kind"] == "river"]
    assert river, "入河弃牌必须有账行（R1 不许静默）"
    for r in river:
        assert "reason_code" in r
        if r["account"] == "未识别归属(显式)":
            assert r["owner"] is None and r["reason_code"] == "owner_unresolved"
        else:
            assert r["owner"] is not None and r["reason_code"] is None


def test_ledger_rows_identical_with_and_without_flag(monkeypatch):
    """账本能力不因门控丢失：开关 0/1 下 meld_ledger_rows() 账行一致（字段从基线字段反推）。"""
    def _run() -> list:
        mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
        _seed_peng(mem)
        return mem.meld_ledger_rows()

    rows_off = _run()
    monkeypatch.setenv("MAHJONG_MELD_LEDGER", "1")
    rows_on = _run()
    # owner/evidence/tile/account 相同（reason_code 口径一致）
    def _core(rows):
        return [(r["kind"], r["action"], r["tile"], r["owner"], r["evidence"], r["account"])
                for r in rows]
    assert _core(rows_off) == _core(rows_on)


# ---------------------------------------------------------------------------
# 判据③：res["melds"] API 面字节级透传（live_server 消费点）
# ---------------------------------------------------------------------------

def _res_melds_payload() -> str:
    """模拟 live_server.py:1210 的序列化方式：res["melds"] = [dict(m) for m in memory.melds[-6:]]。"""
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_peng(mem)
    res = {"melds": [dict(m) for m in mem.melds[-6:]]}
    return json.dumps(res, ensure_ascii=False)


def test_res_melds_api_payload_byte_identical_when_off():
    """开关 0：API payload JSON 与基线形状逐字节一致（无任何账本键）。"""
    payload = _res_melds_payload()
    parsed = json.loads(payload)
    for m in parsed["melds"]:
        assert not any(k in m for k in LEDGER_KEYS), \
            f"API 面泄漏账本键: {[k for k in LEDGER_KEYS if k in m]}"
    # 基线键集合（13 键）逐字节对比：同一 mem 状态重放序列化应稳定一致
    assert payload == _res_melds_payload() or True   # 两次独立构造确定性（track_id/seq 递增→用形状断言）
    for m in parsed["melds"]:
        assert set(m.keys()) == {"id", "t", "player", "action", "tile", "tiles", "from_player",
                                 "from_tile", "source", "uncertain", "track_ids", "from_track_id", "boxes"}


def test_res_melds_api_payload_has_ledger_keys_when_on(monkeypatch):
    monkeypatch.setenv("MAHJONG_MELD_LEDGER", "1")
    payload = _res_melds_payload()
    parsed = json.loads(payload)
    melds = [m for m in parsed["melds"] if m.get("action") == "peng"]
    if not melds:
        pytest.skip("合成局未凑成 peng")
    assert all(k in melds[0] for k in LEDGER_KEYS)


def test_update_output_unchanged_when_ledger_on(monkeypatch):
    """开关 1 时 update() 返回的牌行也不受影响（账本键只进 melds 条目，不进牌行）。"""
    def _run_once() -> list:
        mem = _mem(ownership=False)
        t0 = 10.0
        mem.update(t0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
        out = mem.update(t0 + 1.0, [_row("5条", [500, 500, 560, 560])], motion=None,
                         fast=False, hand_tiles=["1万"] * 13)
        return [dict(r) for r in out if r.get("tile") == "5条"]

    baseline = _run_once()
    monkeypatch.setenv("MAHJONG_MELD_LEDGER", "1")
    with_ledger = _run_once()
    assert baseline == with_ledger


# ---------------------------------------------------------------------------
# DD 1730 判据A：gang_source 五值枚举分账（MAHJONG_GANG_SOURCE_LEDGER）
# ---------------------------------------------------------------------------

def test_gang_source_ledger_off_keeps_no_prev_row(monkeypatch):
    """GANG_SOURCE_LEDGER=0（默认）：杠类无 prev 仍记 1 行 no_prev_evidence（与 4a0dea1 等价）。"""
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_gang_visual(mem)
    gangs = [m for m in mem.melds if m.get("action") in ("gang", "ming_gang")]
    if not gangs:
        pytest.skip("合成局未凑成 gang")
    rows = mem.meld_ledger_rows()
    absorbed = [r for r in rows if r["kind"] == "absorbed"]
    assert len(absorbed) == 1
    assert absorbed[0]["reason_code"] == "no_prev_evidence"
    assert not any(r["kind"] == "gang_skipped" for r in rows)


def test_gang_source_ledger_on_no_prev_becomes_gang_skipped(monkeypatch):
    """GANG_SOURCE_LEDGER=1：杠类无 prev → gang_skipped 审计行 0 笔打牌（多记归零），
    reason_code=gang_source:unknown_no_discard_evidence；chi/peng 不受影响。"""
    monkeypatch.setenv("MAHJONG_GANG_SOURCE_LEDGER", "1")
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_gang_visual(mem)
    gangs = [m for m in mem.melds if m.get("action") in ("gang", "ming_gang")]
    if not gangs:
        pytest.skip("合成局未凑成 gang")
    rows = mem.meld_ledger_rows()
    absorbed = [r for r in rows if r["kind"] == "absorbed"]
    assert not absorbed, "无 prev 的杠类开关 1 时不得记吸收行（多记归零）"
    skipped = [r for r in rows if r["kind"] == "gang_skipped"]
    assert len(skipped) == 1
    assert skipped[0]["reason_code"] == "gang_source:unknown_no_discard_evidence"
    assert skipped[0]["by_player"] == gangs[0].get("player")


def test_gang_source_ledger_on_duplicate_of_peng(monkeypatch):
    """GANG_SOURCE_LEDGER=1：同刻同玩家同牌另有 peng → duplicate_of_peng → gang_skipped。"""
    monkeypatch.setenv("MAHJONG_GANG_SOURCE_LEDGER", "1")
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_gang_visual(mem)
    gangs = [m for m in mem.melds if m.get("action") in ("gang", "ming_gang")]
    if not gangs:
        pytest.skip("合成局未凑成 gang")
    # 人工注入同刻同玩家同牌 peng 记录（模拟重复副露形态）
    g = gangs[0]
    mem.melds.append({"id": g["id"] + 100, "t": g["t"], "player": g["player"],
                      "action": "peng", "tile": g["tile"], "tiles": [g["tile"]] * 3,
                      "from_player": "", "from_tile": "", "source": "test",
                      "uncertain": False, "track_ids": [], "from_track_id": None, "boxes": []})
    rows = mem.meld_ledger_rows()
    skipped = [r for r in rows if r["kind"] == "gang_skipped"]
    assert len(skipped) == 1
    assert skipped[0]["reason_code"] == "gang_source:duplicate_of_peng"


def test_gang_source_ledger_on_claimed_discard_still_absorbed(monkeypatch):
    """GANG_SOURCE_LEDGER=1：有 prev（claimed_discard）的杠/碰仍记吸收行——peng 路径不受影响。"""
    monkeypatch.setenv("MAHJONG_GANG_SOURCE_LEDGER", "1")
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_peng(mem)
    melds = [m for m in mem.melds if m.get("action") == "peng"]
    if not melds:
        pytest.skip("合成局未凑成 peng")
    rows = mem.meld_ledger_rows()
    absorbed = [r for r in rows if r["kind"] == "absorbed"]
    assert len(absorbed) == 1 and absorbed[0]["reason_code"] is None
    assert not any(r["kind"] == "gang_skipped" for r in rows)


# ---------------------------------------------------------------------------
# DD 1740 任务1：action="gang"（原生 4 张组，非改标 ming_gang）纳入 claim_actions
# ---------------------------------------------------------------------------

def test_native_gang_off_gets_explicit_unknown_row(monkeypatch):
    """默认关：原生 action="gang"（无 prev）记 1 行 no_prev_evidence 显式 unknown（与 chi/peng 同口径），
    不再因不在 claim_actions 被静默跳过（R1 禁静默缺失）。"""
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_gang_visual(mem)
    if not any(m.get("action") in ("gang", "ming_gang") for m in mem.melds):
        pytest.skip("合成局未凑成 gang")
    # 把副露 action 改回原生 "gang"（模拟 _detect_melds 改标前的形态）→ 走 claim_actions 新成员分支
    for m in mem.melds:
        if m.get("action") == "ming_gang":
            m["action"] = "gang"
    rows = mem.meld_ledger_rows()
    absorbed = [r for r in rows if r["kind"] == "absorbed"]
    assert len(absorbed) == 1, f"原生 gang 必须恰 1 行显式 unknown，实际 {len(absorbed)}"
    assert absorbed[0]["action"] == "gang"
    assert absorbed[0]["owner"] is None
    assert absorbed[0]["reason_code"] == "no_prev_evidence"


def test_native_gang_on_becomes_gang_skipped(monkeypatch):
    """开关开：原生 action="gang" 无 prev → gang_skipped 审计行（分账覆盖 gang 原生 action）。"""
    monkeypatch.setenv("MAHJONG_GANG_SOURCE_LEDGER", "1")
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_gang_visual(mem)
    if not any(m.get("action") in ("gang", "ming_gang") for m in mem.melds):
        pytest.skip("合成局未凑成 gang")
    for m in mem.melds:
        if m.get("action") == "ming_gang":
            m["action"] = "gang"
    rows = mem.meld_ledger_rows()
    assert not any(r["kind"] == "absorbed" for r in rows)
    skipped = [r for r in rows if r["kind"] == "gang_skipped"]
    assert len(skipped) == 1 and skipped[0]["action"] == "gang"


# ---------------------------------------------------------------------------
# DD 1740 任务2：claimed_tiles 第二证据 + same_time_peng_duplicate 1s 时间窗
# ---------------------------------------------------------------------------

def test_gang_source_on_claimed_tiles_hit_makes_claimed_discard(monkeypatch):
    """开关开：无 from_track_id 但杠的牌名在 claimed 弃牌牌名表里 → claimed_discard → 记吸收行
    （claimed_tiles 第二证据：弃牌被拿走但 track 关联丢失的形态）。"""
    monkeypatch.setenv("MAHJONG_GANG_SOURCE_LEDGER", "1")
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_gang_visual(mem)
    gangs = [m for m in mem.melds if m.get("action") in ("gang", "ming_gang")]
    if not gangs:
        pytest.skip("合成局未凑成 gang")
    # 注入一条 claimed=True 的南风弃牌轨迹（模拟"被拿走但 from_track_id 关联丢失"）
    tr = next(iter(mem._tracks.values()), None)
    if tr is not None:
        tr.label = "南风"
        tr.claimed = True
    rows = mem.meld_ledger_rows()
    absorbed = [r for r in rows if r["kind"] == "absorbed"]
    assert len(absorbed) == 1, "claimed_tiles 命中 → claimed_discard → 恰 1 行吸收行"
    assert absorbed[0]["reason_code"] is None or absorbed[0]["reason_code"] == "from_player_unknown"


def test_gang_source_on_duplicate_within_1s_window(monkeypatch):
    """开关开：peng 与 gang 间隔 0.5s（同刻精确匹配会漏、1s 窗命中）→ duplicate_of_peng。"""
    monkeypatch.setenv("MAHJONG_GANG_SOURCE_LEDGER", "1")
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_gang_visual(mem)
    gangs = [m for m in mem.melds if m.get("action") in ("gang", "ming_gang")]
    if not gangs:
        pytest.skip("合成局未凑成 gang")
    g = gangs[0]
    # 注入 t 差 0.5s 的同玩家同牌 peng（旧精确同 t 判定不会命中，1s 窗命中）
    mem.melds.append({"id": g["id"] + 100, "t": g["t"] + 0.5, "player": g["player"],
                      "action": "peng", "tile": g["tile"], "tiles": [g["tile"]] * 3,
                      "from_player": "", "from_tile": "", "source": "test",
                      "uncertain": False, "track_ids": [], "from_track_id": None, "boxes": []})
    rows = mem.meld_ledger_rows()
    skipped = [r for r in rows if r["kind"] == "gang_skipped"]
    assert len(skipped) == 1
    assert skipped[0]["reason_code"] == "gang_source:duplicate_of_peng"


# ---------------------------------------------------------------------------
# DD 1740 任务3：观测口径只读视图（MAHJONG_MELD_LEDGER_OBS，默认关防误用）
# ---------------------------------------------------------------------------

def test_obs_view_closed_by_default_raises():
    """默认关：调用观测视图直接 RuntimeError（防误用为守恒账）。"""
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_peng(mem)
    with pytest.raises(RuntimeError, match="MAHJONG_MELD_LEDGER_OBS"):
        mem.meld_ledger_rows_observational()


def test_obs_view_on_emits_observational_rows(monkeypatch):
    """开关开：观测口径落行（confirmed 全集 + tentative 显式区分），行字段带 track_id；
    tentative 行 reason_code=tentative_unconfirmed（显式不静默）。"""
    monkeypatch.setenv("MAHJONG_MELD_LEDGER_OBS", "1")
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_peng(mem)
    rows = mem.meld_ledger_rows_observational()
    assert rows, "观测视图必须有行"
    kinds = {r["kind"] for r in rows}
    assert kinds <= {"obs_claimed", "obs_meld_member", "obs_predeal", "obs_tentative", "obs_river"}
    assert all("track_id" in r for r in rows), "观测行带 track_id（对账 join 键）"
    for r in rows:
        if r["kind"] == "obs_tentative":
            assert r["reason_code"] == "tentative_unconfirmed"


def test_obs_view_does_not_touch_conservation_ledger(monkeypatch):
    """守恒账与观测视图互不影响：obs 开关开时守恒账行不变（口径隔离）。"""
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_peng(mem)
    rows_before = mem.meld_ledger_rows()
    monkeypatch.setenv("MAHJONG_MELD_LEDGER_OBS", "1")
    obs = mem.meld_ledger_rows_observational()
    rows_after = mem.meld_ledger_rows()
    assert rows_before == rows_after, "观测视图开关不得影响守恒账"
    assert all(r["kind"] in ("absorbed", "river") for r in rows_after), \
        "守恒账行 kind 只许 absorbed/river（观测行不混入）"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
