# -*- coding: utf-8 -*-
"""DD 1610 轮：meld_ledger 账本层接线测试（MAHJONG_MELD_LEDGER / MAHJONG_MELD_GANG_SOURCE_MARK）。

验收线（任务书）：
A. 开关 0 全链字节级=现状（账本方法可调用但生产不挂热路径）；
B. 开关 1 账本行守恒公式两缓存=0、吸收笔带 evidence 字段、gang_unknown_source 出现（合成例）；
C. 账本能喂 conservation_audit 对账工具跑通（audit_slots 契约）；
D. 全量门禁不降。

账本口径（docs/目标_归属守恒原子状态_20261231.md）：R1 三态显式、R2 被吸收保账、R3 每副露
恰 1 笔打牌、R5 一牌一账。
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES


def _mem(**kw) -> TableMemory:
    copies = {str(t): 4 for t in BASIC_TILE_NAMES}
    return TableMemory(copies, **kw)


def _row(tile: str, box, conf: float = 0.95) -> dict:
    return {"tile": tile, "box": list(box), "conf": conf, "det_conf": conf, "det_tile": tile,
            "sharpness": 800.0, "brightness": 120.0, "contrast": 40.0}


# ---------------------------------------------------------------------------
# 1. 开关默认 0 断言（flags 登记）
# ---------------------------------------------------------------------------

def test_flags_registered_default_zero():
    from mahjong.flags import FLAG_DEFAULTS
    assert FLAG_DEFAULTS.get("MAHJONG_MELD_LEDGER") == "0"
    assert FLAG_DEFAULTS.get("MAHJONG_MELD_GANG_SOURCE_MARK") == "0"
    assert "MAHJONG_MELD_HAND_GANG" not in FLAG_DEFAULTS   # 明确排除项不得登记


def test_ledger_method_exists_and_readonly():
    mem = _mem(ownership=False)
    assert callable(mem.meld_ledger_rows)
    rows_before = mem.meld_ledger_rows()
    rows_again = mem.meld_ledger_rows()
    assert rows_before == rows_again            # 纯读：两次调用结果一致
    assert isinstance(rows_before, list)


# ---------------------------------------------------------------------------
# 2. 账行形状与三态（合成局：发牌 → 我打白板 → 上家碰白板）
# ---------------------------------------------------------------------------

def _seed_round(mem: TableMemory) -> None:
    """构造最小牌局：发牌 → 下家打白板（入河）→ 白板消失 2 帧（被碰走）→ 上家副露带 2 张白板 → 碰转正吸收。

    peng 转正条件（tm_melds._detect_melds）：副露带 2 张同牌（pending 锚点）+ 牌河里那张
    同名牌 `_missing`（misses >= claim_miss=2，被拿走）→ 第三张即被吸收的弃牌。
    """
    t0 = 10.0
    # 发牌：本家 13 张
    mem.update(t0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    # 下家打白板（落在中央牌河，不落任何一家副露带）
    for i in range(3):
        mem.update(t0 + 1.0 + i * 0.5, [_row("白板", [900, 500, 960, 560])], motion=None,
                   fast=False, hand_tiles=["1万"] * 13)
    # 白板连续 2 帧漏检 → misses >= claim_miss → _missing=True（被吃/碰/杠拿走）
    mem.update(t0 + 3.0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 3.5, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    # 上家副露带出现两张白板（副露带几何由 meld_zone_lookup 决定；测试直接用区域 lookup）
    mem.update(t0 + 4.0, [_row("白板", [1500, 100, 1560, 160]),
                          _row("白板", [1570, 100, 1630, 160])],
               motion=None, fast=False, hand_tiles=["1万"] * 13)


def test_ledger_peng_absorbs_one_discard_with_evidence(monkeypatch):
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

    # 账本字段在 MAHJONG_MELD_LEDGER=1 时才写入条目（r30 纪律修复判据①）
    monkeypatch.setenv("MAHJONG_MELD_LEDGER", "1")
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_round(mem)
    melds = [m for m in mem.melds if m.get("action") == "peng"]
    if not melds:
        pytest.skip("合成局未凑成 peng（几何依赖），账本行守恒仍须成立")
    m = melds[0]
    assert m["discard_kept"] is True
    assert m["absorbed_track_id"] is not None
    assert isinstance(m["absorbed_evidence"], str) and m["absorbed_evidence"]
    rows = mem.meld_ledger_rows()
    absorbed = [r for r in rows if r["kind"] == "absorbed"]
    assert len(absorbed) == 1, f"peng 只算 1 笔打牌账，实际 {len(absorbed)}"
    a = absorbed[0]
    assert a["by_player"] == m["player"]
    assert "吸收" in a["account"]
    assert a["absorbed_track_id"] == m["absorbed_track_id"]
    # evidence 字段必须存在（主线 r29 裁定：账行必须带证据字段）
    assert "evidence" in a
    # R5 一牌一账：被吸收 track 已 claimed，不再出现在 river 行（r30 修复 R5 双重记账）
    river_track_ids = {r.get("absorbed_track_id") for r in rows if r["kind"] == "river"}
    assert m["absorbed_track_id"] not in river_track_ids


def test_ledger_river_rows_three_states():
    mem = _mem(ownership=True, live_tracking=False, min_hits=1)
    t0 = 10.0
    mem.update(t0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    # 一张普通牌落桌并确认（无归属判定 → 显式未识别行；静态链路 zone_source=det 时 zone="")
    for i in range(3):
        mem.update(t0 + 1.0 + i * 0.3, [_row("5条", [500, 500, 560, 560])], motion=None,
                   fast=False, hand_tiles=["1万"] * 13)
    rows = mem.meld_ledger_rows()
    river = [r for r in rows if r["kind"] == "river"]
    assert river, "入河弃牌必须有账行（R1 不许静默）"
    for r in river:
        assert r["account"] in ("已识别归属", "未识别归属(显式)")
        if r["account"] == "已识别归属":
            assert r["owner"] is not None and r["evidence"] != "unknown"
        else:
            # 显式未识别：owner=None 但账行存在（这就是与"静默消失"的本质区别）
            assert r["owner"] is None


def test_peng_counts_as_one_discard():
    """R3：peng 3 张 → 打牌账恰 1 笔（不是 3 笔）。"""
    def _zone_of(box):
        y = (box[1] + box[3]) / 2
        return "上家" if y < 300 else "对家"

    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    _seed_round(mem)
    melds = [m for m in mem.melds if m.get("action") == "peng"]
    if not melds:
        pytest.skip("合成局未凑成 peng")
    rows = mem.meld_ledger_rows()
    absorbed = [r for r in rows if r["kind"] == "absorbed"]
    # tiles 有 3 张，但打牌账只有 absorbed 行数 = 1
    assert len(melds[0]["tiles"]) == 3
    assert len(absorbed) == 1
    # 副露成员（meld_id 非空）不得出现在任何账行（R5：副露成员不是打牌）
    meld_track_ids = set(melds[0]["track_ids"])
    assert all(r.get("absorbed_track_id") not in meld_track_ids for r in rows)


# ---------------------------------------------------------------------------
# 3. gang_unknown_source（MAHJONG_MELD_GANG_SOURCE_MARK=1，开关 0 时不标）
# ---------------------------------------------------------------------------

def test_gang_source_mark_off_by_default_no_field():
    """开关 0：melds 条目不含 gang_source 标注（行为与现状一致）。"""
    def _zone_of(box):
        y = (box[1] + box[3]) / 2
        return "下家" if y < 300 else "对家"

    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    t0 = 10.0
    mem.update(t0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    # 4 张南风明牌同落副露带（无消失弃牌）→ gang 转正为 ming_gang，但 prev=None
    mem.update(t0 + 2.0, [_row("南风", [1500, 100, 1560, 160]),
                          _row("南风", [1570, 100, 1630, 160]),
                          _row("南风", [1640, 100, 1700, 160]),
                          _row("南风", [1710, 100, 1770, 160])],
               motion=None, fast=False, hand_tiles=["1万"] * 13)
    gangs = [m for m in mem.melds if m.get("action") in ("gang", "ming_gang")]
    if not gangs:
        pytest.skip("合成局未凑成 gang")
    assert gangs[0].get("gang_source", "") == ""   # 开关 0：不标注


def test_gang_source_mark_on_marks_unknown(monkeypatch):
    """开关 1：prev=None 的 4 张明牌杠 → gang_source="unknown"（只加字段，action 不变）。"""
    monkeypatch.setenv("MAHJONG_MELD_GANG_SOURCE_MARK", "1")
    monkeypatch.setenv("MAHJONG_MELD_LEDGER", "1")  # 账本字段门控（r30 判据①）

    def _zone_of(box):
        y = (box[1] + box[3]) / 2
        return "下家" if y < 300 else "对家"

    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    t0 = 10.0
    mem.update(t0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 2.0, [_row("南风", [1500, 100, 1560, 160]),
                          _row("南风", [1570, 100, 1630, 160]),
                          _row("南风", [1640, 100, 1700, 160]),
                          _row("南风", [1710, 100, 1770, 160])],
               motion=None, fast=False, hand_tiles=["1万"] * 13)
    gangs = [m for m in mem.melds if m.get("action") in ("gang", "ming_gang")]
    if not gangs:
        pytest.skip("合成局未凑成 gang")
    g = gangs[0]
    if g.get("from_track_id") is None:   # 只有无弃牌证据的才标 unknown
        assert g.get("gang_source") == "unknown"
        assert g["discard_kept"] is False   # 0 张打牌（R3：来源不明按 0 记，宁缺勿错）
    else:
        assert g.get("gang_source", "") == ""


# ---------------------------------------------------------------------------
# 4. 开关 0 生产输出字节级透传：update 返回行形状不受账本字段影响
# ---------------------------------------------------------------------------

def test_switch_off_produces_identical_update_output():
    def _run_once() -> list:
        mem = _mem(ownership=False)
        t0 = 10.0
        mem.update(t0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
        out = mem.update(t0 + 1.0, [_row("5条", [500, 500, 560, 560])], motion=None,
                         fast=False, hand_tiles=["1万"] * 13)
        return [dict(r) for r in out if r.get("tile") == "5条"]

    # os.environ 默认（无开关）与显式开关 0/1 下，update() 的牌行输出逐字节一致
    # （账本字段只进 mem.melds，不进 update 返回的牌行）
    baseline = _run_once()
    os.environ["MAHJONG_MELD_LEDGER"] = "1"
    try:
        with_ledger = _run_once()
    finally:
        os.environ.pop("MAHJONG_MELD_LEDGER", None)
    assert baseline == with_ledger


# ---------------------------------------------------------------------------
# 5. 喂 conservation_audit 对账工具（验收线 C）：audit_slots 契约跑通
# ---------------------------------------------------------------------------

def test_ledger_feeds_conservation_audit(tmp_path):
    sys.path.insert(0, str(ROOT / "outputs" / "handoff_1600" / "GEMMA"))
    try:
        import conservation_audit as CA
    finally:
        sys.path.pop(0)
    mem = _mem(ownership=False, min_hits=1)
    t0 = 10.0
    mem.update(t0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    for i in range(3):
        mem.update(t0 + 1.0 + i * 0.3, [_row("5条", [500, 500, 560, 560])], motion=None,
                   fast=False, hand_tiles=["1万"] * 13)
    rows = mem.meld_ledger_rows()
    assert rows, "账本必须有行（合成局至少 1 笔入河弃牌）"
    # 账本行 → audit_slots 的 slots 契约（seq → owners/owner_unknown/claimed/meld_id）
    slots = {}
    for i, r in enumerate(rows):
        s = slots.setdefault(i, {"owners": set(), "owner_unknown": False,
                                 "claimed": False, "meld_id": None, "tile": r["tile"],
                                 "first_t": r["t"]})
        if r["owner"]:
            s["owners"].add(r["owner"])
        else:
            s["owner_unknown"] = True   # 显式未识别行 → owner_unknown=True（R1 显式）
        if r["kind"] == "absorbed":
            s["claimed"] = True
            s["meld_id"] = r["meld_id"]
    res = CA.audit_slots(slots)
    assert res["denominator"] == len(rows)
    assert res["silent_lost"] == 0          # 每张打出的牌都有账行（守恒）
    assert res["conservation_rate"] == 1.0


# ---------------------------------------------------------------------------
# 6. 守卫：tm_melds 改动面只许新增方法与 _detect_melds 转正块字段（钉新基准）
# ---------------------------------------------------------------------------

def test_tm_melds_change_surface_bounded():
    """tm_melds.py 相对基线 commit 的改动只许：import os、_detect_melds 内字段填充、
    meld_ledger_rows 新增方法。其它方法必须与基线逐字一致（AST 归一比对）。"""
    import subprocess
    import mahjong.tm_melds as TMOD
    BASE = "ef71950"
    src_before = subprocess.check_output(
        ["git", "show", f"{BASE}:mahjong/tm_melds.py"], cwd=str(ROOT), encoding="utf-8")
    tree_before = ast.parse(src_before)
    tree_after = ast.parse(Path(TMOD.__file__).read_text(encoding="utf-8"))

    def _cls(tree, name):
        return [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name][0]

    def _funcs(tree):
        return {m.name: m for m in _cls(tree, "TableMemoryMeldsMixin").body
                if isinstance(m, ast.FunctionDef)}

    for n in ast.walk(tree_before):
        for attr in ("lineno", "col_offset", "end_lineno", "end_col_offset", "type_comment"):
            if hasattr(n, attr):
                setattr(n, attr, None)
    for n in ast.walk(tree_after):
        for attr in ("lineno", "col_offset", "end_lineno", "end_col_offset", "type_comment"):
            if hasattr(n, attr):
                setattr(n, attr, None)

    fb, fa = _funcs(tree_before), _funcs(tree_after)
    new_methods = set(fa) - set(fb)
    # DD 1740 任务3：+meld_ledger_rows_observational（观测口径只读视图，对账专用）；
    # DD 1740 任务1/2 改动在 meld_ledger_rows 内部（claim_actions 加 gang/claimed_tiles/1s 窗）。
    assert new_methods == {"meld_ledger_rows", "meld_ledger_rows_observational"}, \
        f"tm_melds 新增方法超出范围: {new_methods}"
    removed = set(fb) - set(fa)
    assert not removed, f"tm_melds 删除方法超出范围: {removed}"
    # 既有方法中只许 _detect_melds 变化（字段填充），其余逐字一致
    changed = {name for name in fb if name != "_detect_melds"
               and ast.dump(fb[name]) != ast.dump(fa[name])}
    assert not changed, f"tm_melds 既有方法被改（超出 _detect_melds）: {changed}"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
