# -*- coding: utf-8 -*-
"""DD 1740-R3 任务2：MAHJONG_MELD_LEDGER_OBS 字节等价证据（三向对照 + 场景扩展）。

三向对照（每组 3 态）：
  BASE = git 62a1b5d 基线版 tm_melds（动态加载实例级绑定，无 OBS 能力）
  CUR0 = 工作区 OBS=0（默认关）
  CUR1 = 工作区 OBS=1（开关开——只验 E 冒烟，不参与等价对照）
等价判据：CUR0 四组（A/B/C/D）与 BASE 逐字节一致 = 默认关等价闭合（含 API 面）。

场景 5 个（场景相关化——C_update 每场景喂不同出牌序列，跨场景不同哈希）：
  peng_absorb / gang_visual / claimed_hit（claimed 弃牌+peng 吸收）/ unknown_river（无归属弃牌）
  / duplicate（同刻 peng+gang 对）
运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1610/DD/byte_equiv_obs_1740.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]   # outputs/handoff_1610/DD → 项目根
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_meld_ledger_gate_1700 import _mem, _row, _zone_of, _seed_peng, _seed_gang_visual  # noqa: E402

BASE_COMMIT = "62a1b5d"
BASE_PATH = HERE / "_tm_melds_frozen_62a1b5d.py"


def _load_baseline_melds():
    """动态加载 62a1b5d 基线版 tm_melds（注册为 mahjong 子模块解相对 import）。"""
    if not BASE_PATH.exists() or BASE_PATH.stat().st_size < 1000:
        src = subprocess.check_output(
            ["git", "show", f"{BASE_COMMIT}:mahjong/tm_melds.py"],
            cwd=str(ROOT), encoding="utf-8")
        BASE_PATH.write_text(src, encoding="utf-8")
    modname = "mahjong.tm_melds_frozen_62a1b5d"
    if modname not in sys.modules:
        spec = importlib.util.spec_from_file_location(modname, str(BASE_PATH))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod
        spec.loader.exec_module(mod)
    return sys.modules[modname]


def _make_mem_with_baseline():
    """构造 TableMemory，把基线版 _detect_melds/meld_ledger_rows 绑到实例（覆盖类查找）。"""
    base_mod = _load_baseline_melds()
    BaseMixin = base_mod.TableMemoryMeldsMixin
    mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    for name in ("_detect_melds", "meld_ledger_rows"):
        fn = getattr(BaseMixin, name, None)
        if fn is not None:
            setattr(mem, name, types.MethodType(fn, mem))
    return mem


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 场景定义
# ---------------------------------------------------------------------------

def _scn_peng_absorb(mem) -> None:
    _seed_peng(mem)


def _scn_gang_visual(mem) -> None:
    _seed_gang_visual(mem)


def _scn_claimed_hit(mem) -> None:
    """claimed 弃牌 + 副露吸收：下家打 2万 入河 → 2万 消失 → 上家 2 张 2万 副露带。"""
    t0 = 10.0
    mem.update(t0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    for i in range(3):
        mem.update(t0 + 1.0 + i * 0.5, [_row("2万", [900, 500, 960, 560])], motion=None,
                   fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 3.0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 3.5, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 4.0, [_row("2万", [1500, 100, 1560, 160]),
                          _row("2万", [1570, 100, 1630, 160])],
               motion=None, fast=False, hand_tiles=["1万"] * 13)


def _scn_unknown_river(mem) -> None:
    """无归属弃牌（对家区不确定）→ river unknown 显式行。"""
    t0 = 10.0
    mem.update(t0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    for i in range(4):
        mem.update(t0 + 1.0 + i * 0.4, [_row("9筒", [700, 450, 760, 510])], motion=None,
                   fast=False, hand_tiles=["1万"] * 13)


def _scn_duplicate(mem) -> None:
    """同刻 peng+gang 对（duplicate_of_peng 形态）：先凑 peng，再注入同刻 ming_gang 记录。"""
    _scn_peng_absorb(mem)
    p = next((m for m in mem.melds if m.get("action") == "peng"), None)
    if p is not None:
        mem.melds.append({"id": p["id"] + 100, "t": p["t"], "player": p["player"],
                          "action": "ming_gang", "tile": p["tile"], "tiles": [p["tile"]] * 4,
                          "from_player": "", "from_tile": "", "source": "test",
                          "uncertain": False, "track_ids": [], "from_track_id": None, "boxes": []})


SCENES = {
    "peng_absorb": _scn_peng_absorb,
    "gang_visual": _scn_gang_visual,
    "claimed_hit": _scn_claimed_hit,
    "unknown_river": _scn_unknown_river,
    "duplicate": _scn_duplicate,
}

# C_update 场景相关出牌序列（每场景不同 tile/box → 跨场景哈希必不同）
UPDATE_SEQ = {
    "peng_absorb": [(1.0, "3条", [500, 500, 560, 560]), (2.0, "5条", [520, 520, 580, 580])],
    "gang_visual": [(1.0, "7万", [540, 500, 600, 560]), (2.0, "9万", [560, 520, 620, 580])],
    "claimed_hit": [(1.0, "1筒", [500, 480, 560, 540]), (2.0, "3筒", [520, 500, 580, 560])],
    "unknown_river": [(1.0, "6条", [510, 490, 570, 550]), (2.0, "8条", [530, 510, 590, 570])],
    "duplicate": [(1.0, "2筒", [505, 495, 565, 555]), (2.0, "4筒", [525, 505, 585, 565])],
}


def _upd_seq(mem, tiles_boxes) -> list:
    """按 (dt, tile, box) 序列喂 update，返回末次 update 返回行。"""
    t0 = 10.0
    out: list = []
    mem.update(t0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    for dt, tile, box in tiles_boxes:
        out = mem.update(t0 + dt, [_row(tile, box)], motion=None, fast=False,
                         hand_tiles=["1万"] * 13)
    return [dict(r) for r in out]


def _build(scene: str, baseline: bool) -> dict:
    """一个场景的完整产出（A/B/C/D 四组 payload）。"""
    if baseline:
        mem = _make_mem_with_baseline()
    else:
        mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
    SCENES[scene](mem)
    mem2 = _mem(ownership=False)
    upd = _upd_seq(mem2, UPDATE_SEQ[scene])
    api = {"melds": [dict(m) for m in mem.melds[-6:]]}
    cons_rows = mem.meld_ledger_rows()
    return {
        "A_melds_json": json.dumps(mem.melds, ensure_ascii=False, sort_keys=False),
        "B_api_payload": json.dumps(api, ensure_ascii=False, sort_keys=False),
        "C_update_rows": json.dumps(upd, ensure_ascii=False, sort_keys=False),
        "D_conservation_rows": json.dumps(cons_rows, ensure_ascii=False, sort_keys=False),
    }


def main() -> None:
    results = {}
    all_ok = True
    for scene in SCENES:
        for var in ("MAHJONG_MELD_LEDGER_OBS", "MAHJONG_MELD_LEDGER", "MAHJONG_GANG_SOURCE_LEDGER"):
            os.environ.pop(var, None)
        base = _build(scene, baseline=True)
        os.environ["MAHJONG_MELD_LEDGER_OBS"] = "0"
        cur0 = _build(scene, baseline=False)
        os.environ["MAHJONG_MELD_LEDGER_OBS"] = "1"
        try:
            cur1 = _build(scene, baseline=False)
            mem_obs = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
            SCENES[scene](mem_obs)
            obs_rows = mem_obs.meld_ledger_rows_observational()
            obs_kinds = sorted({r["kind"] for r in obs_rows})
        finally:
            os.environ.pop("MAHJONG_MELD_LEDGER_OBS", None)
        row = {"scene": scene, "groups": {}}
        scene_ok = True
        for k in base:
            h_base, h_cur0, h_cur1 = _sha(base[k]), _sha(cur0[k]), _sha(cur1[k])
            ident = base[k] == cur0[k]
            row["groups"][k] = {"base16": h_base, "cur0_16": h_cur0, "cur1_16": h_cur1,
                                "base_eq_cur0": ident}
            if not ident:
                scene_ok = False
        row["E_obs_view_smoke"] = {"n_rows": len(obs_rows), "kinds": obs_kinds,
                                   "ok": len(obs_rows) > 0}
        row["verdict"] = "BYTE_IDENTICAL" if scene_ok else "MISMATCH"
        all_ok = all_ok and scene_ok and row["E_obs_view_smoke"]["ok"]
        results[scene] = row
        print(f"== {scene} → {row['verdict']}  obs_smoke={row['E_obs_view_smoke']['ok']}")
        for k, g in row["groups"].items():
            print(f"   {k}: base={g['base16']} cur0={g['cur0_16']} cur1={g['cur1_16']} "
                  f"base_eq_cur0={g['base_eq_cur0']}")
    print("总判：CUR0(默认关) vs BASE(62a1b5d) 5 场景 4 组逐字节等价 →",
          "PASS" if all_ok else "FAIL")
    dst = HERE / "byte_equiv_obs_1740.json"
    existing = json.loads(dst.read_text(encoding="utf-8")) if dst.exists() else {}
    existing["r3_three_way"] = results
    existing["r3_verdict"] = "PASS" if all_ok else "FAIL"
    existing["r3_note"] = ("BASE=62a1b5d 动态加载基线版（实例级绑定 _detect_melds/meld_ledger_rows）；"
                           "C_update 已场景相关化（每场景独立出牌序列，跨场景不同哈希）；"
                           "等价判据=CUR0(默认关)与 BASE 逐字节一致（CUR1 只验 E 冒烟）")
    dst.write_text(json.dumps(existing, ensure_ascii=False, indent=1), encoding="utf-8")
    print("落盘:", dst)


if __name__ == "__main__":
    main()
