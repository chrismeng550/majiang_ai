# -*- coding: utf-8 -*-
"""DD 1700 判据①字节级证据：当前 tm_melds（开关 0）vs 基线 ef71950 的 melds 条目逐字节对比。

方法：git show ef71950:mahjong/tm_melds.py 的 _detect_melds 方法体在内存中动态构建一个
"基线 TableMemory 子类"，与当前 TableMemory 在同一合成局上分别跑 peng 场景 + gang 场景，
把 mem.melds JSON 序列化（sort_keys=False，dict 字面量序=生产序列化序）逐字节对比。

运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1610/DD/byte_equiv_evidence_1700.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES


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


def _seed_peng(mem):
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


def _seed_gang(mem):
    t0 = 10.0
    mem.update(t0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
    mem.update(t0 + 2.0, [_row("南风", [1500, 100, 1560, 160]),
                          _row("南风", [1570, 100, 1630, 160]),
                          _row("南风", [1640, 100, 1700, 160]),
                          _row("南风", [1710, 100, 1770, 160])],
               motion=None, fast=False, hand_tiles=["1万"] * 13)


def _run_scenario(mem, seed):
    seed(mem)
    return [json.dumps(dict(m), ensure_ascii=False, sort_keys=False) for m in mem.melds]


def build_baseline_class():
    """从基线 ef71950 的 tm_melds.py 源码提取基线 _detect_melds 函数（不做类组装，
    实例级 MethodType 绑定即可对比）。"""
    src = subprocess.check_output(
        ["git", "show", "ef71950:mahjong/tm_melds.py"], cwd=str(ROOT), encoding="utf-8")
    mod = types.ModuleType("baseline_tm_melds_1610")
    mod.__dict__["__name__"] = "mahjong.baseline_tm_melds_1610"
    mod.__dict__["__package__"] = "mahjong"     # 允许 exec 内的相对 import（from .tm_geometry import ...）
    sys.modules["mahjong.baseline_tm_melds_1610"] = mod
    exec(compile(src, "ef71950_tm_melds.py", "exec"), mod.__dict__)
    return mod  # mod.TableMemoryMeldsMixin._detect_melds 即基线函数


def main() -> int:
    out = {"baseline_commit": "ef71950", "scenarios": {}}
    BaselineMod = build_baseline_class()
    baseline_detect = BaselineMod.TableMemoryMeldsMixin._detect_melds
    copies = {str(t): 4 for t in BASIC_TILE_NAMES}

    ok_all = True
    for name, seed in (("peng_absorb", _seed_peng), ("gang_visual4", _seed_gang)):
        mem_base = TableMemory(copies, ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
        # 实例级替换：基线 _detect_melds 绑定到该实例（其余方法全生产代码）
        mem_base._detect_melds = types.MethodType(baseline_detect, mem_base)
        base_rows = _run_scenario(mem_base, seed)
        mem_cur = TableMemory(copies, ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
        cur_rows = _run_scenario(mem_cur, seed)
        same = base_rows == cur_rows
        ok_all = ok_all and same and len(base_rows) > 0
        out["scenarios"][name] = {
            "baseline_melds": base_rows,
            "current_ledger_off_melds": cur_rows,
            "byte_identical": same,
            "n_melds": len(base_rows),
        }
    out["verdict"] = "BYTE_IDENTICAL" if ok_all else "MISMATCH"
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
