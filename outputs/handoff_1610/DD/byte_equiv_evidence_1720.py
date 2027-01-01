# -*- coding: utf-8 -*-
"""DD 1720 判据C：字节等价证据 v2——场景扩至 5 个 + API 面（res["melds"] 全 payload）字节全等。

场景（≥4 要求，实做 5）：
  peng_absorb   碰吸收弃牌（1700 版保留）
  gang_visual4  4 张明牌杠 prev=None（1700 版保留）
  chi_absorb    吃（同花色连续三张：弃牌 3万 + 副露带 4万/5万）
  no_meld       整段只有入河弃牌、副露带空（mem.melds 恒空）
  multi_meld    同段连转两副露（peng + chi，验证去重/序贯路径）

对比口径（判据C 要求"JSON 序列化字节全等，不只键集合"）：
  - mem.melds 每条目 json.dumps(sort_keys=False)（dict 字面量序=生产序列化序）逐字节对比；
  - API 面：模拟 live_server.py:1210 `res={"melds":[dict(m) for m in memory.melds[-6:]]}`
    整包 json.dumps(ensure_ascii=False) 逐字节对比（含键序、列表序、值类型）。
反证：MAHJONG_MELD_LEDGER=1 时同驱动 MISMATCH。

运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1610/DD/byte_equiv_evidence_1720.py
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


def _seed_gang(mem):
    _deal(mem)
    t0 = 10.0
    mem.update(t0 + 2.0, [_row("南风", [1500, 100, 1560, 160]),
                          _row("南风", [1570, 100, 1630, 160]),
                          _row("南风", [1640, 100, 1700, 160]),
                          _row("南风", [1710, 100, 1770, 160])],
               motion=None, fast=False, hand_tiles=["1万"] * 13)


def _seed_chi(mem):
    """吃：下家打 3万 入河 → 消失 2 帧 → 上家副露带 4万+5万 相邻出现（与 3万 组成连续三张）。"""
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


def _seed_no_meld(mem):
    """无副露：两张不同弃牌先后入河，副露带恒空。"""
    _deal(mem)
    t0 = 10.0
    for i in range(3):
        mem.update(t0 + 1.0 + i * 0.4, [_row("5条", [500, 500, 560, 560])], motion=None,
                   fast=False, hand_tiles=["1万"] * 13)
    for i in range(3):
        mem.update(t0 + 4.0 + i * 0.4, [_row("9筒", [800, 550, 860, 610])], motion=None,
                   fast=False, hand_tiles=["1万"] * 13)


def _seed_multi_meld(mem):
    """多副露：peng 转正后再来一组 chi（弃牌 6条 → 消失 → 副露带 7条+8条）。
    弃牌位置 [700,650] 远离白板弃牌 [900,500]（避免追踪并轨成同一轨迹）。"""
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
    ("gang_visual4", _seed_gang),
    ("chi_absorb", _seed_chi),
    ("no_meld", _seed_no_meld),
    ("multi_meld", _seed_multi_meld),
)


def _api_payload(mem) -> str:
    """live_server.py:1210 同款序列化：整包 JSON（键序=字面量序）。"""
    res = {"melds": [dict(m) for m in mem.melds[-6:]]}
    return json.dumps(res, ensure_ascii=False, sort_keys=False)


def build_baseline_mod():
    src = subprocess.check_output(
        ["git", "show", "ef71950:mahjong/tm_melds.py"], cwd=str(ROOT), encoding="utf-8")
    mod = types.ModuleType("baseline_tm_melds_1720")
    mod.__dict__["__name__"] = "mahjong.baseline_tm_melds_1720"
    mod.__dict__["__package__"] = "mahjong"
    sys.modules["mahjong.baseline_tm_melds_1720"] = mod
    exec(compile(src, "ef71950_tm_melds.py", "exec"), mod.__dict__)
    return mod


def main() -> int:
    out = {"baseline_commit": "ef71950", "api_byte_compare": True,
           "scenarios": {}}
    baseline_detect = build_baseline_mod().TableMemoryMeldsMixin._detect_melds
    copies = {str(t): 4 for t in BASIC_TILE_NAMES}

    ok_all = True
    for name, seed in SCENARIOS:
        mem_base = TableMemory(copies, ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
        mem_base._detect_melds = types.MethodType(baseline_detect, mem_base)
        seed(mem_base)
        base_entries = [json.dumps(dict(m), ensure_ascii=False, sort_keys=False) for m in mem_base.melds]
        base_api = _api_payload(mem_base)

        mem_cur = TableMemory(copies, ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
        seed(mem_cur)
        cur_entries = [json.dumps(dict(m), ensure_ascii=False, sort_keys=False) for m in mem_cur.melds]
        cur_api = _api_payload(mem_cur)

        entries_same = base_entries == cur_entries
        api_same = base_api == cur_api
        ok = entries_same and api_same and (len(base_entries) > 0 or name == "no_meld")
        ok_all = ok_all and ok
        out["scenarios"][name] = {
            "melds_byte_identical": entries_same,
            "api_payload_byte_identical": api_same,
            "byte_identical": ok,
            "n_melds_baseline": len(base_entries),
            "api_payload_baseline": base_api,
            "api_payload_current": cur_api,
            "first_diff_note": "" if (entries_same and api_same) else
            "entries_diff" if not entries_same else "api_diff",
        }
    out["verdict"] = "BYTE_IDENTICAL" if ok_all else "MISMATCH"
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
