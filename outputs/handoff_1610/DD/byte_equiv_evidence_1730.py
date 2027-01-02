# -*- coding: utf-8 -*-
"""DD 1730 判据C：字节等价证据 v3（三态版）——补齐归档生成脚本。

背景：byte_equiv_evidence_1730.json 随 commit 2673499 入库，但其生成脚本未归档
（本轮派工单任务4"1730字节复现脚本补齐归档"）。本脚本以 1720 版（byte_equiv_evidence_1720.py）
为底版改造，三态矩阵复现 1730 轮全部字节证据：

  A态 off（MAHJONG_MELD_LEDGER=0，默认）：5 场景（peng_absorb/gang_visual4/chi_absorb/
      no_meld/multi_meld）当前 vs 基线 ef71950 的 mem.melds 条目 + API 面
      （live_server.py:1210 同款 res={"melds":[...]} 整包）逐字节全等；
      该态输出块必须与在库 byte_equiv_evidence_1730.json **逐字段相等**（复现校验）。
  B态 on（MELD_LEDGER=1, GANG_SOURCE=0）：条目多出守恒账本键 → 反证 MISMATCH。
  C态 双开（MELD_LEDGER=1, GANG_SOURCE=1）：条目与 B态逐字节相同
      （gang_source_mark 默认空，GANG_SOURCE 不改条目字节）→ 反证 MISMATCH。

  1730 轮核心增量（gang_source 账行差，meld_ledger_rows() 读取时判定）：
      gang_visual4（4 张明牌杠 prev=None）在 GANG_SOURCE=0 记 1 笔 absorbed
      （reason_code=no_prev_evidence，1730 前口径）；双开时归零为 0 笔打牌 +
      1 行 kind=gang_skipped 审计行（reason_code=gang_source:unknown_no_discard_evidence）。
      peng_absorb 作对照组：peng 不属杠类，两态账行必须逐字段相同。

基线提取：git show ef71950:mahjong/tm_melds.py → 落盘 _tm_melds_frozen_ef71950.py
（subprocess 失败时 shell 兜底）→ 动态注册为 mahjong 子模块解相对 import →
实例级 MethodType 绑定基线 _detect_melds（其余方法全生产代码）。

运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1610/DD/byte_equiv_evidence_1730.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES

BASE_COMMIT = "ef71950"
FROZEN = HERE / "_tm_melds_frozen_ef71950.py"
ARCHIVED_JSON = HERE / "byte_equiv_evidence_1730.json"

LEDGER_OFF = ("0", "false", "off", "no", "")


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
    """git show ef71950 提取基线 tm_melds（落盘冻结文件缓存；subprocess 失败 shell 兜底）。"""
    if not FROZEN.exists() or FROZEN.stat().st_size < 1000:
        try:
            src = subprocess.check_output(
                ["git", "show", f"{BASE_COMMIT}:mahjong/tm_melds.py"],
                cwd=str(ROOT), encoding="utf-8")
        except Exception:
            src = subprocess.check_output(
                f'git -C "{ROOT}" show {BASE_COMMIT}:mahjong/tm_melds.py',
                shell=True, encoding="utf-8")
        FROZEN.write_text(src, encoding="utf-8")
    src = FROZEN.read_text(encoding="utf-8")
    modname = "mahjong.baseline_tm_melds_1730"
    mod = types.ModuleType(modname)
    mod.__dict__["__name__"] = modname
    mod.__dict__["__package__"] = "mahjong"   # 允许 exec 内的相对 import（from .tm_geometry import ...）
    sys.modules[modname] = mod
    exec(compile(src, "ef71950_tm_melds.py", "exec"), mod.__dict__)
    return mod


def _new_mem():
    copies = {str(t): 4 for t in BASIC_TILE_NAMES}
    return TableMemory(copies, ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)


def _run_scenarios(baseline_detect) -> dict:
    """当前开关环境下跑全部 5 场景，返回与在库 json scenarios 同构的块。"""
    scenarios = {}
    for name, seed in SCENARIOS:
        mem_base = _new_mem()
        mem_base._detect_melds = types.MethodType(baseline_detect, mem_base)
        seed(mem_base)
        base_entries = [json.dumps(dict(m), ensure_ascii=False, sort_keys=False) for m in mem_base.melds]
        base_api = _api_payload(mem_base)

        mem_cur = _new_mem()
        seed(mem_cur)
        cur_entries = [json.dumps(dict(m), ensure_ascii=False, sort_keys=False) for m in mem_cur.melds]
        cur_api = _api_payload(mem_cur)

        entries_same = base_entries == cur_entries
        api_same = base_api == cur_api
        ok = entries_same and api_same and (len(base_entries) > 0 or name == "no_meld")
        scenarios[name] = {
            "melds_byte_identical": entries_same,
            "api_payload_byte_identical": api_same,
            "byte_identical": ok,
            "n_melds_baseline": len(base_entries),
            "api_payload_baseline": base_api,
            "api_payload_current": cur_api,
            "first_diff_note": "" if (entries_same and api_same) else
            "entries_diff" if not entries_same else "api_diff",
        }
    return scenarios


def _verdict(scenarios: dict) -> str:
    return "BYTE_IDENTICAL" if all(s["byte_identical"] for s in scenarios.values()) else "MISMATCH"


def _gang_ledger_delta(baseline_detect) -> dict:
    """1730 轮核心增量：MAHJONG_GANG_SOURCE_LEDGER 开关只改账行、不改条目字节。

    gang_visual4（4 张明牌杠 prev=None、无 claimed 弃牌证据）：
      关=1 笔 absorbed（no_prev_evidence，1730 前口径）；开=0 笔打牌 + gang_skipped 审计行。
    peng_absorb 对照：peng 非杠类，开关两态账行必须逐字段相同。
    """
    delta = {}
    # 前置：条目字节对 GANG_SOURCE 开关不敏感（B vs C 的 api_payload_current 逐场景相同）
    os.environ["MAHJONG_MELD_LEDGER"] = "1"
    os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = "0"
    scen_b = _run_scenarios(baseline_detect)
    os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = "1"
    scen_c = _run_scenarios(baseline_detect)
    delta["entries_stable_across_gang_source_flag"] = all(
        scen_b[n]["api_payload_current"] == scen_c[n]["api_payload_current"]
        for n, _ in SCENARIOS)

    # 账行差：每个状态新开 mem 重放（GANG_SOURCE 在 meld_ledger_rows() 调用时读取）
    def _claim_rows():
        rows = mem.meld_ledger_rows()
        return [r for r in rows if r["kind"] in ("absorbed", "gang_skipped")]

    os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = "0"
    mem = _new_mem()
    _seed_gang(mem)
    gang_off = _claim_rows()
    os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = "1"
    mem = _new_mem()
    _seed_gang(mem)
    gang_on = _claim_rows()
    delta["gang_visual4"] = {
        "gang_source_off_rows": gang_off,
        "gang_source_on_rows": gang_on,
        "play_rows_off": sum(1 for r in gang_off if r["kind"] == "absorbed"),
        "play_rows_on": sum(1 for r in gang_on if r["kind"] == "absorbed"),
        "skipped_rows_on": sum(1 for r in gang_on if r["kind"] == "gang_skipped"),
    }
    # 对照组：peng 账行不受开关影响
    os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = "0"
    mem = _new_mem()
    _seed_peng(mem)
    peng_off = _claim_rows()
    os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = "1"
    mem = _new_mem()
    _seed_peng(mem)
    peng_on = _claim_rows()
    delta["peng_absorb_control"] = {
        "rows_identical_across_gang_source_flag": peng_off == peng_on,
        "n_rows": len(peng_off),
    }
    return delta


def main() -> int:
    baseline_detect = build_baseline_mod().TableMemoryMeldsMixin._detect_melds
    archived = json.loads(ARCHIVED_JSON.read_text(encoding="utf-8")) if ARCHIVED_JSON.exists() else None

    # A态 off（默认）：必须复现在库 json
    os.environ["MAHJONG_MELD_LEDGER"] = "0"
    os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = "0"
    off_scen = _run_scenarios(baseline_detect)
    off_block = {"baseline_commit": BASE_COMMIT, "api_byte_compare": True,
                 "scenarios": off_scen, "verdict": _verdict(off_scen)}
    off_matches = (archived == off_block) if archived is not None else False

    # B/C 态反证 + gang_source 账行差
    os.environ["MAHJONG_MELD_LEDGER"] = "1"
    os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = "0"
    on_scen = _run_scenarios(baseline_detect)
    on_block = {"verdict": _verdict(on_scen), "scenarios": on_scen}
    delta = _gang_ledger_delta(baseline_detect)

    g4 = delta["gang_visual4"]
    expectations = {
        "off_verdict_is_BYTE_IDENTICAL": off_block["verdict"] == "BYTE_IDENTICAL",
        "off_block_matches_archived_json": off_matches,
        "on_verdict_is_MISMATCH": on_block["verdict"] == "MISMATCH",
        "entries_stable_across_gang_source_flag": delta["entries_stable_across_gang_source_flag"],
        "gang_play_rows_off_is_1": g4["play_rows_off"] == 1,
        "gang_play_rows_on_is_0": g4["play_rows_on"] == 0,
        "gang_skipped_row_on_with_unknown_source": bool(g4["gang_source_on_rows"]) and
        g4["gang_source_on_rows"][0].get("reason_code") == "gang_source:unknown_no_discard_evidence",
        "peng_rows_identical_across_flag": delta["peng_absorb_control"]["rows_identical_across_gang_source_flag"],
    }
    out = {
        "baseline_commit": BASE_COMMIT,
        "api_byte_compare": True,
        "states": {
            "off": {"env": {"MAHJONG_MELD_LEDGER": "0", "MAHJONG_GANG_SOURCE_LEDGER": "0"},
                    "scenarios": off_scen, "verdict": off_block["verdict"]},
            "on": {"env": {"MAHJONG_MELD_LEDGER": "1", "MAHJONG_GANG_SOURCE_LEDGER": "0"},
                   "scenarios": on_scen, "verdict": on_block["verdict"]},
            # C态（双开）条目与 B态逐字节相同（见 entries_stable_across_gang_source_flag），
            # 场景块不再重复落，账行差单独见 gang_source_ledger_delta_1730。
        },
        "gang_source_ledger_delta_1730": delta,
        "reproduces_archived_json": off_matches,
        "expectations": expectations,
        "verdict": "PASS" if all(expectations.values()) else "FAIL",
    }
    # 复原默认关（脚本退出前不留环境脏态——对同进程后续调用无影响，纯卫生）
    os.environ["MAHJONG_MELD_LEDGER"] = "0"
    os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = "0"
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
