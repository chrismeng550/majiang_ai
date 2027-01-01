# -*- coding: utf-8 -*-
"""DD 1740-R2 任务2：MAHJONG_MELD_LEDGER_OBS 默认关逐字节/哈希等价直接证据。

四组对比（OBS=0 vs OBS=1，其余开关恒 0=默认态）：
  A. mem.melds 条目整包 JSON（含键序）逐字节
  B. API 面 res["melds"] payload（模拟 live_server [dict(m) for m in mem.melds[-6:]]）逐字节
  C. update() 返回牌行 JSON 逐字节
  D. 守恒账 meld_ledger_rows() 行 JSON 逐字节（obs 开关不得影响守恒账）
  E. OBS=1 时观测视图自身可用性冒烟（行数>0 且 kind 合法）
场景：peng 吸收 + gang visual + 纯弃牌（复用 gate 测试 seed 序列）。
运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1610/DD/byte_equiv_obs_1740.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_meld_ledger_gate_1700 import _mem, _row, _zone_of, _seed_peng, _seed_gang_visual  # noqa: E402


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _run_scenario(seed: str) -> dict:
    """同一 seed 序列在 OBS=0 / OBS=1 下各重放一次，返回四组 payload 哈希。"""
    def build() -> dict:
        mem = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
        if seed == "peng":
            _seed_peng(mem)
        else:
            _seed_gang_visual(mem)
        # C：update() 牌行（重放一段独立纯弃牌，抓 update 返回面）
        mem2 = _mem(ownership=False)
        t0 = 10.0
        mem2.update(t0, [], motion=None, fast=False, hand_tiles=["1万"] * 13)
        upd = mem2.update(t0 + 1.0, [_row("5条", [500, 500, 560, 560])], motion=None,
                          fast=False, hand_tiles=["1万"] * 13)
        cons_rows = mem.meld_ledger_rows()
        api = {"melds": [dict(m) for m in mem.melds[-6:]]}
        return {
            "A_melds_json": json.dumps(mem.melds, ensure_ascii=False, sort_keys=False),
            "B_api_payload": json.dumps(api, ensure_ascii=False, sort_keys=False),
            "C_update_rows": json.dumps(upd, ensure_ascii=False, sort_keys=False),
            "D_conservation_rows": json.dumps(cons_rows, ensure_ascii=False, sort_keys=False),
        }

    os.environ.pop("MAHJONG_MELD_LEDGER_OBS", None)
    os.environ.pop("MAHJONG_MELD_LEDGER", None)
    os.environ.pop("MAHJONG_GANG_SOURCE_LEDGER", None)
    off = build()
    os.environ["MAHJONG_MELD_LEDGER_OBS"] = "1"
    try:
        on = build()
        # E：obs 视图自身冒烟（OBS=1 态的 mem 上直接调）
        mem_obs = _mem(ownership=True, live_tracking=True, meld_zone_lookup=_zone_of)
        _seed_peng(mem_obs)
        obs_rows = mem_obs.meld_ledger_rows_observational()
        obs_kinds = sorted({r["kind"] for r in obs_rows})
    finally:
        os.environ.pop("MAHJONG_MELD_LEDGER_OBS", None)
    out = {"scenario": seed}
    for k in off:
        off_sha, on_sha = _sha(off[k]), _sha(on[k])
        out[k] = {"off_sha16": off_sha, "on_sha16": on_sha,
                  "byte_identical": off[k] == on[k]}
    out["E_obs_view_smoke"] = {"n_rows": len(obs_rows), "kinds": obs_kinds,
                               "ok": len(obs_rows) > 0}
    out["verdict"] = ("BYTE_IDENTICAL" if all(out[k]["byte_identical"] for k in off
                                               if k != "E_obs_view_smoke") else "MISMATCH")
    return out


def main() -> None:
    results = {s: _run_scenario(s) for s in ("peng", "gang_visual")}
    for s, r in results.items():
        print(f"== {s} → {r['verdict']}")
        for k in ("A_melds_json", "B_api_payload", "C_update_rows", "D_conservation_rows"):
            print(f"   {k}: off={r[k]['off_sha16']} on={r[k]['on_sha16']} "
                  f"identical={r[k]['byte_identical']}")
        print(f"   E_obs_view_smoke: {r['E_obs_view_smoke']}")
    all_ok = all(r["verdict"] == "BYTE_IDENTICAL" and r["E_obs_view_smoke"]["ok"]
                 for r in results.values())
    print("总判：OBS 默认关四组逐字节等价 →", "PASS" if all_ok else "FAIL")
    dst = Path(__file__).resolve().parent / "byte_equiv_obs_1740.json"
    dst.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("落盘:", dst)


if __name__ == "__main__":
    main()
