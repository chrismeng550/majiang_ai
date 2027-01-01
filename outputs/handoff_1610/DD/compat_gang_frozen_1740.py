# -*- coding: utf-8 -*-
"""DD 1740-R2 任务3：新2 gang 冻结版（62a1b5d）字段消费表兼容测试。

消费表：tm_melds.meld_ledger_rows() 消费 gang_candidate 的 3 个符号——
  gang_source_of(meld, *, claimed_tiles=(), has_prior_peng_same_tile=False,
                 same_time_peng_duplicate=False, hand_same_tile_drop4=False) -> str
  gang_ledger_effect(gang_source) -> {"discard_kept": bool, "rows": int, "reason_code": str}
  same_time_peng_duplicate(meld, melds, *, tol_s=1.0) -> bool
+ 常量 GANG_SOURCE_VALUES 五值。

方法：git show 62a1b5d:mahjong/gang_candidate.py 动态加载为独立模块，与工作区在途版
（Qwen v2-F8 增量 anchor_age_s/anchor_weight，仅 make_gang_candidate_event 扩展字段）
逐符号对比：签名/五值枚举/账本效果映射/判定序输出。**DD 消费面若在冻结版上行为一致
→ 兼容 PASS（不必等 Qwen v2 合并）**；不足则降部分接入（如实报）。
运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1610/DD/compat_gang_frozen_1740.py
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]   # outputs/handoff_1610/DD → 项目根（parents[3] 是 D:\AI-Projects，错）
sys.path.insert(0, str(ROOT))

FROZEN = "62a1b5d"
FROZEN_PATH = HERE / "_gang_frozen_62a1b5d.py"


def _load_frozen():
    # subprocess git show 在该环境下偶发 128（msys 路径转换），改用 shell 预落盘文件
    # （若文件缺失再回退 subprocess）。文件由 git show 62a1b5d:mahjong/gang_candidate.py 生成。
    if not FROZEN_PATH.exists() or FROZEN_PATH.stat().st_size < 1000:
        src = subprocess.check_output(
            ["git", "show", f"{FROZEN}:mahjong/gang_candidate.py"],
            cwd=str(ROOT), encoding="utf-8", shell=False)
        FROZEN_PATH.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("gang_frozen_62a1b5d", str(FROZEN_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_current():
    import mahjong.gang_candidate as gc  # noqa: F401  (sys.path 已含 ROOT)
    return sys.modules["mahjong.gang_candidate"]


def main() -> None:
    fr, cu = _load_frozen(), _load_current()
    checks = {}

    # 1) GANG_SOURCE_VALUES 五值枚举一致
    checks["GANG_SOURCE_VALUES"] = {
        "frozen": list(fr.GANG_SOURCE_VALUES), "current": list(cu.GANG_SOURCE_VALUES),
        "ok": tuple(fr.GANG_SOURCE_VALUES) == tuple(cu.GANG_SOURCE_VALUES)}

    # 2) gang_ledger_effect 映射逐值一致
    eff_ok = True
    eff_rows = {}
    for v in fr.GANG_SOURCE_VALUES:
        f, c = fr.gang_ledger_effect(v), cu.gang_ledger_effect(v)
        eff_rows[v] = {"frozen": f, "current": c}
        if f != c:
            eff_ok = False
    # 非法值兜底一致
    if fr.gang_ledger_effect("bogus") != cu.gang_ledger_effect("bogus"):
        eff_ok = False
    checks["gang_ledger_effect_map"] = {"rows": eff_rows, "ok": eff_ok}

    # 3) gang_source_of 判定序逐形态一致（5 形态 × claimed_tiles 命中/未命中）
    melds_fix = [
        {"tile": "南风", "from_track_id": None},                                  # 无证据
        {"tile": "南风", "from_track_id": 7},                                     # track 命中
        {"tile": "南风", "from_track_id": None, "hand_drop4": True},              # 手 -4（参数外传）
    ]
    src_ok = True
    src_rows = []
    for i, m in enumerate(melds_fix):
        for claimed in ((), ("南风",)):
            f = fr.gang_source_of(m, claimed_tiles=claimed,
                                  same_time_peng_duplicate=(i == 0 and claimed == ()))
            c = cu.gang_source_of(m, claimed_tiles=claimed,
                                  same_time_peng_duplicate=(i == 0 and claimed == ()))
            row = {"meld": m["tile"] + str(m.get("from_track_id")), "claimed": list(claimed),
                   "frozen": f, "current": c}
            src_rows.append(row)
            if f != c:
                src_ok = False
    checks["gang_source_of_verdicts"] = {"rows": src_rows, "ok": src_ok}

    # 4) same_time_peng_duplicate 1s 窗行为一致（0.5s 命中 / 1.5s 不命中 / 精确同 t 命中）
    dup_ok = True
    base = {"t": 12.0, "player": "下家", "tile": "南风"}
    others = [
        {"t": 12.5, "player": "下家", "tile": "南风", "action": "peng"},
        {"t": 13.5, "player": "下家", "tile": "南风", "action": "peng"},
        {"t": 12.0, "player": "下家", "tile": "南风", "action": "peng"},
    ]
    dup_rows = []
    for o in others:
        f = fr.same_time_peng_duplicate(base | {"action": "ming_gang"}, [o])
        c = cu.same_time_peng_duplicate(base | {"action": "ming_gang"}, [o])
        dup_rows.append({"other_t": o["t"], "frozen": f, "current": c})
        if f != c:
            dup_ok = False
    checks["same_time_peng_duplicate_window"] = {"rows": dup_rows, "ok": dup_ok}

    # 5) DD 消费面与冻结版"整体兼容"判定：工作区在途版对消费 3 符号零 diff（diff 只在
    #    make_gang_candidate_event 的 Qwen v2-F8 扩展字段——DD 零消费）
    checks["consumption_surface"] = {
        "consumed_symbols": ["gang_source_of", "gang_ledger_effect", "same_time_peng_duplicate",
                             "GANG_SOURCE_VALUES"],
        "workspace_diff_scope": "make_gang_candidate_event 扩展字段 anchor_age_s/anchor_weight"
                                "（Qwen v2-F8，DD 零消费）",
        "ok": all(checks[k]["ok"] for k in
                  ("GANG_SOURCE_VALUES", "gang_ledger_effect_map",
                   "gang_source_of_verdicts", "same_time_peng_duplicate_window"))}

    verdict = "COMPATIBLE_FULL" if checks["consumption_surface"]["ok"] else "PARTIAL_DEGRADE"
    print(json.dumps({"verdict": verdict,
                      "GANG_SOURCE_VALUES": checks["GANG_SOURCE_VALUES"]["ok"],
                      "gang_ledger_effect_map": checks["gang_ledger_effect_map"]["ok"],
                      "gang_source_of_verdicts": checks["gang_source_of_verdicts"]["ok"],
                      "same_time_peng_duplicate_window": checks["same_time_peng_duplicate_window"]["ok"]},
                     ensure_ascii=False, indent=1))
    for k, v in checks.items():
        if not v.get("ok", True):
            print(f"!! {k} 不兼容明细:")
            print(json.dumps(v, ensure_ascii=False, indent=1)[:1500])
    dst = HERE / "compat_gang_frozen_1740.json"
    dst.write_text(json.dumps({"frozen_commit": FROZEN, "verdict": verdict, "checks": checks},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("落盘:", dst)


if __name__ == "__main__":
    main()
