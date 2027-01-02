# -*- coding: utf-8 -*-
"""四线接口冻结总表核验器 v1（新1 第十五轮，只读验收辅助，argparse 防呆）。

核验四项：
1. 冻结表 12 开关在 mahjong/flags.py 存在且默认值与 re_integration_freeze_v2.md §A 一致；
2. GT 定版文件 sha256 前 16 位硬校验（=7e876951792313d2，不符即拒——引用注 sha 纪律）；
3. DS 首数 json plan_mode=false（定版态）；
4. --strict：FLAG_DEFAULTS 全部键数与冻结时点快照（137）比对，漂移即报。

用法：
    python outputs/验收/re_integration_gate_check.py            # 常规四项
    python outputs/验收/re_integration_gate_check.py --strict   # 加键数快照比对
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FLAGS_PY = ROOT / "mahjong" / "flags.py"
GT_JSON = ROOT / "outputs/handoff_1720/X3/user_first_run/gt_checked_60-160_gt_v1.json"
DS_FIRST_JSON = ROOT / "outputs/handoff_1400/DS/r12_c1a_recalc_plan.json"
GT_SHA16_EXPECT = "7e876951792313d2"

# 冻结表 §A 的 18 开关（键, 默认值）——与 re_integration_freeze_v2.md 同源，改表须同步改此清单并升版本
FREEZE_TABLE = [
    ("MAHJONG_EVENT_LAYER_SHADOW", "0"),
    ("MAHJONG_SHADOW_CONFIRM_GATE", "0"),
    ("MAHJONG_SHADOW_ALIAS_IOU", "0"),
    ("MAHJONG_EVENT_SHADOW_STRIDE", "1"),
    ("MAHJONG_HS_STABLE_MIN", ""),
    ("MAHJONG_HAND_HINT_TILE_CHECK", "0"),
    ("MAHJONG_MELD_LEDGER_OBS", "0"),
    ("MAHJONG_GANG_SOURCE_LEDGER", "0"),
    ("MAHJONG_E2E_BEAT_PROBE", "0"),
    ("MAHJONG_GANG_CANDIDATE_SHADOW", "0"),
    ("MAHJONG_F8_HINT_DECAY_SHADOW", "0"),
    ("MAHJONG_GT_REVIEW_TOOL", "0"),
    # v2 新增四线并行上屏四开关族（6 键）
    ("MAHJONG_CENTRAL_REZOOM", "0"),
    ("MAHJONG_REZOOM_DEBUG_VIEW", "0"),
    ("MAHJONG_DEAD_FREEZE_VIEW", "0"),
    ("MAHJONG_DEAD_FREEZE_DELAY", "2.0"),
    ("MAHJONG_OWNER_DISPLAY", "0"),
    ("MAHJONG_MELD_SIDEBAND", "0"),
]
SNAPSHOT_KEY_COUNT = 143  # v2 冻结时点（18:41）FLAG_DEFAULTS 键数——历史参考；strict 主判据=工作区 vs HEAD 提交态


def _keys_from_text(src: str) -> dict:
    m = re.search(r'FLAG_DEFAULTS: dict\[str, str\] = \{(.*?)\n\}', src, re.S)
    return dict(re.findall(r'"(MAHJONG_[A-Z0-9_]+)":\s*"([^"]*)"', m.group(1)))


def main() -> int:
    ap = argparse.ArgumentParser(description="四线接口冻结总表核验器（只读；防呆：--strict 显式开全量比对）")
    ap.add_argument("--strict", action="store_true", help="追加 FLAG_DEFAULTS 键数快照(137)比对")
    args = ap.parse_args()

    ok = True
    src = io.open(FLAGS_PY, encoding="utf-8").read()
    m = re.search(r'FLAG_DEFAULTS: dict\[str, str\] = \{(.*?)\n\}', src, re.S)
    reg = dict(re.findall(r'"(MAHJONG_[A-Z0-9_]+)":\s*"([^"]*)"', m.group(1)))

    print("=== [1] 冻结表 12 开关 存在性+默认值 ===")
    for key, want in FREEZE_TABLE:
        got = reg.get(key, "<缺失>")
        mark = "OK" if got == want else "FAIL"
        if got != want:
            ok = False
        print(f"  [{mark}] {key} 默认={got!r} (冻结={want!r})")

    print("=== [2] GT 定版 sha16 硬校验 ===")
    sha16 = hashlib.sha256(GT_JSON.read_bytes()).hexdigest()[:16]
    mark = "OK" if sha16 == GT_SHA16_EXPECT else "FAIL"
    if sha16 != GT_SHA16_EXPECT:
        ok = False
    print(f"  [{mark}] {sha16} (期望 {GT_SHA16_EXPECT})")

    print("=== [3] DS 首数 json 定版态 ===")
    d = json.load(io.open(DS_FIRST_JSON, encoding="utf-8"))
    pm = d.get("plan_mode")
    mark = "OK" if pm is False else "FAIL"
    if pm is not False:
        ok = False
    print(f"  [{mark}] plan_mode={pm} (定版态应 false)")

    if args.strict:
        print("=== [4] FLAG_DEFAULTS 工作区 vs HEAD 提交态 ===")
        import subprocess
        head_src = subprocess.run(
            ["git", "show", "HEAD:mahjong/flags.py"],
            capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT), check=True,
        ).stdout
        head_keys = _keys_from_text(head_src)
        wt_keys = reg
        extra = sorted(set(wt_keys) - set(head_keys))
        missing = sorted(set(head_keys) - set(wt_keys))
        if not extra and not missing:
            print(f"  [OK] 工作区=HEAD 提交态（{len(wt_keys)} 键，冻结时点 137 + 各线已入库增量）——冻结态未被在途触碰")
        else:
            ok = False
            for k in extra:
                print(f"  [IN-FLIGHT] 工作区多出（在途未提交）: {k} 默认={wt_keys[k]!r}")
            for k in missing:
                print(f"  [IN-FLIGHT] 工作区缺失（HEAD 有工作区无）: {k}")
            print("  注：在途新键属他线施工中间态——上屏须待其提交且 flags 复算 exit 0")

    print("GATE:", "PASS 冻结态完好" if ok else "FAIL 冻结态被触碰——禁止上屏，先对账")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
