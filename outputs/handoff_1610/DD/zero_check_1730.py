# -*- coding: utf-8 -*-
"""DD 1730 归零验证：dense_100_145 段 no_prev 行构成 + gang_skipped 审计行。

口径纠正依据：reason_codes_v1.md v1.1 §4 —— peng no_prev（3 张可见真明碰、
弃牌未跟踪）记显式 unknown 行是账本第一性原理的正确口径，不算多记；
只有杠类无弃牌证据却记吸收行才是多记。本脚本逐行打印构成作数字证据。

运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1610/DD/zero_check_1730.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["MAHJONG_MELD_LEDGER"] = "1"
os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))

import reconcile_1720 as R  # noqa: E402

data = R.dd_ledger_rows(R.CACHES["dense_100_145"])
rows = data["rows"]

absorbed = [r for r in rows if r.get("kind") == "absorbed"]
skipped = [r for r in rows if r.get("kind") == "gang_skipped"]
river = [r for r in rows if r.get("kind") == "river"]
no_prev = [r for r in absorbed if r.get("reason_code") == "no_prev_evidence"]

print("== dense_100_145 (MAHJONG_MELD_LEDGER=1, MAHJONG_GANG_SOURCE_LEDGER=1)")
print("absorbed:", len(absorbed), " river:", len(river), " gang_skipped:", len(skipped))
for r in skipped:
    print("   [gang_skipped] account=%s | reason=%s" % (r.get("account"), r.get("reason_code")))
print("no_prev absorbed rows:", len(no_prev))
for r in no_prev:
    print("   [no_prev] account=%s | action=%s | tile=%s | player=%s"
          % (r.get("account"), r.get("action"), r.get("tile"), r.get("player")))

gang_no_prev = [r for r in no_prev if str(r.get("action") or "") in ("gang", "ming_gang")]
peng_no_prev = [r for r in no_prev if str(r.get("action") or "") == "peng"]
print()
print("杠类 no_prev（多记，判据要求归零）:", len(gang_no_prev))
print("peng no_prev（口径纠正后不算多记，显式 unknown 行）:", len(peng_no_prev))
verdict = "PASS" if len(gang_no_prev) == 0 else "FAIL"
print("判据：杠类多记归零 →", verdict)

out_path = HERE / "zero_check_1730.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({
        "segment": "dense_100_145",
        "flags": {"MAHJONG_MELD_LEDGER": "1", "MAHJONG_GANG_SOURCE_LEDGER": "1"},
        "absorbed": len(absorbed),
        "river": len(river),
        "gang_skipped": len(skipped),
        "gang_skipped_detail": [
            {"account": r.get("account"), "reason_code": r.get("reason_code")} for r in skipped],
        "no_prev_total": len(no_prev),
        "no_prev_gang": len(gang_no_prev),
        "no_prev_peng": len(peng_no_prev),
        "no_prev_detail": [
            {"account": r.get("account"), "action": r.get("action"), "tile": r.get("tile"),
             "player": r.get("player")} for r in no_prev],
        "verdict": verdict,
    }, f, ensure_ascii=False, indent=1)
print("落盘:", out_path)
