# -*- coding: utf-8 -*-
"""交接1400看门狗（r25巡检用，只读）：判断 RT/DD/GEMMA/DS 四路交付状态。

判据（与任务书口径一致）：
- report.md 存在 → 已交付候选
- report.md 落盘后 ≥ STABLE_MIN 分钟未再改写 → 稳定可审
- .mainline_reviewed 存在 → 已审阅入库（跳过，不重复审阅）
- 目录不存在/无 report.md → 未开工或未交付：保持等待，不抢跑、不碰其目录

用法: python outputs/handoff_1400/MAIN/watch_1400.py [--json 输出路径]
纯只读，不写任何交付目录（除显式 --json 输出）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # D:/ai/majiang_ai
HANDOFF = ROOT / "outputs" / "handoff_1400"
ROLES = ["RT", "DD", "GEMMA", "DS"]
STABLE_MIN = 10.0


def status_for(role: str, now: float) -> dict:
    d = HANDOFF / role
    if not d.is_dir():
        return {"role": role, "state": "NOT_STARTED", "note": "目录不存在，保持等待不抢跑"}
    report = d / "report.md"
    if not report.is_file():
        others = sorted(p.name for p in d.iterdir() if p.is_file())
        return {"role": role, "state": "NO_REPORT", "files": others,
                "note": "无 report.md，未交付，保持等待"}
    age_min = (now - report.stat().st_mtime) / 60.0
    reviewed = (d / ".mainline_reviewed").is_file()
    if reviewed:
        state = "REVIEWED"
    elif age_min >= STABLE_MIN:
        state = "STABLE_REVIEWABLE"
    else:
        state = "WRITING"
    return {"role": role, "state": state,
            "report_age_min": round(age_min, 1),
            "report_bytes": report.stat().st_size}


def main() -> int:
    as_json = None
    if "--json" in sys.argv:
        as_json = Path(sys.argv[sys.argv.index("--json") + 1])
    now = time.time()
    rows = [status_for(r, now) for r in ROLES]
    for row in rows:
        print(f"{row['role']:>6} {row['state']:<18} "
              + (f"report_age={row.get('report_age_min','-')}min "
                 f"bytes={row.get('report_bytes','-')}" if "state" in row and "report_age_min" in row else row.get("note", "")))
    if as_json:
        as_json.parent.mkdir(parents=True, exist_ok=True)
        as_json.write_text(json.dumps({"checked_at": int(now), "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"json -> {as_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
