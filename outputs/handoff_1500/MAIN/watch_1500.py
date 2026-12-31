"""看门狗 r26（交接1500轮 + 1400/DS 遗留）：只判断交付完整性，不审阅不抢跑。

判据（与 1400 看门狗一致）：
- report.md 存在 且 落盘 >= STABLE_MIN 分钟未被改写  -> REVIEWABLE（可审）
- report.md 存在但仍在改写窗内                              -> STABILIZING
- 目录存在但无 report.md                                    -> IN_PROGRESS（或未开工若目录空）
- 目录不存在                                                -> NOT_STARTED
- 已 REVIEWABLE 且有 .mainline_reviewed                      -> REVIEWED
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone

STABLE_MIN = 10.0
TARGETS = [
    ("1400", "DS"),
    ("1500", "RT"),
    ("1500", "DD"),
    ("1500", "GEMMA"),
]

ROOT = r"D:\ai\majiang_ai\outputs"


def probe(round_no: str, model: str) -> dict:
    d = os.path.join(ROOT, f"handoff_{round_no}", model)
    out = {"round": round_no, "model": model, "dir": d}
    if not os.path.isdir(d):
        out["status"] = "NOT_STARTED"
        return out
    report = os.path.join(d, "report.md")
    if not os.path.isfile(report):
        # 目录内容概览：判断是空目录(未产出)还是有中间产物(在途)
        entries = []
        for name in sorted(os.listdir(d)):
            p = os.path.join(d, name)
            if name in ("__pycache__", ".pytest_tmp", ".pytest_full") or name.startswith(".pytest"):
                continue
            entries.append((name, os.path.getmtime(p) if os.path.isfile(p) else "dir"))
        out["status"] = "IN_PROGRESS" if entries else "EMPTY_DIR"
        out["files"] = [n for n, _ in entries]
        return out
    mtime = os.path.getmtime(report)
    age_min = (time.time() - mtime) / 60.0
    reviewed = os.path.isfile(os.path.join(d, ".mainline_reviewed"))
    out["report_mtime"] = datetime.fromtimestamp(mtime, timezone.utc).astimezone().strftime("%H:%M:%S")
    out["age_min"] = round(age_min, 1)
    if reviewed:
        out["status"] = "REVIEWED"
    elif age_min >= STABLE_MIN:
        out["status"] = "REVIEWABLE"
    else:
        out["status"] = "STABILIZING"
        out["review_at"] = datetime.fromtimestamp(mtime + STABLE_MIN * 60, timezone.utc).astimezone().strftime("%H:%M:%S")
    return out


def main() -> None:
    results = [probe(r, m) for r, m in TARGETS]
    print(json.dumps(results, ensure_ascii=False, indent=1))
    reviewable = [x for x in results if x["status"] == "REVIEWABLE"]
    print("\nSUMMARY:", " ".join(f"{x['round']}/{x['model']}={x['status']}" for x in results))
    print("REVIEWABLE:", reviewable if reviewable else "none")


if __name__ == "__main__":
    sys.exit(main())
