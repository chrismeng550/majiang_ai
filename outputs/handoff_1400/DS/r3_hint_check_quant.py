# -*- coding: utf-8 -*-
"""DS 修复轮 R3：hint 牌名校验（判据 V6）离线判别力量化——校验前后真假 hint 数对比。

数据源（与 r2_hint_supply_diag.md 同源，60–160s 判据段的可用缓存拼段；145–160s 无缓存）：
- outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl（60–100s；40–60s 仅作 HS 预热，不计 hint）
- outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl（100–145s）

真假口径（对照 r2_hint_supply_diag 与 GT 预标）：
- 发财@67.0 = 真（GT 预标 67.86 发财，Δ0.9s）
- 白板@78.1 = 假（1换1 误检残留机理，R2 已考古）
- 9筒@82.3  = 假（draw 误加后消失，tsumogiri 误判）
- 1筒@137.5 = 未定（gt_v2 扩段待校对；判假为保守方向）

判据 V6：a) reason=discard 且 added 非空（1换1 形态）→ 假；
        b) 产出前 2.0s 手牌观测出现率 < 0.5 → 假；观测窗空 fail-open。
运行：./.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r3_hint_check_quant.py
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from mahjong.live_hand_evidence import HandEvidenceTracker

TRUTH = {
    (67.0, "发财"): "真",
    (78.1, "白板"): "假",
    (82.3, "9筒"): "假",
    (137.5, "1筒"): "未定",
}


def replay(path: str, lo: float, hi: float, label: str, warm_lo: float = None) -> None:
    with open(path, "rb") as f:
        import pickle
        obj = pickle.load(f)
    seg_all = sorted((e for e in obj if (warm_lo or lo) <= e["t"] <= hi),
                     key=lambda e: e["t"])
    tr = HandEvidenceTracker()
    hist: deque = deque()
    hints: list[tuple] = []
    for e in seg_all:
        t = float(e["t"])
        h = e.get("hand") or []
        names = {str(x) for x in h if str(x).strip()}
        in_window = lo <= t <= hi
        rows = [{"tile": x, "box": [100.0 + 50.0 * i, 600.0, 150.0 + 50.0 * i, 670.0],
                 "conf": 0.9} for i, x in enumerate(h)]
        # 观测历史维护（与生产 4.6 块同款）
        hist.append((t, names))
        while hist and t - hist[0][0] > 3.0:
            hist.popleft()
        r = tr.update(t, rows, observe=True, frame_h=720.0)
        d = r.get("discard")
        if d and in_window:
            hints.append((round(t, 1), d, r.get("reason"), list(r.get("added") or []),
                          tuple(hist)))
    print(f"=== {label} ===")
    for t, d, reason, added, hist_at in hints:
        # 判据 V6
        if reason == "discard" and added:
            verdict, why = "假", "form_1v1"
        else:
            seen = sum(1 for ot, nm in hist_at if t - ot <= 2.0 and d in nm)
            total = sum(1 for ot, _ in hist_at if 0.0 <= t - ot <= 2.0)
            rate = (seen / total) if total else 1.0
            if total and rate < 0.5:
                verdict, why = "假", f"obs_rate_low({seen}/{total}={rate:.2f})"
            else:
                verdict, why = "留", f"pass({seen}/{total}={rate:.2f})" if total else "pass(fail-open)"
        truth = TRUTH.get((t, d), "?")
        print(f"  hint t={t} {d} reason={reason} 真值={truth} → 校验={verdict} ({why})")


if __name__ == "__main__":
    replay("outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl", 60, 100, "60-100s", warm_lo=40)
    replay("outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl", 100, 145, "100-145s")
