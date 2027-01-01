# -*- coding: utf-8 -*-
"""新2 C 线：F8 漏检错锚 diagnostics 的离线触发频次统计（纯只读，不接生产）。

口径：
- 影子 hint 表（Qwen 1710 shadow_tables）：hints total / consumed / expired（= 无对应 discard 候选）；
  以及 hint→consume 的延迟分布（latency = consumed_candidate.t_first - hint.t）。
- 用 ``mahjong.gang_candidate.hint_timeout_weight`` 的降权曲线算「有多少 hint 会被超时降权」。
- 占位：缓存段 hand 单张消失事件（未作判据，只作探索）。

输出：outputs/新2/f8_diagnostics_stats.json
运行：.venv/Scripts/python.exe -X utf8 outputs/新2/f8_diagnostics_stats.py
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mahjong.gang_candidate import (  # noqa: E402
    F8_HINT_FULL_UNTIL_S, F8_HINT_ZERO_AT_S, hint_timeout_weight,
)

HERE = Path(__file__).resolve().parent
SHADOW_DIR = ROOT / "outputs/handoff_1710/QWEN"
CACHES = {
    "dense_40_100_s3": ROOT / "outputs/pkg_live/cache_dyn_40_100_s3.pkl",
    "sparse_40_100_v5": ROOT / "outputs/pkg_live/cache_dyn_40_100_v5.pkl",
    "dense_100_145_s3": ROOT / "outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl",
}


def _assert_no_holdout(p: Path) -> None:
    assert "280_320" not in p.name and "280_320" not in str(p), "HOLDOUT_FORBIDDEN"


def shadow_hint_stats() -> dict:
    per = {}
    for fn in ("shadow_tables_dense_40_100.json", "shadow_tables_sparse_40_100.json",
               "shadow_tables_dense_100_145.json"):
        p = SHADOW_DIR / fn
        _assert_no_holdout(p)
        d = json.loads(p.read_text(encoding="utf-8"))
        cands = {c.get("ceid"): c for c in d["candidates"]}
        rows = []
        # 消费时刻以 track_links(consumes_hint).t 为准（= 影子把 hint 绑到候选的那一帧），
        # 不用 candidate.t_first（候选可早于 hint 出现，差值会为负，语义不是「超时」）。
        link_t = {}
        for l in d.get("track_links") or []:
            if l.get("kind") == "consumes_hint" and isinstance(l.get("left"), list) \
                    and l["left"][0] == "hint":
                link_t.setdefault(int(l["left"][1]), []).append(float(l["t"]))
        for h in d.get("hints") or []:
            cb = cands.get(h.get("consumed_by"))
            ts = link_t.get(int(h.get("oid") or 0)) or []
            age = None if not ts else round(ts[0] - float(h.get("t")), 3)
            w = None if age is None else hint_timeout_weight(age)
            rows.append({"t": h.get("t"), "tile": h.get("tile"), "consumed": cb is not None,
                         "age_at_consume_s": age, "weight_at_consume": w,
                         "downweighted": (w is not None and w < 1.0)})
        per[fn] = rows
    allrows = [r for v in per.values() for r in v]
    hints_total = len(allrows)
    hints_expired = sum(1 for r in allrows if not r["consumed"])
    consumed = [r for r in allrows if r["consumed"]]
    return {
        "per_file": per,
        "hints_total": hints_total,
        "hints_consumed": len(consumed),
        "hints_expired_no_candidate": hints_expired,
        "expired_rate": round(hints_expired / hints_total, 4) if hints_total else None,
        "consumed_age_s": [r["age_at_consume_s"] for r in consumed],
        "consumed_downweighted": sum(1 for r in consumed if r["downweighted"]),
        "curve": {"full_until_s": F8_HINT_FULL_UNTIL_S, "zero_at_s": F8_HINT_ZERO_AT_S},
    }


def cache_hand_event_stats() -> dict:
    out = {}
    for name, p in CACHES.items():
        _assert_no_holdout(p)
        d = pickle.loads(p.read_bytes())
        n = len(d)
        single = 0
        no_match = 0
        for i in range(1, n):
            h0 = Counter(str(t) for t in (d[i - 1].get("hand") or []) if t)
            h1 = Counter(str(t) for t in (d[i].get("hand") or []) if t)
            rem = h0 - h1
            if sum(rem.values()) == 1:
                single += 1
                tile = next(iter(rem))
                win = [y for y in d[i:] if float(y["t"]) - float(d[i]["t"]) <= 5.0]
                hit = any(any(str(r.get("tile")) == tile for r in (y.get("rows") or [])) for y in win)
                if not hit:
                    no_match += 1
        out[name] = {"frames": n, "hand_single_removal_events": single,
                     "no_table_match_within_5s": no_match,
                     "rate": round(no_match / single, 4) if single else None}
    return out


def main() -> None:
    res = {"shadow_hint": shadow_hint_stats(), "cache_hand_events_exploratory": cache_hand_event_stats()}
    (HERE / "f8_diagnostics_stats.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
