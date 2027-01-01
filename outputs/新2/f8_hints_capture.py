# -*- coding: utf-8 -*-
"""新2 C 线第三轮：F8 真机采集脚本 —— hints 触发频次 / age / expired 统计。

用途：真机统一窗口（60–160s，与 DS A/B / RT 追拍 / Qwen 事件层影子共用）打开
``MAHJONG_EVENT_LAYER_SHADOW=1``（Qwen 在线钩子，默认关）后，钩子把每帧证据写
``evidence_*.jsonl``（目录由 ``MAHJONG_EVENT_SHADOW_LOG_DIR`` 指定）。本脚本读该目录/文件：
  - 对 evidence 日志：用 mahjong.event_shadow.replay_log 确定性重放 → 四表 → hints/links；
  - 对离线 shadow_tables JSON：直接读 hints + track_links；
统计每条 hint：出生时刻 t、是否被消费（consumes_hint link 时刻 - 出生 = age）、是否 expired、
按 ``gang_candidate.hint_timeout_weight(age)`` 的降权系数、0.8/1.5/3.0s 分桶、每分钟触发率、
按窗口长度外推达目标样本量（≥60 条 hints）所需窗口数。

用法：
  # 真机采后：读钩子日志目录（自动找 evidence_*.jsonl）
  .venv/Scripts/python.exe -X utf8 outputs/新2/f8_hints_capture.py \
      --dir <MAHJONG_EVENT_SHADOW_LOG_DIR> --json-out outputs/新2/f8_capture_result.json
  # 单文件
  .venv/Scripts/python.exe -X utf8 outputs/新2/f8_hints_capture.py --evidence <evidence_xxx.jsonl>
  # 离线 shadow_tables JSON（冒烟/复核）
  .venv/Scripts/python.exe -X utf8 outputs/新2/f8_hints_capture.py \
      --shadow-tables outputs/handoff_1710/QWEN/shadow_tables_dense_40_100.json
  # 合成自检（保证 consumed / 降权 / expired 三路径都走到）
  .venv/Scripts/python.exe -X utf8 outputs/新2/f8_hints_capture.py --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mahjong import gang_candidate as GC  # noqa: E402

HOLD_OUT = "280_320"
WINDOW_S = 100.0        # 统一窗口 60–160s = 100s
TARGET_HINTS = 60       # 样本量目标（上轮 n=7 不够）
AGE_BUCKETS = (
    ("le_0.8", 0.0, GC.F8_HINT_FULL_UNTIL_S),
    ("0.8_1.5", GC.F8_HINT_FULL_UNTIL_S, 1.5),
    ("1.5_3.0", 1.5, GC.F8_HINT_ZERO_AT_S),
    ("gt_3.0", GC.F8_HINT_ZERO_AT_S, float("inf")),
)
ANCHOR_FLOOR = 0.3


def _assert_not_holdout(path: Path) -> None:
    assert HOLD_OUT not in str(path.name) and HOLD_OUT not in str(path), "留出段禁入"


def _bucket_of(age: float) -> str:
    for name, lo, hi in AGE_BUCKETS:
        if lo < age <= hi or (lo == 0.0 and age == 0.0 and hi > 0.0):
            return name
    return AGE_BUCKETS[-1][0]


def hint_stats_from_tables(tables: Mapping[str, Any], *, source: str = "") -> dict[str, Any]:
    """从影子四表（EventShadow.dump_tables 形状）统计 hints age/expired/降权。

    只统计 **external**（真机 hand_hint 触发）的 hint；影子自产的 internal hint
    （多重集差分内部锚）排除，单独计数 ``n_internal_excluded``。
    """
    hints = list(tables.get("hints") or [])
    links = list(tables.get("track_links") or [])
    # 消费时刻 = consumes_hint link 的 t（不是 candidate.t_first，候选可早于 hint）
    link_t: dict[int, list[float]] = {}
    for l in links:
        try:
            left = l.get("left")
            if l.get("kind") == "consumes_hint" and isinstance(left, (list, tuple)) \
                    and left[0] == "hint":
                link_t.setdefault(int(left[1]), []).append(float(l["t"]))
        except (TypeError, ValueError, IndexError):
            continue
    rows: list[dict[str, Any]] = []
    n_internal = 0
    for h in hints:
        if str(h.get("src") or "") == "internal":
            n_internal += 1
            continue
        try:
            ht = float(h.get("t"))
        except (TypeError, ValueError):
            continue
        oid = int(h.get("oid") or 0)
        consumed = bool(h.get("consumed_by"))
        ages = sorted(link_t.get(oid) or [])
        age = round(ages[0] - ht, 3) if (consumed and ages) else None
        weight = GC.hint_timeout_weight(age) if age is not None else None
        rows.append({
            "oid": oid,
            "t": ht,
            "tile": str(h.get("tile") or ""),
            "src": str(h.get("src") or "external"),
            "consumed": consumed,
            "expired": bool(h.get("expired")),
            "age_at_consume_s": age,
            "weight_at_consume": weight,
            "downweighted": (weight is not None and weight < 1.0),
            "zero_weight": (weight is not None and weight <= 0.0),
            "should_anchor": (None if age is None else GC.hint_should_anchor(age, weight_floor=ANCHOR_FLOOR)),
        })
    st = _summarize(rows, source=source)
    st["n_internal_excluded"] = n_internal
    return st


def _summarize(rows: Sequence[Mapping[str, Any]], *, source: str = "",
               n_frames: int | None = None, t_range: Sequence[float] | None = None) -> dict[str, Any]:
    total = len(rows)
    consumed = [r for r in rows if r["consumed"]]
    expired = [r for r in rows if r["expired"] and not r["consumed"]]
    ages = [float(r["age_at_consume_s"]) for r in consumed if r["age_at_consume_s"] is not None]
    buckets = {name: 0 for name, _, _ in AGE_BUCKETS}
    for a in ages:
        buckets[_bucket_of(a)] += 1
    duration_s = None
    if t_range and len(t_range) == 2 and t_range[1] > t_range[0]:
        duration_s = round(float(t_range[1]) - float(t_range[0]), 3)
    rate_per_min = None
    if duration_s:
        rate_per_min = round(total / (duration_s / 60.0), 4)
    expected_per_window = None if rate_per_min is None else round(rate_per_min * WINDOW_S / 60.0, 2)
    windows_needed = None if not expected_per_window else int(math.ceil(TARGET_HINTS / expected_per_window))
    return {
        "source": source,
        "n_frames": n_frames,
        "duration_s": duration_s,
        "hints_total": total,
        "n_internal_excluded": 0,
        "hints_consumed": len(consumed),
        "hints_expired": len(expired),
        "hints_open": total - len(consumed) - len(expired),
        "expired_rate": round(len(expired) / total, 4) if total else None,
        "consumed_age_s": ages,
        "age_buckets": buckets,
        "consumed_downweighted": sum(1 for r in consumed if r["downweighted"]),
        "consumed_zero_weight": sum(1 for r in consumed if r["zero_weight"]),
        "consumed_should_anchor": sum(1 for r in consumed if r["should_anchor"]),
        "rate_per_min": rate_per_min,
        "expected_per_window_100s": expected_per_window,
        "windows_needed_for_target": windows_needed,
        "target_hints": TARGET_HINTS,
        "window_s": WINDOW_S,
        "rows": list(rows),
    }


def stats_from_evidence(path: Path) -> dict[str, Any]:
    _assert_not_holdout(path)
    from mahjong.event_shadow import replay_log
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    shadow = replay_log(path)
    tables = shadow.dump_tables()
    ts = []
    for l in lines:
        try:
            rec = json.loads(l)
        except json.JSONDecodeError:
            continue
        if rec.get("tab"):
            continue
        if rec.get("t") is not None:
            ts.append(float(rec["t"]))
    st = hint_stats_from_tables(tables, source=f"evidence:{path.name}")
    st["n_frames"] = len(ts)
    if ts:
        st["t_range"] = [min(ts), max(ts)]
        st["duration_s"] = round(max(ts) - min(ts), 3)
        if st["duration_s"] > 0:
            st["rate_per_min"] = round(st["hints_total"] / (st["duration_s"] / 60.0), 4)
            st["expected_per_window_100s"] = round(st["rate_per_min"] * WINDOW_S / 60.0, 2)
            st["windows_needed_for_target"] = (
                int(math.ceil(TARGET_HINTS / st["expected_per_window_100s"]))
                if st["expected_per_window_100s"] else None)
    return st


def stats_from_shadow_tables(path: Path) -> dict[str, Any]:
    _assert_not_holdout(path)
    tables = json.loads(path.read_text(encoding="utf-8"))
    st = hint_stats_from_tables(tables, source=f"shadow_tables:{path.name}")
    # 离线 shadow_tables 不带帧时间轴 → 时长/速率不可知（不瞎估）；速率只在 evidence 真机日志上有
    st["duration_s"] = None
    st["rate_per_min"] = None
    return st


def aggregate(stats_list: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for st in stats_list:
        rows.extend(st.get("rows") or [])
    dur = sum(float(st.get("duration_s") or 0.0) for st in stats_list)
    t_range = None
    trs = [st.get("t_range") for st in stats_list if st.get("t_range")]
    if trs:
        t_range = [min(x[0] for x in trs), max(x[1] for x in trs)]
    agg = _summarize(rows, source="aggregate", t_range=t_range if dur > 0 else None)
    agg["n_internal_excluded"] = sum(int(st.get("n_internal_excluded") or 0) for st in stats_list)
    if dur > 0:
        agg["duration_s"] = round(dur, 3)
        agg["rate_per_min"] = round(len(rows) / (dur / 60.0), 4)
        agg["expected_per_window_100s"] = round(agg["rate_per_min"] * WINDOW_S / 60.0, 2) \
            if agg["rate_per_min"] else None
        agg["windows_needed_for_target"] = (
            int(math.ceil(TARGET_HINTS / agg["expected_per_window_100s"]))
            if agg["expected_per_window_100s"] else None)
    return agg


# ---------------------------------------------------------------------------
# 合成自检：覆盖 consumed(age 0) / 降权(age 2s) / 零权(age 5s) / expired 四条路径
# ---------------------------------------------------------------------------
def _write_smoke_evidence(path: Path) -> None:
    recs: list[dict[str, Any]] = []

    def frame(t: float, **kw: Any) -> None:
        rec = {"t": t, "tracked_rows": [], "hand_tiles": None, "hand_hint": None,
               "melds": [], "turn": None, "greedy_history": []}
        rec.update(kw)
        recs.append(rec)

    base_hand = ["9条", "白板", "2万", "3筒"]
    # 0) hint 1：立即消费（age 0.0 → weight 1.0）
    frame(0.0, hand_tiles=["5万"] + base_hand)
    frame(1.0, hand_tiles=base_hand, hand_hint="5万",
          tracked_rows=[{"track_id": 11, "tile": "5万", "confirmed": True, "first_t": 1.0, "seq": 1}])
    # 1) hint 2：2s 后消费（age 2.0 → weight 0.4545，降权但 ≥0.3 仍可锚）
    frame(30.0, hand_tiles=base_hand + ["2万"], hand_hint="2万")
    frame(32.0, hand_tiles=base_hand + ["2万"],
          tracked_rows=[{"track_id": 21, "tile": "2万", "confirmed": True, "first_t": 32.0, "seq": 2}])
    # 2) hint 3：5s 后消费（age 5.0 → weight 0.0，零权）
    frame(40.0, hand_tiles=base_hand + ["3筒"], hand_hint="3筒")
    frame(45.0, hand_tiles=base_hand + ["3筒"],
          tracked_rows=[{"track_id": 31, "tile": "3筒", "confirmed": True, "first_t": 45.0, "seq": 3}])
    # 3) hint 4：永不消费 → 超 deadline(8s) expired
    frame(50.0, hand_tiles=base_hand + ["9条"], hand_hint="9条")
    for t in (52.0, 54.0, 56.0, 60.0):
        frame(t, hand_tiles=base_hand + ["9条"])
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")


def smoke() -> int:
    out_dir = Path(__file__).resolve().parent / "_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    ev = out_dir / "evidence_smoke.jsonl"
    _write_smoke_evidence(ev)
    st = stats_from_evidence(ev)
    ok = True
    checks = [
        ("hints_total(external) == 4", st["hints_total"] == 4, st["hints_total"]),
        ("internal hints excluded == 1", st["n_internal_excluded"] == 1, st["n_internal_excluded"]),
        ("hints_consumed == 3", st["hints_consumed"] == 3, st["hints_consumed"]),
        ("hints_expired == 1", st["hints_expired"] == 1, st["hints_expired"]),
        ("ages == [0.0, 2.0, >=3.0] (3rd may be consumed by ledger later)",
         len(st["consumed_age_s"]) == 3 and st["consumed_age_s"][0] == 0.0
         and st["consumed_age_s"][1] == 2.0 and st["consumed_age_s"][2] >= 3.0,
         st["consumed_age_s"]),
        ("downweighted == 2 (age2, age5)", st["consumed_downweighted"] == 2, st["consumed_downweighted"]),
        ("zero_weight == 1 (age5)", st["consumed_zero_weight"] == 1, st["consumed_zero_weight"]),
        ("should_anchor == 2 (age0, age2)", st["consumed_should_anchor"] == 2, st["consumed_should_anchor"]),
        ("age_buckets le_0.8=1/1.5=1/gt_3=1",
         st["age_buckets"]["le_0.8"] == 1 and st["age_buckets"]["1.5_3.0"] == 1
         and st["age_buckets"]["gt_3.0"] == 1, st["age_buckets"]),
        ("rate_per_min computed", st["rate_per_min"] is not None and st["rate_per_min"] > 0,
         st["rate_per_min"]),
        ("windows_needed_for_target computed", isinstance(st["windows_needed_for_target"], int),
         st["windows_needed_for_target"]),
    ]
    for name, cond, val in checks:
        print(f"[{'PASS' if cond else 'FAIL'}] {name} :: {val}")
        ok = ok and cond
    (out_dir / "f8_smoke.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out_dir / "f8_smoke.json")
    return 0 if ok else 1


def _discover(dir_path: Path) -> tuple[list[Path], list[Path]]:
    ev = sorted(p for p in dir_path.glob("evidence_*.jsonl") if p.is_file())
    tb = sorted(p for p in dir_path.glob("shadow_tables*.json") if p.is_file())
    return ev, tb


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="F8 hints age/expired 采集（影子）")
    ap.add_argument("--evidence", action="append", default=[], help="evidence_*.jsonl 路径（可多次）")
    ap.add_argument("--shadow-tables", action="append", default=[], help="shadow_tables JSON 路径（可多次）")
    ap.add_argument("--dir", default="", help="钩子日志目录（自动发现 evidence_*.jsonl / shadow_tables*.json）")
    ap.add_argument("--json-out", default="", help="输出 JSON 路径（缺省 outputs/新2/f8_capture_result.json）")
    ap.add_argument("--smoke", action="store_true", help="只跑合成自检")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.smoke:
        return smoke()

    ev_paths = [Path(p) for p in args.evidence]
    tb_paths = [Path(p) for p in args.shadow_tables]
    if args.dir:
        d = Path(args.dir)
        assert d.is_dir(), f"目录不存在: {d}"
        ev, tb = _discover(d)
        ev_paths += ev
        tb_paths += tb
    if not ev_paths and not tb_paths:
        print("没有输入：请给 --evidence / --shadow-tables / --dir（或 --smoke）")
        return 2

    results = []
    for p in ev_paths:
        results.append(stats_from_evidence(p))
    for p in tb_paths:
        results.append(stats_from_shadow_tables(p))
    agg = aggregate(results)
    out = {"per_source": results, "aggregate": agg}
    out_path = Path(args.json_out) if args.json_out else (
        Path(__file__).resolve().parent / "f8_capture_result.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[F8] sources={len(results)} hints_total={agg['hints_total']} "
          f"consumed={agg['hints_consumed']} expired={agg['hints_expired']} "
          f"downweighted={agg['consumed_downweighted']} zero={agg['consumed_zero_weight']} "
          f"rate/min={agg['rate_per_min']} expected/100s={agg['expected_per_window_100s']} "
          f"windows_needed>={agg['windows_needed_for_target']}")
    print("saved", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
