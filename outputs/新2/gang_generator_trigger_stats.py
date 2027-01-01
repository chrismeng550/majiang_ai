# -*- coding: utf-8 -*-
"""新2 C 线第三轮：A 级候选生成器离线触发统计（判据段 60–160s + 缓存回归段）。

口径：
- 判据段 = 真机 60–160s：ledger_pass_00/01（GEMMA 1610 真机内部账本）+ dense_100_145 缓存
  （100–145 全段落在 60–160 内）+ dense_40_100_s3 的 t∈[60,100] 子区间 + GT 60–160 副露带标注。
- 回归段（不作判据）= dense_40_100_s3 全段 / sparse_40_100_v5 全段。
- 留出段 280–320s 禁入（assert）。
- 两级输出：每段 n_candidates / A,B,C 分布 / 证据码计数 / gang_kind / gang_source / 状态；
  生成器跑两遍比 sha256（确定性）。
运行：.venv/Scripts/python.exe -X utf8 outputs/新2/gang_generator_trigger_stats.py
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mahjong import gang_candidate as GC  # noqa: E402

HERE = Path(__file__).resolve().parent

CACHES = {
    "dense_100_145": ROOT / "outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl",
    "dense_40_100_s3": ROOT / "outputs/pkg_live/cache_dyn_40_100_s3.pkl",
    "sparse_40_100_v5": ROOT / "outputs/pkg_live/cache_dyn_40_100_v5.pkl",
}
LEDGERS = {
    "ledger_pass_00": ROOT / "outputs/handoff_1610/GEMMA/ledger_pass_00.json",
    "ledger_pass_01": ROOT / "outputs/handoff_1610/GEMMA/ledger_pass_01.json",
}
GT_LABELS = ROOT / "outputs/pkg_annot/labels_v4.jsonl"

ENV_ON = {GC.SHADOW_FLAG: "1"}


def _cache_stats(name: str, path: Path, *, t_min: float | None = None) -> dict:
    assert "280_320" not in path.name and "280_320" not in name, "留出段禁入"
    items = pickle.loads(path.read_bytes())
    frames = [
        {"t": float(it["t"]), "hand": it.get("hand"), "rows": it.get("rows")}
        for it in items
        if t_min is None or float(it["t"]) >= float(t_min)
    ]
    t0 = time.perf_counter()
    d1 = GC.run_shadow(frames, env=ENV_ON)
    ms = (time.perf_counter() - t0) * 1000.0
    d2 = GC.run_shadow(frames, env=ENV_ON)
    cands = d1["candidates"]
    return {
        "kind": "cache",
        "n_frames": len(frames),
        "t_range": [round(frames[0]["t"], 3), round(frames[-1]["t"], 3)] if frames else None,
        "n_candidates": d1["summary"]["n_candidates"],
        "tiers": d1["summary"]["tiers"],
        "gang_kinds": d1["summary"]["gang_kinds"],
        "gang_sources": d1["summary"]["gang_sources"],
        "evidence_counts": d1["summary"]["evidence_counts"],
        "status_counts": dict(Counter(c["status"] for c in cands)),
        "tile_unknown": d1["summary"]["tile_unknown"],
        "deterministic": d1["sha256"] == d2["sha256"],
        "sha256_prefix": d1["sha256"][:16],
        "run_ms": round(ms, 2),
        "candidates": [
            {k: c.get(k) for k in ("ceid", "t_first", "t_last", "gang_kind", "gang_tier",
                                   "gang_source", "evidence_codes", "posterior", "tile_unknown",
                                   "status", "closed_reason", "obs_frames", "source")}
            for c in cands
        ],
    }


def _ledger_stats(name: str, path: Path) -> dict:
    assert "280_320" not in path.name and "280_320" not in name, "留出段禁入"
    raw = json.loads(path.read_text(encoding="utf-8"))
    ledger = raw.get("ledger") or raw
    gen = GC.GangCandidateGenerator()
    t0 = time.perf_counter()
    gen.observe_ledger(ledger)
    dump = gen.finalize()
    ms = (time.perf_counter() - t0) * 1000.0
    cands = dump["candidates"]
    effects = {str(c["ceid"]): GC.gang_ledger_effect(c["gang_source"]) for c in cands}
    return {
        "kind": "ledger",
        "n_melds": len(ledger.get("melds") or []),
        "n_claimed": len(ledger.get("claimed") or []),
        "n_gang_melds": dump["summary"]["n_ledger_melds"],
        "n_candidates": dump["summary"]["n_candidates"],
        "tiers": dump["summary"]["tiers"],
        "gang_kinds": dump["summary"]["gang_kinds"],
        "gang_sources": dump["summary"]["gang_sources"],
        "evidence_counts": dump["summary"]["evidence_counts"],
        "tile_unknown": dump["summary"]["tile_unknown"],
        "ledger_effects": effects,
        "run_ms": round(ms, 2),
        "candidates": [
            {k: c.get(k) for k in ("ceid", "t_first", "gang_kind", "gang_tier", "gang_source",
                                   "evidence_codes", "posterior", "tile_unknown", "status",
                                   "closed_reason", "source", "track_id")}
            for c in cands
        ],
    }


def _gt_stats() -> dict:
    rows = [json.loads(l) for l in GT_LABELS.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    by_f: dict[int, Counter] = defaultdict(Counter)
    n_frames = set()
    for r in rows:
        if "副露带" not in str(r.get("zone")):
            continue
        t_ms = int(r["t_ms"])
        if not (60000 <= t_ms <= 160000):
            continue
        n_frames.add(((r.get("frame")), t_ms))
        by_f[t_ms][(r.get("zone"), r.get("tile"))] += 1
    mx = Counter()
    frames_ge4 = 0
    for t_ms, c in by_f.items():
        m = max(c.values()) if c else 0
        mx[m] += 1
        if m >= 4:
            frames_ge4 += 1
    return {
        "segment": "60-160s (labels_v4 副露带)",
        "n_t_groups": len(by_f),
        "n_frames_with_meld_zone": len(n_frames),
        "max_group_dist": dict(sorted(mx.items())),
        "frames_with_group_ge4": frames_ge4,
        "candidates_from_gt": 0,  # 无 4 张组 → 生成器在 GT 上无 strong 触发
    }


def main() -> None:
    out = {"criteria": {}, "regression": {}, "gt": _gt_stats(), "notes": {}}

    out["criteria"]["dense_100_145"] = _cache_stats("dense_100_145", CACHES["dense_100_145"])
    out["criteria"]["dense_40_100_s3_t60_100"] = _cache_stats(
        "dense_40_100_s3@60-100", CACHES["dense_40_100_s3"], t_min=60.0)
    for nm, p in LEDGERS.items():
        out["criteria"][nm] = _ledger_stats(nm, p)

    out["regression"]["dense_40_100_s3"] = _cache_stats("dense_40_100_s3", CACHES["dense_40_100_s3"])
    out["regression"]["sparse_40_100_v5"] = _cache_stats("sparse_40_100_v5", CACHES["sparse_40_100_v5"])

    out["notes"] = {
        "criteria_definition": "60-160s 真机段/GT 段；dense_100_145=100-145s 全段在内；"
                               "dense_40_100_s3@60-100 为其 [60,100] 子区间（同一缓存截取）；"
                               "ledger_pass_00/01 = 真机 60-160s 内部账本",
        "regression_definition": "40-100s 缓存整段（含 40-60，故只作回归，不作判据）",
        "holdout": "280-320s 未读未用（脚本 assert 禁入）",
        "generator_flag": GC.SHADOW_FLAG,
    }

    # 汇总表
    print("== 判据段 60-160s ==")
    for name, s in out["criteria"].items():
        print(f"  {name:24s} frames/melds={s.get('n_frames', s.get('n_melds')):>4} "
              f"cands={s['n_candidates']:>3} tiers={s['tiers']} kinds={s['gang_kinds']} "
              f"ev={s['evidence_counts']}")
    print("== 回归段 40-100s（不作判据）==")
    for name, s in out["regression"].items():
        print(f"  {name:24s} frames={s['n_frames']:>4} cands={s['n_candidates']:>3} "
              f"tiers={s['tiers']} ev={s['evidence_counts']}")
    print("== GT 60-160s 副露带 ==")
    print(" ", json.dumps(out["gt"], ensure_ascii=False))

    (HERE / "gang_generator_trigger_stats.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", HERE / "gang_generator_trigger_stats.json")


if __name__ == "__main__":
    main()
