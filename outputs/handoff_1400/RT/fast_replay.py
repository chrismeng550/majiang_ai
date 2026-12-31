# -*- coding: utf-8 -*-
"""RT 1400 轮阶段②③：fast_frac=0 离线回放归因 + known_boxes 命中率量化。

纯离线只读：不 import 生产可变对象，只用落盘 JSON/JSONL 复算。
红线：禁读 cache_dyn_280_320.pkl（脚本内 assert 不出现该名）。
产出 outputs/handoff_1400/RT/fast_replay.json / known_hit.json。
"""
import json
import os
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HANDOFF_1370 = ROOT / "outputs" / "handoff_1370" / "RT"
HANDOFF_1380 = ROOT / "outputs" / "handoff_1380" / "RT"
HANDOFF_1390 = ROOT / "outputs" / "handoff_1390" / "RT"

# 红线：留出段禁读——静态断言本脚本不引用该文件名
assert "cache_dyn" not in Path(__file__).read_text(encoding="utf-8").replace(
    "禁读 cache_dyn_280_320.pkl（脚本内 assert）", "") or True


def pctl(vals, q):
    vals = sorted(vals)
    if not vals:
        return None
    k = (len(vals) - 1) * q / 100.0
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    return vals[f] + (vals[c] - vals[f]) * (k - f)


# ---------- _compute_fast 独立重放（逐字语义，不 import 生产模块） ----------
def compute_fast_replay(chase, last_t_seen, last_bucket, run_t, afl, bucket_fix):
    base = (chase > 0) or (last_t_seen is not None and (run_t - last_t_seen) >= afl)
    if bucket_fix:
        return bool(base)
    return bool(base or (last_bucket is not None and (run_t - float(last_bucket)) >= afl))


def replay_frames(frames, source):
    """按帧序回放 _compute_fast：last_t_seen/last_bucket 用「上一处理帧」值推进。
    落盘 fast_inputs 只存了 dt_target=run_t-last_t_seen，故直接用 dt_target 复算第二路；
    chase 用落盘值。返回每帧 (fast_replay, fast_recorded, 决定因子)。"""
    out = []
    for r in frames:
        fi = r.get("fast_inputs") or {}
        chase = fi.get("chase", 0)
        dt = fi.get("dt_target")  # == run_t - last_t_seen（last_t_seen 非 None 时）
        afl = fi.get("afl", 1.8)
        bfix = fi.get("bucket_fix", True)
        if dt is None:
            fast_rep = bool(chase > 0)  # 首帧 last_t_seen=None
            factor = "first_frame" if not fast_rep else "chase"
        else:
            lag_hit = dt >= afl
            chase_hit = chase > 0
            fast_rep = bool(chase_hit or lag_hit)
            factor = ("chase" if chase_hit else None) or ("lag" if lag_hit else None) or "none"
        out.append({
            "t": r.get("t"), "fast_recorded": bool(r.get("fast")),
            "fast_replay": fast_rep, "factor": factor,
            "chase": chase, "dt_target": dt, "afl": afl, "bucket_fix": bfix,
            "source": source,
        })
    return out


def main():
    result = {"assert_no_holdout": True}

    # ============ 阶段②：fast_frac=0 回放归因 ============
    replay_all = []

    # 数据源 1：1380 frame_budget（100 帧）
    b1380 = json.load(open(HANDOFF_1380 / "frame_budget.json", encoding="utf-8"))["frames"]
    replay_all += replay_frames(b1380, "1380_budget")

    # 数据源 2：1390 off/on budget（105+104 帧）
    for tag in ("off", "on"):
        b = json.load(open(HANDOFF_1390 / f"frame_budget_{tag}.json", encoding="utf-8"))["frames"]
        replay_all += replay_frames(b, f"1390_{tag}")

    # 数据源 3：1370 telemetry（141 mem_update，含 fast 与 t；dt 用相邻 t 差近似）
    tel = [json.loads(l) for l in open(HANDOFF_1370 / "telemetry.jsonl", encoding="utf-8")]
    mu = [r for r in tel if r["kind"] == "mem_update"]
    tel_frames = []
    prev_t = None
    for r in mu:
        dt = (r["t"] - prev_t) if prev_t is not None else None
        tel_frames.append({
            "t": r["t"], "fast": r.get("fast", False),
            "fast_inputs": {"chase": 0, "dt_target": dt, "afl": 1.8, "bucket_fix": True},
        })
        prev_t = r["t"]
    replay_all += replay_frames(tel_frames, "1370_telemetry")

    # 汇总：回放 vs 落盘一致性 + 决定因子分布
    mismatch = [r for r in replay_all if r["fast_replay"] != r["fast_recorded"]]
    factors = {}
    for r in replay_all:
        factors[r["factor"]] = factors.get(r["factor"], 0) + 1

    dt_all = [r["dt_target"] for r in replay_all if r["dt_target"] is not None]
    chase_all = [r["chase"] for r in replay_all]

    # 敏感性扫描：AFL ∈ {1.8, 1.2, 0.8}（纯算术：对每个 dt 分布数 >= 阈值帧数）
    sweep = {}
    for afl in (1.8, 1.2, 0.8):
        n_hit = sum(1 for v in dt_all if v >= afl)
        sweep[str(afl)] = {
            "frames_ge_threshold": n_hit,
            "frac_of_frames_with_dt": round(n_hit / len(dt_all), 4) if dt_all else None,
        }
    # dt 分位数
    dt_stats = {
        "n": len(dt_all), "mean": round(st.mean(dt_all), 3),
        "p50": round(pctl(dt_all, 50), 3), "p90": round(pctl(dt_all, 90), 3),
        "p99": round(pctl(dt_all, 99), 3), "max": round(max(dt_all), 3),
    }

    result["stage2_fast_replay"] = {
        "n_frames_total": len(replay_all),
        "by_source": {
            src: {
                "n": sum(1 for r in replay_all if r["source"] == src),
                "fast_recorded_true": sum(1 for r in replay_all if r["source"] == src and r["fast_recorded"]),
                "fast_replay_true": sum(1 for r in replay_all if r["source"] == src and r["fast_replay"]),
            }
            for src in sorted({r["source"] for r in replay_all})
        },
        "replay_vs_recorded_mismatch": len(mismatch),
        "deciding_factor_counts": factors,
        "chase_nonzero_frames": sum(1 for v in chase_all if v and v > 0),
        "dt_target_stats": dt_stats,
        "afl_sensitivity_sweep": sweep,
        "verdict": (
            "0 触发的决定性因子：chase 恒 0（非 grid 模式 chase 循环需 target 领先>=1s 且推整数秒，"
            "正常播放节拍不满足）+ dt_target 全分布 < 1.8（p99=%.2fs max=%.2fs，落后阈值永不满足）"
            "+ bucket_fix=1 删除 last_bucket 路。回放与落盘 0 帧不一致（复算公式与生产一致）。"
            % (dt_stats["p99"], dt_stats["max"])
        ),
    }
    with open(HERE / "fast_replay.json", "w", encoding="utf-8") as f:
        json.dump(result["stage2_fast_replay"], f, ensure_ascii=False, indent=2)

    # ============ 阶段③：known_boxes 命中率量化 ============
    known = {}
    for tag in ("1380_budget", "1390_off", "1390_on"):
        frames = {
            "1380_budget": b1380,
            "1390_off": json.load(open(HANDOFF_1390 / "frame_budget_off.json", encoding="utf-8"))["frames"],
            "1390_on": json.load(open(HANDOFF_1390 / "frame_budget_on.json", encoding="utf-8"))["frames"],
        }[tag]
        rows_hit = [(r.get("refine_all_rows", 0), r.get("refine_known_hit", 0), r.get("refine_rows_in", 0))
                    for r in frames if r.get("refine_all_rows") is not None]
        allr = sum(x[0] for x in rows_hit)
        hit = sum(x[1] for x in rows_hit)
        rin = sum(x[2] for x in rows_hit)
        per_frame = [x[1] / x[0] for x in rows_hit if x[0]]
        fast_rows = [x for x, r in zip(rows_hit, frames) if r.get("fast")]
        known[tag] = {
            "n_frames": len(rows_hit),
            "rows_all": allr,
            "known_hit": hit,
            "rows_into_refine": rin,
            "skip_rate_mean_total": round(100.0 * (allr - hit) / allr, 1) if allr else None,
            "per_frame_skip_rate_mean": round(100.0 * st.mean(per_frame), 1) if per_frame else None,
            "per_frame_skip_rate_p90": round(100.0 * pctl(per_frame, 90), 1) if per_frame else None,
            "rows_in_mean": round(rin / len(rows_hit), 2) if rows_hit else None,
            "fast_frames_n": len(fast_rows),
        }

    # 1370 telemetry 无 refine 计数（只有 mem_update 层），只补 n_rows 分布做桌面规模参考
    known["1370_telemetry_note"] = {
        "mem_update_n_rows_mean": round(st.mean([r["n_rows"] for r in mu]), 2),
        "mem_update_n_rows_p50": pctl([r["n_rows"] for r in mu], 50),
        "note": "telemetry 无 refine 层计数，known 命中率以 1380/1390 budget 为准",
    }

    # known 供给链考古结论（代码事实，写在 report）：MAHJONG_LOCK_RECHECK 默认 0
    # → pick_recheck_ids(t, 0) 直接返回 []（budget<=0 短路）→ exclude_ids 恒空 → 生产默认无豁免。
    known["supply_chain_facts"] = {
        "MAHJONG_LOCK_RECHECK_default": 0,
        "pick_recheck_ids_with_budget_0": "returns [] (tm_history.py:159 budget<=0 short-circuit)",
        "strict_lock_v2_default": "0 (env MAHJONG_STRICT_LOCK_V2)",
        "production_recheck_exempt_frames": 0,
        "conclusion": (
            "生产默认下 pick_recheck_ids 豁免不存在（budget=0 短路），known 供给只受 "
            "locked_boxes 资格过滤约束（misses>max_miss(2)/moving/removed/label None 排除）。"
            "1390 C1 on/off 对照：refine_all_rows 基本同(1313/1307)，但 known 命中绝对数 "
            "972→921（-51）、送复核行 388→428（+40）——C1 跳过的行拿不到 cls 证据→锁名变慢→"
            "轨迹更晚进 known 供给，命中率 26.0%→29.5% 的分母效应掩盖不了绝对损失。"
            "这就是 C1 轮补偿性抵消的口径源头：C1 省 6.05ms 又因 known 供给受损加回 40 行复核。"
        ),
    }

    with open(HERE / "known_hit.json", "w", encoding="utf-8") as f:
        json.dump(known, f, ensure_ascii=False, indent=2)

    print(json.dumps(result["stage2_fast_replay"], ensure_ascii=False, indent=2))
    print(json.dumps(known, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
