# -*- coding: utf-8 -*-
"""RT 第十四轮阶段②③④：blink 逐帧取证 + 画像统计 + 盲区判据回放自验。

输入：outputs/handoff_1370/RT/telemetry.jsonl（阶段①）+ telemetry_pass.json（视图帧序列）。
blink 口径（既有）：视图输出序列里某 track_id 消失 ≥0.45s 后又出现（count_blinks 同款）。
取证：每个 blink 回溯起点帧（消失发生的那一帧）前 2 帧的特征：
  - 检测行数骤降（n_rows 相对前 5 帧中位数 ≤ 阈值比）；
  - 位移尖峰（shift_px > 阈值）；
  - 手遮挡代理（white 门拒绝数、n_rows 绝对值低）。
产出 blink_forensics.json（每 blink 一行归因）+ blind_criteria_selfcheck.json（判据回放自验）。
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLINK_GAP_S = 0.45
DROP_RATIO_CAND = [0.30, 0.45, 0.60]
SPIKE_PX_CAND = [12.0, 18.0, 25.0]


def load_frames() -> list[tuple[float, list[dict]]]:
    p = HERE / "telemetry_pass.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    return [(float(t), rows) for t, rows in d["frames"]]


def count_blinks(frames: list[tuple[float, list[dict]]]) -> list[dict]:
    """既有 blink 口径：tid 消失 ≥0.45s 又出现；返回事件列表（含起点帧 t）。"""
    gone_since: dict[int, float] = {}
    last_seen: dict[int, float] = {}
    events: list[dict] = []
    for t, rows in frames:
        present = {int(r["track_id"]) for r in rows if r.get("track_id") is not None}
        for tid in list(gone_since):
            if tid in present:
                gap = t - gone_since.pop(tid)
                if gap >= BLINK_GAP_S:
                    events.append({"track_id": tid, "start_t": round(gone_since.get(tid, t), 3),
                                   "reappear_t": round(t, 3), "gap_s": round(gap, 3)})
        for tid in present:
            last_seen[tid] = t
        for tid in last_seen:
            if tid not in present and tid not in gone_since:
                gone_since[tid] = last_seen[tid]
    return events


def build_frame_features() -> dict[float, dict]:
    """从 telemetry.jsonl 聚合每帧 mem_update 特征（white 门按顺序对齐 mem_update 帧）。"""
    mem: list[dict] = []
    white: list[dict] = []
    for line in (HERE / "telemetry.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["kind"] == "mem_update":
            mem.append(r)
        elif r["kind"] == "white_gate":
            white.append(r)
    feats: dict[float, dict] = {}
    for i, m in enumerate(mem):
        n_before = white[i]["n_before"] if i < len(white) else None
        n_after = white[i]["n_after"] if i < len(white) else None
        occl_n = sum(v for k, v in m.get("misses_hist", {}).items() if int(k) > 0)
        feats[m["t"]] = {
            "t": m["t"], "fast": m["fast"], "n_rows": m["n_rows"],
            "n_white_before": n_before, "n_white_after": n_after,
            "n_white_rejected": (n_before - n_after) if n_before is not None and n_after is not None else None,
            "shift_px": m.get("shift_px"), "occluded_mig": m.get("occluded_mig", 0),
            "new_tids": m.get("new_tids", 0), "delta_miss": m.get("delta_miss", 0),
            "n_occluded_tracks": occl_n, "n_tracks": m.get("n_tracks", 0),
        }
    return feats


def nearest_feat(feats: dict[float, dict], t: float) -> dict | None:
    if not feats:
        return None
    return feats[min(feats, key=lambda ft: abs(ft - t))]


def main() -> None:
    frames = load_frames()
    blinks = count_blinks(frames)
    feats = build_frame_features()
    times = sorted(feats)

    def hist_row_counts(t: float, k: int = 5) -> list[int]:
        before = [feats[x]["n_rows"] for x in times if x < t - 1e-6]
        return before[-k:]

    # ---- 阶段②：逐 blink 取证 ----
    forensics: list[dict] = []
    for ev in blinks:
        t0 = ev["start_t"]
        ft = nearest_feat(feats, t0)
        hist = hist_row_counts(t0)
        med = statistics.median(hist) if hist else None
        f = {
            **ev,
            "start_n_rows": ft["n_rows"] if ft else None,
            "start_shift_px": ft["shift_px"] if ft else None,
            "start_fast": ft["fast"] if ft else None,
            "prev5_median_rows": med,
            "hist5": hist,
            "occluded_mig_at_start": ft["occluded_mig"] if ft else None,
            "new_tids_at_start": ft["new_tids"] if ft else None,
        }
        if ft and med is not None and med >= 2:
            f["drop_ratio"] = round(ft["n_rows"] / med, 3)
        else:
            f["drop_ratio"] = None
        forensics.append(f)

    # ---- 阶段③：画像统计 ----
    spike_at_start = [f for f in forensics if (f["start_shift_px"] or 0) > 25.0]
    spike12 = [f for f in forensics if (f["start_shift_px"] or 0) > 12.0]
    drop30 = [f for f in forensics if f["drop_ratio"] is not None and f["drop_ratio"] <= 0.30]
    drop60 = [f for f in forensics if f["drop_ratio"] is not None and f["drop_ratio"] <= 0.60]
    lowrows = [f for f in forensics if (f["start_n_rows"] or 99) <= 3]
    any_blind = [f for f in forensics if f in spike12 or f in drop60 or f in lowrows]
    blind_any = []
    for f in forensics:
        hit = ((f["start_shift_px"] or 0) > 12.0
               or (f["drop_ratio"] is not None and f["drop_ratio"] <= 0.60)
               or (f["start_n_rows"] or 99) <= 3)
        blind_any.append({**f, "blind_hit": hit})
    n_blind = sum(1 for f in blind_any if f["blind_hit"])
    # 全帧统计（分母=全部 mem_update 帧）
    all_feats = [feats[t] for t in times]
    spikes_all = [x for x in all_feats if (x["shift_px"] or 0) > 12.0]
    # blink 起点帧的检测数中位数
    start_rows = [f["start_n_rows"] for f in forensics if f["start_n_rows"] is not None]
    # 正常帧（非 blink 起点）对照
    def nearest_key(d: dict[float, dict], t: float) -> float:
        return min(d, key=lambda k: abs(k - t)) if d else 0.0

    blink_start_ts = {nearest_key(feats, f["start_t"]) for f in forensics}

    normal_rows = [feats[t]["n_rows"] for t in times if t not in blink_start_ts]

    profile = {
        "n_frames": len(all_feats), "n_blinks": len(blinks),
        "blink_per_min": round(len(blinks) / ((frames[-1][0] - frames[0][0]) / 60.0), 1),
        "blink_start_rows_median": statistics.median(start_rows) if start_rows else None,
        "normal_frame_rows_median": statistics.median(normal_rows) if normal_rows else None,
        "frames_shift_gt12": len(spikes_all), "frames_shift_gt25": len([x for x in all_feats if (x["shift_px"] or 0) > 25.0]),
        "blink_start_spike25": len(spike_at_start), "blink_start_spike12": len(spike12),
        "blink_start_drop30": len(drop30), "blink_start_drop60": len(drop60),
        "blink_start_lowrows_le3": len(lowrows),
        "blink_start_any_blind": n_blind,
        "fast_frames": sum(1 for x in all_feats if x["fast"]),
        "note": "shift_px 为轨迹运动补偿平均平移；drop_ratio=start_n_rows/prev5_median_rows",
    }

    # ---- 阶段④：判据网格回放自验 ----
    grid = []
    for dr in DROP_RATIO_CAND:
        for sp in SPIKE_PX_CAND:
            hit = miss_fp = 0
            fp_normal = 0
            n_normal = 0
            for t in times:
                x = feats[t]
                hist = [feats[y]["n_rows"] for y in times if y < t - 1e-6][-5:]
                med = statistics.median(hist) if len(hist) >= 3 else None
                drop = (med is not None and med >= 2 and x["n_rows"] <= med * dr)
                spike = (x["shift_px"] is not None and x["shift_px"] > sp)
                blind = drop or spike
                if blind:
                    if any(abs(t - f["start_t"]) <= 0.45 for f in forensics):
                        hit += 1
                    else:
                        fp_normal += 1
                else:
                    n_normal += 1
            grid.append({
                "drop_ratio": dr, "spike_px": sp,
                "blind_frames": hit + fp_normal,
                "hit_blink_starts": hit,
                "false_positive_frames": fp_normal,
                "hit_rate": round(hit / max(1, len(forensics)), 3),
                "fp_rate": round(fp_normal / max(1, n_normal + fp_normal), 3),
            })
    # 选优：hit>=0.8 且 fp<=0.20 且 blind_frames 最少
    passing = [g for g in grid if g["hit_rate"] >= 0.80 and g["fp_rate"] <= 0.20]
    best = min(passing, key=lambda g: g["blind_frames"]) if passing else None

    out = {
        "profile": profile, "criteria_grid": grid,
        "recommended": best,
        "n_blink_events": len(forensics),
    }
    (HERE / "blink_forensics.json").write_text(
        json.dumps({"forensics": forensics, **out}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(profile, ensure_ascii=False, indent=1))
    print("recommended:", json.dumps(best, ensure_ascii=False))
    print("top grid rows:")
    for g in sorted(grid, key=lambda g: (-g["hit_rate"], g["fp_rate"]))[:6]:
        print(" ", json.dumps(g))


def nearest_key(d, t):
    return min(d, key=lambda k: abs(k - t)) if d else 0.0


if __name__ == "__main__":
    main()
