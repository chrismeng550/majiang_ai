# -*- coding: utf-8 -*-
"""V1 离线代理验证（纯 pkl 缓存回放，不加载 ONNX/不解码视频/不跑 1x/不碰留出缓存）。

口径与局限（必须写进报告，不能夸大）：
- pkl 缓存是预先跑好的「整帧 + 中央 ROI」结果，离线里 ``wide_once`` 只能做**几何子集代理**：
  保留中心点落在 `_wide_table_roi_box(1920,1080,None)` 内的行（乐观上界，真实 wide_once
  是单次宽 ROI 裁切重跑检测，输出与代理不完全一致）。
- 三条臂共用同一套调度/抽样序列与同一套后处理链（逐位公平）：
    always_default : 非 fast 帧用全量缓存行
    always_wide    : 非 fast 帧用 wide_once 几何代理子集
    auto_policy    : 非 fast 帧由 V1_wide_auto_policy.WideAutoPolicy 因果逐帧决定
  fast 帧三臂一致：按生产 fast 规则用 wide_once 代理子集 + mem.update(fast=True)。
- 链参数（L0/L1 相同）：strict_lock=True, use_stab=False, use_bowl=True, white_guard=True, recheck_n=0。
- 留出缓存 cache_dyn_280_320.pkl：本脚本从不读取（硬拒绝）。
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
LIVE = ROOT / "outputs" / "pkg_live"
PROP = ROOT / "outputs" / "proposal_eval_1227"
for _p in (str(ROOT), str(LIVE), str(PROP), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dead_ledger_eval_lib as L  # noqa: E402
import replay_official as R  # noqa: E402
import P1_replay_lib as PL  # noqa: E402
import COORD_paired_eval as CE  # noqa: E402
from mahjong.river_ledger import BowlViewGate, apply_strict_lock_policy  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.live_correct import _exclude_meldzone_ledger_rows  # noqa: E402
from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
from mahjong.vision_gates import withhold_ghost_white_rows  # noqa: E402
from mahjong.vision_features import _wide_table_roi_box  # noqa: E402
from V1_wide_auto_policy import WideAutoPolicy  # noqa: E402

HERE1228 = HERE
OUT_JSON = HERE1228 / "V1_offline_results.json"
SEG = (40.0, 100.0)
WROI = _wide_table_roi_box(1920, 1080, None)
ARMS = ("always_default", "always_wide", "auto_policy")


def wide_subset(rows: Sequence[Mapping[str, Any]], wroi: Optional[Sequence[float]] = WROI) -> list[dict]:
    """wide_once 几何代理：只保留中心点落在宽桌 ROI 内的行（保持原顺序，不改行内容）。"""
    if wroi is None:
        return [dict(r) for r in rows or ()]
    x1, y1, x2, y2 = (float(wroi[0]), float(wroi[1]), float(wroi[2]), float(wroi[3]))
    out: list[dict] = []
    for r in rows or ():
        b = r.get("box") or []
        if len(b) < 4:
            continue
        cx = (float(b[0]) + float(b[2])) * 0.5
        cy = (float(b[1]) + float(b[3])) * 0.5
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            out.append(r)
    return out


def replay(items: Sequence[dict], arm: str, *, policy_cfg: Optional[Mapping[str, Any]] = None,
           strict_lock: bool = True, use_bowl: bool = True, white_guard: bool = True) -> dict[str, Any]:
    """按生产链路回放一条臂，返回未归属帧序列与调用计数。"""
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm!r}")
    mem = PL.make_table_memory("prod")
    if strict_lock:
        apply_strict_lock_policy(mem)
    bvg = BowlViewGate() if use_bowl else None
    bowls = PL.bowl_map_from_dense(items) if use_bowl else {}
    pol = WideAutoPolicy(policy_cfg) if arm == "auto_policy" else None
    u_frames: list[tuple[float, list[dict]]] = []
    n_default = n_wide = n_nonfast = n_fast = 0
    prev_t: Optional[float] = None
    for it in items:
        t = float(it["t"])
        motion = it.get("motion")
        hand = it.get("hand")
        dt = None if prev_t is None else (t - prev_t)
        prev_t = t
        is_fast = bool(it.get("_fast_flag", False))
        known = mem.locked_boxes(motion, exclude_ids=[])
        rows_all = list(it.get("rows") or [])
        if is_fast:
            n_fast += 1
            mode = "fast"
            rows_det = wide_subset(rows_all)
        else:
            n_nonfast += 1
            if arm == "always_default":
                mode = "default"
            elif arm == "always_wide":
                mode = "wide_once"
            else:
                mode = pol.decide(t, motion=motion)
            if mode == "default":
                n_default += 1
                rows_det = rows_all
            else:
                n_wide += 1
                rows_det = wide_subset(rows_all)
        rows_in, _pmeta = PL.apply_cls_policy(
            rows_det, known, "prod_fast_exact", is_fast=is_fast, dt=dt, dt_fast=1.2,
        )
        if white_guard:
            rows_in = [dict(r) for r in rows_in]
            withhold_ghost_white_rows(rows_in)
        mem.update(t, rows_in, motion=motion, fast=is_fast, hand_tiles=hand or None, hand_discard=None)
        if pol is not None and not is_fast:
            pol.report_processed(t, mode, rows_in)
        hr = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
        h = filter_dead_history_rows(h, hide_occluded=True)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        h = apply_fp_filter(h, now_t=t, tracks=all_tr)
        h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
        bowl_box = bowls.get(str(round(t, 4))) if use_bowl else None
        if bvg is not None:
            h = bvg.filter_rows(h, bowl_box)
        u_frames.append((t, R.unowned_of(h)))
    return {"u_frames": u_frames, "n_nonfast": n_nonfast, "n_fast": n_fast,
            "n_default": n_default, "n_wide": n_wide,
            "default_frac_nonfast": (n_default / n_nonfast) if n_nonfast else 0.0}


def _metrics(frames: Sequence[tuple[float, Sequence[dict]]]) -> dict[str, Any]:
    m = L.eval_frames(frames, SEG)
    return {"P": round(m["precision"], 4), "R": round(m["recall"], 4), "Top1": round(m["top1"], 4),
            "pos_R": round(m["pos_recall"], 4), "pred_rows": m["pred_rows"], "gt_rows": m["gt_rows"],
            "snaps": m["snap_times"], "churn": [m["churn"]["removed_events"],
                                               m["churn"]["renamed_at_pos_events"],
                                               m["churn"]["order_inversions"]]}


def _paired(a_frames, b_frames) -> dict[str, Any]:
    comp = CE.compare_arms(a_frames, b_frames, seg=SEG)
    d = comp["paired"]["dedup_gt"]["m45"]["delta"]
    dr = comp["paired"]["raw_gt"]["m45"]["delta"]
    return {"n_common_snaps": comp["n_common_snaps"],
            "dedup_dP_pp": d["dP_pp"], "dedup_dR_pp": d["dR_pp"], "dedup_dTop1_pp": d["dTop1_pp"],
            "raw_dP_pp": dr["dP_pp"], "raw_dR_pp": dr["dR_pp"], "raw_dTop1_pp": dr["dTop1_pp"]}


def run_L0(items0: Sequence[dict]) -> dict[str, Any]:
    """链 L0（无 fast 调度，纯抽样相位）：只看 wide_once 与 default 的检测差异 + 策略能否自适应。"""
    out: dict[str, Any] = {"phases": []}
    plan = [(0.9, (0.0, 0.3, 0.6)), (1.2, (0.0, 0.3, 0.6, 0.9))]
    for step, phases in plan:
        for ph in phases:
            its = PL.resample_with_phase(items0, step, ph)
            row: dict[str, Any] = {"step": step, "phase": ph, "n_frames": len(its), "arms": {}}
            frames_by_arm = {}
            for arm in ARMS:
                r = replay(its, arm)
                frames_by_arm[arm] = r["u_frames"]
                row["arms"][arm] = {**_metrics(r["u_frames"]),
                                    "default_frac": round(r["default_frac_nonfast"], 4)}
            row["paired_auto_vs_default"] = _paired(frames_by_arm["always_default"], frames_by_arm["auto_policy"])
            row["paired_auto_vs_wide"] = _paired(frames_by_arm["always_wide"], frames_by_arm["auto_policy"])
            out["phases"].append(row)
            print(f"[L0 step={step} ph={ph}] " + " | ".join(
                f"{a}: P={row['arms'][a]['P']:.4f} R={row['arms'][a]['R']:.4f} "
                f"T1={row['arms'][a]['Top1']:.4f} df={row['arms'][a]['default_frac']:.2f}" for a in ARMS),
                flush=True)
    out["mean"] = {a: {k: round(sum(p["arms"][a][k] for p in out["phases"]) / len(out["phases"]), 4)
                       for k in ("P", "R", "Top1", "pos_R", "default_frac")} for a in ARMS}
    return out


def _service_fn(k: int, rng: Any, fast: bool) -> float:
    base = 0.62 if fast else 0.90
    return base + rng.uniform(-0.04, 0.04)


def run_L1(items0: Sequence[dict], seeds: Sequence[int] = (0, 1, 2, 3, 4, 5)) -> dict[str, Any]:
    """链 L1：simulate_worker_trace 调度（bucket_fix=True，非 fast≈0.90s / fast≈0.62s）多随机种子。"""
    out: dict[str, Any] = {"seeds": []}
    for seed in seeds:
        trace = PL.simulate_worker_trace(SEG[0], SEG[1], _service_fn, bucket_fix=True, seed=int(seed))
        obs = list(trace.get("observed_frames") or [])
        its = PL.select_items_for_trace(items0, [float(f["run_t"]) for f in obs])
        fast_by_t = {round(float(f["run_t"]), 3): bool(f["fast"]) for f in obs}
        for it in its:
            it["_fast_flag"] = bool(fast_by_t.get(round(float(it["t"]), 3), False))
        row: dict[str, Any] = {"seed": int(seed), "n_frames": len(its),
                               "fast_frac_trace": trace.get("fast_frac_observed"), "arms": {}}
        frames_by_arm = {}
        for arm in ARMS:
            r = replay(its, arm)
            frames_by_arm[arm] = r["u_frames"]
            row["arms"][arm] = {**_metrics(r["u_frames"]),
                                "default_frac": round(r["default_frac_nonfast"], 4)}
        row["paired_auto_vs_default"] = _paired(frames_by_arm["always_default"], frames_by_arm["auto_policy"])
        row["paired_auto_vs_wide"] = _paired(frames_by_arm["always_wide"], frames_by_arm["auto_policy"])
        out["seeds"].append(row)
        print(f"[L1 seed={seed} n={len(its)}] " + " | ".join(
            f"{a}: P={row['arms'][a]['P']:.4f} R={row['arms'][a]['R']:.4f} "
            f"T1={row['arms'][a]['Top1']:.4f} df={row['arms'][a]['default_frac']:.2f}" for a in ARMS),
            flush=True)
    out["mean"] = {a: {k: round(sum(s["arms"][a][k] for s in out["seeds"]) / len(out["seeds"]), 4)
                       for k in ("P", "R", "Top1", "pos_R", "default_frac")} for a in ARMS}
    return out


def proxy_removed_stats(items0: Sequence[dict]) -> dict[str, Any]:
    """宽 ROI 几何代理在开发缓存上到底扔掉了多少行（区分度自检：扔得少→离线代理看不出 wide 的召回代价）。"""
    tot = rem = nf = 0
    fr: list[float] = []
    for it in items0:
        rows = it.get("rows") or []
        if not rows:
            continue
        n = len(rows)
        k = len(wide_subset(rows))
        tot += n
        rem += (n - k)
        nf += 1
        fr.append((n - k) / n)
    fr.sort()
    mid = fr[len(fr) // 2] if fr else 0.0
    return {"frames": nf, "rows": tot, "removed_by_wide_proxy": rem,
            "mean_removed_pct": round(100.0 * rem / max(1, tot), 2),
            "median_frame_removed_pct": round(100.0 * mid, 2),
            "max_frame_removed_pct": round(100.0 * (max(fr) if fr else 0.0), 2)}


def geometry_100_145() -> dict[str, Any]:
    """100–145s 段描述性统计（只作几何分布证据，不做 P/R 结论——该段 GT 只有 t=120 一个快照）。"""
    p = PROP / "cache_dyn_100_145_s03.pkl"
    items = pickle.loads(p.read_bytes())
    if WROI is None:
        return {"error": "wroi_none"}
    bins: dict[int, list[dict]] = {}
    for it in items:
        t = float(it["t"])
        rows = it.get("rows") or []
        n = len(rows)
        n_out = 0
        widths = []
        for r in rows:
            b = r.get("box") or []
            if len(b) < 4:
                continue
            cx = (float(b[0]) + float(b[2])) * 0.5
            cy = (float(b[1]) + float(b[3])) * 0.5
            if not (WROI[0] <= cx <= WROI[2] and WROI[1] <= cy <= WROI[3]):
                n_out += 1
            widths.append(float(b[2]) - float(b[0]))
        if n == 0:
            continue
        b0 = int(t // 10) * 10
        widths.sort()
        bins.setdefault(b0, []).append({
            "outside_frac": n_out / n,
            "median_w": widths[len(widths) // 2] if widths else 0.0,
            "n": n,
        })
    table = []
    for b0 in sorted(bins):
        g = bins[b0]
        table.append({"t_bin": f"{b0}-{b0 + 10}s", "frames": len(g),
                      "mean_outside_frac": round(sum(x["outside_frac"] for x in g) / len(g), 4),
                      "median_box_w_px": round(sum(x["median_w"] for x in g) / len(g), 1),
                      "mean_rows": round(sum(x["n"] for x in g) / len(g), 2)})
    return {"wroi": list(WROI), "table": table}


def main() -> None:
    t0 = time.time()
    dense = PL.load_cache(PL.DENSE_NAME)
    res: dict[str, Any] = {"seg": list(SEG), "wroi": list(WROI) if WROI else None,
                           "proxy_note": "wide_once 用几何子集代理（中心点在宽 ROI 内），非真实宽 ROI 裁切重跑检测"}
    res["L0"] = run_L0(dense)
    print("[L0 mean]", json.dumps(res["L0"]["mean"], ensure_ascii=False), flush=True)
    res["L1"] = run_L1(dense)
    print("[L1 mean]", json.dumps(res["L1"]["mean"], ensure_ascii=False), flush=True)
    res["geom_100_145"] = geometry_100_145()
    print("[geom 100-145]", json.dumps(res["geom_100_145"], ensure_ascii=False), flush=True)
    res["proxy_removed_stats"] = proxy_removed_stats(dense)
    print("[proxy removed]", json.dumps(res["proxy_removed_stats"], ensure_ascii=False), flush=True)

    # 验收门（离线代理口径）
    gate: dict[str, Any] = {}
    for name, blk, rows in (("L0", res["L0"], res["L0"]["phases"]), ("L1", res["L1"], res["L1"]["seeds"])):
        m = blk["mean"]
        red = 1.0 - float(m["auto_policy"]["default_frac"])
        dR = (float(m["auto_policy"]["R"]) - float(m["always_wide"]["R"])) * 100.0
        dT = (float(m["auto_policy"]["Top1"]) - float(m["always_wide"]["Top1"])) * 100.0
        dPd = (float(m["auto_policy"]["P"]) - float(m["always_default"]["P"])) * 100.0
        dRd = (float(m["auto_policy"]["R"]) - float(m["always_default"]["R"])) * 100.0
        gate[name] = {
            "default_call_reduction_vs_always_default": round(red, 4),
            "auto_minus_always_wide_R_pp": round(dR, 3),
            "auto_minus_always_wide_Top1_pp": round(dT, 3),
            "auto_minus_always_default_P_pp": round(dPd, 3),
            "auto_minus_always_default_R_pp": round(dRd, 3),
            "pass_reduction_ge_30pct": bool(red >= 0.30),
            "pass_wide_R_drop_lt_1pp": bool(dR > -1.0),
            "pass_wide_Top1_drop_lt_1pp": bool(dT > -1.0),
        }
    res["gate"] = gate
    res["elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== GATE ===", json.dumps(gate, ensure_ascii=False, indent=2), flush=True)
    print("wrote", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
