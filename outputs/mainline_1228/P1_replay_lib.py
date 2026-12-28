# -*- coding: utf-8 -*-
"""并行 P1：纯 pkl 离线模拟「低帧率 + known/fast 剥 cls」回放核心库（2026-12-28）。

铁律：
- 只读 pkl / 预计算碗框 json / 纯 Python 内存逻辑；绝不加载 ONNX、不解码视频、不跑 1x。
- 绝不读取留出缓存 cache_dyn_280_320.pkl（load_cache 硬拒绝）。
- 不修改任何生产文件；所有参数覆盖只作用于本进程新建的 TableMemory 实例。
"""
from __future__ import annotations

import collections
import math
import pickle
import random
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "outputs" / "pkg_live"
HERE1227 = ROOT / "outputs" / "proposal_eval_1227"
HERE = Path(__file__).resolve().parent
for _p in (str(ROOT), str(LIVE), str(HERE1227), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import replay_official as R  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.live_correct import _exclude_meldzone_ledger_rows  # noqa: E402
from mahjong.live_helpers import (  # noqa: E402
    _compute_fast,
    _drop_stale_occluded_history,
    _filter_hand_band_history,
)
from mahjong.river_ledger import (  # noqa: E402
    BowlViewGate,
    RiverHistoryStabilizer,
    apply_strict_lock_policy,
)
from mahjong.table_memory import OCCLUDED, TENTATIVE, tile_distance  # noqa: E402
from mahjong.tm_geometry import warp_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402

DENSE_NAME = "cache_dyn_40_100_s3.pkl"
SPARSE_NAME = "cache_dyn_40_100.pkl"
HOLDOUT_NAME = "cache_dyn_280_320.pkl"  # 禁碰，仅作拒绝名单常量

DENSE_STEM_BOWL_KEY = "cache_dyn_40_100_s3.pkl"


def load_cache(name: str) -> list[dict]:
    """只读 40–100s 稠密/稀疏缓存；硬拒绝任何留出缓存。"""
    if name != DENSE_NAME and name != SPARSE_NAME:
        raise ValueError(f"P1 forbidden cache name: {name!r} (only {DENSE_NAME} / {SPARSE_NAME} allowed)")
    return pickle.loads((LIVE / name).read_bytes())


def _motion_mat(m: Any) -> Optional[np.ndarray]:
    return None if m is None else np.asarray(m, dtype=np.float64)


def compose_motion(m_cur: Any, m_acc: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """与 replay_official.resample_items 完全一致的矩阵复合：p_cur = m_cur @ m_prev_total @ p_old。"""
    M = _motion_mat(m_cur)
    if m_acc is not None and M is not None:
        return M @ m_acc
    if M is not None:
        return M
    return m_acc


def resample_with_phase(items: Sequence[dict], step: float, phase_s: float = 0.0) -> list[dict]:
    """按步长 step 抽样并跨跳帧累乘 motion；phase_s=0 时与 replay_official.resample_items 逐位一致。

    phase_s 用于采样相位敏感性分析（纯抽样起点偏移，不涉任何牌名/GT 信息）。
    纯函数：不修改输入 items 或其中的 motion/rows。
    """
    if not items:
        return []
    if step <= 0:
        raise ValueError("step must be > 0")
    if phase_s < 0:
        raise ValueError("phase_s must be >= 0")
    t0 = float(items[0]["t"])
    # 先按相位切掉起点前缓存帧，再在子序列上严格执行 replay_official.resample_items（motion 从子序列首帧起累乘，
    # 被切掉的前 phase_s 秒不喂给 memory，等价于晚 phase_s 秒启动采样）。
    # 若需保留 t0 之前的 motion 预热上下文，相位平移量在 0.3s 缓存网格上本就只有 offset 个离散相位类。
    sub = [it for it in items if float(it["t"]) >= t0 + float(phase_s) - 1e-6] if phase_s > 0 else list(items)
    out: list[dict] = []
    acc: Optional[np.ndarray] = None
    if not sub:
        return []
    next_t = float(sub[0]["t"])
    for it in sub:
        if float(it["t"]) < next_t - 1e-6:
            acc = compose_motion(it.get("motion"), acc)
            continue
        M_use = compose_motion(it.get("motion"), acc)
        it2 = dict(it)
        it2["motion"] = M_use
        out.append(it2)
        acc = None
        next_t = float(it["t"]) + float(step)
    return out


def select_items_for_trace(items: Sequence[dict], target_times: Sequence[float]) -> list[dict]:
    """给定一串目标时刻（如模拟 worker 的 run_t），按因果顺序选稠密缓存帧并复合 motion。

    规则（只看时间与索引，不看牌名/GT）：
    - 第 k 个目标时刻 tt_k 在剩余未选索引 j > prev_j 中选 |items[j].t - tt_k| 最小者（平局取较小 j）；
    - 若没有 j > prev_j，则跳过该目标时刻（worker 不会读比上一处理帧还早的帧给 memory）；
    - 输出 item 的 't' 取被选中稠密帧的真实缓存时刻（保证 bowl key 精确、L.eval_frames 对齐真值帧），
      '_run_t' 记录目标时刻 tt_k 供滞后统计。
    """
    out: list[dict] = []
    prev_j = -1
    n = len(items)
    ts = [float(x["t"]) for x in items]
    acc: Optional[np.ndarray] = None
    for tt in target_times:
        tt = float(tt)
        # 在 j > prev_j 中找最近索引（单调指针 + 左右比较即可，因为 ts 递增）
        lo, hi = prev_j + 1, n - 1
        if lo > hi:
            break
        # 二分找第一个 ts[j] >= tt
        a, b = lo, hi + 1
        while a < b:
            mid = (a + b) // 2
            if ts[mid] < tt - 1e-9:
                a = mid + 1
            else:
                b = mid
        cand = []
        if a <= hi:
            cand.append(a)
        if a - 1 >= lo:
            cand.append(a - 1)
        best_j = min(cand, key=lambda j: (abs(ts[j] - tt), j))
        # 把 prev_j+1 .. best_j 的 motion 全部复合进 acc
        for j in range(prev_j + 1, best_j + 1):
            acc = compose_motion(items[j].get("motion"), acc)
        it2 = dict(items[best_j])
        it2["motion"] = acc
        it2["_run_t"] = round(tt, 4)
        out.append(it2)
        prev_j = best_j
        acc = None
    return out


def bowl_map_from_dense(items: Sequence[dict]) -> dict[str, Any]:
    """用 s3 预计算碗框表按帧 t 查（稀疏 t 与 s3 子集逐一对齐、碗框值一致，避免 cache_name 键缺失静默关碗门）。"""
    s3 = R.BOWL_PRE.get(DENSE_STEM_BOWL_KEY, {})
    out = {}
    for it in items:
        key = str(round(float(it["t"]), 4))
        if key in s3:
            out[key] = s3[key]
    return out


def is_new_box_for_tracks(box: Sequence[float], track_boxes: Sequence[Sequence[float]], dist_tol: float = 0.6) -> bool:
    """纯函数：框中心距（以牌宽归一，tile_distance）小于 dist_tol 的已有轨迹框都不存在 → 视为新框。"""
    for tb in track_boxes or ():
        if tb is not None and len(tb) >= 4 and tile_distance(box, tb) <= dist_tol:
            return False
    return True


def _det_row(r: Mapping[str, Any]) -> dict:
    """真实 fast 帧中未被分类复核的行：保留检测牌名/置信度、无 cls_tile/cls_conf、且不标 cls_skipped。"""
    rc = dict(r)
    rc["tile"] = str(r.get("det_tile") or r.get("tile") or "")
    rc["conf"] = float(r.get("det_conf") if r.get("det_conf") is not None else (r.get("conf") or 0.0))
    for k in ("class_top3", "cls_conf", "cls_tile", "cls_source", "cls_skipped"):
        rc.pop(k, None)
    return rc


def apply_cls_policy(
    rows: Sequence[Mapping[str, Any]],
    known_boxes: Sequence[Sequence[float]],
    policy: str,
    *,
    is_fast: bool = False,
    track_boxes: Sequence[Sequence[float]] = (),
    dt_fast: float = 1.2,
    dt: Optional[float] = None,
    todo_mode: str = "known_fast",
    new_box_dist: float = 0.6,
    fast1_proxy: str = "cls",
) -> tuple[list[dict], dict]:
    """分类保留策略纯函数（只改返回的新 dict 列表，不改输入行）。

    policy:
      - full        : 提示词口径「保留原缓存行所有字段（除 locked_boxes 正常规则外）」→ known_boxes 内剥 cls；
      - known_strip : 所有落在 locked_boxes 框内的行一律 E._strip_cls；
      - nostrip     : 额外参照（完全不剥 cls，纯分类不降级时的采样上限）；
      - fast_mix    : is_fast 为 True 时，除「新框」外都剥 cls；否则按 known_strip。
                      todo_mode="known_fast"（默认）按 vision_analyze.py 的 known_fast/todo_fast 定义：
                                 不在 known_boxes（locked_boxes）内的行 = todo_fast 保留 cls；
                      todo_mode="unmatched_tracks" 按「尚未有任何活跃轨迹匹配的新框」：
                                 与任一 track_boxes 距离 <= new_box_dist 的行都剥 cls。
      - prod_fast_exact : 额外机理对照（模拟 vision_analyze._stage_table_refine + vision_auto._apply_cls_vote_row
                      真实单方向分支）：fast 帧所有行均无 cls_tile/cls_conf/cls_skipped；
                      known_fast 内行只有 det_tile/det_conf；todo_fast 行用 fast1_proxy 近似
                      （"cls" = 乐观上界：用缓存四方向 cls_tile 近似单方向分类被接受；"det" = 悲观下界：
                      假设单方向分类未被接受，退回检测标签），且 cls_skipped 不设置。
    """
    rows = list(rows or ())
    fast_now = bool(is_fast)
    meta = {"policy": policy, "is_fast": fast_now, "n_strip": 0, "n_full_cls": 0, "n_fast1": 0}
    out: list[dict] = []

    if policy in ("full", "known_strip", "nostrip"):
        for r in rows:
            if policy != "nostrip" and _box_in_known(r["box"], known_boxes):
                out.append(E._strip_cls(r))
                meta["n_strip"] += 1
            else:
                out.append(dict(r))
                meta["n_full_cls"] += 1
        return out, meta

    if policy == "fast_mix":
        for r in rows:
            if not fast_now:
                strip_it = _box_in_known(r["box"], known_boxes)
            elif todo_mode == "known_fast":
                strip_it = _box_in_known(r["box"], known_boxes)
            else:
                strip_it = not is_new_box_for_tracks(r["box"], track_boxes, new_box_dist)
            if strip_it:
                out.append(E._strip_cls(r))
                meta["n_strip"] += 1
            else:
                out.append(dict(r))
                meta["n_full_cls"] += 1
        return out, meta

    if policy == "prod_fast_exact":
        for r in rows:
            if not fast_now:
                if _box_in_known(r["box"], known_boxes):
                    out.append(E._strip_cls(r))
                    meta["n_strip"] += 1
                else:
                    out.append(dict(r))
                    meta["n_full_cls"] += 1
            else:
                if _box_in_known(r["box"], known_boxes):
                    out.append(_det_row(r))
                    meta["n_strip"] += 1
                else:
                    rc = _det_row(r)
                    if fast1_proxy == "cls" and r.get("cls_tile"):
                        rc["tile"] = str(r.get("cls_tile"))
                        cc = r.get("cls_conf")
                        rc["conf"] = float(cc if cc is not None else (r.get("conf") or 0.0))
                        rc["cls_source"] = "cls_fast1_proxy"
                        meta["n_fast1"] += 1
                    else:
                        meta["n_strip"] += 1
                    out.append(rc)
        return out, meta

    raise ValueError(f"unknown policy: {policy!r}")


def filter_det_rows(
    rows: Sequence[Mapping[str, Any]],
    det_mode: str = "all",
    *,
    is_fast: bool = False,
    roi_now: bool = True,
    wide_proxy: str = "union_in_wroi",
    w: int = 1920,
    h: int = 1080,
) -> list[dict]:
    """检测可用行过滤纯函数（模拟实时检测/ROI 门控，不改行内容本身）。

    - det_mode="all"：原样保留所有缓存行（提示词网格默认口径，不模拟检测端丢失）；
    - det_mode="roi_nofast"：仅在非 fast 且 roi_now=False 时去掉 roi=True 行（模拟非 fast 帧关 ROI）；
    - det_mode="live_like"：非 fast 帧按 roi_now 决定是否含 roi=True 行；fast 帧模拟 wide_once（单次宽桌 ROI
      检测）——因 pkl 中没有真实 1401x481 宽 ROI 裁切的单跑检测框，这里只给两个边界代理：
        wide_proxy="union_in_wroi"（乐观上界：中心落在宽桌 ROI 内的全部缓存行并集）；
        wide_proxy="roi_only_in_wroi"（中央 ROI 参照：只保留中心在宽 ROI 内的 roi=True 行）。
    """
    rows = [dict(r) for r in (rows or ())]

    def _in_b(b, box):
        cx, cy = (float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0
        return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]

    if det_mode == "all":
        return rows
    if det_mode == "roi_nofast":
        if not is_fast and not roi_now:
            return [r for r in rows if not r.get("roi")]
        return rows
    if det_mode == "live_like":
        if is_fast:
            from mahjong.vision_features import _wide_table_roi_box
            wroi = _wide_table_roi_box(w, h, None)
            if wroi is None:
                return rows
            in_w = [r for r in rows if _in_b(wroi, r["box"])]
            if wide_proxy == "union_in_wroi":
                return in_w
            if wide_proxy == "roi_only_in_wroi":
                return [r for r in in_w if r.get("roi")]
            raise ValueError(f"unknown wide_proxy: {wide_proxy!r}")
        if not roi_now:
            return [r for r in rows if not r.get("roi")]
        return rows
    raise ValueError(f"unknown det_mode: {det_mode!r}")


def make_table_memory(ctor: str = "prod"):
    if ctor == "prod":
        return R.prod_table_memory()
    if ctor == "legacy":
        return E.make_memory(
            row_box_mode="current", refresh_moved=True, strong_refresh=True,
            strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        )
    raise ValueError(f"unknown ctor: {ctor!r}")


def apply_param_overrides(mem: Any, overrides: Optional[Mapping[str, Any]] = None, *, enabled: bool = True) -> Any:
    """只对实例设置数值参数（默认 enabled=False 时完全不动实例），不碰类定义/生产文件。"""
    if not enabled or not overrides:
        return mem
    allowed_keys = {"occlude_after", "assoc_margin", "lock_min_hits", "min_hits", "lock_fallback_hits", "fast_weight"}
    for k, v in overrides.items():
        if k not in allowed_keys:
            raise ValueError(f"override key not in whitelist: {k}")
        setattr(mem, k, v if k not in ("assoc_margin", "fast_weight") else float(v))
    return mem


def lowfps_assoc_candidate_overrides(profile: str = "baseline", *, enabled: bool = False) -> dict[str, Any]:
    """候选关联参数纯函数（默认关 enabled=False → 返回空 dict，零副作用）。

    具体参数值由 P1_param_sweep.json 实跑结果填入（只在稠密重采样低帧率 + 原生稀疏缓存上筛选验证，
    绝不读 cache_dyn_280_320.pkl）。
    """
    profiles = {
        # 占位默认 = 不覆盖；main 实验脚本跑完后按真实最优值生成 P1_candidate_params.json 并由本函数读取可选覆盖
        "baseline": {},
    }
    if not enabled:
        return {}
    # 允许外部 JSON 提供已验证的候选值（文件不存在则回落到内置参数）
    cand_file = HERE / "P1_candidate_params.json"
    if cand_file.exists():
        import json
        data = json.loads(cand_file.read_text(encoding="utf-8"))
        if profile in data.get("profiles", {}):
            return dict(data["profiles"][profile])
    return dict(profiles.get(profile, {}))


def simulate_worker_trace(
    start_s: float,
    end_s: float,
    service_fn: Callable[..., float],
    *,
    poll_gap: float = 0.38,
    poll_overhead: float = 0.012,
    loop_overhead_s: float = 0.05,
    auto_fast_lag: float = 1.8,
    bucket_fix: bool = False,
    seed: int = 0,
) -> dict:
    """纯 Python 复刻 _auto_worker 非栅格模式 + real_1x_abba 浏览器轮询（不读视频、不跑模型）。

    - service_fn(k, rng, fast) -> 本轮墙钟服务耗时 S（fast 参数在 _fast_decision 之后给出，符合因果顺序）；
    - record.target_t 只在 HTTP 轮询到达时更新为 t_video（对应 _serve_glasses_api:2114）；
      轮询墙钟间隔 = poll_gap + poll_overhead（real_1x_abba 里 next_poll = now + 0.38 加请求/循环耗时，
      主线实测 n_polls=102 / wall_s=40.02 → 实际轮询周期 ~0.392s）；
    - 每次轮询记录当前已落位的最新 auto_result.t（与 real_1x_abba.py raw_by_res_t 完全一致：
      只统计在轮询时刻真正被浏览器看到过的 res_t，未被轮询看到的中间结果被覆盖则不计入 n_raw_frames）；
    - 结果落位后到下一次循环头读 target_t 之间额外消耗 loop_overhead_s 墙钟（循环尾 Step 5A 追拍等开销）。
    """
    rng = random.Random(seed)
    wall_limit = end_s - start_s

    # 预生成轮询计划（轮询间隔确定性部分 poll_gap + poll_overhead）
    poll_times = []
    wp = 0.0
    while wp <= wall_limit + 1e-9:
        poll_times.append(round(wp, 6))
        wp += (poll_gap + poll_overhead)
    target_schedule = [(pt, start_s + pt) for pt in poll_times]  # (wall_time, target_t_value)

    def target_at(w: float) -> float:
        val = start_s
        for wt, tv in target_schedule:
            if wt <= w + 1e-9:
                val = tv
            else:
                break
        return val

    w = 0.0
    last_bucket: Optional[int] = None
    last_t_seen: Optional[float] = None
    frames: list[dict] = []
    stores: list[tuple[float, float]] = []  # (wall_store, res_t)

    k = 0
    while w < wall_limit:
        t = min(max(target_at(w), start_s), max(start_s, end_s - 0.05))
        bucket = int(t)
        playing = last_t_seen is not None and (t - last_t_seen) >= 0.10
        if bucket == last_bucket and not playing:
            w += 0.03
            continue

        chase = 0
        now_t0 = min(max(target_at(w), start_s), max(start_s, end_s - 0.05))
        while chase < 3:
            now_t = now_t0
            if now_t - t < 1.0:
                break
            t2 = min(max(now_t, start_s), max(start_s, end_s - 0.05))
            if int(t2) <= bucket:
                break
            t = t2
            chase += 1
        run_t = t
        run_bucket = int(run_t)

        fast = bool(_compute_fast(chase, last_t_seen, last_bucket, run_t, auto_fast_lag, bucket_fix))
        S = float(service_fn(k, rng, fast))
        if S <= 0.01:
            S = 0.01
        w_done = w + S
        if w_done > wall_limit + 1e-9:
            break  # 结果在浏览器停止轮询之后才落位，不会被任何轮询看到
        stores.append((round(w_done, 6), round(run_t, 3)))
        frames.append({
            "k": k, "wall_start": round(w, 4), "wall_done": round(w_done, 4),
            "run_t": round(run_t, 3),
            "dt_prev_run_t": None if last_t_seen is None else round(run_t - last_t_seen, 4),
            "chase": chase, "fast": fast, "service_s": round(S, 4),
            "lag_at_done": round((start_s + w_done) - run_t, 4),
        })
        last_bucket = run_bucket
        last_t_seen = run_t
        w = w_done + loop_overhead_s
        k += 1

    # real_1x_abba.py 完全同构的轮询采集
    polls = []
    raw_by_res_t: dict[float, float] = {}
    raw_lags: list[float] = []
    for wp in poll_times:
        if wp > wall_limit + 1e-9:
            continue
        disp = None
        for ws, rt in stores:
            if ws <= wp + 1e-6:
                disp = rt
            else:
                break
        t_video = start_s + wp
        if disp is not None:
            polls.append({"t_video": round(t_video, 4), "res_t": disp, "lag": round(t_video - disp, 4)})
            raw_by_res_t[round(disp, 4)] = disp
            raw_lags.append(t_video - disp)

    pairs_res = sorted(raw_by_res_t.values())
    pairs_res_in = [x for x in pairs_res if start_s - 0.5 <= x <= end_s + 1.0]
    dts = [pairs_res_in[i] - pairs_res_in[i - 1] for i in range(1, len(pairs_res_in))]
    worker_frames_for_items = [f for f in frames if start_s - 0.5 <= f["run_t"] <= end_s + 1.0]
    # 供回放取帧的 run_t 序列：用所有已落位且被观察到的唯一 res_t（按时间排序，与 pairs_res_in 对齐），
    # 每帧的 fast 标志取该 res_t 最后一次 worker 帧的 fast 标志
    fast_by_rt = {}
    for f in worker_frames_for_items:
        fast_by_rt[round(f["run_t"], 3)] = bool(f["fast"])
    observed_frames = []
    for rt in pairs_res_in:
        # 找到 run_t 最接近 rt 的 worker 帧的 fast 标志
        best = min(worker_frames_for_items, key=lambda f: abs(f["run_t"] - rt)) if worker_frames_for_items else None
        observed_frames.append({"run_t": rt, "fast": bool(best["fast"]) if best else False})

    lags = [p["lag"] for p in polls]
    return {
        "observed_frames": observed_frames,
        "all_worker_frames": frames,
        "polls": polls,
        "poll_wall_times": [pt for pt in poll_times if pt <= wall_limit + 1e-9],
        "n_raw_frames": len(pairs_res_in),
        "res_t_range": [round(pairs_res_in[0], 2), round(pairs_res_in[-1], 2)] if pairs_res_in else None,
        "lag_req_minus_res_mean": round(sum(raw_lags) / len(raw_lags), 2) if raw_lags else None,
        "mean_poll_lag": round(sum(lags) / max(1, len(lags)), 3) if lags else None,
        "n_polls": len(polls),
        "fast_frac_worker": round(sum(1 for f in frames if f["fast"]) / max(1, len(frames)), 4),
        "fast_frac_observed": round(sum(1 for f in observed_frames if f["fast"]) / max(1, len(observed_frames)), 4),
        "mean_dt_res": round(sum(dts) / max(1, len(dts)), 4) if dts else None,
    }


def _compact_track(tr: Any) -> dict:
    b = list(getattr(tr, "box", []) or [])
    return {
        "track_id": int(getattr(tr, "track_id", -1)),
        "seq": int(getattr(tr, "seq", 0) or 0),
        "tile": getattr(tr, "label", None),
        "label_source": str(getattr(tr, "label_source", "") or ""),
        "track_state": str(getattr(tr, "state", "") or ""),
        "misses": int(getattr(tr, "misses", 0)),
        "hits": int(getattr(tr, "hits", 0)),
        "confirmed": bool(getattr(tr, "confirmed", False)),
        "pending_association": bool(getattr(tr, "pending_association", False)),
        "collision": bool(getattr(tr, "collision", False)),
        "retracted": bool(getattr(tr, "retracted", False)),
        "hidden": bool(getattr(tr, "hidden", False)),
        "claimed": bool(getattr(tr, "claimed", False)),
        "meld": getattr(tr, "meld_id", None) is not None,
        "moving": bool(getattr(tr, "moving", False)),
        "first_t": round(float(getattr(tr, "first_t", 0.0) or 0.0), 3),
        "confirm_t": (None if getattr(tr, "confirm_t", None) is None else round(float(tr.confirm_t), 3)),
        "cls_conf": round(float(getattr(tr, "cls_conf", 0.0) or 0.0), 3),
        "box": [round(float(x), 1) for x in b[:4]] if len(b) >= 4 else [],
    }


def run_p1_replay(
    items: Sequence[dict],
    *,
    mode: str = "prod_v1",
    strict_lock: Optional[bool] = None,
    ctor: str = "prod",
    policy: str = "full",
    dt_fast: float = 1.2,
    todo_mode: str = "known_fast",
    new_box_dist: float = 0.6,
    fast1_proxy: str = "cls",
    recheck_n: int = 0,
    use_bowl: bool = True,
    use_stab: bool = True,
    use_bowl_dense_map: bool = True,
    mem_overrides: Optional[Mapping[str, Any]] = None,
    mem_update_fast: bool = False,
    use_item_fast_flag: bool = False,
    hand_skip_on_fast: bool = False,
    det_mode: str = "all",
    roi_on_nofast: str = "time_gap",   # "always" | "time_gap" | "never"
    roi_gap_s: float = 1.0,            # live_server.ROI_GAP = 1.0
    wide_proxy: str = "union_in_wroi",
    white_guard: bool = False,
    hand_boxes_mode: str = "none",
    seg: tuple[float, float] = (40, 100),
    collect_diagnostics: bool = False,
) -> dict:
    """按 replay_official 同款过滤链回放；支持扩展分类策略与实例级关联参数覆盖。

    默认参数（ctor="prod", mode="prod_v1", policy="full", recheck_n=0, use_bowl=True, use_stab=True）
    与 replay_official.run_replay 逐位一致（在单测与 sanity 脚本中验证）。
    """
    mem = make_table_memory(ctor)
    eff_strict = strict_lock if strict_lock is not None else (mode == "prod_v1")
    if eff_strict:
        apply_strict_lock_policy(mem)
    apply_param_overrides(mem, mem_overrides, enabled=True)

    bvg = BowlViewGate() if use_bowl else None
    stab = RiverHistoryStabilizer() if use_stab else None
    if use_bowl:
        bowls = bowl_map_from_dense(items) if use_bowl_dense_map else dict(R.BOWL_PRE.get(SPARSE_NAME, {}))
    else:
        bowls = {}
    cm = R.copies_map()

    u_frames, all_frames, seq = [], [], []
    over4, max_c, ord_viol = 0, 0, 0
    prev_t: Optional[float] = None
    last_hand: Optional[list] = None
    last_roi_t: Optional[float] = None
    tot_strip = tot_rows = tot_fast = 0
    n_roi_used = 0

    diag_frames = []
    track_hist: dict[int, list[dict]] = collections.defaultdict(list)
    label_events: list[dict] = []
    removed_events: list[dict] = []
    prev_labels: dict[int, Optional[str]] = {}
    prev_live_ids: dict[int, dict] = {}

    for idx, it in enumerate(items):
        t = float(it["t"])
        motion = it.get("motion")
        hand = it.get("hand")
        dt = None if prev_t is None else (t - prev_t)

        if use_item_fast_flag:
            is_fast = bool(it.get("_fast_flag", False))
        elif policy in ("fast_mix", "prod_fast_exact") and dt_fast is not None:
            # fast_mix 按提示词「实际相邻两帧间隔 > dt_fast」；prod_fast_exact 也可由 dt_fast 或 item flag 驱动
            is_fast = bool(dt is not None and dt > dt_fast)
        else:
            is_fast = False

        if policy in ("fast_mix", "prod_fast_exact"):
            known = mem.locked_boxes(motion) if is_fast else (
                mem.locked_boxes(motion, exclude_ids=(mem.pick_recheck_ids(t, recheck_n) if recheck_n > 0 else []))
            )
        else:
            ids = mem.pick_recheck_ids(t, recheck_n) if recheck_n > 0 else []
            known = mem.locked_boxes(motion, exclude_ids=ids)

        tr_boxes = []
        if policy == "fast_mix" and todo_mode == "unmatched_tracks" and is_fast:
            for tr in getattr(mem, "_tracks", {}).values():
                if getattr(tr, "removed", False):
                    continue
                wb = warp_box(tr.box, motion) if motion is not None else list(tr.box)
                if wb:
                    tr_boxes.append(wb)

        # 模拟实时 roi_now 门控（live_server.py:1418：非 fast 或 run_t-last_roi_t>=0.8，且 desk_diff>=8 或 run_t-last_roi_t>=ROI_GAP=1.0；
        # 离线无像素 desk_diff 时，roi_on_nofast="time_gap" 即只采用确定性的 1.0s 间隔分支）
        roi_due = (last_roi_t is None) or ((t - last_roi_t) >= roi_gap_s - 1e-6) or ((t - last_roi_t) < 0)
        if roi_on_nofast == "always":
            roi_now = True
        elif roi_on_nofast == "never":
            roi_now = False
        else:
            roi_now = bool(roi_due and (not is_fast or (last_roi_t is None) or (t - last_roi_t >= 0.8)))
        if not is_fast and roi_now:
            last_roi_t = t
            n_roi_used += 1

        det_rows = filter_det_rows(
            it.get("rows") or [], det_mode,
            is_fast=is_fast, roi_now=roi_now, wide_proxy=wide_proxy,
        )
        rows_in, pmeta = apply_cls_policy(
            det_rows, known, policy,
            is_fast=is_fast, track_boxes=tr_boxes, dt_fast=dt_fast, dt=dt,
            todo_mode=todo_mode, new_box_dist=new_box_dist, fast1_proxy=fast1_proxy,
        )
        if white_guard:
            # 与 vision_analyze._stage_table_finalize 顺序一致：在分类复核/跳过之后、memory.update 之前做幽灵白板门
            from mahjong.vision_gates import withhold_ghost_white_rows
            rows_in = [dict(r) for r in rows_in]
            withhold_ghost_white_rows(rows_in)
        # 幽灵白板门若把非 cls_skipped 行的 tile 改成 '?'，TableMemory 仍会看到 cls_tile（与生产一致，生产也未清 cls_tile）
        tot_strip += pmeta["n_strip"]
        tot_rows += len(rows_in)
        tot_fast += 1 if is_fast else 0

        if hand_skip_on_fast and is_fast and last_hand is not None:
            hand_use = last_hand
        else:
            hand_use = hand or None
            if hand:
                last_hand = list(hand)

        mem.update(
            t, rows_in, motion=motion, fast=(mem_update_fast and is_fast),
            hand_tiles=hand_use, hand_discard=None,
        )
        prev_t = t

        hr = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))

        def _ids(rows_):
            return {int(r["track_id"]) for r in rows_ if r.get("track_id") is not None}

        s0 = _ids(hr)
        h1 = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
        s1 = _ids(h1)
        h2 = filter_dead_history_rows(h1, hide_occluded=True)
        s2 = _ids(h2)
        # 缓存 item['hand'] 是牌名字符串，无手牌框坐标；hand_boxes_mode="synthetic_band" 时仅测试用，默认 "none" 与 replay_official 一致
        hb_boxes = []
        if hand_boxes_mode == "row_boxes" and isinstance(hand_use, list) and hand_use and isinstance(hand_use[0], Mapping):
            hb_boxes = [r["box"] for r in hand_use if r.get("box")]
        h3 = _filter_hand_band_history(h2, hb_boxes, 1920, 1080)
        s3 = _ids(h3)
        h4 = apply_fp_filter(h3, now_t=t, tracks=all_tr)
        s4 = _ids(h4)
        h5 = _exclude_meldzone_ledger_rows(h4, 1920, 1080)
        s5 = _ids(h5)

        bowl_box = bowls.get(str(round(t, 4))) if use_bowl else None
        excl = None
        if bvg is not None:
            h6 = bvg.filter_rows(h5, bowl_box)
        else:
            h6 = h5
        s6 = _ids(h6)
        if bvg is not None:
            excl = bvg.exclude_circle(bowl_box)
        h7 = stab.update(h6, t, motion=motion, copies=cm, tracks=all_tr, exclude_circle=excl) if stab is not None else h6
        if stab is not None:
            # 稳定器输出行的 track_id 是 disp_tid(=slot_id)，真实底层轨迹 id 在 table_track_id
            s7 = {int(r["table_track_id"]) for r in h7 if r.get("table_track_id") is not None}
        else:
            s7 = _ids(h7)
        h = h7
        u = R.unowned_of(h)

        cnt = collections.Counter(str(r["tile"]) for r in u)
        mc = max(cnt.values()) if cnt else 0
        max_c = max(max_c, mc)
        if mc > 4:
            over4 += 1
        if len(u) > 1:
            ss = [int(r.get("slot_id", r.get("seq", 0))) for r in u]
            if ss != sorted(ss):
                ord_viol += 1
        u_frames.append((t, u))
        all_frames.append((t, h))
        seq.append((t, [(r.get("track_id"), str(r.get("tile"))) for r in u], u))

        if collect_diagnostics:
            stage_sets = [s0, s1, s2, s3, s4, s5, s6, s7]
            stage_names = ["history_rows", "drop_stale", "hide_occluded", "hand_band", "fp_filter", "meldzone", "bowl", "stabilizer"]

            def _stage_map(tid_):
                m = {}
                for nm, st in zip(stage_names, stage_sets):
                    m[nm] = (tid_ in st)
                return m

            trs = [_compact_track(tr) for tr in mem._tracks.values()]
            for tr_d in trs:
                tr_d["stages"] = _stage_map(tr_d["track_id"])
            # _gone 轨迹也可能通过 history_rows/_gone 留在牌河，补齐它们的 stage 存活信息供诊断
            gone_diag = []
            for tr in getattr(mem, "_gone", []):
                gd = _compact_track(tr)
                gd["stages"] = _stage_map(gd["track_id"])
                gone_diag.append(gd)
            cur_by_id = {r["track_id"]: r for r in trs}
            for gd in gone_diag:
                cur_by_id.setdefault(gd["track_id"], gd)
            all_diag_tracks = list(cur_by_id.values())
            for tid, old_d in prev_live_ids.items():
                if tid not in cur_by_id:
                    removed_events.append({"t": round(t, 3), "track_id": tid, "last_state": old_d})
            prev_live_ids = cur_by_id
            for tid, row_d in cur_by_id.items():
                if prev_labels.get(tid) != row_d["tile"]:
                    label_events.append({
                        "t": round(t, 3), "track_id": tid, "from": prev_labels.get(tid),
                        "to": row_d["tile"], "source": row_d["label_source"],
                        "hits": row_d["hits"], "box": row_d["box"],
                    })
                    prev_labels[tid] = row_d["tile"]
                track_hist[tid].append({"t": round(t, 3), **row_d})
            # 被清出 _tracks 且不在 _gone 的轨迹（removed=True 且未 confirmed 的）也要留最后状态
            diag_frames.append({
                "t": round(t, 3), "run_t": it.get("_run_t", round(t, 4)), "is_fast": is_fast,
                "n_rows_raw": len(it.get("rows") or []), "n_strip": pmeta["n_strip"],
                "n_known_boxes": len(known),                 "n_tracks": len(all_diag_tracks),
                "n_u": len(L.filter_output_rows(u)),
                "tracks": all_diag_tracks,
            })

    res = {
        "u_frames": u_frames, "all_frames": all_frames, "seq": seq,
        "over4": over4, "max_tile": max_c, "ord_viol": ord_viol,
        "n_frames": len(items), "n_fast": tot_fast, "fast_frac": round(tot_fast / max(1, len(items)), 4),
        "strip_frac": round(tot_strip / max(1, tot_rows), 4),
        "roi_nofast_frames": n_roi_used,
    }
    if collect_diagnostics:
        res["diag_frames"] = diag_frames
        res["track_hist"] = dict(track_hist)
        res["label_events"] = label_events
        res["removed_events"] = removed_events
        # 包含已被 remove 的轨迹最后快照（从 label_events 和 diag 补）
        mem_last_tracks = {}
        for tr in list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", [])):
            mem_last_tracks[int(tr.track_id)] = _compact_track(tr)
        res["final_mem_tracks"] = mem_last_tracks
        # 收集全过程出现过的所有 track_id 的最终已知状态（取 track_hist 最后一条，若之后消失标注 last_seen_t）
        last_track_state = {}
        for tid, arr in track_hist.items():
            last_track_state[tid] = arr[-1]
        for tid, st in mem_last_tracks.items():
            last_track_state[tid] = st
        res["last_track_state"] = last_track_state
        res["mem_fixes"] = [dict(x) for x in getattr(mem, "fixes", [])]
    return res


def summarize_p1(res: dict, seg: tuple[float, float] = (40, 100), *, use_all_frames: bool = False) -> dict:
    r = dict(res)
    if use_all_frames:
        r["u_frames"] = res["all_frames"]
    return R.summarize(r, seg)


def eval_on_gt_subset(u_frames: Sequence[tuple[float, Sequence[dict]]], seg: tuple[float, float],
                      allowed_tg: Optional[set[float]] = None) -> dict:
    """L.eval_frames 的包装：可选只评落在 allowed_tg（GT 快照时刻集合）内的快照，用于与 1x 同子集对照。"""
    gt = L.gt_snapshots()
    orig = L.gt_snapshots

    def _filtered(min_river_rows: int = 4):
        d = orig(min_river_rows)
        if allowed_tg is None:
            return d
        return {t: v for t, v in d.items() if any(abs(t - a) < 1e-6 for a in allowed_tg)}

    L.gt_snapshots = _filtered
    try:
        return L.eval_frames(u_frames, seg)
    finally:
        L.gt_snapshots = orig
