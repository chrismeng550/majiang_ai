# -*- coding: utf-8 -*-
"""P1 回放与策略纯函数合成单测（纯合成数据，不读 pkl/GT，不加载模型）。"""
from __future__ import annotations

import copy
import math
import sys

import numpy as np
import pytest

from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "outputs" / "mainline_1228"))

import P1_replay_lib as P  # noqa: E402
import replay_official as R  # noqa: E402


def _make_items(n=20, dt=0.3, speed_x=10.0, t0=40.0):
    """合成缓存项：motion 为上一帧→本帧的 x 方向平移矩阵 M = [[1,0,dx],[0,1,0],[0,0,1]]。"""
    items = []
    for i in range(n):
        dx = dt * speed_x if i > 0 else 0.0
        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        items.append({"t": round(t0 + i * dt, 6), "rows": [], "hand": [], "motion": M})
    return items


def _shifted_x(m):
    return float(np.asarray(m, dtype=float)[0, 2])


def test_holdout_cache_is_hard_refused():
    with pytest.raises(ValueError):
        P.load_cache("cache_dyn_280_320.pkl")
    with pytest.raises(ValueError):
        P.load_cache("../pkg_live/cache_dyn_280_320.pkl")


def test_resample_phase0_matches_official_and_motion_accumulates():
    items = _make_items(21, dt=0.3, speed_x=10.0)
    snap = copy.deepcopy(items)
    got = P.resample_with_phase(items, 0.9, phase_s=0.0)
    ref = R.resample_items(items, 0.9)
    assert len(got) == len(ref)
    for a, b in zip(got, ref):
        assert abs(a["t"] - b["t"]) < 1e-6
        assert np.allclose(a["motion"], b["motion"])
    # 每次抽样间隔 0.9s，速度 10px/s → 位移应为 9px（首帧 motion 按原缓存为 0 或前 0.3s 平移，验证非首帧）
    assert math.isclose(_shifted_x(got[1]["motion"]), 9.0, abs_tol=1e-5)
    # 输入未被修改
    for a, b in zip(items, snap):
        assert np.allclose(a["motion"], b["motion"])


def test_resample_phase_shifts_grid_and_validates():
    items = _make_items(21, dt=0.3, speed_x=10.0)
    r0 = P.resample_with_phase(items, 0.9, phase_s=0.0)
    r1 = P.resample_with_phase(items, 0.9, phase_s=0.3)
    assert abs(r1[0]["t"] - (r0[0]["t"] + 0.3)) < 1e-6
    assert abs(r1[1]["t"] - (r0[1]["t"] + 0.3)) < 1e-6
    assert math.isclose(_shifted_x(r1[1]["motion"]), 9.0, abs_tol=1e-5)  # motion 从 40.3 首帧累计到 41.2（跨被跳过的 40.6）
    with pytest.raises(ValueError):
        P.resample_with_phase(items, 0.0)
    with pytest.raises(ValueError):
        P.resample_with_phase(items, 0.9, phase_s=-0.1)


def test_select_items_for_trace_monotonic_and_motion():
    items = _make_items(30, dt=0.3, speed_x=20.0)
    targets = [40.05, 40.92, 41.01, 42.4]  # 含两个非常接近的目标时刻
    sel = P.select_items_for_trace(items, targets)
    ts = [x["t"] for x in sel]
    assert all(ts[i] < ts[i + 1] for i in range(len(ts) - 1))  # 严格递增，不重复喂同一帧
    # 验证 motion 复合与按索引差直接计算一致（10px/0.3s? speed=20, dt=0.3 → dx=6px/帧）
    for k in range(1, len(sel)):
        j_cur = round((sel[k]["t"] - 40.0) / 0.3)
        j_prev = round((sel[k - 1]["t"] - 40.0) / 0.3)
        expected_dx = (j_cur - j_prev) * 6.0
        assert math.isclose(_shifted_x(sel[k]["motion"]), expected_dx, abs_tol=1e-5)


def test_is_new_box_for_tracks():
    b_new = [200, 200, 260, 260]
    b_old_near = [205, 205, 265, 265]
    assert P.is_new_box_for_tracks(b_new, []) is True
    assert P.is_new_box_for_tracks(b_new, [[205, 205, 265, 265]], dist_tol=0.6) is False
    assert P.is_new_box_for_tracks(b_new, [[900, 900, 960, 960]], dist_tol=0.6) is True


def _sample_rows():
    return [
        {"box": [100, 100, 160, 160], "tile": "5万", "conf": 0.95, "det_tile": "3万", "det_conf": 0.6,
         "cls_tile": "5万", "cls_conf": 0.98, "roi": True},
        {"box": [300, 300, 360, 360], "tile": "东风", "conf": 0.9, "det_tile": "南风", "det_conf": 0.7,
         "cls_tile": "东风", "cls_conf": 0.92, "roi": False},
        {"box": [900, 500, 960, 560], "tile": "白板", "conf": 0.8, "det_tile": "白板", "det_conf": 0.3,
         "cls_tile": "白板", "cls_conf": 0.85, "roi": True},
    ]


def test_filter_det_rows_modes():
    rows = _sample_rows()
    snap = copy.deepcopy(rows)
    assert P.filter_det_rows(rows, "all") == rows
    no_roi = P.filter_det_rows(rows, "roi_nofast", is_fast=False, roi_now=False)
    assert len(no_roi) == 1 and no_roi[0]["box"] == [300, 300, 360, 360]
    fast_live = P.filter_det_rows(rows, "live_like", is_fast=True, wide_proxy="union_in_wroi")
    # [100,100] 和 [300,300] 均在宽 ROI (269,205,1670,686) 内？100,100 不在（<269,<205）→ 被滤掉
    assert all(r["box"] != [100, 100, 160, 160] for r in fast_live)
    assert rows == snap  # 输入不被修改


def test_apply_cls_policy_full_known_strip_fastmix():
    rows = _sample_rows()
    snap = copy.deepcopy(rows)
    known = [[95, 95, 165, 165]]  # 覆盖第 0 行
    full, _ = P.apply_cls_policy(rows, known, "full")
    ks, _ = P.apply_cls_policy(rows, known, "known_strip")
    assert full == ks  # 解释提示词 full 与 known_strip 在 locked_boxes 规则下等价
    assert full[0]["cls_skipped"] is True and full[0]["tile"] == "3万" and "cls_tile" not in full[0]
    assert full[1].get("cls_tile") == "东风"

    # fast_mix known_fast：fast 帧仍剥 known_boxes（与非 fast 的 known_strip 集合相同）
    fm_kf, _ = P.apply_cls_policy(rows, known, "fast_mix", is_fast=True, todo_mode="known_fast")
    assert fm_kf == ks
    # fast_mix unmatched_tracks：fast 帧连第 1 行（有已有轨迹框靠近但不在 known_boxes）也剥掉，只留远处新框
    trk_boxes = [[100, 100, 160, 160], [305, 305, 365, 365]]
    fm_trk, _ = P.apply_cls_policy(rows, known, "fast_mix", is_fast=True, todo_mode="unmatched_tracks", track_boxes=trk_boxes)
    assert fm_trk[0]["cls_skipped"] is True
    assert fm_trk[1]["cls_skipped"] is True  # 有已有轨迹匹配 → 非新框 → 剥 cls
    assert "cls_skipped" not in fm_trk[2] and fm_trk[2]["cls_tile"] == "白板"  # 远离已知框与已有轨迹的新框 → 保留 cls
    # 非 fast 帧不受 track_boxes 影响
    fm_trk_nf, _ = P.apply_cls_policy(rows, known, "fast_mix", is_fast=False, todo_mode="unmatched_tracks", track_boxes=trk_boxes)
    assert fm_trk_nf == ks
    assert rows == snap


def test_prod_fast_exact_row_fields():
    rows = _sample_rows()
    known = [[95, 95, 165, 165]]
    out_cls, _ = P.apply_cls_policy(rows, known, "prod_fast_exact", is_fast=True, fast1_proxy="cls")
    for r in out_cls:
        assert "cls_tile" not in r and "cls_conf" not in r and "cls_skipped" not in r
    assert out_cls[0]["tile"] == "3万" and out_cls[0]["conf"] == 0.6  # known_fast 行只有检测标签
    assert out_cls[1]["tile"] == "东风" and out_cls[1]["cls_source"] == "cls_fast1_proxy"  # 乐观 proxy

    out_det, _ = P.apply_cls_policy(rows, known, "prod_fast_exact", is_fast=True, fast1_proxy="det")
    assert all(r["tile"] == r["det_tile"] for r in out_det)  # 悲观下界：全部退回 det 标签

    out_nf, _ = P.apply_cls_policy(rows, known, "prod_fast_exact", is_fast=False)
    assert out_nf[0]["cls_skipped"] is True and out_nf[1].get("cls_tile") == "东风"  # 非 fast 与 known_strip 一致


def test_apply_param_overrides_whitelist_and_switch():
    from types import SimpleNamespace
    mem = SimpleNamespace(occlude_after=4, assoc_margin=0.2)
    P.apply_param_overrides(mem, {"occlude_after": 2}, enabled=False)
    assert mem.occlude_after == 4
    P.apply_param_overrides(mem, {"occlude_after": 2, "assoc_margin": 0.15}, enabled=True)
    assert mem.occlude_after == 2 and math.isclose(mem.assoc_margin, 0.15)
    with pytest.raises(ValueError):
        P.apply_param_overrides(mem, {"tile": "1万"}, enabled=True)


def test_simulate_worker_trace_deterministic_and_fast_rule():
    def svc(k, rng, fast):
        return 2.0 if k == 0 else 1.0  # 第 0 帧很慢 → 第 1 帧 dt>=1.8 必触发 fast

    t1 = P.simulate_worker_trace(60.0, 100.0, svc, seed=7, poll_overhead=0.0)
    t2 = P.simulate_worker_trace(60.0, 100.0, svc, seed=7, poll_overhead=0.0)
    assert t1["all_worker_frames"] == t2["all_worker_frames"]  # 确定性
    wf = t1["all_worker_frames"]
    assert wf[0]["fast"] is False  # 首帧 last_t_seen=None, last_bucket=None → 非 fast
    assert wf[1]["fast"] is True and wf[1]["dt_prev_run_t"] >= 1.8  # dt>=AUTO_FAST_LAG 触发
    # 轮询看到的 res_t 单调不减（auto_result 更晚 t 不被旧结果覆盖）
    rts = [p["res_t"] for p in t1["polls"]]
    assert all(rts[i] <= rts[i + 1] for i in range(len(rts) - 1))
