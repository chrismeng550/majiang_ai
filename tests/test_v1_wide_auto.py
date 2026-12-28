# -*- coding: utf-8 -*-
"""V1 纯合成单测：因果性 wide_once 门 + engine 钩子 + GPU 复验脚本纯函数。

不加载模型/视频/锁，不读 pkl。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "outputs" / "mainline_1228"
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pytest

import V1_wide_auto_policy as W
from V1_wide_auto_policy import (RECOMMENDED_CONFIG, WideAutoPolicy,
                                 install_wide_auto_engine_hook, motion_translation_px,
                                 summarize_rows)


# --------------------------------------------------------------------------- policy


def _feed(pol: WideAutoPolicy, t: float, mode: str, rows=None):
    pol.report_processed(t, mode, rows)


def _rows(n_in: int, n_out: int = 0):
    # 落在真实宽桌 ROI (269,205,1670,686) 内的行 + 落在 ROI 外的行（y≈900）
    out = []
    for i in range(n_in):
        out.append({"box": [400.0 + i * 5, 300.0, 460.0 + i * 5, 360.0]})
    for i in range(n_out):
        out.append({"box": [400.0 + i * 5, 900.0, 460.0 + i * 5, 960.0]})
    return out


def test_decide_returns_only_allowed_literals():
    pol = WideAutoPolicy()
    for t in range(0, 40):
        mode = pol.decide(float(t), motion=None)
        assert mode in ("wide_once", "default")
        pol.report_processed(float(t), mode, _rows(6))


def test_cold_start_is_default_then_wide_once():
    pol = WideAutoPolicy({"warmup_frames": 1, "default_refresh_s": 3.0})
    assert pol.decide(0.0) == "default"
    pol.report_processed(0.0, "default", _rows(6))
    assert pol.decide(0.5) == "wide_once"


def test_causality_same_history_same_output_and_prev_summary_ignored():
    rows = _rows(6)
    p1, p2 = WideAutoPolicy(), WideAutoPolicy()
    for t in (0.0, 0.4, 0.8):
        m1 = p1.decide(t)
        m2 = p2.decide(t)
        assert m1 == m2
        p1.report_processed(t, m1, rows)
        p2.report_processed(t, m2, rows)
    # 传入完全不同的 prev_summary 不影响输出（忽略外部数据，防未来信息泄漏）
    a = p1.decide(1.2, motion=None, prev_summary=None)
    b = p2.decide(1.2, motion=None,
                  prev_summary={"n_rows": 0, "outside_frac": 1.0, "mode": "wide_once"})
    assert a == b


def test_reset_clears_state_back_to_default():
    pol = WideAutoPolicy({"warmup_frames": 1, "default_refresh_s": 10.0})
    assert pol.decide(0.0) == "default"
    pol.report_processed(0.0, "default", _rows(6))
    assert pol.decide(0.5) == "wide_once"
    pol.reset()
    assert pol.decide(0.6) == "default"


def test_default_refresh_due_forces_default():
    pol = WideAutoPolicy({"warmup_frames": 1, "default_refresh_s": 3.0, "max_wide_streak": 99})
    assert pol.decide(0.0) == "default"
    pol.report_processed(0.0, "default", _rows(6))
    assert pol.decide(1.0) == "wide_once"
    pol.report_processed(1.0, "wide_once", _rows(6))
    assert pol.decide(2.9) == "wide_once"
    assert pol.decide(3.0) == "default"


def test_large_motion_forces_default_and_window():
    pol = WideAutoPolicy({"warmup_frames": 1, "default_refresh_s": 30.0, "motion_px_trigger": 14.0,
                          "motion_force_default_s": 2.0})
    assert pol.decide(0.0) == "default"
    pol.report_processed(0.0, "default", _rows(6))
    assert pol.decide(0.5, motion=[[1.0, 0.0, 3.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]) == "wide_once"
    big = [[1.0, 0.0, 25.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]]
    assert pol.decide(1.0, motion=big) == "default"
    pol.report_processed(1.0, "default", _rows(6))
    assert pol.decide(2.5, motion=None) == "default"      # 强制窗内
    pol.report_processed(2.5, "default", _rows(6))
    assert pol.decide(3.5, motion=None) == "wide_once"     # 窗口已过


def test_low_rows_after_wide_once_forces_default():
    pol = WideAutoPolicy({"warmup_frames": 1, "default_refresh_s": 30.0, "low_rows_ratio": 0.55,
                          "low_rows_min_baseline": 3, "low_rows_force_default_s": 2.0})
    assert pol.decide(0.0) == "default"
    pol.report_processed(0.0, "default", _rows(10))         # 基线 10 行
    assert pol.decide(0.3) == "wide_once"
    pol.report_processed(0.3, "wide_once", _rows(3))        # 3 < 0.55*10
    assert pol.decide(0.6) == "default"


def test_default_outside_frac_forces_default_window():
    pol = WideAutoPolicy({"warmup_frames": 1, "default_refresh_s": 30.0,
                          "outside_frac_trigger": 0.25, "outside_force_default_s": 3.0,
                          "wroi_box": (0.0, 0.0, 500.0, 500.0)})
    assert pol.decide(0.0) == "default"
    pol.report_processed(0.0, "default", _rows(4, 4))      # 4/8 落在 wroi 外
    pol.report_processed(0.3, "default", _rows(4, 4))
    assert pol.decide(0.6) == "default"                     # outside_frac 触发
    pol.report_processed(0.6, "default", _rows(8, 0))
    assert pol.decide(1.0) == "default"                     # 强制窗内
    pol.report_processed(1.0, "default", _rows(8, 0))
    assert pol.decide(4.0) == "wide_once"


def test_max_wide_streak_cap():
    pol = WideAutoPolicy({"warmup_frames": 1, "default_refresh_s": 100.0, "max_wide_streak": 2})
    assert pol.decide(0.0) == "default"
    pol.report_processed(0.0, "default", _rows(6))
    assert pol.decide(0.2) == "wide_once"
    pol.report_processed(0.2, "wide_once", _rows(6))
    assert pol.decide(0.4) == "wide_once"
    pol.report_processed(0.4, "wide_once", _rows(6))
    assert pol.decide(0.6) == "default"


def test_back_seek_resets_and_fast_reports_do_not_advance_default_timer():
    pol = WideAutoPolicy({"warmup_frames": 1, "default_refresh_s": 2.0})
    assert pol.decide(10.0) == "default"
    pol.report_processed(10.0, "default", _rows(6))
    pol.report_processed(12.5, "fast", _rows(6))   # fast 帧不推进 default 计时
    assert pol.decide(12.5) == "default"           # 已超 2s → default
    pol.report_processed(12.5, "default", _rows(6))
    # 回拖 0.5s 以上 → reset → 冷启动 default
    assert pol.decide(5.0) == "default"


def test_motion_translation_px_and_summarize_rows():
    assert motion_translation_px(None) == 0.0
    assert abs(motion_translation_px([[1, 0, 3.0], [0, 1, 4.0], [0, 0, 1]]) - 5.0) < 1e-9
    assert abs(motion_translation_px({"dx": 3.0, "dy": -4.0}) - 5.0) < 1e-9
    sm = summarize_rows(_rows(3, 1), wroi=(0.0, 0.0, 1000.0, 500.0))
    assert sm["n_rows"] == 4 and sm["n_out_wroi"] == 1
    assert abs(sm["outside_frac"] - 0.25) < 1e-9


def test_recommended_config_is_plain_dict():
    assert isinstance(RECOMMENDED_CONFIG, dict)
    assert RECOMMENDED_CONFIG["default_refresh_s"] > 0


# --------------------------------------------------------------------------- engine hook


class _FakeEngine:
    def __init__(self):
        self.calls = []

    def analyze_frame(self, frame, rules, fast=False, **kw):
        self.calls.append({"fast": fast, "kw": dict(kw)})
        return {"table": [{"tile": "1万", "box": [400.0, 300.0, 460.0, 360.0]}]}


def test_hook_non_fast_injects_policy_decision_and_fast_passes_through():
    eng = _FakeEngine()
    pol = WideAutoPolicy({"warmup_frames": 1, "default_refresh_s": 30.0})
    clock = {"t": 0.0}
    uninstall = install_wide_auto_engine_hook(eng, pol, clock=lambda: clock["t"])

    eng.analyze_frame("f", "r", fast=False)         # 冷启动 → default
    assert eng.calls[-1]["kw"]["table_detect_mode"] == "default"
    clock["t"] = 0.5
    eng.analyze_frame("f", "r", fast=False)         # → wide_once
    assert eng.calls[-1]["kw"]["table_detect_mode"] == "wide_once"
    clock["t"] = 0.8
    eng.analyze_frame("f", "r", fast=True, table_detect_mode="wide_once")  # fast 透传不改
    assert eng.calls[-1]["fast"] is True
    assert eng.calls[-1]["kw"]["table_detect_mode"] == "wide_once"

    uninstall()
    uninstall()                                      # 幂等
    eng.analyze_frame("f", "r", fast=False)
    assert "table_detect_mode" not in eng.calls[-1]["kw"]   # 已恢复原方法


def test_hook_reports_rows_to_policy():
    eng = _FakeEngine()
    pol = WideAutoPolicy({"warmup_frames": 5, "default_refresh_s": 30.0})
    install_wide_auto_engine_hook(eng, pol, clock=lambda: 0.0)
    eng.analyze_frame("f", "r", fast=False)
    assert pol._base_rows == 1
    assert pol.stats()["n_decided"] == 1


# --------------------------------------------------------------------------- V1_gpu_abba pure funcs


def test_validate_seg_args_holdout_guard():
    import V1_gpu_abba as G
    assert G.validate_seg_args(60, 100) is None
    assert G.validate_seg_args(280, 320) is not None
    assert "留出段" in G.validate_seg_args(280, 320)
    assert G.validate_seg_args(280, 320, allow_holdout=True) is None
    assert G.validate_seg_args(100, 100) is not None


def test_check_health():
    import V1_gpu_abba as G
    assert G.check_health(20, "") is None
    assert G.check_health(9, "") is not None
    assert G.check_health(20, "boom") is not None


def test_build_preset_env_modes():
    import V1_gpu_abba as G
    p = G.build_preset_env("prod_default")
    assert p["MAHJONG_NORMAL_TABLE_MODE"] == "default"
    assert p["MAHJONG_HAND_RECHECK_GAP"] == "1.2"
    c = G.build_preset_env("cpu_river_fast")
    assert c["MAHJONG_NORMAL_TABLE_MODE"] == "wide_once"
    w = G.build_preset_env("wide_auto")
    assert w["MAHJONG_NORMAL_TABLE_MODE"] == "default"
    assert w["MAHJONG_HAND_RECHECK_GAP"] == c["MAHJONG_HAND_RECHECK_GAP"]
    ov = G.build_preset_env("wide_auto", {"X_KEY": "1"})
    assert ov["X_KEY"] == "1"
    with pytest.raises(ValueError):
        G.build_preset_env("nope")


# --------------------------------------------------------------------------- 协调者审查修复守卫


def test_fast_report_does_not_clobber_last_nonfast_mode():
    """修复前 report_processed('fast') 会覆盖 _last_mode，导致 fast 后的下一非 fast 决策丢失 low_rows/streak 触发。"""
    pol = WideAutoPolicy({"warmup_frames": 1, "default_refresh_s": 30.0, "low_rows_ratio": 0.55,
                          "low_rows_min_baseline": 3, "low_rows_force_default_s": 2.0})
    assert pol.decide(0.0) == "default"
    pol.report_processed(0.0, "default", _rows(10))
    assert pol.decide(0.3) == "wide_once"
    pol.report_processed(0.3, "wide_once", _rows(2))     # wide_once 只出 2 行（< 5.5）
    pol.report_processed(0.5, "fast", _rows(20))          # 中间插一帧 fast
    assert pol._last_mode == "wide_once"
    assert pol.decide(0.7) == "default"                  # low_rows 仍然触发
    pol.report_processed(0.7, "default", _rows(10))

    # wide_streak 同样不被 fast 掩盖
    p2 = WideAutoPolicy({"warmup_frames": 1, "default_refresh_s": 100.0, "max_wide_streak": 2})
    assert p2.decide(0.0) == "default"
    p2.report_processed(0.0, "default", _rows(6))
    p2.report_processed(0.2, "wide_once", _rows(6))
    p2.report_processed(0.3, "wide_once", _rows(6))
    p2.report_processed(0.35, "fast", _rows(6))
    assert p2.decide(0.4) == "default"


def test_hook_estimates_motion_from_frames_causally_when_kw_missing():
    """worker 不传 motion kw 时，钩子用前后帧小灰度因果估算 motion，大幅位移能触发 default。"""
    np = pytest.importorskip("numpy")
    rng = np.random.RandomState(7)
    base = rng.randint(0, 255, (360, 640, 3), dtype=np.uint8)
    shifted = np.zeros_like(base)
    shift = 40
    shifted[:, shift:, :] = base[:, :-shift, :]          # 画面内容向右平移 40px

    eng = _FakeEngine()
    pol = WideAutoPolicy({"warmup_frames": 1, "default_refresh_s": 30.0, "motion_px_trigger": 14.0})
    clock = {"t": 10.0}
    install_wide_auto_engine_hook(eng, pol, clock=lambda: clock["t"])
    # 第一帧冷启动 default；用 8 行模拟建立基线
    eng.analyze_frame(base, "r", fast=False)
    pol._base_rows = 8
    clock["t"] = 10.4
    eng.analyze_frame(shifted, "r", fast=False)          # 不传 motion kw，靠帧差估算
    assert pol.events[-1]["reason"].startswith("motion"), pol.events[-1]

    # 关闭自算 motion 后，同图像无 motion kw 不触发 motion 规则
    eng2 = _FakeEngine()
    pol2 = WideAutoPolicy({"warmup_frames": 1, "default_refresh_s": 30.0, "motion_px_trigger": 14.0})
    clock2 = {"t": 10.0}
    install_wide_auto_engine_hook(eng2, pol2, clock=lambda: clock2["t"],
                                  estimate_motion_from_frames=False)
    eng2.analyze_frame(base, "r", fast=False)
    clock2["t"] = 10.4
    eng2.analyze_frame(shifted, "r", fast=False)
    assert not pol2.events[-1]["reason"].startswith("motion")


def test_build_preset_env_rel_modes_and_overlap_guard():
    import V1_gpu_abba as G
    rel = G.build_preset_env("cpu_river_fast_rel")
    assert rel["MAHJONG_RELEASE_DRIFTED_LOCK"] == "1"
    assert rel["MAHJONG_NORMAL_TABLE_MODE"] == "wide_once"
    assert rel["MAHJONG_RELEASE_DRIFT_PX"] == "60.0"
    wrel = G.build_preset_env("wide_auto_rel")
    assert wrel["MAHJONG_RELEASE_DRIFTED_LOCK"] == "1"
    assert wrel["MAHJONG_NORMAL_TABLE_MODE"] == "default"
    assert G.validate_seg_args(270, 290) is not None
    assert G.validate_seg_args(315, 340) is not None
    assert G.validate_seg_args(270, 290, allow_holdout=True) is None
