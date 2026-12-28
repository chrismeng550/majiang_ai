# -*- coding: utf-8 -*-
"""V1：因果自适应的 wide_once 门（纯函数/轻量类，无全局副作用，不加载任何模型）。

契约（协调者真机复验脚本按此导入）::

    RECOMMENDED_CONFIG: dict
    class WideAutoPolicy:
        __init__(config=None)
        reset()
        decide(t, motion=None, prev_summary=None) -> "wide_once" | "default"
        report_processed(t, mode, rows=None)
    install_wide_auto_engine_hook(engine, policy, *, clock=None) -> uninstall()

严格因果：``decide`` 的入参只有 ``t``、``motion`` 与历史 ``report_processed`` 记录，
**没有**「当前帧检测结果」这个入口；``prev_summary`` 只为 API 兼容保留，内部有历史状态时
一律忽略它（宁可不用，也不接受外部塞进来的当前帧信息）。

设计（三类正交风险）：
1. 固定节流：``wide_once`` 连续用久了位置会漂 → 距上一帧 ``default`` 超过 ``default_refresh_s``
   强制补一帧 ``default`` 刷新位置；另有 ``max_wide_streak`` 兜底。
2. 输入框分布信号：
   - 上一帧 ``wide_once`` 的行数相对上次 ``default`` 基线异常偏低 → 说明宽 ROI 里漏得多，短窗切回 ``default``；
   - 上一帧 ``default`` 里有大量行落在宽桌 ROI 之外 → 宽 ROI 裁切已经偏出真实牌桌区域，短窗切回 ``default``。
3. 相机大幅转动：``motion`` 平移幅度超过 ``motion_px_trigger`` → 当前帧直接 ``default`` 并短窗保持。
"""
from __future__ import annotations

import math
import time
from typing import Any, Iterable, Mapping, Optional, Sequence

# 冻结的推荐参数（离线代理验证后定稿；单测锁住语义）
RECOMMENDED_CONFIG: dict[str, Any] = {
    "default_refresh_s": 3.0,        # 距上一帧 default 超过这么久 → 强制 default 刷位置
    "warmup_frames": 2,              # 开场先跑 N 帧 default 建立行数基线
    "max_wide_streak": 8,            # 连续 wide_once 帧数上限（兜底）
    "motion_px_trigger": 14.0,       # motion 平移幅度超过多少像素 → 当前帧 default + 短窗保持
    "motion_force_default_s": 2.0,
    "low_rows_ratio": 0.55,          # wide_once 行数 < 该比例 × 基线 → 切回 default
    "low_rows_min_baseline": 3,      # 基线行数太小时比例判据不可靠，不启用
    "low_rows_force_default_s": 2.0,
    "outside_frac_trigger": 0.25,    # default 帧里落在宽 ROI 外的行占比 ≥ 该值 → 宽 ROI 偏了
    "outside_force_default_s": 3.0,
    "back_seek_tol_s": 0.5,          # t 倒退超过该值视为回拖 → reset
    "wroi_wh": (1920, 1080),         # 用于取宽桌 ROI 的标称分辨率
}

_ALLOWED_MODES = ("wide_once", "default")

_WROI_CACHE: dict[tuple[int, int], Optional[tuple[float, float, float, float]]] = {}


def default_wroi(wh: tuple[int, int] = (1920, 1080)) -> Optional[tuple[float, float, float, float]]:
    """宽桌 ROI 框（像素坐标）。取不到（例如无 mahjong 包的单测环境）返回 None。"""
    key = (int(wh[0]), int(wh[1]))
    if key in _WROI_CACHE:
        return _WROI_CACHE[key]
    box = None
    try:
        from mahjong.vision_features import _wide_table_roi_box  # 延迟导入，失败不影响策略
        b = _wide_table_roi_box(int(wh[0]), int(wh[1]), None)
        if b is not None and len(b) >= 4:
            box = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    except Exception:
        box = None
    _WROI_CACHE[key] = box
    return box


def _center(box: Sequence[float]) -> tuple[float, float]:
    return (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5


def motion_translation_px(motion: Any) -> float:
    """把 motion（3x3 / 2x3 矩阵，或 {'dx','dy'} 字典，或 None）折算成平移幅度（像素）。"""
    if motion is None:
        return 0.0
    if isinstance(motion, Mapping):
        try:
            return math.hypot(float(motion.get("dx", 0.0) or 0.0), float(motion.get("dy", 0.0) or 0.0))
        except (TypeError, ValueError):
            return 0.0
    try:
        rows = list(motion)
        if len(rows) >= 2 and len(rows[0]) >= 3 and len(rows[1]) >= 3:
            return math.hypot(float(rows[0][2]), float(rows[1][2]))
    except Exception:
        return 0.0
    return 0.0


def summarize_rows(rows: Optional[Iterable[Mapping[str, Any]]],
                   wroi: Optional[Sequence[float]] = None) -> dict[str, Any]:
    """行摘要（纯函数）：总行数、落在宽 ROI 内/外的行数。供 policy 内部与离线评估共用。"""
    n = n_in = n_out = 0
    for r in rows or ():
        if not isinstance(r, Mapping):
            continue
        b = r.get("box") or []
        if len(b) < 4:
            continue
        n += 1
        if wroi is not None and len(wroi) >= 4:
            cx, cy = _center(b)
            if float(wroi[0]) <= cx <= float(wroi[2]) and float(wroi[1]) <= cy <= float(wroi[3]):
                n_in += 1
            else:
                n_out += 1
    return {"n_rows": n, "n_in_wroi": n_in, "n_out_wroi": n_out,
            "outside_frac": (n_out / n) if n else 0.0}


class WideAutoPolicy:
    """因果自适应 wide_once 门（会话内状态；线程间请单实例单用或外加锁）。

    用法（真机子进程）::

        policy = WideAutoPolicy()
        uninstall = install_wide_auto_engine_hook(engine, policy, clock=lambda: record.target_t)
        # ... worker 跑完后 uninstall()

    离线（V1_offline_eval）::

        mode = policy.decide(t, motion=item.get("motion"))
        # 用该 mode 对应的检测可用集跑完本帧后：
        policy.report_processed(t, mode, rows_used)
    """

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        cfg = dict(RECOMMENDED_CONFIG)
        if isinstance(config, Mapping):
            for k, v in config.items():
                if k in cfg:
                    cfg[k] = v
        self.config: dict[str, Any] = cfg
        self._wroi = cfg.get("wroi_box")
        self.reset()

    # ---------- 状态 ----------
    def reset(self) -> None:
        self._last_t: Optional[float] = None
        self._last_mode: Optional[str] = None
        self._last_default_t: Optional[float] = None
        self._base_rows: Optional[int] = None       # 上次 default 帧行数基线
        self._last_wide_rows: Optional[int] = None
        self._last_outside_frac: float = 0.0
        self._wide_streak: int = 0
        self._force_until: Optional[float] = None
        self._n_decided: int = 0
        self._n_wide: int = 0
        self._n_default: int = 0
        self.events: list[dict[str, Any]] = []       # 诊断（最近 200 条）

    # ---------- 内部 ----------
    def _wroi_box(self) -> Optional[Sequence[float]]:
        if self._wroi is not None:
            return self._wroi
        wh = self.config.get("wroi_wh") or (1920, 1080)
        return default_wroi((int(wh[0]), int(wh[1])))

    def _log(self, t: float, reason: str, mode: str) -> None:
        self.events.append({"t": round(float(t), 3), "reason": reason, "mode": mode})
        if len(self.events) > 200:
            del self.events[:-200]

    def stats(self) -> dict[str, Any]:
        return {"n_decided": self._n_decided, "n_wide": self._n_wide, "n_default": self._n_default,
                "wide_frac": (self._n_wide / self._n_decided) if self._n_decided else 0.0}

    # ---------- 决策 ----------
    def decide(self, t: float, motion: Any = None, prev_summary: Optional[Mapping[str, Any]] = None) -> str:
        """返回 ``"wide_once"`` 或 ``"default"``。

        只用 ``t``、``motion`` 与本对象内部历史（``report_processed`` 写入）。
        ``prev_summary`` 一律忽略（见模块 docstring 的因果约束）。
        """
        del prev_summary  # 故意不用：策略状态只能来自内部 report_processed
        t = float(t)
        if self._last_t is not None and t < self._last_t - float(self.config["back_seek_tol_s"]):
            self.reset()  # 回拖：整段状态作废，从 default 重新开始
        mode, reason = self._decide_impl(t, motion)
        self._last_t = t
        self._n_decided += 1
        if mode == "wide_once":
            self._n_wide += 1
        else:
            self._n_default += 1
        self._log(t, reason, mode)
        return mode

    def _decide_impl(self, t: float, motion: Any) -> tuple[str, str]:
        c = self.config
        if self._last_default_t is None and self._base_rows is None:
            return "default", "cold_start"
        if self._n_decided < int(c["warmup_frames"]):
            return "default", "warmup"
        if self._last_default_t is None or (t - self._last_default_t) >= float(c["default_refresh_s"]):
            return "default", "default_refresh_due"
        if self._force_until is not None and t < self._force_until:
            return "default", "force_window"
        mv = motion_translation_px(motion)
        if mv >= float(c["motion_px_trigger"]):
            self._force_until = max(self._force_until or t, t + float(c["motion_force_default_s"]))
            return "default", f"motion({mv:.1f}px)"
        if self._last_mode == "wide_once" and self._wide_streak >= int(c["max_wide_streak"]):
            return "default", "wide_streak_cap"
        if self._last_mode == "wide_once" and self._base_rows:
            if self._base_rows >= int(c["low_rows_min_baseline"]) and self._last_wide_rows is not None:
                if self._last_wide_rows < float(c["low_rows_ratio"]) * float(self._base_rows):
                    self._force_until = max(self._force_until or t, t + float(c["low_rows_force_default_s"]))
                    return "default", f"low_rows({self._last_wide_rows}<{c['low_rows_ratio']}x{self._base_rows})"
        if self._last_mode == "default" and self._last_outside_frac >= float(c["outside_frac_trigger"]):
            self._force_until = max(self._force_until or t, t + float(c["outside_force_default_s"]))
            return "default", f"outside_frac({self._last_outside_frac:.2f})"
        return "wide_once", "default_ok"

    # ---------- 反馈 ----------
    def report_processed(self, t: float, mode: str, rows: Optional[Sequence[Mapping[str, Any]]] = None) -> None:
        """本帧处理完毕后调用：写入该帧实际用的 mode 与得到的 rows，供下一帧决策。

        协调者真机审查修正：`"fast"` 等其他 mode 只推进 ``_last_t``，**不覆盖** ``_last_mode``。
        原实现先执行 ``self._last_mode = m`` 再分支，导致中间插一帧 fast 后，下一次非 fast 决策的
        ``_last_mode == "wide_once"``（low_rows / wide_streak）与 ``_last_mode == "default"``（outside_frac）
        守卫被静默跳过——与 docstring「不影响基线」的语义矛盾。
        """
        t = float(t)
        m = str(mode or "").strip()
        if m not in ("default", "wide_once"):
            if self._last_t is None or t > self._last_t:
                self._last_t = t
            return
        wroi = self._wroi_box()
        sm = summarize_rows(rows, wroi)
        self._last_mode = m
        if m == "default":
            self._last_default_t = t
            if sm["n_rows"] > 0:
                self._base_rows = int(sm["n_rows"])
            self._last_outside_frac = float(sm["outside_frac"])
            self._wide_streak = 0
        else:  # wide_once
            self._wide_streak += 1
            self._last_wide_rows = int(sm["n_rows"])
        if self._last_t is None or t > self._last_t:
            self._last_t = t


def install_wide_auto_engine_hook(
    engine: Any,
    policy: WideAutoPolicy,
    *,
    clock: Optional[Any] = None,
    table_key: str = "table",
    estimate_motion_from_frames: bool = True,
) -> Any:
    """在 engine 实例上装一个 ``analyze_frame`` 包装器（只改实例属性，不改类/文件）。

    - 非 fast 帧：``mode = policy.decide(t, motion=...)`` 并把 ``table_detect_mode=mode`` 传给原方法；
    - fast 帧：完全透传（不改 ``table_detect_mode``；fast 帧的检测模式仍由生产
      ``MAHJONG_FAST_TABLE_MODE`` 决定），但仍向 ``policy.report_processed`` 报一次 ``"fast"``；
    - 返回卸载函数（幂等；只有当前方法仍是本包装器时才还原）。

    协调者真机审查修正（motion 因果自算）：
    生产 ``live_worker._analyze_stage`` 调 ``engine.analyze_frame`` 时**不传** ``motion`` kw（worker 在
    ``_run`` 闭包里用 ``_small_gray(frame, 640)`` + ``estimate_motion`` 算完只用于 region_lock/locked_boxes）。
    因此这里在 ``motion`` kw 缺失且 ``estimate_motion_from_frames=True`` 时，用**与 worker 完全相同的公式**
    从当前输入帧和上一已处理帧小灰度图因果估算 motion（只用 ≤ 当前帧图像，零未来信息）；时间跳变 >2.5s
    或回拖时不跨段估算（与 worker 的 jumped 重置一致）。
    """
    if engine is None:
        raise ValueError("engine is None")
    orig = engine.analyze_frame
    if getattr(orig, "_v1_wide_auto_hook", False):
        return getattr(orig, "_v1_uninstall", lambda: None)

    motion_state: dict[str, Any] = {"prev_gray": None, "last_t": None}

    def _now() -> float:
        if clock is not None:
            try:
                return float(clock())
            except Exception:
                pass
        return time.monotonic()

    def _rows_of(res: Any) -> Optional[list]:
        if isinstance(res, Mapping):
            r = res.get(table_key)
            if isinstance(r, (list, tuple)):
                return list(r)
        return None

    def _causal_motion(frame: Any, t: float, kw: Mapping[str, Any]) -> Any:
        m = kw.get("motion")
        cur_gray = None
        last_t = motion_state["last_t"]
        prev_gray = motion_state["prev_gray"]
        if estimate_motion_from_frames and frame is not None:
            try:
                from mahjong.table_memory import _small_gray
                cur_gray = _small_gray(frame, 640)
            except Exception:
                cur_gray = None
        # 记录本帧小灰度供下一帧使用（fast 帧也记录，与 worker 的 prev_gray 更新一致）
        if cur_gray is not None:
            motion_state["prev_gray"] = cur_gray
            motion_state["last_t"] = t
        elif last_t is None or t < last_t or (t - last_t) > 2.5:
            motion_state["prev_gray"] = None
            motion_state["last_t"] = t
        if m is not None:
            return m
        if cur_gray is None or prev_gray is None or last_t is None:
            return None
        if not (0.0 <= float(t) - float(last_t) <= 2.5):
            return None
        try:
            from mahjong.table_memory import estimate_motion
            return estimate_motion(prev_gray, cur_gray, orig_size=(int(frame.shape[1]), int(frame.shape[0])))
        except Exception:
            return None

    def wrapped(frame: Any, rules: Any = None, *args: Any, **kw: Any) -> Any:
        t = _now()
        if bool(kw.get("fast", False)):
            _causal_motion(frame, t, kw)  # 只更新 prev_gray，不改 fast 参数
            res = orig(frame, rules, *args, **kw)
            try:
                policy.report_processed(t, "fast", _rows_of(res))
            except Exception:
                pass
            return res
        motion = _causal_motion(frame, t, kw)
        mode = policy.decide(t, motion=motion)
        kw2 = dict(kw)
        kw2["table_detect_mode"] = mode
        res = orig(frame, rules, *args, **kw2)
        try:
            policy.report_processed(t, mode, _rows_of(res))
        except Exception:
            pass
        return res

    wrapped._v1_wide_auto_hook = True  # type: ignore[attr-defined]
    engine.analyze_frame = wrapped

    def uninstall() -> None:
        if getattr(engine, "analyze_frame", None) is wrapped:
            engine.analyze_frame = orig

    wrapped._v1_uninstall = uninstall  # type: ignore[attr-defined]
    return uninstall
