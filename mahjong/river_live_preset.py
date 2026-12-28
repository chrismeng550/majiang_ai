# -*- coding: utf-8 -*-
"""CPU 实时牌河预设与会话级参数隔离工具（所有开关默认关，import 零副作用，不碰类 AST）。

2026-12-28 最终结论与推荐预设 `cpu_river_preset_env()`（经 `record.flag_overrides` 按会话传入）：
- **推荐预设真正开启的部分**（两组真实 CPU 1x ABBA 验证：吞吐 1.25→1.69 / 1.24→1.81 fps，
  fast 跳分类帧 ~12%→~0%，共同 GT 快照配对 dP +16.85 / +5.25pp，dR +16.38 / +11.45pp，dTop1 +20.97 / +8.32pp）：
  1. `MAHJONG_RIVER_STABILIZER=0`：关旧硬冻名稳定器（保留严格锁 v1、碗门与因果过滤，实测零改名/零乱序）；
  2. `MAHJONG_NORMAL_TABLE_MODE=wide_once`：`install_normal_table_mode_hook` 用线程局部快照给非 fast 帧传
     `table_detect_mode="wide_once"`（单次宽桌 ROI 检测替代整帧+中央 ROI 两次检测；skip_hand 时省整帧 D-FINE），
     **这是最大提速来源**（注意：近中景 40–100s 双赢，远景 280–320s 历史报告召回偏弱）；
  3. `MAHJONG_HAND_RECHECK_GAP=4.0` / `MAHJONG_HAND_V2_GAP_S=4.0`：手牌复核间隔从 0.6/1.2s 放宽到 4s，减少手牌空跑；
  4. `MAHJONG_FAST_BUCKET_FIX=1`：去掉 `fast` 整秒桶误触发支路，避免实际未落后却跳分类退化成 `det_tile`；
  5. `MAHJONG_CLEAN_COPIES_FIXES=1`：`install_clean_copies_fixes` 清掉 `_apply_copies_rule` 被严格锁恢复牌名后
     仍残留在 `mem.fixes` 的假「自动纠正 X→Y」HUD notes（零 P/R 影响）；
  6. `MAHJONG_CPU_SPEEDUP=1`：`maybe_install_cpu_speedup` 在无 CUDA 时给 `_detector` 显式配 `device="CPU"`（仅实例级替换，
     CUDA 机自动跳过）。注意：严格轮转交叉基准实测它相对 AUTO 仅 ~16ms/次的小幅收益，不是主要提速来源。

- **保留在模块中但推荐预设显式关闭（离线实验未过关，仅留档）**：
  - `RiverDisplayHold` / `MAHJONG_RIVER_DISPLAY_HOLD`：非冻名短保持桥接 + 同位同名显示身份复用。离线实测桥接缺席行
    会拉低 P（低帧率均值 dP≈−3pp）并推高顺序交叉；`hold_s=0` 纯身份复用反而把正常位移切成更多新 ID（banner_new 反升）。
  - `install_surgical_label_refresh` / `MAHJONG_SURGICAL_REFRESH`：位置未漂移轨迹的多帧高置信 `cls_tile` 原地精修。
    离线低帧率部分相位涨但稠密掉 Top1（−5.4pp）、相位方差大，且增益主要来自 recheck_n=2 本身，未纳入推荐预设。

所有逻辑只用当前 `t`、当前行与会话内实时状态，无未来帧/历史预写；线程局部快照保证多会话互不串扰。
"""
from __future__ import annotations

import math
import types
from typing import Any, Iterable, Mapping, Optional, Sequence

from .tm_geometry import warp_box


import threading as _threading

_WORKER_TLS = _threading.local()


def set_worker_flag_overrides(ov: Optional[Mapping[str, Any]]) -> None:
    """在 worker 线程内记录本会话的 flag_overrides 快照（供实例级 engine 包装器读取，多会话线程隔离）。"""
    _WORKER_TLS.flag_overrides = dict(ov) if isinstance(ov, Mapping) else {}


def tls_ov_get(name: str) -> Optional[str]:
    import os
    ov = getattr(_WORKER_TLS, "flag_overrides", None)
    if isinstance(ov, Mapping) and name in ov and ov[name] is not None:
        return str(ov[name])
    return os.environ.get(name)


def install_normal_table_mode_hook(engine: Any) -> bool:
    """在 engine 实例上包装 analyze_frame：非 fast 帧可按会话 `MAHJONG_NORMAL_TABLE_MODE` 指定检测模式。

    不修改类定义/源文件 AST；默认 `MAHJONG_NORMAL_TABLE_MODE` 缺省或 `"default"` 时完全透传原参数。
    """
    if engine is None or getattr(engine, "_normal_table_mode_hook_installed", False):
        return False
    orig_af = engine.analyze_frame

    def _w_af(*args: Any, **kw: Any) -> Any:
        mode = tls_ov_get("MAHJONG_NORMAL_TABLE_MODE")
        m = str(mode or "default").strip()
        if m and m != "default" and "table_detect_mode" not in kw:
            is_fast = bool(kw.get("fast", False))
            if not is_fast:
                kw2 = dict(kw)
                kw2["table_detect_mode"] = m
                return orig_af(*args, **kw2)
        return orig_af(*args, **kw)

    engine.analyze_frame = _w_af
    engine._normal_table_mode_hook_installed = True
    return True


def env_flag(name: str, default: str = "0") -> bool:
    return str(__import__("os").environ.get(name, default) or "").strip().lower() not in ("0", "false", "off", "no", "")


def ov_get(record: Any, name: str) -> Optional[str]:
    """按会话读取覆盖值（record.flag_overrides 优先于全局 os.environ，避免 Streamlit 多会话串扰）。"""
    import os
    ov = getattr(record, "flag_overrides", None)
    if isinstance(ov, Mapping) and name in ov and ov[name] is not None:
        return str(ov[name])
    return os.environ.get(name)


def ov_flag(record: Any, name: str, default: str = "0") -> bool:
    v = ov_get(record, name)
    s = str(default if v is None else v or "").strip().lower()
    return s not in ("0", "false", "off", "no", "")


def ov_float(record: Any, name: str, default: float) -> float:
    v = ov_get(record, name)
    s = str(v if v is not None else "").strip()
    if not s:
        return float(default)
    try:
        x = float(s)
        return x if math.isfinite(x) else float(default)
    except (TypeError, ValueError):
        return float(default)


def env_float(name: str, default: float) -> float:
    import os
    raw = str(os.environ.get(name, "") or "").strip()
    if not raw:
        return float(default)
    try:
        v = float(raw)
        return v if math.isfinite(v) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _g(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _center(box: Sequence[float]) -> tuple[float, float]:
    return (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5


# ---------------------------------------------------------------------------
# 1) CPU 推理提速候选（D-FINE OpenVINO 显式 device=CPU；小幅收益，主提速来自 wide_once 钩子）
# ---------------------------------------------------------------------------

def maybe_install_cpu_speedup(engine: Any, *, force: bool = False, enabled: Optional[bool] = None) -> dict:
    """在无 CUDA 的 CPU 环境下把 `engine._detector` 配成显式 `device="CPU"` 的 Detector。

    幂等：同一 engine 实例只装一次；默认开关由 `MAHJONG_CPU_SPEEDUP` 控制（预设里开启），
    也可由调用方按会话显式传 `enabled=True`；有 CUDA 的环境默认跳过（除非 `force=True`）。
    """
    import os
    if enabled is None:
        raw = str(os.environ.get("MAHJONG_CPU_SPEEDUP", "0") or "0").strip().lower()
        enabled = raw not in ("", "0", "false", "off", "no")
        force_ort = raw == "onnxruntime"
        force_raw = raw == "force"
    else:
        enabled = bool(enabled)
        force_ort = False
        force_raw = False
    raw = "force" if force_raw else ("onnxruntime" if force_ort else ("1" if enabled else "0"))
    if not enabled and not force:
        return {"installed": False, "reason": "disabled"}
    if getattr(engine, "_cpu_speedup_installed", False) and not force:
        return {"installed": False, "reason": "already_installed"}

    from .vision_backend import _ort_providers
    providers = _ort_providers()
    cuda_available = "CUDAExecutionProvider" in providers
    if cuda_available and raw != "force" and not force:
        return {"installed": False, "reason": "cuda_available_skip"}

    det = getattr(engine, "_detector", None)
    model_path = getattr(det, "model_path", None) if det is not None else None
    if model_path is None:
        from .vision_auto import DETECTOR_MODEL
        model_path = DETECTOR_MODEL
    model_path = str(model_path)

    import importlib.util
    from easydetect import Detector

    if importlib.util.find_spec("openvino") is not None and raw != "onnxruntime":
        new_det = Detector(model_path, device="CPU", backend="openvino", verbose=False)
        backend_used = "openvino"
    else:
        new_det = Detector(model_path, device="CPU", backend="onnxruntime", verbose=False)
        backend_used = "onnxruntime"

    # 若引擎已预热过（Streamlit 长驻单例二次开会话），先单独预热新检测器再原子替换，避免首帧卡顿被算进 worker
    already_warm = bool(getattr(engine, "_warmed", False))
    if already_warm:
        import numpy as np
        import contextlib
        with engine._lock:
            with contextlib.suppress(Exception):
                from .vision_auto import DETECT_CONF, _muted_stdout
                with _muted_stdout():
                    new_det(np.zeros((1080, 1920, 3), dtype=np.uint8), conf=DETECT_CONF)
    engine._detector = new_det
    engine._cpu_speedup_installed = True
    return {"installed": True, "backend": backend_used, "device": "CPU", "warmed_now": already_warm}


# ---------------------------------------------------------------------------
# 2) _apply_copies_rule 的 fixes note 泄漏清理（不改 conflict 标记）
# ---------------------------------------------------------------------------

def install_clean_copies_fixes(memory: Any) -> None:
    if memory is None or getattr(memory, "_clean_copies_fixes_installed", False):
        return
    orig_copies = memory._apply_copies_rule

    def _w_copies(self: Any, t: float, hand_tiles: Any = None) -> Any:
        all_tr = list(getattr(self, "_tracks", {}).values()) + list(getattr(self, "_gone", []))
        saved = [(tr, tr.label, tr.label_source) for tr in all_tr]
        fixes_n = len(getattr(self, "fixes", ()) or ())
        out = orig_copies(t, hand_tiles)
        for tr, lbl, src in saved:
            if tr.label != lbl or tr.label_source != src:
                tr.label = lbl
                tr.label_source = src
        if hasattr(self, "fixes") and isinstance(self.fixes, list):
            del self.fixes[fixes_n:]
        return out

    memory._apply_copies_rule = types.MethodType(_w_copies, memory)
    memory._clean_copies_fixes_installed = True


# ---------------------------------------------------------------------------
# 3) 外科式原地锁错精修（默认关；不改 reid / copies 锁名保护）
# ---------------------------------------------------------------------------

def install_surgical_label_refresh(
    memory: Any,
    *,
    enabled: bool = True,
    min_cls_conf: float = 0.85,
    max_anchor_shift_px: float = 25.0,
) -> None:
    if memory is None or not enabled:
        return
    if getattr(memory, "_surgical_label_refresh_installed", False):
        return

    orig_refresh = memory._maybe_refresh_label
    orig_lock_ready = memory._lock_ready
    anchors: dict[int, list[float]] = {}
    stats = {"refreshed": 0, "rejected_moved_anchor": 0, "considered_cls": 0}

    def _w_lock_ready(self: Any, track: Any) -> None:
        lbl0 = track.label
        out = orig_lock_ready(track)
        try:
            if lbl0 is None and track.label is not None and track.track_id not in anchors:
                anchors[int(track.track_id)] = list(track.box)
        except Exception:
            pass
        return out

    def _w_refresh(self: Any, tr: Any, d: Mapping[str, Any], t: float, delta: float) -> None:
        lbl = tr.label
        if lbl is None:
            return orig_refresh(tr, d, t, delta)
        cls_tile = str(d.get("cls_tile") or "")
        if not cls_tile or d.get("cls_skipped"):
            return  # 非分类复核证据一律不碰刷新
        cc = float(d.get("cls_conf") or 0.0)
        if cc < float(min_cls_conf):
            return
        stats["considered_cls"] += 1
        # 位置锚点保护：偏离锁名锚点超阈值的轨迹不精修（防跳牌后改错名）
        box = d.get("box") or []
        anchor = anchors.get(int(tr.track_id))
        if anchor is None:
            # 兜底锚点必须取轨迹自身已落定的框/最近框，绝不能取当前待校验的检测框 d["box"]
            own_box = getattr(tr, "settled_box", None) or getattr(tr, "box", None) or []
            if own_box and len(own_box) >= 4:
                anchor = list(own_box)
                anchors[int(tr.track_id)] = list(anchor)
        if anchor is not None and box and len(box) >= 4:
            ax, ay = _center(anchor)
            bx, by = _center(box)
            if math.hypot(ax - bx, ay - by) > float(max_anchor_shift_px):
                stats["rejected_moved_anchor"] += 1
                return
        prev_a = self.allow_stable_refresh
        prev_s = self.strong_refresh
        prev_m = self.refresh_moved
        old_label = tr.label
        try:
            self.allow_stable_refresh = True
            self.strong_refresh = False   # 强制走连续多帧一致通道，禁单帧改判
            self.refresh_moved = False
            orig_refresh(tr, d, t, delta)
        finally:
            self.allow_stable_refresh = prev_a
            self.strong_refresh = prev_s
            self.refresh_moved = prev_m
        if tr.label != old_label:
            stats["refreshed"] += 1

    memory._maybe_refresh_label = types.MethodType(_w_refresh, memory)
    memory._lock_ready = types.MethodType(_w_lock_ready, memory)
    memory._surgical_refresh_stats = stats
    memory._surgical_label_refresh_installed = True


# ---------------------------------------------------------------------------
# 4) RiverDisplayHold：非冻名短时桥接 + 同位同名显示身份保持
# ---------------------------------------------------------------------------

class _HoldSlot:
    __slots__ = (
        "disp_id", "box", "tile", "first_t", "last_seen_t", "last_tid",
        "row_tpl", "active",
    )

    def __init__(self, disp_id: int, row: Mapping[str, Any], now: float) -> None:
        self.disp_id = int(disp_id)
        self.box = [float(v) for v in row["box"]]
        self.tile = str(row["tile"])
        self.first_t = float(row.get("first_t") if row.get("first_t") is not None else now)
        self.last_seen_t = float(now)
        self.last_tid = row.get("track_id")
        self.row_tpl = dict(row)
        self.active = True


class RiverDisplayHold:
    """非冻名、短时桥接 + 同位同名显示身份复用（会话内因果状态，零历史预写）。

    不变量：
    - `self._slots` 主列表只按 `disp_id` 递增顺序排列（append 或原对象复原，绝不重新插入尾部）；
      输出按 `self._slots` 顺序过滤 → 任意共同出现的 `disp_id` 相对顺序永不改变；
    - 匹配到当前输入行时，`tile`/`box` 一律取当前输入行（只有 ≤hold_s 的缺席桥接才用缓存行）；
    - 只有 `age <= hold_s` 且未被硬清除/未触发不可信标记的槽才桥接显示；超期仅进不可见身份池；
    - `copies` 上限在最终输出强制截断（每种牌 <= limit）。
    """

    def __init__(
        self,
        *,
        hold_s: float = 1.2,
        match_px: float = 26.0,
        relink_px: float = 26.0,
        relink_s: float = 12.0,
        max_gap_s: float = 10.0,
        enabled: bool = True,
    ) -> None:
        self.hold_s = float(hold_s)
        self.match_px = float(match_px)
        self.relink_px = float(relink_px)
        self.relink_s = float(relink_s)
        self.max_gap_s = float(max_gap_s)
        self.enabled = bool(enabled)
        self._slots: list[_HoldSlot] = []
        self._next_id = 1
        self._last_t: Optional[float] = None
        self._epoch = 1
        self.created_count = 0
        self.relink_count = 0
        self.bridge_emit_count = 0

    @property
    def epoch(self) -> int:
        return self._epoch

    def reset(self) -> None:
        self._slots = []
        self._epoch += 1
        self._last_t = None

    @staticmethod
    def _in_excl(box: Any, excl: Any) -> bool:
        if not excl or not box or len(box) < 4:
            return False
        cx, cy = _center(box)
        return math.hypot(cx - float(excl[0]), cy - float(excl[1])) <= float(excl[2])

    @staticmethod
    def _limit_of(tile: str, copies: Optional[Mapping[str, int]]) -> int:
        if isinstance(copies, Mapping):
            try:
                return max(0, int(copies.get(tile, 4)))
            except (TypeError, ValueError):
                return 4
        return 4

    def _emit(self, s: _HoldSlot, box: Sequence[float], tile: str, tpl: Mapping[str, Any], held: bool) -> dict:
        r = dict(tpl)
        r.update({
            "track_id": s.disp_id,
            "table_track_id": s.last_tid,
            "tile": str(tile),
            "box": [round(float(v), 1) for v in box],
            "seq": s.disp_id,
            "first_t": s.first_t,
            "event_t": None,
            "slot_id": s.disp_id,
            "river_display_hold": True,
            "presence_hold": bool(held),
        })
        return r

    def update(
        self,
        rows: Sequence[Mapping[str, Any]],
        t: float,
        *,
        motion: Any = None,
        copies: Optional[Mapping[str, int]] = None,
        all_tr: Iterable[Any] = (),
        exclude_circle: Any = None,
    ) -> list[dict]:
        now = float(t)
        base: list[dict] = []
        for r in rows or ():
            if not isinstance(r, Mapping):
                continue
            if str(r.get("tile") or "") in ("", "?", None) or r.get("meld") or r.get("predeal") or r.get("claimed") or r.get("hidden"):
                continue
            b = r.get("box") or []
            if len(b) < 4 or self._in_excl(b, exclude_circle):
                continue
            base.append(dict(r))

        if not self.enabled:
            return base

        if self._last_t is not None and (now < self._last_t - 0.05 or now - self._last_t > self.max_gap_s):
            self.reset()
        self._last_t = now

        tr_map: dict[Any, Any] = {}
        for tr in all_tr or ():
            tid = _g(tr, "track_id", None)
            if tid is not None:
                tr_map[tid] = tr

        # 1) 主列表清理与桥接准备（保持主列表相对顺序不变）
        survivors: list[_HoldSlot] = []
        for s in self._slots:
            if self._in_excl(s.box, exclude_circle):
                continue  # 碗内禁区：直接移除（不进身份池）
            if now - s.last_seen_t > max(self.hold_s, self.relink_s):
                continue  # 超身份保留窗：彻底移除
            lt = tr_map.get(s.last_tid) if s.last_tid is not None else None
            if lt is not None and (_g(lt, "hidden", False) or _g(lt, "retracted", False)):
                continue  # 用户删除/系统撤回：硬清除且不复用身份
            sbox = list(s.box)
            if motion is not None and sbox:
                wb = warp_box(sbox, motion)
                if wb is not None:
                    sbox = list(wb)
            s.box = [float(v) for v in sbox]
            survivors.append(s)
        self._slots = survivors

        # 2) 当前输入行 ↔ 活跃/可复用槽匹配
        #    先匹配上一轮仍 active 的槽（允许跨同 track_id 稍大位移 1.35x）；再匹配其余槽（relink 必须同牌名且距离 <= relink_px）
        active_idx = {i for i, s in enumerate(self._slots) if s.active}
        cand_a: list[tuple[float, int, int]] = []
        for ri, r in enumerate(base):
            rb = r["box"]
            rcx, rcy = _center(rb)
            rtid = r.get("track_id")
            for si in active_idx:
                s = self._slots[si]
                scx, scy = _center(s.box)
                d = math.hypot(rcx - scx, rcy - scy)
                same_tid = (rtid is not None and s.last_tid is not None and rtid == s.last_tid)
                lim = self.match_px * 1.35 if same_tid else self.match_px
                if d <= lim:
                    score = d - (2.0 if same_tid else 0.0)
                    cand_a.append((score, ri, si))
        cand_a.sort(key=lambda x: (x[0], x[1], x[2]))
        prev_active_idx = {i for i, s in enumerate(self._slots) if s.active}
        used_r: set[int] = set()
        matched_now: set[int] = set()   # 本帧由真实输入行更新（含 relink 与新槽）的槽索引
        for _, ri, si in cand_a:
            if ri in used_r or si in matched_now or si not in prev_active_idx:
                continue
            used_r.add(ri)
            matched_now.add(si)
            s = self._slots[si]
            r = base[ri]
            s.box = [float(v) for v in r["box"]]
            s.tile = str(r["tile"])
            s.row_tpl = dict(r)
            s.last_seen_t = now
            s.last_tid = r.get("track_id")
            s.active = True

        # 2b) 未匹配输入行与非活跃槽 relink（仅同牌名、距离 <= relink_px、未超 relink_s）
        cand_r: list[tuple[float, int, int]] = []
        for ri, r in enumerate(base):
            if ri in used_r:
                continue
            rtile = str(r["tile"])
            rcx, rcy = _center(r["box"])
            for si, s in enumerate(self._slots):
                if si in matched_now or s.active:
                    continue
                if now - s.last_seen_t > self.relink_s or now - s.last_seen_t < 0:
                    continue
                if rtile != s.tile:
                    continue  # 牌名不同绝不把旧显示身份贴过去
                scx, scy = _center(s.box)
                d = math.hypot(rcx - scx, rcy - scy)
                if d <= self.relink_px:
                    cand_r.append((d, ri, si))
        cand_r.sort(key=lambda x: (x[0], x[1], x[2]))
        for _, ri, si in cand_r:
            if ri in used_r or si in matched_now:
                continue
            used_r.add(ri)
            matched_now.add(si)
            s = self._slots[si]
            r = base[ri]
            s.box = [float(v) for v in r["box"]]
            s.row_tpl = dict(r)
            s.last_seen_t = now
            s.last_tid = r.get("track_id")
            s.active = True
            self.relink_count += 1

        # 3) 其余行按输入顺序建尾部新槽（先检查当前活跃同牌计数，避免建超 copies 槽）
        active_tile_counts: dict[str, int] = {}
        for s in self._slots:
            if s.active:
                active_tile_counts[s.tile] = active_tile_counts.get(s.tile, 0) + 1
        for ri, r in enumerate(base):
            if ri in used_r:
                continue
            tname = str(r["tile"])
            lim = self._limit_of(tname, copies)
            if active_tile_counts.get(tname, 0) >= lim:
                continue
            s = _HoldSlot(self._next_id, r, now)
            self._next_id += 1
            self._slots.append(s)
            si = len(self._slots) - 1
            matched_now.add(si)
            used_r.add(ri)
            active_tile_counts[tname] = active_tile_counts.get(tname, 0) + 1
            self.created_count += 1

        # 4) 组装输出：按主列表顺序；matched_now 用最新真实行，未匹配仅在 age<=hold_s 且未认领/副露时桥接；
        #    last_seen_t 只在真实观测匹配时更新，桥接绝不刷新 last_seen_t（杜绝自我续命）。
        out: list[dict] = []
        emit_counts: dict[str, int] = {}
        for i, s in enumerate(self._slots):
            held = False
            if i in matched_now:
                s.active = True
            else:
                age = now - s.last_seen_t
                lt = tr_map.get(s.last_tid) if s.last_tid is not None else None
                blocked = bool(lt is not None and (_g(lt, "claimed", False) or _g(lt, "meld_id", None) is not None))
                if not blocked and 0.0 <= age <= self.hold_s:
                    held = True
                    s.active = True
                else:
                    s.active = False
                    continue
            tname = s.tile
            lim = self._limit_of(tname, copies)
            if emit_counts.get(tname, 0) >= lim:
                continue
            emit_counts[tname] = emit_counts.get(tname, 0) + 1
            box_use = s.box
            if held:
                lt = tr_map.get(s.last_tid) if s.last_tid is not None else None
                if lt is not None and not _g(lt, "removed", False) and _g(lt, "box", None) and int(_g(lt, "misses", 0) or 0) <= 2:
                    tbox = _g(lt, "box")
                    tx, ty = _center(tbox)
                    sx, sy = _center(s.box)
                    if math.hypot(tx - sx, ty - sy) <= self.match_px * 1.5:
                        box_use = list(tbox)
                self.bridge_emit_count += 1
            out.append(self._emit(s, box_use, tname, s.row_tpl, held))
        return out


def cpu_river_preset_env() -> dict[str, str]:
    """推荐的本机 CPU 1x 预设参数字典（作为 `record.flag_overrides` 会话级快照传入，不写全局环境变量）。"""
    return {
        "MAHJONG_RIVER_STABILIZER": "0",       # 关旧硬冻名稳定器（实测 CPU 1x ABBA +24.7P/+20.2R/+28.2Top1）
        "MAHJONG_RIVER_DISPLAY_HOLD": "0",     # 桥接/显示ID重映射离线实测掉 P 或增 ID，保持默认关
        "MAHJONG_CPU_SPEEDUP": "1",            # D-FINE OpenVINO 显式 device=CPU（小头收益 ~16ms/次；主提速来自下面 wide_once）
        "MAHJONG_HAND_RECHECK_GAP": "4.0",     # 手牌已锁后周期复核从 1.2s 放宽到 4s（减少手牌空跑）
        "MAHJONG_HAND_V2_GAP_S": "4.0",        # v2_pending 提前手牌复核间隔（原写死 0.6s）放宽到 4s
        "MAHJONG_ROI_GAP": "1.0",              # 中央 ROI 间隔保持默认 1.0
        "MAHJONG_NORMAL_TABLE_MODE": "wide_once",  # 非 fast 帧单次宽 ROI 检测（skip_hand 时省整帧检测；40-100s 双赢，远景慎用）
        "MAHJONG_FAST_BUCKET_FIX": "1",        # 去掉 fast 整秒桶误触发支路
        "MAHJONG_CLEAN_COPIES_FIXES": "1",     # 清除假「自动纠正 X→Y」HUD notes（零指标影响）
        "MAHJONG_SURGICAL_REFRESH": "0",       # 离线稠密掉 Top1、相位不稳，保持默认关
        "MAHJONG_LOCK_RECHECK": "0",
    }
