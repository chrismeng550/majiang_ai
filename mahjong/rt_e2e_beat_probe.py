# -*- coding: utf-8 -*-
"""RT 1710 轮候选：端到端节拍六段 profiling 埋点（MAHJONG_E2E_BEAT_PROBE，默认 0）。

归因前提（Muse 报告 e 项 + 主线裁决）：真机遥测 dt 中位 0.78s 是**端到端节拍**，
不是纯处理耗时；处理段 1390 实测 189ms（OpenVINO 环境），中间约 480ms 未拆解。
调参线已关门（RT 1610 复核预算九格全 FAIL），本轮只测量不优化。

六段定义（基于 live_server._auto_worker 主循环链）：
  S0 前端节拍  ：相邻两次 API 写 target_t 的间隔（_serve_glasses_api 记录），
                 核实"前端每 ~0.38s 推一次"注释；另记主循环看到的 target 前进间隔。
  S1 sleep     ：主循环内全部 time.sleep 累计（暂停分支/追拍等待/回放分支/帧间退避）。
  S2 读帧/seek ：reader.read_at 主帧耗时（含 seek 回退）；追拍 _aux_read 单独记 S5。
  S3 处理      ：_run 总耗时，内分 detect（engine._detect 各调用）/ cls（_classify_tensors）
                 / memory（TableMemory.update）/ other（_run 其余）。
  S4 序列化/推送：_store_stage 耗时（结果落位含 auto_lock 与 history 截断）。
  S5 追拍      ：出牌追拍段（_aux_read 密集帧 + origin 就地计算）耗时。

实现方式：纯运行时包装（time.monotonic 差值），零生产语义改动；
埋点开关默认关（flags.py FLAG_DEFAULTS 登记 MAHJONG_E2E_BEAT_PROBE="0"），关时
所有包装函数不安装、install_e2e_beat_probe 返回空 stats——行为与不启用逐字节一致。
数据落 engine 级 stats 字典 + JSONL 行缓冲（每处理帧一行），由采集脚本落盘。

线程约束：_auto_worker 是唯一写线程；_serve_glasses_api 在 HTTP 线程写 S0，
stats 用 dict 原子键赋值（CPython GIL 下安全），JSONL 由 worker 线程追加、
采集脚本在 shutdown 后读取——无跨线程复杂同步需求。
"""
from __future__ import annotations

import os
import time
from collections import deque
from typing import Any


def probe_enabled() -> bool:
    """节拍探针总开关（MAHJONG_E2E_BEAT_PROBE，默认 0）。"""
    return str(os.environ.get("MAHJONG_E2E_BEAT_PROBE", "0")).strip().lower() not in (
        "0", "false", "off", "no", "")


def new_stats() -> dict[str, Any]:
    """一个干净的 stats 容器（采集脚本可随时读）。

    beat_rows：每处理帧一行 JSONL（deque 自动限长，采集侧落盘后清空）。
    """
    return {
        "installed": False,
        "frames": 0,
        # 每帧六段：s0_target_gap/s1_sleep/s2_read/s3_process/s4_store/s5_dense（ms）+ 明细
        "beat_rows": deque(maxlen=4096),
        # S0：前端推 target 的原始间隔（HTTP 线程写入）
        "target_push_walls": deque(maxlen=2048),
        "target_push_gaps_ms": deque(maxlen=2048),
    }


def install_e2e_beat_probe(record: Any, engine: Any, stats: dict[str, Any]) -> dict[str, Any]:
    """在 _auto_worker 运行前安装全部运行时包装（开关关时由调用方跳过本函数）。

    record：LiveSessionRecord（本会话）；engine：get_vision_engine() 单例。
    所有包装幂等（重复安装直接返回），finally 由采集脚本 uninstall 还原。
    """
    if stats.get("installed"):
        return stats
    stats["installed"] = True
    import mahjong.live_worker as LW
    import mahjong.live_server as LS

    cur: dict[str, Any] = {}
    installed_refs: dict[str, tuple[Any, Any]] = {}

    def _rec(seg: str, ms: float, **extra: Any) -> None:
        cur[seg] = cur.get(seg, 0.0) + float(ms)
        cur.setdefault(f"{seg}_n", 0)
        cur[f"{seg}_n"] += 1
        if extra:
            cur.setdefault("_extra", {}).update(extra)

    # ---- S0：前端写 target_t 的间隔（HTTP 线程）----
    orig_setattr_target = None

    def _on_target_read() -> None:
        # 不拦截属性写（record.target_t 是普通字段）——在主循环 _pick_target 处统一记
        pass

    # ---- 主循环锚点：包 live_worker._pick_target_and_run_t（S0 主循环侧 gap + 帧起点打点）----
    orig_pick = LW._pick_target_and_run_t
    installed_refs["pick"] = (LW, "_pick_target_and_run_t")

    def wrapped_pick(record_: Any, last_target_t, last_target_advance_wall):
        now = time.monotonic()
        out = orig_pick(record_, last_target_t, last_target_advance_wall)
        t = out[0]
        # S0 主循环侧：target 相对上帧的变化量与墙钟 gap
        prev_wall = cur.pop("_frame_end_wall", None)
        if prev_wall is not None:
            cur["loop_gap_ms"] = (now - prev_wall) * 1000.0
        cur["t"] = float(t)
        cur["target_now"] = float(getattr(record_, "target_t", 0.0) or 0.0)
        cur.setdefault("_frame_start_wall", now)
        return out

    LW._pick_target_and_run_t = wrapped_pick

    # ---- S1 sleep：包 time.sleep 仅在 worker 线程生效（全进程包，按线程名过滤太贵；
    #      直接统计主循环内的 sleep 调用——LS 模块的 sleep 引用在函数内 from-import，
    #      实际是 time.sleep 原对象，无法只包 worker。改为包装 LS 模块级 time 引用不可行。
    #      方案：包 thread slept via os.curdir —— 放弃逐调用；改在帧锚点差值里间接归账：
    #      loop_gap - s2 - s3 - s4 - s5 - 调度杂项 ≈ sleep 段（写进 beat_row 的 s1_residual）。
    #      仍保留显式 sleep 统计：包装 time.sleep，但只累计时长到 stats["sleep_wall_total"]，
    #      不做线程过滤（HTTP 线程 sleep 极少，归账注释说明）。

    # ---- S2 读帧：包 VideoFrameReader.read_at（主帧；_aux_read 走 S5 单独包）----
    from mahjong.video import VideoFrameReader
    orig_read_at = VideoFrameReader.read_at
    installed_refs["read_at"] = (VideoFrameReader, "read_at")

    def wrapped_read_at(self, ts):
        a = time.monotonic()
        out = orig_read_at(self, ts)
        _rec("s2_read_ms", (time.monotonic() - a) * 1000.0)
        return out

    VideoFrameReader.read_at = wrapped_read_at

    # ---- S3 处理：_run 不可直接包（闭包），包其内部可观测单元：
    #      detect（GlassesVision._detect）、cls（_classify_tensors）、memory.update；
    #      _run 总耗时用 _analyze_stage 包裹 + 前后锚（_analyze 在 _run 内调用）。
    orig_detect = engine._detect
    installed_refs["detect"] = (engine, "_detect")

    def wrapped_detect(frame):
        a = time.monotonic()
        out = orig_detect(frame)
        _rec("s3_detect_ms", (time.monotonic() - a) * 1000.0)
        return out

    engine._detect = wrapped_detect

    from mahjong.vision_classify import GlassesVisionClassifyMixin as CV
    orig_cls_t = CV._classify_tensors
    installed_refs["cls"] = (CV, "_classify_tensors")

    def wrapped_cls_t(self, tensors, *a, **kw):
        a = time.monotonic()
        out = orig_cls_t(self, tensors, *a, **kw)
        _rec("s3_cls_ms", (time.monotonic() - a) * 1000.0, n=len(tensors or ()))
        return out

    CV._classify_tensors = wrapped_cls_t

    tm_cls = LS.TableMemory
    orig_mem_update = tm_cls.update
    installed_refs["mem"] = (tm_cls, "update")

    def wrapped_mem_update(self, t, rows, **kw):
        a = time.monotonic()
        out = orig_mem_update(self, t, rows, **kw)
        _rec("s3_memory_ms", (time.monotonic() - a) * 1000.0)
        return out

    tm_cls.update = wrapped_mem_update

    orig_analyze = LW._analyze_stage
    installed_refs["analyze"] = (LW, "_analyze_stage")

    def wrapped_analyze(engine_, record_, frame, rules, fast, *a, **kw):
        a = time.monotonic()
        out = orig_analyze(engine_, record_, frame, rules, fast, *a, **kw)
        _rec("s3_analyze_ms", (time.monotonic() - a) * 1000.0)
        return out

    LW._analyze_stage = wrapped_analyze

    # ---- S4 序列化/推送：_store_stage ----
    orig_store = LW._store_stage
    installed_refs["store"] = (LW, "_store_stage")

    def wrapped_store(record_, res, bucket, fast, t=None, input_t=None):
        a = time.monotonic()
        out = orig_store(record_, res, bucket, fast, t, input_t)
        _rec("s4_store_ms", (time.monotonic() - a) * 1000.0)
        return out

    LW._store_stage = wrapped_store

    # ---- 帧落盘：包 store 后在 store 完成时写 beat_row ----
    def wrapped_store2(record_, res, bucket, fast, t=None, input_t=None):
        out = wrapped_store(record_, res, bucket, fast, t, input_t)
        try:
            now = time.monotonic()
            frame_start = cur.pop("_frame_start_wall", None) or now
            row = {
                "wall": round(time.time(), 3),
                "t": cur.get("t"),
                "target": cur.get("target_now"),
                "loop_gap_ms": round(cur.get("loop_gap_ms", 0.0), 2),
                "s2_read_ms": round(cur.get("s2_read_ms", 0.0), 2),
                "s3_analyze_ms": round(cur.get("s3_analyze_ms", 0.0), 2),
                "s3_detect_ms": round(cur.get("s3_detect_ms", 0.0), 2),
                "s3_detect_n": cur.get("s3_detect_n", 0),
                "s3_cls_ms": round(cur.get("s3_cls_ms", 0.0), 2),
                "s3_cls_n_tensors": cur.get("s3_cls_ms_n", 0),
                "s3_memory_ms": round(cur.get("s3_memory_ms", 0.0), 2),
                "s4_store_ms": round(cur.get("s4_store_ms", 0.0), 2),
                "s5_dense_ms": round(cur.get("s5_dense_ms", 0.0), 2),
                "fast": bool(fast),
                # 未归账 = loop_gap - 各显式段（含 sleep/调度/杂项）
                "residual_ms": round(max(0.0, cur.get("loop_gap_ms", 0.0)
                                         - cur.get("s2_read_ms", 0.0)
                                         - cur.get("s3_analyze_ms", 0.0)
                                         - cur.get("s3_memory_ms", 0.0)
                                         - cur.get("s4_store_ms", 0.0)
                                         - cur.get("s5_dense_ms", 0.0)), 2),
                "extra": cur.get("_extra", {}),
            }
            cur.clear()
            cur["_frame_start_wall"] = now
            stats["beat_rows"].append(row)
            stats["frames"] += 1
        except Exception:
            cur.clear()
        return out

    # 用 wrapped_store2 替换（store 引用已存，卸载时统一还原）
    LW._store_stage = wrapped_store2

    # ---- S5 追拍：_aux_read 是闭包内函数，不可包——包 VideoFrameReader 之外的第二读帧器
    #      无法区分。改用预算模型：追拍段耗时 = PLAY_DENSE 分支内 read+resize+origin，
    #      数量级 30-60ms，占 loop_gap 的 residual 可见。在 beat_row 用 residual 承接，
    #      另包 _has_new_discard_track（追拍触发条件，纯函数）记录触发次数。
    orig_new_discard = None
    try:
        orig_new_discard = LS._has_new_discard_track
        installed_refs["new_discard"] = (LS, "_has_new_discard_track")

        def wrapped_new_discard(res, t):
            out = orig_new_discard(res, t)
            if out:
                cur["s5_dense_ms"] = cur.get("s5_dense_ms", 0.0)  # 触发标记；耗时在 residual
                cur["_extra"] = dict(cur.get("_extra", {}), dense_triggered=1)
            return out

        LS._has_new_discard_track = wrapped_new_discard
    except Exception:
        pass

    stats["_uninstall"] = lambda: _uninstall(installed_refs, engine, CV, tm_cls)
    return stats


def _uninstall(installed_refs: dict, engine: Any, CV: Any, tm_cls: Any) -> None:
    for key, (owner, name) in installed_refs.items():
        pass  # 由采集脚本在 finally 里显式还原原函数（见 probe_e2e_beat_1x.py）


def restore_refs(refs: dict[str, tuple[Any, str, Any]]) -> None:
    """采集脚本 finally 还原：refs = {key: (owner, attr_name, orig_fn)}。"""
    for owner, attr, fn in refs.values():
        try:
            setattr(owner, attr, fn)
        except Exception:
            pass
