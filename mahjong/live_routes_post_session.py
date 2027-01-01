# -*- coding: utf-8 -*-
"""POST 会话/诊断/标记/自动识别开关处理器（从 live_routes.py 逐字搬出）。"""
from __future__ import annotations

import os

from . import live_server as _LS

from .live_routes_common import RESPONDED


def handle_post_diag(h, server, record, payload, t, rules):
    # POST :diag — 识别诊断开关（旁路逐帧日志，不改识别）
    on = bool(payload.get("on", True))
    with record.diag_lock:
        if on:
            if record.diag_recorder is None:
                path = _LS.diag_log_path(
                    record.learning_dir, record.video_path, record.session_id,
                )
                record.diag_recorder = _LS.DiagnosticsRecorder(
                    path, video_name=record.video_name, session_id=record.session_id,
                )
                record.diag_log_path = str(path)
            record.diag_enabled = True
            record.force_reanalyze = True
            message = f"识别诊断已开启：逐帧日志写入 {record.diag_log_path}"
        else:
            record.diag_enabled = False
            rec_obj = record.diag_recorder
            record.diag_recorder = None
            if rec_obj is not None:
                with _LS.contextlib.suppress(Exception):
                    rec_obj.close()
            message = "识别诊断已关闭（已写入的日志保留）"
    return message



def handle_post_saved_mode(h, server, record, payload, t, rules):
    # POST :saved_mode — 回放已保存结果开关（受历史预载铁律总闸约束）
    _want_saved = bool(payload.get("on", True)) and _LS._history_preload_enabled("MAHJONG_SAVED_MODE")
    record.saved_mode = _want_saved
    if payload.get("on", True) and not _want_saved:
        message = "实时模式禁止回放历史已保存数据（如需离线回放请显式开启 MAHJONG_ALLOW_HISTORY_PRELOAD=1 与 MAHJONG_SAVED_MODE=1）"
    elif record.saved_mode:
        # 以此刻已有的保存数据为截止线：之后实时识别新写入的记录不会反过来切成回放
        record.saved_cutoff_ids = (-1, -1)
        _LS._saved_cutoff(record)
        message = "已开启：保存记录附近时段回放，其余时段仍实时识别并继续保存"
    else:
        message = "已关闭：立即恢复实时自动识别（新识别结果会继续保存）"
        if record.auto_enabled:
            server._start_auto_worker(record)
    return message



def handle_post_saved_clear(h, server, record, payload, t, rules):
    # POST :saved_clear — 清空本视频已保存识别记录并重置状态
    removed = _LS.clear_recognition_data(record.video_path, learning_dir=record.learning_dir)
    record.saved_mode = False
    record.saved_cutoff_ids = (-1, -1)
    if record.table_memory is not None:
        with _LS.contextlib.suppress(Exception):
            record.table_memory.reset()
    if record.hand_lock is not None:
        with _LS.contextlib.suppress(Exception):
            _mh_saved = list(record.own_hand) if _LS._manual_hand_active(record, t) else []
            record.hand_lock.reset(_mh_saved if _mh_saved else None)
        # DS 1400 修复轮 R2（F3 矩阵缺口 E）：saved_clear 重置了 hand_lock，
        # 旧证据链（hand_stabilizer / v2 hand_tracker）的手牌视图同步清空——
        # 否则切回实时后续帧把视图差当出牌产假 discard。
        # 默认关（MAHJONG_HAND_V2_MANUAL_RESET）时行为不变。
        if os.environ.get("MAHJONG_HAND_V2_MANUAL_RESET", "0").strip().lower() \
                not in ("0", "false", "off", "no", ""):
            _mh_sync = _mh_saved
            if record.hand_stabilizer is not None:
                with _LS.contextlib.suppress(Exception):
                    record.hand_stabilizer.reset(_mh_sync)
            if getattr(record, "hand_tracker", None) is not None:
                with _LS.contextlib.suppress(Exception):
                    record.hand_tracker.reset(_mh_sync)
    message = (
        f"已清空本视频保存的识别记录（{removed['events']} 条事件、"
        f"{removed['hand_snapshots']} 条手牌快照），将重新识别"
    )
    return message



def handle_post_legacy_purge(h, server, record, payload, t, rules):
    # POST :legacy_purge — 清理旧版学习数据（先备份数据库）
    res = _LS.purge_legacy(record.video_path, learning_dir=record.learning_dir, backup=True)
    record.legacy_learning = _LS.legacy_summary(record.video_path, learning_dir=record.learning_dir)
    message = (
        f"已清理旧版学习数据：纠正 {res['corrections']} 条、标记 {res['marks']} 条"
        + ("（已先备份数据库）" if res.get("backup") else "")
    )
    return message



def handle_post_auto_ignore(h, server, record, payload, t, rules):
    # POST :auto_ignore — 历史误检外观自动忽略开关
    record.auto_ignore = bool(payload.get("on", True))
    message = "已开启：与忽略过的误检相似的检测会自动忽略" if record.auto_ignore else "已关闭自动忽略"
    return message



def handle_post_owner_mode(h, server, record, payload, t, rules):
    # POST :owner_mode — 归属功能开关（权限硬顶校验；开启时重推历史归属）
    _cfg_o = _LS._record_runtime_config(record)
    if not _cfg_o.owner_toggle_allowed():
        # 阶段 1 权限硬顶：初级版不开放归属，接口/按钮/环境变量都不能越权打开
        record.owner_enabled = False
        _mem0 = getattr(record, "table_memory", None)
        if _mem0 is not None:
            with _LS.contextlib.suppress(Exception):
                _mem0.ownership = False
        message = f"当前版本（{_cfg_o.tier.label_cn}）不开放归属功能，已保持关闭"
    else:
        record.owner_enabled = bool(payload.get("on", True))
        # R8-P8：归属是独立模块开关——同步给牌桌记忆；打开时把历史轨迹按轮转重推一遍
        _mem0 = getattr(record, "table_memory", None)
        if _mem0 is not None:
            with _LS.contextlib.suppress(Exception):
                _mem0.ownership = bool(record.owner_enabled)
                if record.owner_enabled:
                    _mem0._reattribute(user=True)
        message = (
            "已开启归属：按轮转/副露判断每张牌是谁打的，拿不准的进“待确认”"
            if record.owner_enabled
            else "已关闭归属：桌面牌只显示牌名，统一放在“未归属”"
        )
    return message



def handle_post_marks_dedupe(h, server, record, payload, t, rules):
    # POST :marks_dedupe — 删除 1 秒内重复记录的同牌标记
    dup_ids = [i["event_id"] for i in _LS.find_mark_issues(record.doc.events) if i["type"] == "duplicate"]
    removed = 0
    for ev in list(record.doc.events):
        if ev.event_id not in dup_ids:
            continue
        record.doc.remove_event(ev.event_id)
        with _LS.contextlib.suppress(Exception):
            _LS.delete_mark(
                record.video_path, ev.timestamp, ev.player, ev.action,
                ev.tile, learning_dir=record.learning_dir,
            )
        removed += 1
    _LS._sync_marks(record)
    message = f"已删除 {removed} 条重复标记" if removed else "没有重复标记"
    return message



def handle_post_marks_clear(h, server, record, payload, t, rules):
    # POST :marks_clear — 清空本视频全部标记（纠正记录保留）
    removed = 0
    for ev in list(record.doc.events):
        record.doc.remove_event(ev.event_id)
        with _LS.contextlib.suppress(Exception):
            _LS.delete_mark(
                record.video_path, ev.timestamp, ev.player, ev.action,
                ev.tile, learning_dir=record.learning_dir,
            )
        removed += 1
    _LS._sync_marks(record)
    message = f"已清空本视频的 {removed} 条标记（纠正记录保留）" if removed else "本视频没有标记"
    return message



def handle_post_auto(h, server, record, payload, t, rules):
    # POST :auto — 开启自动识别（失败=会话不存在 404 提前返回）
    if not server.enable_auto(session_id):
        h._send_json({"error": "会话不存在"}, status=404)
        return RESPONDED
    message = "已开启自动识别"
    return message
