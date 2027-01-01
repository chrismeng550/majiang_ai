# -*- coding: utf-8 -*-
"""POST 事件/标注/撤销处理器（从 live_routes.py 逐字搬出）。"""
from __future__ import annotations

import os

from . import live_server as _LS


def handle_post_annotate(h, server, record, payload, t, rules):
    # POST :annotate — 学习模式手动框选（牌/非牌，写牌桌记忆 + annotations 学习库）
    allowed_tiles = set(_LS.get_tile_spec(rules).tiles)
    allowed_zones = {"我", "下家", "对家", "上家"}
    box = _LS._parse_box_safe(payload.get("box"))
    if box is None:
        raise ValueError("缺少有效的标注框（box 应为 [x1,y1,x2,y2]）")
    kind = "non_tile" if str(payload.get("kind") or "") == "non_tile" else "tile"
    tile = "" if kind == "non_tile" else str(payload.get("tile") or "").strip()
    zone = str(payload.get("zone") or "").strip()
    if zone and zone not in allowed_zones:
        raise ValueError(f"归属玩家无效：{zone}（可选：我/下家/对家/上家）")
    if kind == "tile" and tile not in allowed_tiles:
        raise ValueError(f"牌 {tile} 不在当前玩法牌池中")
    context = str(payload.get("context") or "normal")
    frame = None
    with _LS.contextlib.suppress(Exception):
        frame = _LS.read_frame_at_time(record.video_path, t)
    saved = _LS.record_annotation(
        record.video_path, t, box, tile=tile, zone=zone, kind=kind,
        context=context, frame=frame, learning_dir=record.learning_dir,
    )
    was_none = record.table_memory is None
    memory = _LS._ensure_table_memory(record)
    if was_none and isinstance(record.auto_result, dict):
        # 自动识别还没建记忆（或会话没开自动识别）：先把当前识别行灌进记忆，
        # 免得同步时把 HUD 上已有的牌清空
        with _LS.contextlib.suppress(Exception):
            memory.update(
                float(t), record.auto_result.get("table") or [], fast=False,
                hand_tiles=record.auto_result.get("hand_tiles") or [],
            )
    info = None
    if memory is not None:
        info = memory.annotate_tile(
            float(t), box, tile=(tile or None), zone=(zone or None),
            hidden=(kind == "non_tile"), fix_id=saved.get("id"),
            force_new=bool(payload.get("force_new")),
        )
        with record.auto_lock:
            if not isinstance(record.auto_result, dict):
                # 自动识别还没出结果时也要让标注当场出现在 HUD（牌桌记忆为准）
                record.auto_result = {
                    "ok": True, "t": float(t),
                    "status": record.auto_status or "running",
                    "hand_tiles": [], "hand": [], "hand_conf": 0.0,
                    "table": [], "table_by_zone": {}, "n_dets": 0,
                    "frame_w": 0, "frame_h": 0,
                }
        _LS._sync_auto_from_memory(record)
    n_annot = _LS.annotations_count(record.video_path, record.learning_dir)
    if kind == "non_tile":
        message = f"已标注：不是牌（以后类似的会自动忽略），已教 {n_annot} 张"
    else:
        message = f"已标注：{tile}" + (f"（{zone} 打的）" if zone else "（归属待确认）") + f"，已教 {n_annot} 张"
    return message



def handle_post_annotate_delete(h, server, record, payload, t, rules):
    # POST :annotate_delete — 撤销一条手动标注（memory.revert）
    try:
        aid = int(payload.get("id"))
    except (TypeError, ValueError):
        raise ValueError("缺少有效的标注 id")
    if not _LS.delete_annotation(aid, learning_dir=record.learning_dir):
        raise ValueError("未找到该标注（可能已被撤销）")
    memory = _LS._ensure_table_memory(record)
    if memory is not None:
        with _LS.contextlib.suppress(Exception):
            memory.revert(aid)
            _LS._sync_auto_from_memory(record)
    message = f"已撤销标注 #{aid}（恢复为自动识别）"
    return message



def handle_post_event(h, server, record, payload, t, rules):
    # POST :event — 录入出牌/吃碰杠/摸牌事件（冲突二次确认；同步标记/手牌锁定）
    event = _LS.build_event_from_payload(payload, rules)
    source = str(payload.get("source") or "manual")
    memory = record.table_memory
    track_id = payload.get("track_id")
    # 已保存识别结果里“待确认（?）”的牌：点一下是谁打的 → 写回保存的识别记录
    if source == "suggest" and isinstance(track_id, str) and track_id.startswith("saved-"):
        try:
            sid = int(track_id.split("-", 1)[1])
        except (TypeError, ValueError):
            raise _LS.ApiError("待确认的牌记录无效", "stale")
        if not _LS.update_recognition_event_player(
            sid, str(event.player), source="user", learning_dir=record.learning_dir,
        ):
            raise _LS.ApiError("这条保存的识别记录不存在（可能已被清空）", "stale")
        message = f"已确认：{event.player} 打 {event.tile or ''}（已写入保存的识别记录）"
    else:
        if source == "suggest" and memory is not None and track_id is not None:
            # “待确认”里点的牌指定了是哪一张：那张牌还在桌上才记得上
            target = memory.get(int(track_id))
            if target is None or not target.live:
                raise _LS.ApiError("这张牌已经不在画面里了（画面变了），请刷新后重试", "stale")
        if event.action == "discard" and not payload.get("force"):
            conflict = _LS.discard_conflict(record.doc.events, event.player, event.tile or "", event.timestamp)
            if conflict:
                # duplicate 一律拒绝（重复点击）；turn_violation 由 HUD 二次确认后带 force 重发
                raise _LS.ApiError(conflict[1], conflict[0])
        record.doc.add_event(event)
        if event.action == "discard" and memory is not None:
            # 用户记了一条出牌 = 已经发牌了：手牌可能一直识别不到，不能因此一直不记牌
            memory.user_marked_discard(float(event.timestamp))
        # 用户标记为准：删掉同一张牌附近已保存的自动识别记录，避免牌河/记牌重复
        with _LS.contextlib.suppress(Exception):
            _LS.delete_recognition_events_near(
                record.video_path, float(event.timestamp),
                tile=event.tile if event.action == "discard" else None,
                tol=3.0, learning_dir=record.learning_dir,
            )
        # 本家事件同步到“手牌锁定”：出牌减一张、摸牌加一张、吃碰杠移到副露
        hl = record.hand_lock
        if hl is not None and event.player == "我":
            with _LS.contextlib.suppress(Exception):
                if event.action == "discard" and event.tile:
                    hl.apply_discard(float(event.timestamp), str(event.tile))
                elif event.action == "draw":
                    hl.apply_draw(float(event.timestamp), str(event.tile or "?"))
                elif event.action in _LS.MELD_ACTIONS:
                    meld_tiles = list(event.tiles) if event.tiles else ([event.tile] if event.tile else [])
                    hl.apply_meld(float(event.timestamp), event.action, meld_tiles,
                                  from_player=str(event.from_player or ""))
                if record.hand_stabilizer is not None and hl.locked:
                    record.hand_stabilizer.reset(hl.tiles)
                # DS 1400 修复轮 R2（F3 矩阵缺口 C）：HUD 事件录入改了 hand_lock 后，
                # v2 HandEvidenceTracker 的手牌视图若不同步，下一帧会把视图差当出牌产假 discard。
                # 默认关（MAHJONG_HAND_V2_MANUAL_RESET）时行为不变。
                if hl.locked and record.hand_tracker is not None \
                        and os.environ.get("MAHJONG_HAND_V2_MANUAL_RESET", "0").strip().lower() \
                        not in ("0", "false", "off", "no", ""):
                    with _LS.contextlib.suppress(Exception):
                        record.hand_tracker.reset(hl.tiles)
        with _LS.contextlib.suppress(Exception):
            mark_tiles = list(event.tiles) if event.tiles else ([event.tile] if event.tile else [])
            _LS.add_mark(
                record.video_path, event.timestamp, event.player, event.action,
                tile=event.tile, tiles=mark_tiles, from_player=event.from_player,
                note="HUD 录入", learning_dir=record.learning_dir,
            )
        if event.action == "discard":
            _LS._sync_marks(record)   # 这条标记是轮转的锚点：后面的牌按它重排
        message = f"已记录并记住：{event.player} {event.action_label} {event.tile or ''}".strip()
    return message



def _undo_sync_trackers(record, player: str, action: str) -> None:
    """DS 修复轮 R3（矩阵 #14 处置）：undo/event_delete 本家 discard/draw 后的证据链对齐。

    量化结论（r3_undo_quant.py）：undo 后 hand_lock 不回滚（维持现状），三载体靠
    _auto_worker 收敛——undo discard 下一帧 v2 产 1 条假 draw 并 apply_draw 回 hand_lock
    （1 帧收敛）；undo draw 下一帧 v2 进 confirming/occlusion，若凑不满 confirm 走
    state_reset（≥1.2s 断档），凑满则产假 discard 污染 hand 锚（假 hint）。
    本方法在 undo 本家 discard/draw 后把 v2 tracker reset 到 hand_lock 当前视图：
    消除 confirming 拖延链与假 discard 污染；假 draw 仍可能产出（v2 视图比 hand_lock
    少一张 undo 前减掉的牌），但该假 draw 只提前手牌复核、不进归属锚（hand_discard 锚
    只吃 discard），且 hand_lock 张数经 worker apply_draw 收敛——危害有界。
    默认关（MAHJONG_HAND_V2_UNDO_SYNC）时行为不变。只动 v2 tracker，不回滚 hand_lock
    （盲回滚会破坏 undo 之前已发生的后续事件状态，见 r3_undo_quant.py 方案对比）。
    """
    if str(player or "") != "我" or str(action or "") not in ("discard", "draw"):
        return
    if os.environ.get("MAHJONG_HAND_V2_UNDO_SYNC", "0").strip().lower() \
            not in ("0", "false", "off", "no", ""):
        hl = record.hand_lock
        ht = getattr(record, "hand_tracker", None)
        if hl is not None and hl.locked and ht is not None:
            with _LS.contextlib.suppress(Exception):
                ht.reset(hl.tiles)


def handle_post_undo(h, server, record, payload, t, rules):
    # POST :undo — 撤销最近一条事件并同步学习库标记
    ordered = sorted(record.doc.events, key=lambda e: (e.timestamp, e.seq or 0))
    if not ordered:
        raise ValueError("没有可撤销的事件")
    last = ordered[-1]
    record.doc.remove_event(last.event_id)
    _undo_sync_trackers(record, last.player, last.action)
    with _LS.contextlib.suppress(Exception):
        _LS.delete_mark(
            record.video_path, last.timestamp, last.player, last.action,
            last.tile, learning_dir=record.learning_dir,
        )
    _LS._sync_marks(record)   # 标记没了：它锚定的那张牌恢复自动判定，后面的牌重排
    message = f"已撤销并同步学习库：{last.player} {last.action_label} {last.tile or ''}".strip()
    return message



def handle_post_event_delete(h, server, record, payload, t, rules):
    # POST :event_delete — 按时间+玩家+动作+牌名删除指定标记
    ts = float(payload.get("timestamp", -1.0))
    player = str(payload.get("player") or "")
    act = str(payload.get("action") or "")
    tile = str(payload.get("tile") or "")
    target = None
    for ev in record.doc.events:
        if (
            abs(float(ev.timestamp) - ts) < 0.02
            and ev.player == player
            and ev.action == act
            and str(ev.tile or "") == tile
        ):
            target = ev
            break
    if target is None:
        raise ValueError("未找到要删除的标记（可能已被删除）")
    record.doc.remove_event(target.event_id)
    _undo_sync_trackers(record, target.player, target.action)
    with _LS.contextlib.suppress(Exception):
        _LS.delete_mark(
            record.video_path, target.timestamp, target.player, target.action,
            target.tile, learning_dir=record.learning_dir,
        )
    _LS._sync_marks(record)
    message = f"已删除标记并同步学习库：{target.player} {target.action_label} {target.tile or ''}".strip()
    return message



def handle_post_correction_delete(h, server, record, payload, t, rules):
    # POST :correction_delete — 撤销单条纠正（含样本图）
    try:
        cid = int(payload.get("id"))
    except (TypeError, ValueError):
        raise ValueError("缺少有效的纠正记录 id")
    removed = _LS.delete_correction(cid, learning_dir=record.learning_dir)
    if not removed:
        raise ValueError("未找到该纠正记录（可能已被删除）")
    if record.table_memory is not None:
        with _LS.contextlib.suppress(Exception):
            record.table_memory.revert(cid)
            _LS._sync_auto_from_memory(record)
    message = f"已撤销纠正记录 #{cid}（含样本），后续识别不再应用"
    return message



def handle_post_correction_clear(h, server, record, payload, t, rules):
    # POST :correction_clear — 清空纠正记录（可按 kinds 分类清）
    kinds_raw = payload.get("kinds")
    kinds = None
    if kinds_raw is not None:
        if not isinstance(kinds_raw, list):
            raise ValueError("kinds 必须是列表")
        kinds = [str(k) for k in kinds_raw]
    allowed_kinds = {"hand", "hand_tile", "table", "table_hide"}
    if kinds and any(k not in allowed_kinds for k in kinds):
        raise ValueError("kinds 含未知类型")
    removed = _LS.clear_corrections(
        record.video_path, learning_dir=record.learning_dir, kinds=kinds
    )
    if record.table_memory is not None and (
        not kinds or any(k in ("table", "table_hide") for k in kinds)
    ):
        with _LS.contextlib.suppress(Exception):
            record.table_memory.revert(None)
            _LS._sync_auto_from_memory(record)
    message = f"已清空 {removed} 条纠正记录（含样本），后续识别不再应用"
    if not kinds:
        record.manual_override = False
        record.manual_override_t = None
    return message
