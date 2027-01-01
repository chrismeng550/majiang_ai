# -*- coding: utf-8 -*-
"""POST 手牌/纠错处理器（从 live_routes.py 逐字搬出）。"""
from __future__ import annotations

import os

from . import live_server as _LS


def handle_post_hand(h, server, record, payload, t, rules):
    # POST :hand — 保存/清空本家手牌（手动覆盖；±MANUAL_HAND_WINDOW 生效；可写学习库）
    tiles = _LS.normalize_hand_input(payload.get("tiles", ""), rules)
    remember = bool(payload.get("remember"))
    learned_msg = ""
    if remember and tiles:
        raw_auto: Optional[dict[str, _LS.Any]] = None
        with record.auto_lock:
            raw_auto = dict(record.auto_result) if record.auto_result else None
        if raw_auto and abs(float(raw_auto.get("t", -99.0)) - t) <= 8.0:
            predicted = [str(x) for x in (raw_auto.get("hand_tiles") or [])]
            if predicted != tiles:
                boxes = [r.get("box") for r in (raw_auto.get("hand") or [])]
                frame = None
                with _LS.contextlib.suppress(Exception):
                    frame = _LS.read_frame_at_time(record.video_path, t)
                saved = _LS.record_hand_correction(
                    record.video_path, t, predicted, tiles,
                    frame=frame, boxes=boxes, learning_dir=record.learning_dir,
                )
                learned_msg = (
                    f"；已写入学习库（纠正 {saved['saved']} 条、样本 {saved['samples']} 张）"
                )
        else:
            saved = _LS.record_hand_correction(
                record.video_path, t, [], tiles, learning_dir=record.learning_dir,
            )
            learned_msg = f"；已写入学习库（纠正 {saved['saved']} 条）"
    record.own_hand = tiles
    record.manual_override = bool(tiles)
    # 手动纠正只在保存时刻附近生效：否则在 90 秒处保存一次，整段视频的手牌都被锁成这一组
    record.manual_override_t = float(t) if tiles else None
    if record.hand_stabilizer is not None:
        with _LS.contextlib.suppress(Exception):
            record.hand_stabilizer.reset(tiles)
    if record.hand_lock is not None:
        with _LS.contextlib.suppress(Exception):
            record.hand_lock.reset(
                tiles, locked=bool(tiles), locked_t=float(t) if tiles else None,
            )
    # DS 1400 轮 F3：手动改手牌后同步 reset v2 HandEvidenceTracker——否则 tracker 仍拿着
    # 旧手牌基线，新观测与旧基线的 1换1 差异会被当成"出牌"产出假 discard，
    # hand_lock.apply_discard 误删真手牌。默认关（MAHJONG_HAND_V2_MANUAL_RESET）时行为不变。
    if os.environ.get("MAHJONG_HAND_V2_MANUAL_RESET", "0").strip().lower() \
            not in ("0", "false", "off", "no", "") \
            and getattr(record, "hand_tracker", None) is not None:
        with _LS.contextlib.suppress(Exception):
            record.hand_tracker.reset(tiles)
    message = (
        f"本家手牌已保存（{len(tiles)} 张，手动覆盖自动识别，仅作用于当前时间 ±{_LS.MANUAL_HAND_WINDOW:.0f} 秒）" if tiles
        else "本家手牌已清空（恢复自动识别）"
    ) + learned_msg
    return message



def handle_post_correct(h, server, record, payload, t, rules):
    # POST :correct — 桌面牌纠正（改名/忽略/改归属，落轨迹+回写已保存记录+学习样本）
    items = payload.get("table") or []
    if not isinstance(items, list) or not items:
        raise ValueError("没有需要保存的桌面牌纠正")
    allowed_tiles = set(_LS.get_tile_spec(rules).tiles)
    allowed_zones = {"我", "下家", "对家", "上家"}
    with record.auto_lock:
        raw_auto = dict(record.auto_result) if record.auto_result else None
    raw_rows = list((raw_auto or {}).get("table") or [])

    def _find_raw_row(box: _LS.Any) -> Optional[dict[str, _LS.Any]]:
        parsed = _LS._parse_box_safe(box)
        if parsed is None or not raw_rows:
            return None
        bcx, bcy = (parsed[0] + parsed[2]) / 2.0, (parsed[1] + parsed[3]) / 2.0
        bw = max(1.0, parsed[2] - parsed[0])
        bh = max(1.0, parsed[3] - parsed[1])
        for row in raw_rows:
            rb = _LS._parse_box_safe(row.get("box"))
            if rb is None:
                continue
            rcx, rcy = (rb[0] + rb[2]) / 2.0, (rb[1] + rb[3]) / 2.0
            if abs(rcx - bcx) <= 0.65 * bw and abs(rcy - bcy) <= 0.65 * bh:
                return row
        return None

    def _box_near(a: _LS.Any, b: _LS.Any) -> bool:
        pa, pb = _LS._parse_box_safe(a), _LS._parse_box_safe(b)
        if pa is None or pb is None:
            return False
        acx, acy = (pa[0] + pa[2]) / 2.0, (pa[1] + pa[3]) / 2.0
        bcx, bcy = (pb[0] + pb[2]) / 2.0, (pb[1] + pb[3]) / 2.0
        aw, ah = max(1.0, pa[2] - pa[0]), max(1.0, pa[3] - pa[1])
        bw, bh = max(1.0, pb[2] - pb[0]), max(1.0, pb[3] - pb[1])
        return abs(acx - bcx) <= 0.65 * max(aw, bw) and abs(acy - bcy) <= 0.65 * max(ah, bh)

    prepared: list[dict[str, _LS.Any]] = []
    track_rows: list[Optional[dict[str, _LS.Any]]] = []
    memory = record.table_memory
    need_frame = False
    for item in items:
        if not isinstance(item, dict):
            continue
        box = item.get("box")
        try:
            saved_id = int(item.get("saved_id") or 0)
        except (TypeError, ValueError):
            saved_id = 0
        saved_ev = (
            _LS.get_recognition_event(saved_id, learning_dir=record.learning_dir)
            if saved_id else None
        )
        raw_row = _find_raw_row(box) if saved_ev is None else None
        raw_uncertain = False
        if saved_ev is not None:
            # 回放出来的已保存行：按保存记录本身的牌名/归属判定是否改动
            pred = str(saved_ev.get("tile") or "")
            raw_zone = str(saved_ev.get("player") or "")
            if raw_zone in ("?", ""):
                raw_zone = ""
                raw_uncertain = True
        elif raw_row is not None:
            pred = str(raw_row.get("tile") or "")
            raw_zone = str(raw_row.get("zone") or "")
            # 待确认的牌内部带着“画面区域猜测”（如 我/下家），不能当成已确认归属
            raw_uncertain = bool(raw_row.get("zone_uncertain")) or raw_zone in ("", "?")
            if raw_zone == "?":
                raw_zone = ""
        else:
            # 兼容 HUD 旧字段（prev_tile）与学习卡片字段（predicted）
            pred = str(item.get("prev_tile") or item.get("predicted") or "")
            raw_zone = str(item.get("prev_zone") or "")
            raw_uncertain = bool(item.get("prev_zone_uncertain")) or raw_zone in ("", "?")
        delete = bool(item.get("delete"))
        tile = "" if delete else str(item.get("tile") or "").strip()
        chosen = str(item.get("zone") or "").strip()
        if delete:
            zone, set_zone = "我", False      # 忽略误检不需要归属
        elif chosen:
            zone, set_zone = chosen, True     # 用户明确选了是谁打的
        else:
            zone, set_zone = raw_zone, False  # 没选归属（只改牌名）：保持原来的判定，可能是“待确认”
        if set_zone and zone not in allowed_zones:
            raise ValueError(f"归属玩家无效：{zone}（可选：我/下家/对家/上家）")
        if not delete:
            if tile not in allowed_tiles:
                raise ValueError(f"牌 {tile} 不在当前玩法牌池中")
            # 待确认的牌：哪怕选的归属正好等于隐藏的区域猜测，也必须算作改动（把归属坐实）
            if tile == pred and (not set_zone or (zone == raw_zone and not raw_uncertain)):
                continue
        tr_now = _LS._find_track_for_item(memory, box, tile=pred, zone=raw_zone) if memory is not None else None
        if tr_now is None and memory is not None and not delete:
            tr_now = _LS._find_track_for_correction(memory, box, pred, t)
        prepared.append({
            "box": box, "predicted": pred, "prev_zone": "" if raw_uncertain else raw_zone,
            "zone_uncertain": raw_uncertain,
            "tile": tile, "zone": zone, "set_zone": set_zone, "delete": delete,
            "saved_id": saved_id,
            # 被推走/碰撞过的轨迹：纠正记录标“移动后纠正”，回放时不再按旧 bbox 套用
            "moved": bool(tr_now and (tr_now.get("moved") or tr_now.get("collision"))),
        })
        track_rows.append(tr_now)
        if delete or tile != pred:
            need_frame = True   # 改牌名存正样本；忽略误检存负样本
    if not prepared:
        message = "桌面牌没有改动"
    else:
        frame = None
        if need_frame:
            with _LS.contextlib.suppress(Exception):
                frame = _LS.read_frame_at_time(record.video_path, t)
        saved = _LS.record_table_correction(
            record.video_path, t, prepared,
            frame=frame, learning_dir=record.learning_dir,
        )
        # 把手动纠正落到整条牌桌轨迹上：之后同一张牌一直有效，不再“过几秒又犯”；
        # 回放出来的已保存行（带 saved_id）直接用 update_recognition_event 写回原记录；
        # 没有对应轨迹时再按时间/牌名/位置找保存的识别记录。
        ids = list(saved.get("ids") or [])
        for idx, item in enumerate(prepared):
            hide = bool(item.get("delete"))
            tr = track_rows[idx] if idx < len(track_rows) else None
            saved_done = False
            sid_saved = int(item.get("saved_id") or 0)
            if sid_saved:
                if hide:
                    saved_done = _LS.delete_recognition_event(
                        sid_saved, learning_dir=record.learning_dir,
                    ) > 0
                else:
                    saved_done = _LS.update_recognition_event(
                        sid_saved,
                        tile=str(item.get("tile") or "") if item.get("tile") else None,
                        player=str(item.get("zone") or "") if item.get("set_zone") else None,
                        source="user", learning_dir=record.learning_dir,
                    )
            if tr is not None:
                info = memory.confirm(
                    int(tr["track_id"]),
                    tile=None if hide else str(item.get("tile") or ""),
                    zone=(str(item.get("zone") or "") if item.get("set_zone") else None),
                    hide=hide,
                    frame=frame,
                )
                if info is not None and idx < len(ids):
                    track_obj = memory.get(int(tr["track_id"]))
                    if track_obj is not None:
                        track_obj.fix_id = int(ids[idx])
                # 同时更新已保存的识别记录，下次直接回放时也是纠正后的牌名/归属
                if not saved_done:
                    with _LS.contextlib.suppress(Exception):
                        first_t = float(tr.get("first_t") or t)
                        cands = _LS.list_recognition_events(
                            record.video_path, t_min=first_t - 2.0, t_max=first_t + 2.0,
                            learning_dir=record.learning_dir,
                        )
                        if cands:
                            target_ev = min(cands, key=lambda ev: abs(float(ev["t"]) - first_t))
                            if hide:
                                _LS.delete_recognition_event(int(target_ev["id"]), learning_dir=record.learning_dir)
                            else:
                                _LS.update_recognition_event(
                                    int(target_ev["id"]),
                                    tile=str(item.get("tile") or "") if item.get("tile") else None,
                                    player=str(item.get("zone") or "") if item.get("set_zone") else None,
                                    source="user", learning_dir=record.learning_dir,
                                )
                continue
            if saved_done:
                continue
            with _LS.contextlib.suppress(Exception):
                saved_evs = _LS.list_recognition_events(
                    record.video_path, t_min=float(t) - 8.0, t_max=float(t) + 8.0,
                    learning_dir=record.learning_dir,
                )
                want_tile = str(item.get("predicted") or "")
                box_i = item.get("box")
                matches: list[tuple[float, dict[str, _LS.Any]]] = []
                for ev in saved_evs:
                    by_tile = bool(want_tile) and str(ev.get("tile") or "") == want_tile
                    by_box = _box_near(box_i, ev.get("box"))
                    if not (by_tile or by_box):
                        continue
                    # 位置对上的优先，其次时间最近的
                    score = abs(float(ev.get("t") or 0.0) - float(t)) - (2.0 if by_box else 0.0)
                    matches.append((score, ev))
                target_ev = min(matches, key=lambda x: x[0])[1] if matches else None
                if target_ev is not None:
                    if hide:
                        _LS.delete_recognition_event(int(target_ev["id"]), learning_dir=record.learning_dir)
                    else:
                        _LS.update_recognition_event(
                            int(target_ev["id"]),
                            tile=str(item.get("tile") or "") if item.get("tile") else None,
                            player=str(item.get("zone") or "") if item.get("set_zone") else None,
                            source="user", learning_dir=record.learning_dir,
                        )
        if memory is not None:
            _LS._sync_auto_from_memory(record)
        # 牌桌记忆里没找到对应轨迹的纠正：直接补到当前 auto_result，保证界面立刻生效
        # （下一帧新轨迹会由学习库 lookup_track_fix 按位置/时间恢复这条纠正）
        for idx, item in enumerate(prepared):
            if idx < len(track_rows) and track_rows[idx] is not None:
                continue
            with _LS.contextlib.suppress(Exception):
                _LS._patch_auto_rows_for_correction(
                    record, item.get("box"), str(item.get("predicted") or ""),
                    str(item.get("tile") or ""), str(item.get("zone") or ""),
                    bool(item.get("set_zone")), bool(item.get("delete")),
                    correction_id=(ids[idx] if idx < len(ids) else None),
                )
        message = f"已保存桌面牌纠正 {saved['saved']} 条"
        if saved["samples"]:
            message += f"、学习样本 {saved['samples']} 张"
        message += "（立即生效并写入学习库）"
    return message



def handle_post_hand_draw(h, server, record, payload, t, rules):
    # POST :hand_draw — 本家摸牌事件（可先记 ?，同步 HandLock）
    hl = record.hand_lock
    if hl is None or not hl.locked:
        raise ValueError("本家手牌尚未锁定，无法按事件更新")
    tile_raw = payload.get("tile")
    tile = str(tile_raw).strip() if tile_raw not in (None, "") else "?"
    if tile != "?" and tile not in set(_LS.get_tile_spec(rules).tiles):
        raise ValueError(f"牌 {tile} 不在当前玩法牌池中")
    hl.apply_draw(float(t), tile)
    if record.hand_stabilizer is not None:
        with _LS.contextlib.suppress(Exception):
            record.hand_stabilizer.reset(hl.tiles)
    # DS 1400 修复轮 R2（F3 矩阵缺口 D）：hand_draw 改了 hand_lock（+1 张）后，
    # v2 HandEvidenceTracker 视图同步（默认关 MAHJONG_HAND_V2_MANUAL_RESET 时行为不变）。
    if os.environ.get("MAHJONG_HAND_V2_MANUAL_RESET", "0").strip().lower() \
            not in ("0", "false", "off", "no", "") \
            and getattr(record, "hand_tracker", None) is not None:
        with _LS.contextlib.suppress(Exception):
            record.hand_tracker.reset(hl.tiles)
    message = f"本家摸牌已记入手牌锁定：{tile}（共 {len(hl.tiles)} 张）"
    return message
