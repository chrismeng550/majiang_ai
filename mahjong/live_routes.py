# -*- coding: utf-8 -*-
"""Live HTTP 传输/路由层（RT_arch R3，从 live_server._make_handler 逐字搬出）。

本层只负责「按路径分派 + 请求解析 + 响应组装」，**不含识别业务**：牌桌记忆、
自动识别线程、学习库等业务逻辑仍由 live_server 与既有模块实现，这里只调用。

等价性设计（重要）：
- 所有模块级名字统一经 ``_LS.<name>`` 在**运行时**从 live_server 命名空间解析，
  与搬运前在 live_server 全局中解析完全一致（包括测试对 live_server 属性的运行时 patch）；
- 循环 import 安全：本模块顶部只取 live_server 的模块对象（不访问属性），
  无论先 import 哪一侧都不会读到半成品属性；
- 路由分派顺序与旧 do_GET 的 if 链、do_POST 的 elif 链逐一一致（见各条目注释）。

修改这里会影响：HTTP 状态码、响应头、路由匹配顺序、404/400/500 语义。
不会影响：识别链路（那是 live_server._auto_worker 与 table_memory 的职责）。
"""
from __future__ import annotations

from . import live_server as _LS  # 运行时动态解析；勿改成 from-import 名单（会固化循环顺序）

# dispatch_post 中 handler 已自行发送响应（对应旧 elif 内的提前 return）
RESPONDED = "__live_routes_responded__"


# -------------------------------------------------------------------------- GET
# 每条路由：(名称, 匹配谓词, 处理函数)。顺序 == 旧 do_GET if 链顺序，改顺序会改匹配语义。


def handle_health(h, server, parts, qs) -> None:
    # 健康检查：纯文本 ok
    h._send_bytes(b"ok", "text/plain; charset=utf-8")


def handle_index(h, server, parts, qs) -> None:
    # 落地页：会话列表 + 玩法/视频选择
    h._send_index()


def handle_glasses_new(h, server, parts, qs) -> None:
    # 创建智能眼镜会话并 302 跳转到 /glasses/<id>
    h._create_glasses_and_redirect(qs)


def handle_glasses_page(h, server, parts, qs) -> None:
    # 眼镜 HUD 页面本体
    h._serve_glasses_page(parts[1])


def handle_api_rulesets(h, server, parts, qs) -> None:
    # 玩法列表（不含规则 config 细节）
    options = [
        {k: v for k, v in item.items() if k != "config"}
        for item in _LS.list_ruleset_options()
    ]
    h._send_json({"rulesets": options})


def handle_api_glasses(h, server, parts, qs) -> None:
    # 眼镜状态 API：?t= 轮询主接口；子路由 corrections/annotations/diag（逐字搬自旧 do_GET 内联链）
    if len(parts) >= 4 and parts[3] == "corrections":
        record = server.get_session(parts[2])
        if record is None:
            h._send_json({"error": "会话不存在"}, status=404)
        else:
            h._send_json({
                "ok": True,
                "corrections": _LS.list_corrections(
                    record.video_path, learning_dir=record.learning_dir
                ),
            })
        return
    if len(parts) >= 4 and parts[3] == "annotations":
        record = server.get_session(parts[2])
        if record is None:
            h._send_json({"error": "会话不存在"}, status=404)
        else:
            h._send_json({
                "ok": True,
                "annotations": _LS.list_annotations(
                    record.video_path, learning_dir=record.learning_dir
                ),
            })
        return
    if len(parts) >= 4 and parts[3] == "diag":
        record = server.get_session(parts[2])
        if record is None:
            h._send_json({"error": "会话不存在"}, status=404)
        else:
            try:
                n = int(_LS._q_float(qs, "n", 5))
            except (TypeError, ValueError):
                n = 5
            rec_obj = getattr(record, "diag_recorder", None)
            summary = rec_obj.summary() if rec_obj is not None else {
                "enabled": bool(record.diag_enabled),
                "path": record.diag_log_path or "", "frames": 0,
                "video": record.video_name, "session": record.session_id,
            }
            h._send_json({
                "ok": True,
                "enabled": bool(record.diag_enabled),
                "log_path": record.diag_log_path,
                "summary": summary,
                "frames": rec_obj.recent(max(1, min(50, n))) if rec_obj is not None else [],
            })
        return
    h._serve_glasses_api(parts[2], qs)
    return


def handle_live_page(h, server, parts, qs) -> None:
    # 旧版大屏页面
    h._serve_live_page(parts[1])


def handle_stream(h, server, parts, qs) -> None:
    # MJPEG 推流（顺序解码 + 按倍速节流）
    h._serve_stream(parts[1], qs)


def handle_frame(h, server, parts, qs) -> None:
    # 单帧 JPEG
    h._serve_frame(parts[1], qs)


def handle_api_analysis(h, server, parts, qs) -> None:
    # 离线分析 API（按会话 id 现算）
    h._serve_analysis(parts[2], qs)
    return


def handle_api_session(h, server, parts, qs) -> None:
    # 会话 meta（规则/手牌/模式），旧 do_GET 内联分支逐字搬入
    record = server.get_session(parts[2])
    if record is None:
        h._send_json({"error": "会话不存在"}, status=404)
    else:
        h._send_json(record.meta())
    return


def handle_export(h, server, parts, qs) -> None:
    # 导出对局文件
    h._serve_export(parts[1])


GET_ROUTES = [
    ("health", lambda p: p == ["health"], handle_health),                      # 健康检查
    ("index", lambda p: not p, handle_index),                                  # 落地页
    ("glasses_new", lambda p: p == ["glasses"], handle_glasses_new),           # 创建会话并跳转
    ("glasses_page", lambda p: p[0] == "glasses" and len(p) >= 2, handle_glasses_page),  # HUD 页
    ("api_rulesets", lambda p: p == ["api", "rulesets"], handle_api_rulesets),  # 玩法列表
    ("api_glasses", lambda p: p[0] == "api" and len(p) >= 3 and p[1] == "glasses",
     handle_api_glasses),                                                      # 眼镜状态 API（含子路由）
    ("live_page", lambda p: p[0] == "live" and len(p) >= 2, handle_live_page),  # 旧大屏页
    ("stream", lambda p: p[0] == "stream" and len(p) >= 2, handle_stream),      # MJPEG 推流
    ("frame", lambda p: p[0] == "frame" and len(p) >= 2, handle_frame),         # 单帧 JPEG
    ("api_analysis", lambda p: p[0] == "api" and len(p) >= 3 and p[1] == "analysis",
     handle_api_analysis),                                                     # 离线分析
    ("api_session", lambda p: p[0] == "api" and len(p) >= 3 and p[1] == "session",
     handle_api_session),                                                      # 会话 meta
    ("export", lambda p: p[0] == "export" and len(p) >= 2, handle_export),      # 导出
]


def dispatch_get(h, server) -> None:
    parsed = _LS.urlparse(h.path)
    parts = [p for p in parsed.path.split("/") if p]
    qs = _LS.parse_qs(parsed.query)

    for _name, _match, handle in GET_ROUTES:
        if _match(parts):
            handle(h, server, parts, qs)
            return
    h._send_json({"error": "not found", "path": parsed.path}, status=404)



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
    message = f"本家摸牌已记入手牌锁定：{tile}（共 {len(hl.tiles)} 张）"
    return message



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



def handle_post_undo(h, server, record, payload, t, rules):
    # POST :undo — 撤销最近一条事件并同步学习库标记
    ordered = sorted(record.doc.events, key=lambda e: (e.timestamp, e.seq or 0))
    if not ordered:
        raise ValueError("没有可撤销的事件")
    last = ordered[-1]
    record.doc.remove_event(last.event_id)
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



POST_HANDLERS = {
    "hand": handle_post_hand, "correct": handle_post_correct, "hand_draw": handle_post_hand_draw,
    "annotate": handle_post_annotate, "annotate_delete": handle_post_annotate_delete,
    "event": handle_post_event, "undo": handle_post_undo, "event_delete": handle_post_event_delete,
    "correction_delete": handle_post_correction_delete, "correction_clear": handle_post_correction_clear,
    "diag": handle_post_diag, "saved_mode": handle_post_saved_mode, "saved_clear": handle_post_saved_clear,
    "legacy_purge": handle_post_legacy_purge, "auto_ignore": handle_post_auto_ignore,
    "owner_mode": handle_post_owner_mode, "marks_dedupe": handle_post_marks_dedupe,
    "marks_clear": handle_post_marks_clear, "auto": handle_post_auto,
}


def dispatch_post(h, server) -> None:
    parsed = _LS.urlparse(h.path)
    parts = [p for p in parsed.path.split("/") if p]
    try:
        length = int(h.headers.get("Content-Length") or 0)
    except (TypeError, ValueError):
        length = 0
    raw = h.rfile.read(length) if length > 0 else b"{}"
    try:
        payload = _LS.json.loads(raw.decode("utf-8") or "{}")
        if not isinstance(payload, dict):
            raise ValueError("请求体必须是 JSON 对象")
    except Exception as exc:
        h._send_json({"error": f"请求 JSON 无效：{exc}"}, status=400)
        return

    if not (parts[:2] == ["api", "glasses"] and len(parts) >= 4):
        h._send_json({"error": "not found", "path": parsed.path}, status=404)
        return
    session_id, action = parts[2], parts[3]
    record = server.get_session(session_id)
    if record is None:
        h._send_json({"error": "会话不存在"}, status=404)
        return
    # 画面时间优先取 URL 上的 ?t=：“待确认”条提交的事件时间是牌落地的时刻，可能早于当前画面
    t = _LS._q_float(
        _LS.parse_qs(parsed.query), "t",
        _LS._q_float({"t": [str(payload.get("t", record.start_time))]}, "t", record.start_time),
    )
    try:
        rules = record.doc.effective_rules()
        message = ""
        handler = POST_HANDLERS.get(action)
        if handler is None:
            h._send_json({"error": f"未知操作：{action}"}, status=404)
            return
        out = handler(h, server, record, payload, t, rules)
        if out is RESPONDED:
            return
        message = out
        h._save_record(record)
        view = h._glasses_payload(record, t)
    except _LS.ApiError as exc:
        h._send_json({"error": str(exc), "code": exc.code}, status=400)
        return
    except ValueError as exc:
        h._send_json({"error": str(exc)}, status=400)
        return
    except Exception as exc:
        h._send_json({"error": f"操作失败：{exc}"}, status=500)
        return
    h._send_json({"ok": True, "message": message, "view": view})
