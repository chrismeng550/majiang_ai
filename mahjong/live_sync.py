# -*- coding: utf-8 -*-
"""RT_arch R8 —— “实时结果与账本/事件同步”函数簇（逐字搬自 live_server 模块级，零逻辑改动）。

职责：把牌桌记忆（TableMemory）里的权威轨迹状态同步到三个消费端——
1. HUD 轮询结果（`_sync_auto_from_memory`：table/table_tracks/table_by_zone/pending 按记忆账本重建，
   手动手牌窗口内不覆盖手牌）；
2. 牌局文档标记（`_sync_marks`：record.doc 的 discard 标记 → memory.apply_marks，绑定后写回事件 id；
   `table_marks` 在 live_correct.py，R7 已搬）；
3. 学习库事件流（`_sync_track_events`：轨迹首现/改名/归属确认 → upsert recognition_events /
   build_event_from_payload / 冲突丢弃标记，是 /correct 与撤销写库的中枢）。
另含三件支撑工具：
- `_ensure_table_memory`：每会话懒建/复用 TableMemory（配置快照变化即重建；状态全在 record 上）；
- `_record_diag_frame`：诊断帧采集（raw dets/rows/rejected + 输入帧落盘，仅 diag 开启时零开销原则不变）；
- `_dense_frames_tail` / `_pop_pending_origin`：追拍密帧窗口尾段与挂账 origin 的就地匹配消费。

判据记录（r8_audit.py）：7 个函数零模块全局写、零 global 声明、零模块级可变对象变异；
默认参数全部是字面量（None/''/0.0）——无 def 期名字求值，双向 import 顺序天然安全。
`_ensure_table_memory` 虽管“每会话状态”，但状态挂在 record.memory* 属性上（搬运前后同一对象），
不触碰 live_server 模块级可变全局 → 符合搬移判据。

导入说明（与 live_routes/live_worker/live_origin/live_saved/live_correct 同一循环安全模式）：
顶层只 `from . import live_server as _LS`（不取名字）；函数体内外部自由名
（TABLE_MEMORY_MAX_ROWS / TABLE_MEMORY_STALE_S / MANUAL_HAND_WINDOW / MELD_ACTIONS 常量，
_env_flag / _boxes_near / table_marks / build_event_from_payload / list_corrections /
get_recognition_event / DiagnosticsRecorder / diag_log_path / TableMemory）一律 `_LS.<name>`
调用期解析；本模块尾部把 7 个原名回填 live_server globals（等效 re-export，调用点零改动）。
"""
from typing import Any, Mapping, Optional, Sequence

from . import live_server as _LS  # 仅模块对象引用，无初始化顺序依赖


def _ensure_table_memory(record: "LiveSessionRecord") -> _LS.TableMemory:
    """取会话的牌桌记忆；没有就按当前玩法建一份（自动识别关闭时手动标注/纠正也要能落到记忆里）。"""
    memory = getattr(record, "table_memory", None)
    if memory is not None:
        return memory
    rules0 = record.doc.effective_rules()
    spec0 = _LS.get_tile_spec(rules0)
    copies = {str(tile): int(spec0.copies.get(tile, 4)) for tile in spec0.tiles}
    turn_order = tuple(rules0.get("turn_order") or ("我", "下家", "对家", "上家"))
    setup = getattr(record.doc, "setup", None) or {}
    dealer = str(setup.get("dealer") or turn_order[0])

    def _lookup(first_t: float, box: Any, **kw: Any) -> Optional[dict[str, Any]]:
        return _LS.lookup_track_fix(record.video_path, first_t, box, record.learning_dir, **kw)

    def _meld_zone(box: Any) -> str:
        fw, fh = _LS._video_size_cached(record.video_path)
        return _LS.meld_zone_of_box(box, fw, fh)

    # lock_min_hits=3：新牌至少看 3 帧（跨帧票数）才锁定牌名，避免最早两帧的误判把牌名定死；
    # 配合密集采样（新牌出现后 +0.3s/+0.6s 补帧）与手牌 TileVoter，整体牌名 Top1 见 outputs/temporal_vote/。
    # 快速帧（只有检测牌名、没有分类复核）的票权重调低到 0.25：需要 6 帧快速票或 2 帧完整票
    # 才能锁定牌名，避免“检测模型把 西风 认成 南风”在追赶帧里被抢先锁定（动态回放实测）。
    # allow_stable_refresh=True：动态播放时首帧锁错、后续每帧都认对却被票池挡住的“锁死不改”，
    # 靠连续 refresh_frames 帧高置信一致证据刷新（静态语义/单测仍默认关，零回归）。
    # live_turn_recovery：动态播放 ~1s/帧时没有手牌/标记锚点，轮转链从第一张起全部待确认且永不恢复；
    # 开启后连续 3 张干净轮转弃牌即可自洽恢复（zone_source="turn_recovered"、zone_conf=0.75，低于强锚点），
    # 真实歧义/冲突/碰撞仍保持待确认。MAHJONG_LIVE_TURN_RECOVERY=0 一键回退 P0 语义。
    live_recovery = _LS._live_turn_recovery_enabled()
    live_tracking = _LS._live_tracking_enabled()
    # quality_weighting：按裁片质量（清晰度/亮度）加权投票，低质量帧只追踪不作牌名证据，
    # 连续帧同牌名打折（不把连续重复帧当独立证据）；MAHJONG_QUALITY_WEIGHTING=0 一键回退。
    quality_weighting = _LS.os.environ.get("MAHJONG_QUALITY_WEIGHTING", "1") != "0"
    record.live_turn_recovery = live_recovery
    record.live_tracking = live_tracking
    # occlude_after=4（仅动态链路）：0.9s 采样下连续漏检 2 帧（1.8s）就移出 rows() 偏激进——
    # 遮挡/部分遮挡的检测召回只有 83.6%，牌被手挡一下就从桌面行里消失、重现时易被当新牌。
    # 保留 4 帧（~3.6s）再转 OCCLUDED，配合遮挡重出现重绑（_rebind_occluded）减少身份切换。
    # Step 5B 接线（调度集成）：副露接棒 override 不被重排清掉 / 单张歧义降级传递（仅强锚点）/
    # 高置信稳定帧快速解除假碰撞。默认开，MAHJONG_LIVE_MELD_TURN=0、MAHJONG_LIVE_AMBIGUITY_PASS=0、
    # MAHJONG_LIVE_FLAG_RELEASE_HITS=0 分别一键回退；静态链路（live_tracking=False）全部保持旧语义。
    def _step5b_flag(name: str) -> bool:
        # 阶段 1：Step5B 开关统一走 capabilities.env_flag_live（与 table_memory 共用同一套解析语义）
        return _LS.env_flag_live(name)
    _rh = _LS.env_release_hits(default=3)
    _release_hits = (_rh if _rh is not None else 3) if live_tracking else 0
    cfg0 = _LS._record_runtime_config(record)
    _mem_lookup = _lookup if _LS._history_preload_enabled("MAHJONG_TRACK_FIX_MEMORY") else None
    memory = _LS.TableMemory(copies, turn_order=turn_order, start_player=dealer, memory_lookup=_mem_lookup,
                          meld_zone_lookup=_meld_zone, lock_min_hits=2, fast_weight=0.25,
                          allow_stable_refresh=True, quality_weighting=quality_weighting,
                          live_turn_recovery=live_recovery,
                          turn_recover_streak=2,
                          occlude_after=4 if live_tracking else 2,
                          live_meld_turn=live_tracking and _step5b_flag("MAHJONG_LIVE_MELD_TURN"),
                          live_ambiguity_pass=live_tracking and _step5b_flag("MAHJONG_LIVE_AMBIGUITY_PASS"),
                          live_flag_release_hits=_release_hits,
                          # Step 5B-R4：origin 强证据门槛收紧（0.72→0.80，实拍里 0.72 档的
                          # “看手从哪一侧伸进来”把 下家·1条 判成了 上家·发财）；弱证据降级
                          # 默认开：弱 origin 与轮转冲突时保留轮转猜测（待确认），不留空洪水。
                          origin_strong_conf=0.80 if live_tracking else 0.72,
                          origin_weak_mode=live_tracking and _step5b_flag("MAHJONG_ORIGIN_WEAK_MODE"),
                          # Step5B-R4：轮转恢复需强锚点（手牌/副露/用户确认）在先——p6_r4 实测
                          # 冷启动纯轮转恢复把错误相位转成确定（wrong_owner 0.36），宁缺毋滥。
                          live_recovery_require_anchor=live_tracking
                          and _step5b_flag("MAHJONG_LIVE_RECOVERY_REQUIRE_ANCHOR"),
                          # Step 5B-R5：轮转计数归属——每张新入河牌（含碰撞/待确认）消耗一个轮次
                          # 槽位，从源头消灭“碰撞打断链→相位跳变→出牌顺序不符逆时针轮转”。
                          live_rotation_counting=live_tracking
                          and _step5b_flag("MAHJONG_LIVE_ROTATION_COUNTING"),
                          live_tracking=live_tracking, assoc_margin=0.20 if live_tracking else 0.40,
                          # 动态牌名 95% 改造（R8）：输出当前检测框 + 允许 moved 轨迹稳定刷新 +
                          # 已锁定牌间歇分类复核（见 _auto_worker / pick_recheck_ids）。
                          row_box_mode="current" if _LS._row_box_current() else "settled",
                          refresh_moved=_LS._refresh_moved_enabled(),
                          strong_refresh=_LS._strong_refresh_enabled(),
                          # R8-P8 模块开关：归属（谁打的）独立于“动态识别+记牌”。
                          # 默认关（owner_enabled=False）→ 不跑轮转判定/重推，只认牌名、记牌、副露去重；
                          # HUD 顶部打开归属时再启用（POST owner_mode 会同步此开关并重推）。
                          # 阶段 1：权限硬顶——初级版（默认）无论 record.owner_enabled / 环境变量如何都恒为 False。
                          ownership=bool(cfg0.owner_toggle_allowed() and getattr(record, "owner_enabled", False)),
                          # handover_dist 默认保持原值 0.9（0.5 离线 A/B 双涨但 1x 线上 ABBA 4 轮未稳定优于基线，按纪律不改默认；
                          # 如需实验可设 MAHJONG_HANDOVER_DIST=0.5）。
                          handover_dist=float(str(_LS.os.environ.get("MAHJONG_HANDOVER_DIST", "0.9") or "0.9")),
                          gaze_guard=bool(cfg0.gaze_guard_enabled()))
    record.table_memory = memory
    return memory


def _sync_marks(record: "LiveSessionRecord") -> None:
    """标记变了（新增/删除/回放）之后：让牌桌记忆把标记绑到桌上对应的牌上，后面的轮转跟着对齐。"""
    memory = getattr(record, "table_memory", None)
    marks = _LS.table_marks(record)
    record.marks = marks
    if memory is None:
        return
    with _LS.contextlib.suppress(Exception):
        if memory.sync_marks(marks):
            _LS._sync_auto_from_memory(record)


def _sync_auto_from_memory(record: "LiveSessionRecord") -> None:
    """把手动纠正后的牌桌记忆同步回 record.auto_result，下一次轮询立即生效。"""
    memory = getattr(record, "table_memory", None)
    if memory is None:
        return
    with _LS.contextlib.suppress(Exception):
        rows = memory.rows()
        visible = [r for r in rows if not r.get("tentative") and r.get("tile") != "?"]
        by_zone: dict[str, list[str]] = {}
        for r in visible:
            by_zone.setdefault(str(r.get("zone") or _LS.UNKNOWN_ZONE), []).append(str(r.get("tile") or ""))
        with record.auto_lock:
            if isinstance(record.auto_result, dict):
                record.auto_result["table"] = visible
                record.auto_result["table_by_zone"] = by_zone
                record.auto_result["table_tracks"] = rows
                record.auto_result["auto_fixes"] = list(memory.fixes[-4:])
                record.auto_result["turn"] = memory.summary()
                record.auto_result["melds"] = [dict(m) for m in memory.melds[-6:]]
                record.auto_result["auto_ignore"] = bool(record.auto_ignore)


def _sync_track_events(
    record: "LiveSessionRecord",
    memory: Any,
    tracked: Sequence[dict[str, Any]],
    t: float,
    frame_w: int,
    frame_h: int,
    saved_keys: set[tuple],
    diag: Optional[dict[str, Any]] = None,
) -> int:
    """牌局事件层：把牌桌记忆里的已确认牌同步成“牌局事件”。

    - 一条物理轨迹最多绑定一条牌局事件（``recognition_events.id``）；绑定后位置变化、遮挡、
      碰撞都不再改写事件的牌名/归属/发生时间；
    - 碰撞 / 身份关联待确认的牌不自动生成事件；
    - 牌名未锁定不写事件（避免之后多帧改判时同一条轨迹写出两条事件）；
    - 已绑定事件完全不可变；新事件必须有本家手牌变化 / 可靠手来向 / 用户确认等动作证据，且归属可信。
    ``diag``（识别诊断，可选）：记录本次新建/补归属/跳过的事件及跳过原因。
    返回本次新绑定的事件数。
    """
    bound = 0
    # 学习库按“同视频 + 同牌 + 0.9 秒内”去重：两张不同轨迹可能被返回同一个事件 id。
    # 一条事件只能绑定一条物理轨迹，否则同一条牌局事件会被重复计入牌河/重复记牌。
    bound_ids: set[int] = set()
    with _LS.contextlib.suppress(Exception):
        for r in list(tracked) + list(memory.rows()):
            if r.get("event_id"):
                bound_ids.add(int(r["event_id"]))

    def _skip(row: Mapping[str, Any], reason: str) -> None:
        if diag is not None:
            diag.setdefault("skipped", []).append({
                "track_id": row.get("track_id"), "tile": str(row.get("tile") or ""),
                "zone": str(row.get("zone") or ""), "reason": reason, "t": round(float(t), 3),
            })

    for row in tracked:
        if row.get("tentative"):
            _skip(row, "tentative")
            continue
        if row.get("predeal"):
            _skip(row, "predeal")
            continue
        if row.get("meld"):
            _skip(row, "meld")
            continue
        if row.get("claimed"):
            _skip(row, "claimed")
            continue
        tile = str(row.get("tile") or "")
        if not tile or tile == "?":
            _skip(row, "tile_unknown")
            continue
        if not row.get("confirmed"):
            _skip(row, "not_confirmed")
            continue
        zone = str(row.get("zone") or "")
        player = zone if (zone in ("我", "下家", "对家", "上家") and not row.get("zone_uncertain")) else "?"
        witnessed = bool(row.get("ev_hand") or row.get("ev_origin") or row.get("user") or row.get("user_fixed"))
        trusted_owner = str(row.get("zone_source") or "") in ("hand", "origin", "user", "mark")
        ev_id = row.get("event_id")
        if ev_id:
            # 已绑定事件是不可变历史；自动帧无论静止、移动或重现都不能改牌名/归属/时间。
            if diag is not None:
                _skip(row, "already_bound")
            continue
        if row.get("marked"):
            _skip(row, "manual_marked")
            continue
        if not witnessed:
            _skip(row, "action_unverified")
            continue   # 静态确认/遮挡重现不是出牌事件
        if player == "?" or not trusted_owner:
            _skip(row, "owner_unverified")
            continue   # 不因轮转推断强行指定玩家
        if row.get("collision"):
            _skip(row, "collision")
            continue   # 碰撞 / 身份关联待确认：不自动生成牌局事件
        if row.get("pending_association"):
            _skip(row, "pending_association")
            continue
        if not (row.get("locked") or row.get("user")):
            _skip(row, "label_not_locked")
            continue   # 牌名还没锁定：先不写事件
        key = (round(float(row.get("first_t") or 0.0), 1), tile, player)
        if key in saved_keys:
            _skip(row, "already_saved")
            continue
        saved_ids = _LS.save_recognition_rows(
            record.video_path, [row], frame_size=(frame_w, frame_h),
            learning_dir=record.learning_dir,
        )
        if saved_ids:
            eid = int(saved_ids[0])
            saved_keys.add(key)
            if eid in bound_ids:
                # 学习库去重把这张（同牌、时间相近的）并返回了已绑定的事件 id：
                # 不把同一事件绑到第二条轨迹，否则就是“同一条牌局事件重复计数”。
                _skip(row, "event_id_already_bound")
                continue
            bound_ids.add(eid)
            memory.bind_event(int(row.get("track_id") or 0), eid, tile, player, t)
            row["event_id"] = eid
            row["event_frozen"] = True
            row["event_tile"] = tile
            row["event_zone"] = player
            bound += 1
            if diag is not None:
                diag.setdefault("created", []).append({
                    "event_id": eid, "track_id": row.get("track_id"),
                    "tile": tile, "player": player, "t": round(float(t), 3),
                    "owner_source": str(row.get("zone_source") or ""),
                })
        elif diag is not None:
            _skip(row, "save_failed")
    return bound


def _record_diag_frame(
    record: "LiveSessionRecord",
    memory: Any,
    res: dict[str, Any],
    tracked: Sequence[dict[str, Any]],
    t: float,
    frame_w: int,
    frame_h: int,
    events_diag: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """识别诊断：把这一帧的检测/分类/追踪/归属/事件中间结果写进 JSONL，并返回帧记录给 HUD。

    只在会话开启诊断且已创建记录器时调用；任何异常都由调用方吞掉，不影响识别结果。
    """
    recorder = getattr(record, "diag_recorder", None)
    if recorder is None:
        return None
    turn_summary: dict[str, Any] = {}
    with _LS.contextlib.suppress(Exception):
        s = memory.summary()
        turn_summary = {
            "last_player": s.get("last_player"),
            "next_player": s.get("next_player"),
            "turn_certain": s.get("turn_certain"),
            "conflict": s.get("conflict"),
            "collision": s.get("collision"),
            "moving": s.get("moving"),
            "pending_association": s.get("pending_association"),
            "owner_unknown": s.get("owner_unknown"),
            "pending_decision": s.get("pending_decision"),
            "deal_seen": s.get("deal_seen"),
            "events_bound": s.get("events_bound"),
        }
    extra = {
        "fast": bool(res.get("fast")),
        "n_dets": res.get("n_dets"),
        "hand_tiles": list(res.get("hand_tiles") or []),
        "hand_locked": bool(res.get("hand_locked")),
        "table_rejected": dict(res.get("table_rejected") or {}),
        "table_by_zone": dict(res.get("table_by_zone") or {}),
    }
    return recorder.log_frame(
        t, frame_w, frame_h, tracked,
        raw_dets=res.get("det_diag") or [],
        turn=turn_summary, events=events_diag or {}, extra=extra,
    )


def _dense_frames_tail(frames: Any) -> list:
    """取末尾“连续相邻间隔 <=0.45s”的密帧段（播放 ~1s 间隔中夹的追拍帧窗口）。"""
    items = list(frames or [])
    if len(items) < 2:
        return items
    tail = [items[-1]]
    for i in range(len(items) - 2, -1, -1):
        if float(items[i + 1][0]) - float(items[i][0]) <= 0.45:
            tail.insert(0, items[i])
        else:
            break
    return tail


def _pop_pending_origin(pending: list, box: Optional[Sequence[float]], t: float) -> Optional[dict]:
    """从追拍算好的待回填 origin 里按“时间 TTL + 框中心距离”取出最匹配的一条（取出即移除）。"""
    if not pending or not box:
        return None
    try:
        cx = (float(box[0]) + float(box[2])) / 2.0
        cy = (float(box[1]) + float(box[3])) / 2.0
        half = max(1.0, float(box[2]) - float(box[0])) * 0.6
    except (TypeError, ValueError):
        return None
    best, best_d = None, None
    for i, p in enumerate(pending):
        try:
            if float(t) - float(p.get("t") or 0.0) > _LS.PENDING_ORIGIN_TTL:
                continue
            pcx = (float(p["box"][0]) + float(p["box"][2])) / 2.0
            pcy = (float(p["box"][1]) + float(p["box"][3])) / 2.0
        except (KeyError, TypeError, ValueError):
            continue
        d = _LS.math.hypot(pcx - cx, pcy - cy)
        if d <= half and (best_d is None or d < best_d):
            best, best_d = i, d
    if best is None:
        return None
    return pending.pop(best)

# 回填 live_server globals（等效 re-export；机制与理由同 R5/R6/R7）。
_LS._ensure_table_memory = _ensure_table_memory
_LS._sync_auto_from_memory = _sync_auto_from_memory
_LS._sync_marks = _sync_marks
_LS._sync_track_events = _sync_track_events
_LS._record_diag_frame = _record_diag_frame
_LS._dense_frames_tail = _dense_frames_tail
_LS._pop_pending_origin = _pop_pending_origin
