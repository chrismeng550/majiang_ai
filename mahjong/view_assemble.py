# -*- coding: utf-8 -*-
"""智能眼镜视图装配子函数（从 glasses.build_glasses_view 按职责逐段抽离）。

所有函数体均逐字来源于原 build_glasses_view，仅显式传参并返回中间结果；
调用顺序与中间计算顺序由 ``mahjong.glasses.build_glasses_view`` 统一编排。
"""
from __future__ import annotations

import os
from typing import Any, Mapping, Optional, Sequence

from .events import PLAYERS, Event
from .rules import get_tile_spec
from .turn_order import order_check_from_view
from .view_format import (
    FINISHED, PHASE_LABELS, PLAYING, UNKNOWN_ZONE, UNOWNED_ZONE, WAITING,
    _hidden_inference_block,
)
from .view_counter import (
    compute_tile_counter, find_mark_issues, group_tile_counter,
    hainan_hand_facts, marks_before_deal, qiqihar_ting_checks,
)
from .view_rivers import (
    _latest_event_for_view, _turn_for_view, _turn_notes, build_rivers,
)


def assemble_auto_inputs(auto_result: Any, owner_enabled: bool) -> dict[str, Any]:
    auto = dict(auto_result or {}) if isinstance(auto_result, Mapping) else {}
    auto_available = bool(auto.get("ok"))
    auto_hand = [str(x) for x in (auto.get("hand_tiles") or [])] if auto_available else []
    auto_hand_rows = list(auto.get("hand") or []) if auto_available else []
    auto_table_all = [r for r in (auto.get("table") or []) if isinstance(r, Mapping)] if auto_available else []
    auto_melds = [dict(m) for m in (auto.get("melds") or []) if isinstance(m, Mapping)] if auto_available else []
    if not owner_enabled:
        # 归属功能关闭：副露只保留动作/牌名，不显示是哪一家的（否则“上家 碰 白板”仍会被当成自动归属）；
        # 桌面牌行也不带 zone/zone_source，避免 HUD 诊断/学习框继续显示“归属”。
        auto_melds = [
            {**m, "player": "", "from_player": "", "uncertain": False, "owner_hidden": True}
            for m in auto_melds
        ]
        # 用户自己纠正/标记过的牌保留他手动选的归属（那不是“自动归属”）；只剥离自动判定出来的 zone。
        auto_table_all = [
            ({**r, "owner_hidden": True} if (r.get("user_fixed") or r.get("user") or r.get("marked")
                                              or str(r.get("zone_source") or "") in ("user", "mark")) else
             {**r, "zone": "", "zone_source": "", "zone_uncertain": False,
              "owner_unknown": True, "owner_hidden": True})
            for r in auto_table_all
        ]
    # 被吃碰拿走的弃牌不再显示；副露牌（吃/碰/杠）保留在 table_tiles 里（带 meld=True），
    # 这样学习模式/桌面框仍能看到它们，但下面算牌河/待确认时会排除，不当成打出的牌。
    auto_table = [r for r in auto_table_all if not r.get("claimed")]
    # 牌河/记牌优先用牌桌记忆的“弃牌历史”（含被手挡住/离开画面的已确认牌），
    # 只有旧版/已保存的识别结果没有该字段时才退回当前可见桌面牌。
    auto_history = [r for r in (auto.get("table_history") or []) if isinstance(r, Mapping)] if auto_available else []
    # table_history 键存在但本帧为空时，严禁退回 auto_table（当前可见帧）：否则未归属列表会突然换源、
    # 顺序和最后一项全变，看起来像“死牌重认了一遍”。仅旧版/已保存结果没有该键时才退回 auto_table。
    # （MAHJONG_RIVER_SRC_NO_EMPTY_FALLBACK=0 可回退旧行为）
    _no_empty_fb = str(os.environ.get("MAHJONG_RIVER_SRC_NO_EMPTY_FALLBACK", "1") or "1").strip() != "0"
    if _no_empty_fb:
        auto_river_src = auto["table_history"] if auto.get("table_history") is not None else auto_table
    else:
        auto_river_src = auto_history if auto_history else auto_table
    turn = auto.get("turn") if isinstance(auto.get("turn"), Mapping) else {}
    region = auto.get("region") if isinstance(auto.get("region"), Mapping) else None
    hand_locked = bool(auto.get("hand_locked")) if auto_available else False
    return {"auto": auto, "auto_available": auto_available, "auto_hand": auto_hand, "auto_hand_rows": auto_hand_rows, "auto_table_all": auto_table_all, "auto_melds": auto_melds, "auto_table": auto_table, "auto_river_src": auto_river_src, "turn": turn, "region": region, "hand_locked": hand_locked}



def assemble_rivers_and_counter(events: Sequence[Event], auto: Mapping[str, Any], auto_river_src: Sequence[Mapping[str, Any]], auto_table_all: Sequence[Mapping[str, Any]], auto_melds: Sequence[Mapping[str, Any]], effective_own: Sequence[str], rules: Mapping[str, Any], doc: Any, owner_enabled: bool) -> dict[str, Any]:
    # 牌河与记牌 = 用户标记的出牌 + 自动识别并判定了归属的桌面牌。
    # 已被标记覆盖的桌面牌（``marked``）不重复计：标记和识别指的是同一张物理牌。
    # 开局阶段（``predeal``：还没识别到手牌时刚冒出来的检测）先不当牌。
    spec = get_tile_spec(rules)
    auto_unmarked = [
        r for r in auto_river_src
        if not r.get("meld") and not r.get("marked") and not r.get("predeal") and not r.get("claimed")
    ]
    extra_visible = [str(r.get("tile")) for r in auto_unmarked if str(r.get("tile") or "") in spec.copies]
    # 副露牌也是桌面上可见的牌，计入“未见牌”扣除（不是打出的牌，不进牌河）
    # R8-P13（C5 溯源 pool_over 白板+6）：旧实现按 meld["tiles"] 长度计（peng 恒 3 张），
    # 一个只有 2 个 track_ids 的疑似副露会虚增成 3 张；被吃碰拿走的弃牌（from_track_id）已从
    # 牌河/未归属排除，补回 1 张。这里按真实轨迹计可见张数 + 认领张数，虚增归零。
    _rows_lookup = auto.get("table_tracks") or auto_table_all
    _track_tile_by_id = {
        r.get("track_id"): str(r.get("tile") or "")
        for r in _rows_lookup if isinstance(r, Mapping) and r.get("track_id") is not None
    }
    for meld in auto_melds:
        _tids = [t for t in (meld.get("track_ids") or []) if t is not None]
        _from_id = meld.get("from_track_id")
        if not _tids and _from_id is None:
            for tile in (meld.get("tiles") or []):
                if str(tile) in spec.copies:
                    extra_visible.append(str(tile))
            continue
        _mtiles = [str(x) for x in (meld.get("tiles") or [])]
        for _i, _tid in enumerate(_tids):
            _t = _track_tile_by_id.get(_tid) or (_mtiles[_i] if _i < len(_mtiles) else str(meld.get("tile") or ""))
            if _t in spec.copies:
                extra_visible.append(_t)
        if _from_id is not None:
            _ct = str(meld.get("tile") or "")
            if _ct in spec.copies:
                extra_visible.append(_ct)
    rivers, pending = build_rivers(events, auto_unmarked)
    if not owner_enabled:
        # 归属功能关闭（默认）：不判断“谁打的”，所有自动识别的桌面牌统一放进“未归属”栏，
        # 不再生成待确认归属。用户标记（events）仍按玩家保留。
        if str(os.environ.get("MAHJONG_UNOWNED_SEQ_ORDER", "1") or "1").strip() != "0":
            # 未归属顺序：严格按 table_history（账本 seq）原顺序构建，死牌只追加尾部、不因 t 或
            # pending 的 seq=0 重排到最前。auto_unmarked 经 build_rivers 后原本就全部进入 rivers 或 pending。
            # 归属关闭时，被标记（mark_key）认领的自动轨迹既不会出现在各家 events 栏（下面已清空/不在未归属），
            # 也不能再从“未归属”里排除——否则会出现“画面有框、记牌少牌/丢牌”。只排除副露/认领/开局旧物。
            # （MAHJONG_UNOWNED_INCLUDE_MARKED=0 可回退旧的排除逻辑）
            _include_marked = str(os.environ.get("MAHJONG_UNOWNED_INCLUDE_MARKED", "1") or "1").strip() != "0"
            _src_unowned = (
                [r for r in auto_river_src if not r.get("meld") and not r.get("predeal") and not r.get("claimed")]
                if _include_marked else auto_unmarked
            )
            unowned = []
            for r in _src_unowned:
                tile = str(r.get("tile") or "")
                if not tile or tile == "?" or (r.get("tentative") and not r.get("confirmed")):
                    continue
                unowned.append({
                    "t": round(float(r.get("event_t") or r.get("first_t") or r.get("t") or 0.0), 3),
                    "tile": tile, "source": "auto", "action": "discard",
                    "seq": int(r.get("seq") or r.get("track_id") or 0),
                    "track_id": r.get("track_id"),
                })
            for _p in PLAYERS:
                _slot = rivers.get(_p)
                if _slot:
                    _slot["auto"] = []
                    _slot["ordered"] = [x for x in (_slot.get("ordered") or []) if x.get("source") != "auto"]
            rivers[UNOWNED_ZONE] = {"marked": [], "auto": [x["tile"] for x in unowned], "ordered": unowned}
            pending = []
        else:
            unowned = []
            for _p in PLAYERS:
                _slot = rivers.get(_p)
                if not _slot:
                    continue
                for _it in _slot.get("ordered") or []:
                    if _it.get("source") == "auto":
                        unowned.append(dict(_it))
                _slot["auto"] = []
                _slot["ordered"] = [x for x in (_slot.get("ordered") or []) if x.get("source") != "auto"]
            for _pd in pending:
                unowned.append({"t": _pd.get("t"), "tile": _pd.get("tile"), "source": "auto",
                                "action": "discard", "seq": 0})
            unowned.sort(key=lambda x: (float(x.get("t") or 0.0), int(x.get("seq") or 0)))
            rivers[UNOWNED_ZONE] = {"marked": [], "auto": [x["tile"] for x in unowned], "ordered": unowned}
            pending = []
    # 逆时针轮转顺序校验：牌河（标记 + 自动识别归属）按时间排成序列，检查连出/跳人/张数失衡
    _turn_order = tuple(str(x) for x in (rules.get("turn_order") or ("我", "下家", "对家", "上家")))
    _setup = getattr(doc, "setup", None) or {}
    order_check = order_check_from_view(
        events, auto_unmarked, turn_order=_turn_order, dealer=str(_setup.get("dealer") or ""),
    )
    if owner_enabled:
        auto_table_by_zone = {
            zone: rivers[zone]["marked"] + rivers[zone]["auto"]
            for zone in rivers if rivers[zone]["marked"] or rivers[zone]["auto"]
        }
        if pending:
            auto_table_by_zone[UNKNOWN_ZONE] = [p["tile"] for p in pending]
    else:
        auto_table_by_zone = {UNOWNED_ZONE: list(rivers[UNOWNED_ZONE]["auto"])} if rivers[UNOWNED_ZONE]["auto"] else {}
    if events or extra_visible:
        counter = compute_tile_counter(rules, events, effective_own, extra_visible)
        river_source = "marked" if events else "auto"
    else:
        counter = compute_tile_counter(rules, [], effective_own)
        river_source = "none"
    remaining = {row["tile"]: int(row["remaining"]) for row in counter}
    unseen_total = sum(remaining.values())
    mark_issues = find_mark_issues(doc.events)

    marked_rivers: dict[str, dict[str, Any]] = {}
    for _p in PLAYERS:
        marked_rivers[_p] = {"discards": [], "melds": []}
    for _e in events:
        slot = marked_rivers.setdefault(_e.player, {"discards": [], "melds": []})
        if _e.action == "discard":
            if _e.tile:
                slot["discards"].append(_e.tile)
        else:
            slot["melds"].append({
                "action": _e.action,
                "action_label": _e.action_label,
                "tile": _e.tile or "",
                "tiles": list(_e.tiles or []),
                "from_player": _e.from_player or "",
                "timestamp": round(float(_e.timestamp), 3),
            })
    marked_rivers = {
        p: v for p, v in marked_rivers.items() if v["discards"] or v["melds"]
    }
    return {"spec": spec, "auto_unmarked": auto_unmarked, "extra_visible": extra_visible, "rivers": rivers, "pending": pending, "order_check": order_check, "auto_table_by_zone": auto_table_by_zone, "counter": counter, "river_source": river_source, "remaining": remaining, "unseen_total": unseen_total, "mark_issues": mark_issues, "marked_rivers": marked_rivers}



def assemble_hand_and_state(analysis: Mapping[str, Any], events: Sequence[Event], auto_table: Sequence[Mapping[str, Any]], effective_own: Sequence[str], manual_hand: Sequence[str], rules: Mapping[str, Any], meta: Mapping[str, Any], mark_issues: Sequence[Mapping[str, Any]], remaining: Mapping[str, int], analyze_hand: Any) -> dict[str, Any]:
    state = analysis.get("state") or {}
    records = [dict(r) for r in (analysis.get("records") or []) if isinstance(r, Mapping)]
    # 标记里不符合规则的那几条，在记录行上标出来（HUD 画红框）
    for iss in mark_issues:
        for r in records:
            if (
                r.get("player") == iss["player"] and str(r.get("tile") or "") == iss["tile"]
                and abs(float(r.get("timestamp") or 0.0) - float(iss["t"])) < 0.01
            ):
                r["issue"] = iss["type"]
                r["issue_text"] = iss["text"]
    observer = str(state.get("observer") or PLAYERS[0])
    players = list(state.get("players") or [])
    if not records and not effective_own and not auto_table and not events:
        phase = WAITING
    elif state.get("status") == "finished":
        phase = FINISHED
    else:
        phase = PLAYING

    my_melds: list[Mapping[str, Any]] = []
    for p in players:
        if p.get("name") == observer:
            my_melds = list(p.get("melds") or [])
            break

    rule_meta = dict(meta.get("rule") or {})
    rule_id = str(rule_meta.get("id") or "")
    if effective_own and rule_id == "qiqihar_mahjong":
        checks = qiqihar_ting_checks(effective_own, my_melds, rules)
    elif effective_own:
        checks = hainan_hand_facts(effective_own)
    else:
        checks = []

    hand_analysis = analyze_hand(effective_own, remaining, rules) if effective_own else {
        "available": False, "hand_count": 0, "note": "尚未识别到本家手牌。"
    }
    hidden_inference = _hidden_inference_block(remaining)
    return {"state": state, "records": records, "observer": observer, "players": players, "phase": phase, "my_melds": my_melds, "rule_meta": rule_meta, "checks": checks, "hand_analysis": hand_analysis, "hidden_inference": hidden_inference}



def assemble_notes(phase: str, auto: Mapping[str, Any], auto_available: bool, auto_melds: Sequence[Mapping[str, Any]], auto_table: Sequence[Mapping[str, Any]], effective_own: Sequence[str], manual_hand: Sequence[str], rivers: Mapping[str, Any], pending: Sequence[Mapping[str, Any]], order_check: Mapping[str, Any], remaining: Mapping[str, int], unseen_total: int, mark_issues: Sequence[Mapping[str, Any]], records: list[dict[str, Any]], state: Mapping[str, Any], players: Sequence[Mapping[str, Any]], observer: str, hand_locked: bool, region: Any, turn: Mapping[str, Any], events: Sequence[Event], meta: Mapping[str, Any], owner_enabled: bool, hand_analysis: Mapping[str, Any]) -> list[str]:
    notes: list[str] = []
    if phase == WAITING:
        notes.append("等待识别：当前时间点还没有识别到本家手牌或桌面牌。")
        if auto.get("warming"):
            notes.append("自动识别模型正在预热（首次加载约需 8~15 秒），请稍候或点播放。")
        elif auto.get("status") == "unavailable":
            notes.append("自动识别模型不可用（models/ 下缺少 ONNX 模型文件）；可在【录入】中手动录入。")
        elif auto.get("status") == "error":
            notes.append("自动识别线程出错：" + str(auto.get("error") or "未知错误") + "；可刷新页面重试或在【录入】中手动录入。")
        elif auto.get("t") is not None:
            n_dets = int(auto.get("n_dets") or 0)
            notes.append(
                f"已自动识别 t={float(auto.get('t')):.1f}s 的画面（检测到 {n_dets} 个候选框），"
                "但未识别到可用的本家手牌或桌面牌：可能画面里牌还扣着/未发完、被手遮挡、角度偏或模型漏检；"
                "识别线程会随画面变化自动重试，也可用【录入】手动修正。"
            )
        elif auto.get("last_t") is not None:
            notes.append(
                f"最近一次识别结果对应 t={float(auto.get('last_t')):.1f}s，与当前画面差距较大（可能识别线程正在追赶或刚拖动进度）。"
                "播放时识别会跳帧追赶，暂停 1~2 秒会自动补一次完整识别。"
            )
        else:
            notes.append("自动识别线程正在处理当前画面；被手遮挡或角度过大的牌可能暂时识别不到。")
    else:
        if auto_available:
            conf = float(auto.get("hand_conf") or 0.0)
            hand_from = auto.get("hand_from_t")
            extra = f"（沿用 t={float(hand_from):.1f}s 的较完整识别）" if hand_from is not None else ""
            n_discards = sum(len(v["marked"]) + len(v["auto"]) for v in rivers.values())
            zone_counts = "、".join(
                f"{z} {len(rivers[z]['marked']) + len(rivers[z]['auto'])} 张"
                for z in PLAYERS if rivers.get(z) and (rivers[z]["marked"] or rivers[z]["auto"])
            ) or "无"
            if pending:
                zone_counts += f"、{UNKNOWN_ZONE} {len(pending)} 张"
            source_label = "已保存识别结果" if auto.get("saved") else "自动识别（ONNX）"
            notes.append(
                f"{source_label}：本家手牌 {len(effective_own)} 张（平均置信度 {conf:.2f}）{extra}；"
                f"牌河 {n_discards} 张（{zone_counts}）；未见牌 {unseen_total} 张。"
            )
            if auto.get("saved"):
                notes.append(
                    f"当前时段回放本视频已保存的识别记录（{int(auto.get('saved_count') or 0)} 条，归属未知 "
                    f"{int(auto.get('saved_unknown') or 0)} 条）；其余时段仍实时识别并继续保存。"
                    "可点顶部“恢复实时识别”，或在【录入 / 纠错】里关闭“使用已保存的识别结果”立即恢复实时。"
                )
                if auto.get("hand_from_realtime"):
                    notes.append("当前时段没有保存的手牌快照，手牌沿用实时识别结果。")
            elif auto.get("saved_mode_enabled"):
                notes.append(
                    "已开启“使用已保存的识别结果”：当前时段附近没有保存记录，正在实时识别并继续保存。"
                )
            if hand_locked:
                lock_t = auto.get("hand_lock_t") or hand_from
                notes.append(
                    f"本家手牌已锁定（t={float(lock_t or 0.0):.1f}s，{len(effective_own)} 张）："
                    "清晰时认准一次后不再逐帧重认，之后按出牌/摸牌/吃碰杠事件更新。"
                )
            if region and region.get("locked"):
                how = {"auto": "按牌墙自动", "manual": "人工标定", "fallback": "整帧兜底"}.get(
                    str(region.get("method") or ""), str(region.get("method") or "")
                )
                notes.append(
                    f"区域已锁定（{how}，按视频保存）：上=对家、左=上家、右=下家、下=我；"
                    "镜头移动时跟随，大范围转动自动重锁。牌落在中间区域分不出是谁打的，归属看“谁的手伸进来”。"
                )
            if auto_melds:
                meld_txt = "；".join(
                    (f"{m.get('player') or '?'} " if owner_enabled else "")
                    + f"{m.get('action')} {' '.join(str(x) for x in (m.get('tiles') or []))}"
                    + ("（待确认）" if (owner_enabled and m.get("uncertain")) else "")
                    for m in auto_melds[-4:]
                )
                notes.append(
                    f"识别到副露（不算打出的牌）{'（归属已关，只显示动作和牌名）' if not owner_enabled else ''}：{meld_txt}。"
                )
            legacy = auto.get("legacy_learning") if isinstance(auto.get("legacy_learning"), Mapping) else {}
            legacy_n = int(legacy.get("corrections") or 0) + int(legacy.get("marks") or 0)
            if legacy_n:
                notes.append(
                    f"检测到旧版学习数据 {legacy_n} 条（旧版纠正/忽略/标记）：已停用、不再自动套用，"
                    "避免旧错误指挥当前识别；可在【录入 / 纠错】里清理旧版数据。"
                )
            stale_s = float(auto.get("stale_s") or 0.0)
            if stale_s >= 1.5:
                notes.append(
                    f"识别结果对应 t={float(auto.get('t') or 0.0):.1f}s，比当前画面滞后约 {stale_s:.1f} 秒"
                    "（播放时识别线程正在追赶，暂停后会自动补一次完整识别）。"
                )
            corr_n = int(auto.get("user_corrections") or 0)
            learned_n = int(auto.get("learned_applied") or 0)
            ltotal = int(auto.get("learning_total") or 0)
            annot_learned = int(auto.get("learned_annotation") or 0)
            annot_total = int(auto.get("annotations_total") or 0)
            if corr_n or learned_n or ltotal or annot_total:
                parts: list[str] = []
                if corr_n:
                    parts.append(f"用户纠正记忆 {corr_n} 处")
                if learned_n:
                    parts.append(f"纠正样本自动纠正 {learned_n} 处")
                if annot_learned:
                    parts.append(f"按你教过的样本复核 {annot_learned} 张")
                if ltotal:
                    parts.append(f"本视频学习库已记住 {ltotal} 条纠正")
                if annot_total:
                    parts.append(f"你已手动教 {annot_total} 张")
                notes.append("自我纠正学习：" + "、".join(parts) + "。")
            if events:
                notes.append(
                    "牌河与记牌 = 你标记的牌 + 自动识别并按轮转判定归属的牌（同一张牌只算一次）。"
                    "改了某张牌是谁打的（或删了标记），后面的牌会按顺序自动重排，不用逐张改。"
                )
                for p in players:
                    if p.get("is_observer") or int(p.get("discard_count") or 0) <= 0:
                        continue
                    danger = "、".join(p.get("danger_tiles") or []) or "暂无"
                    tags = "、".join(p.get("tags") or []) or "暂无标签"
                    notes.append(
                        f"{p.get('name')}（按记牌推演）：已出 {p.get('discard_count', 0)} 张；{tags}；"
                        f"听牌风险 {p.get('tenpai_hint', '—')}；危险牌 {danger}。"
                    )
            if owner_enabled:
                notes.append(
                    "自动识别基于本地视觉模型：本家手牌较可靠，桌面牌被手遮挡/倾斜/过小时会漏检。"
                    "桌面牌是谁打的不看画面位置，按轮转规则判定（庄家先出、逆时针，吃碰后从吃碰的人继续）；"
                    "拿不准的标“待确认”。"
                )
                notes.extend(_turn_notes(turn, pending))
            else:
                notes.append(
                    "自动识别基于本地视觉模型：本家手牌较可靠，桌面牌被手遮挡/倾斜/过小时会漏检。"
                    "归属显示已关闭（默认）：桌面打出的牌只识别牌名，不判断是谁打的，统一显示在“未归属”栏；"
                    "需要判断归属时点右上角/顶部的“归属：关”手动开启。"
                )
            if owner_enabled and order_check.get("checked") and not order_check.get("ok"):
                notes.append(
                    "⚠ 出牌顺序校验未通过：" + str(order_check.get("summary") or "")
                    + "。按规则庄家先出、逆时针轮转，没人吃碰杠时各家已出张数最多差 1 张；"
                    "请点“待确认”核对归属，或到【录入 / 纠错】改正记错的那张。"
                )
            rejected = auto.get("table_rejected") if isinstance(auto.get("table_rejected"), Mapping) else {}
            rej_total = sum(int(v or 0) for v in rejected.values())
            if rej_total:
                rej_parts = "、".join(
                    f"{label} {int(rejected.get(key) or 0)}"
                    for key, label in (("oversize", "过大"), ("back", "牌背"), ("face", "非牌面"), ("hand", "手牌区"))
                    if int(rejected.get(key) or 0)
                )
                notes.append(f"非牌面过滤：这一帧拦掉 {rej_total} 个不是牌的检测（{rej_parts}），不进牌桌。")
            n_ignored = int(turn.get("auto_ignored") or 0)
            if auto.get("auto_ignore", True) and n_ignored:
                notes.append(
                    f"自动忽略：最近有 {n_ignored} 处检测长得像你以前忽略过的东西（筹码、牌背之类），已直接忽略；"
                    "如果误伤了真牌，可在【录入 / 纠错】里关闭“自动忽略”。"
                )
            n_predeal = int(turn.get("predeal") or 0)
            if n_predeal and not turn.get("hand_seen"):
                notes.append(
                    f"开局阶段（还没识别到本家手牌，= 还没发牌）：桌面上的 {n_predeal} 处检测先不记牌"
                    "（筹码、骰子盘常被误认成牌），识别到手牌后才开始按轮转自动记牌。"
                )
            elif n_predeal:
                notes.append(
                    f"开局时就在桌上的 {n_predeal} 处东西（筹码、骰子盘之类）不算牌，也不会记到任何人头上。"
                )
            early_marks = marks_before_deal(events, turn, float(meta.get("start_time") or 0.0))
            if early_marks:
                notes.append(
                    f"有 {len(early_marks)} 条出牌标记记在发牌之前（最早 t={float(early_marks[0].timestamp):.1f}s）："
                    "发牌前不可能有人出牌，多半是旧版本自动归属出错时记下的。"
                    "到【录入 / 纠错】里点“清空全部标记”（改名/忽略的纠正不受影响）。"
                )
            n_hidden = int(turn.get("hidden_restored") or 0)
            if n_hidden:
                notes.append(
                    f"已按你以前点过的“忽略”自动忽略 {n_hidden} 处误检（筹码、骰子盘之类），不用再点；"
                    "如果误伤了真牌，到【录入 / 纠错】的“已保存的纠正记录”里撤销对应的“忽略误检”。"
                )
            for fx in list(auto.get("auto_fixes") or [])[-2:]:
                if isinstance(fx, dict) and fx.get("to"):
                    notes.append(
                        f"自动纠正：{fx.get('from') or '?'}→{fx.get('to')}（{fx.get('reason') or '规则校验'}）"
                    )
        else:
            notes.append(
                f"已记录公开动作 {len(records)} 条；未见牌 {unseen_total} 张；当前轮到 {state.get('current_player', '?')}。"
            )
            if not manual_hand:
                notes.append("尚未录入本家手牌：在【录入】中填写本家手牌后可看到规则校验与手牌事实。")
            for p in players:
                if p.get("is_observer"):
                    continue
                tags = "、".join(p.get("tags") or []) or "暂无标签"
                danger = "、".join(p.get("danger_tiles") or []) or "暂无"
                notes.append(
                    f"{p.get('name')}：已出 {p.get('discard_count', 0)} 张；{tags}；"
                    f"听牌风险提示 {p.get('tenpai_hint', '—')}；危险牌提示 {danger}。"
                )
        if hand_analysis.get("available"):
            if hand_analysis.get("recommendations"):
                rec = hand_analysis["recommendations"][0]
                notes.append(
                    f"手牌分析（通用牌型）：推荐打 {rec['discard']} → {rec['shanten_label']}，"
                    f"进张 {rec['waits_total']} 张（未计番种/听牌准入）。"
                )
            else:
                notes.append(
                    f"手牌分析（通用牌型）：{hand_analysis.get('shanten_label')}，"
                    f"进张 {hand_analysis.get('waits_total', 0)} 张（未计番种/听牌准入）。"
                )
        else:
            notes.append(f"手牌分析：{hand_analysis.get('note')}")
        notes.append("暗牌推断为均匀先验基线（未结合出牌行为），仅作概率参考；胡牌/番种/听牌判定引擎尚未接入。")

    if mark_issues:
        dup_n = sum(1 for i in mark_issues if i["type"] == "duplicate")
        turn_n = len(mark_issues) - dup_n
        issue_parts = []
        if dup_n:
            issue_parts.append(f"{dup_n} 条重复标记")
        if turn_n:
            issue_parts.append(f"{turn_n} 处同一个人连出两张")
        notes.append(
            "⚠ 已标记的牌不符合规则：" + "、".join(issue_parts)
            + "。到【录入 / 纠错】里删掉记错的那条（重复的可一键删除），牌河和记牌会跟着改正。"
        )
    return notes



def assemble_opponents(river_source: str, players: Sequence[Mapping[str, Any]], observer: str, rivers: Mapping[str, Any], hidden_inference: Mapping[str, Any]) -> list[dict[str, Any]]:
    # 对手信息：牌河（标记 + 自动识别）各出了什么；听牌风险/危险牌来自按标记的推演（有标记才有）
    if river_source in ("marked", "auto"):
        info_by_name = {str(p.get("name") or ""): p for p in players}
        opponents = []
        for zone in (p for p in PLAYERS if p != observer):
            riv = rivers.get(zone) or {"marked": [], "auto": []}
            tiles = riv["marked"] + riv["auto"]
            info = info_by_name.get(zone) or {}
            opp_inf = hidden_inference["by_player"].get(zone) or {}
            opponents.append({
                "name": zone,
                "discard_count": len(tiles),
                "marked_count": len(riv["marked"]),
                "auto_count": len(riv["auto"]),
                "hand_count": int(info.get("hand_count") or 13),
                "visible_tiles": tiles,
                "last_discard": tiles[-1] if tiles else None,
                "danger_tiles": list(info.get("danger_tiles") or []),
                "tenpai_hint": info.get("tenpai_hint") or "—",
                "tags": list(info.get("tags") or []),
                "hidden_top": list(opp_inf.get("top") or [])[:4],
                "inferred": bool(info),
            })
    else:
        opponents = [
            {
                "name": p.get("name"),
                "discard_count": p.get("discard_count", 0),
                "hand_count": p.get("hand_count", 0),
                "visible_tiles": [],
                "last_discard": (p.get("last_discard") or {}).get("tile") if p.get("last_discard") else None,
                "danger_tiles": list(p.get("danger_tiles") or []),
                "tenpai_hint": p.get("tenpai_hint"),
                "tags": list(p.get("tags") or []),
                "hidden_top": [],
            }
            for p in players
            if not p.get("is_observer")
            and (int(p.get("discard_count") or 0) > 0 or p.get("melds"))
        ]
    return opponents



def assemble_view_result(meta: Mapping[str, Any], t: float, phase: str, auto: Mapping[str, Any], auto_available: bool, auto_table: Sequence[Mapping[str, Any]], auto_melds: Sequence[Mapping[str, Any]], auto_hand_rows: Sequence[Mapping[str, Any]], hand_source: str, hand_locked: bool, region: Any, state: Mapping[str, Any], records: list[dict[str, Any]], river_source: str, marked_rivers: Mapping[str, Any], counter: Sequence[Mapping[str, Any]], effective_own: Sequence[str], checks: Sequence[Mapping[str, Any]], hand_analysis: Mapping[str, Any], hidden_inference: Mapping[str, Any], auto_table_by_zone: Mapping[str, Any], turn: Mapping[str, Any], order_check: Mapping[str, Any], opponents: Sequence[Mapping[str, Any]], notes: Sequence[str], analysis: Mapping[str, Any], owner_enabled: bool, rule_meta: Mapping[str, Any], mark_issues: Sequence[Mapping[str, Any]], observer: str, pending: Sequence[Mapping[str, Any]], rivers: Mapping[str, Any], unseen_total: int) -> dict[str, Any]:
    return {
        "session_id": meta.get("session_id"),
        "video_name": meta.get("video_name"),
        "start_time": meta.get("start_time"),
        "end_time": meta.get("end_time"),
        "time": round(float(t), 3),
        "mode": meta.get("mode"),
        "is_simulated": False,
        "rule": rule_meta,
        "phase": phase,
        "phase_label": PHASE_LABELS.get(phase, phase),
        "recognition": {
            "auto": bool(auto_available),
            "warming": bool(auto.get("warming")),
            "status": auto.get("status") or ("running" if auto_available else "idle"),
            "auto_t": auto.get("t"),
            "last_t": auto.get("last_t"),
            "n_dets": auto.get("n_dets"),
            "frame_w": auto.get("frame_w"),
            "frame_h": auto.get("frame_h"),
            "stale_s": float(auto.get("stale_s") or 0.0),
            "fresh": bool(auto.get("fresh", True)),
            "fast": bool(auto.get("fast")),
            "user_corrections": int(auto.get("user_corrections") or 0),
            "learned": int(auto.get("learned_applied") or 0),
            "learning_total": int(auto.get("learning_total") or 0),
            "learning_samples": int(auto.get("learning_samples") or 0),
            "hand_source": hand_source,
            "hand_conf": float(auto.get("hand_conf") or 0.0) if auto_available else 0.0,
            "hand_lock_t": auto.get("hand_lock_t"),
            "saved": bool(auto.get("saved")),
            "saved_count": int(auto.get("saved_count") or 0),
            "hand_locked": hand_locked,
            "region_locked": bool(region and region.get("locked")),
            "label": (
                "已保存识别结果 · 该时段回放"
                if auto.get("saved")
                else "自动识别 · 本地 ONNX 视觉模型（本家手牌 + 桌面可见牌）"
                if auto_available
                else "自动识别准备中 / 未识别到牌面"
                if auto.get("warming") or auto.get("status") == "running"
                else "未接入自动识牌（手动录入同步）"
            ),
        },
        "state": {
            "status": state.get("status"),
            "current_player": state.get("current_player"),
            "observer": observer,
            "wall_remaining": None if phase == WAITING else (None if auto_available else state.get("wall_remaining")),
            "unseen_total": unseen_total,
            "discard_count": (
                sum(len(v["marked"]) + len(v["auto"]) for v in rivers.values())
                if river_source in ("marked", "auto")
                else state.get("discard_count", 0)
            ),
            "conservation_ok": state.get("conservation_ok", True),
        },
        "records": records,
        "river_source": river_source,
        "marked_rivers": marked_rivers,
        "latest_event": _latest_event_for_view(analysis.get("latest_event"), owner_enabled),
        "tile_counter": counter,
        "tile_groups": group_tile_counter(counter),
        "own_hand": effective_own,
        "own_hand_rows": auto_hand_rows if hand_source == "auto" else [],
        "checks": checks,
        "hand_analysis": hand_analysis,
        "hidden_inference": hidden_inference,
        "table_tiles": auto_table if auto_available else [],
        "table_by_zone": auto_table_by_zone,
        # 自动识别到的副露（吃/碰/杠）：不算打出的牌
        "melds": auto_melds,
        # 区域锁定摘要（上=对家、左=上家、右=下家、下=我）与手牌锁定状态
        "region": dict(region) if region else None,
        "own_hand_locked": hand_locked,
        "saved_mode": bool(auto.get("saved")),
        "saved_summary": dict(auto.get("saved_summary") or {}),
        "legacy_learning": dict(auto.get("legacy_learning") or {}),
        # 牌河（各玩家已出的牌）= marked（用户标记）+ auto（自动识别并按轮转判定归属）
        "rivers": rivers,
        # 归属拿不准、等用户点一下是谁打的牌（归属功能关闭时恒为空）
        "pending": pending,
        # 归属（谁打的）功能开关：默认关，可在 HUD 顶部手动开启
        "owner_enabled": bool(owner_enabled),
        # 牌桌记忆的轮转状态：next_player / last_player / last_placed / chain_broken …
        # 归属关闭时不向界面暴露“谁打的/待确认”语义，只保留时间/手牌状态等字段
        "turn": _turn_for_view(turn, owner_enabled),
        # 逆时针轮转顺序校验（连出两张 / 跳过某家 / 各家张数相差超过 1 张）
        "order_check": order_check,
        "auto_ignore": bool(auto.get("auto_ignore", True)),
        "table_rejected": dict(auto.get("table_rejected") or {}) if isinstance(auto.get("table_rejected"), Mapping) else {},
        "mark_issues": mark_issues,
        "opponents": opponents,
        "notes": notes,
    }



