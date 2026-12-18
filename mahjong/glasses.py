# -*- coding: utf-8 -*-
"""智能眼镜模拟的核心逻辑：玩法选择、真实事件同步、记牌器与规则校验。

设计原则
--------
1. **先选玩法，再做分析**：玩法信息、牌池、规则校验全部来自规则数据库
   ``data/rules/mahjong_rules.db``（海南麻将 136 张 / 齐齐哈尔麻将 112 张等）。
2. **不编造牌面**：智能眼镜模拟使用 ``SYNC_MODE``，只展示人工录入或已标注的真实
   事件；没有事件时显示“等待开局 / 未识别到牌面”，绝不生成模拟手牌与出牌。
3. **记牌器是确定性的**：按当前玩法的牌池（每种牌的张数）减去已见牌
   （本家手牌 + 已记录的弃牌/副露/花牌），得到每张牌的剩余张数。
4. 规则校验目前只做静态检查（如齐齐哈尔麻将的听牌准入条件），完整的胡牌/番种/
   听牌判定仍待独立规则引擎实现，界面会明确标注“未接入自动识牌 / 未接入规则引擎”。
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from . import rule_db
from .events import PLAYERS, Event
from .rules import get_tile_spec
from .tiles import parse_tiles, tile_rank, tile_suit

WAITING = "waiting"
PLAYING = "playing"
FINISHED = "finished"

PHASE_LABELS = {
    WAITING: "等待开局",
    PLAYING: "行牌中",
    FINISHED: "牌局结束",
}

GROUP_ORDER = ("万", "筒", "条", "字", "花")

VISIBLE_ACTIONS = (
    "discard", "chi", "peng", "ming_gang", "an_gang", "bu_gang", "gang",
    "flower", "hu", "zimo", "dianpao",
)


# ---------------------------------------------------------------------------
# 玩法（规则集）
# ---------------------------------------------------------------------------

def list_ruleset_options(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """返回规则库中全部可选玩法（用于首页卡片），按规则集 id 排序。"""
    db = Path(db_path) if db_path else rule_db.DEFAULT_DB_PATH
    if not db.exists():
        return []
    options: list[dict[str, Any]] = []
    for rs in rule_db.list_rule_sets(db):
        rid = str(rs["id"])
        try:
            cfg = rule_db.export_runtime_config(db_path=db, rule_set_id=rid)
        except Exception:
            continue
        spec = get_tile_spec(cfg)
        st = rule_db.stats(db, rule_set_id=rid)
        fans = rule_db.list_fan_types(db_path=db, rule_set_id=rid)
        core_fans = [f["name"] for f in fans if f.get("scope") == "core"][:8]
        options.append({
            "id": rid,
            "name": str(rs.get("name") or rid),
            "short_name": str(rs.get("name") or rid).split("（")[0],
            "region": str(rs.get("region") or ""),
            "family": str(rs.get("family") or ""),
            "tile_set": spec.set_id,
            "tile_count": spec.total,
            "tile_kinds": len(spec.tiles),
            "status": rs.get("status"),
            "status_label": str(rs.get("status_label") or ""),
            "summary": str(rs.get("summary") or ""),
            "rule_items": st["rule_items"],
            "fan_types": st["fan_types"],
            "open_questions": st["open_questions"],
            "core_fans": core_fans,
            "config": cfg,
        })
    return options


def load_ruleset_config(
    rule_set_id: Optional[str] = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """按玩法 id 导出运行配置（不传 id 时使用规则库当前选中的玩法）。"""
    db = Path(db_path) if db_path else rule_db.DEFAULT_DB_PATH
    return rule_db.export_runtime_config(db_path=db, rule_set_id=rule_set_id)


def ruleset_meta(rules: Mapping[str, Any], rule_set_id: Optional[str] = None,
                 rule_name: Optional[str] = None) -> dict[str, Any]:
    """从运行配置中提取界面展示所需的玩法元信息。"""
    spec = get_tile_spec(rules)
    return {
        "id": rule_set_id or str(rules.get("rule_id") or ""),
        "name": rule_name or str(rules.get("name") or ""),
        "tile_set": spec.set_id,
        "tile_count": spec.total,
        "tile_kinds": len(spec.tiles),
        "tiles": list(spec.tiles),
    }


# ---------------------------------------------------------------------------
# 记牌器
# ---------------------------------------------------------------------------

def visible_events_up_to(doc: Any, t: float) -> list[Event]:
    """返回时间点 t 之前（含）已确认的事件，按时间/序号排序。"""
    limit = float(t) + 1e-9
    events = [
        e for e in doc.events
        if e.confirmed and float(e.timestamp) <= limit
    ]
    return sorted(events, key=lambda e: (float(e.timestamp), e.seq or 0))


def _suit_group(tile: str) -> str:
    suit = tile_suit(tile)
    if suit in ("万", "筒", "条"):
        return suit
    if suit == "花":
        return "花"
    return "字"


def compute_tile_counter(
    rules: Mapping[str, Any],
    events: Sequence[Event],
    own_hand: Sequence[str] = (),
    extra_visible: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """按规则牌池计算每张牌的已见张数与剩余张数（记牌器）。

    已见牌 = 本家手牌 + 额外可见牌（自动识别的桌面牌）+ 已确认的公开事件
    （出牌 1 张、副露/杠取完整 tiles、花牌 1 张）。摸牌、胡牌事件不计入已见，
    避免与本家手牌/弃牌重复计数。
    """
    spec = get_tile_spec(rules)
    seen: Counter[str] = Counter()
    for tile in list(own_hand or ()) + list(extra_visible or ()):
        if tile not in spec.copies:
            raise ValueError(f"牌 {tile} 不在当前玩法牌池 {spec.set_id} 中")
        seen[tile] += 1
    for event in events:
        if not event.confirmed:
            continue
        action = event.action
        if action in ("draw", "zimo", "hu", "dianpao", "pass", "unknown"):
            continue
        if action == "discard" or action == "flower":
            if event.tile:
                seen[event.tile] += 1
            continue
        if action in ("chi", "peng", "ming_gang", "an_gang", "bu_gang", "gang"):
            for tile in event.tiles:
                seen[tile] += 1
    rows: list[dict[str, Any]] = []
    for tile in spec.tiles:
        total = int(spec.copies[tile])
        used = min(int(seen.get(tile, 0)), total)
        rows.append({
            "tile": tile,
            "group": _suit_group(tile),
            "total": total,
            "seen": used,
            "remaining": total - used,
            "is_flower": tile in spec.flowers,
        })
    return rows


def group_tile_counter(counter: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """把记牌器按 万/筒/条/字/花 分组，保持牌序。"""
    grouped: dict[str, list[Mapping[str, Any]]] = {key: [] for key in GROUP_ORDER}
    for row in counter:
        grouped.setdefault(str(row["group"]), []).append(row)
    return [
        {"group": key, "tiles": list(grouped.get(key, []))}
        for key in GROUP_ORDER
        if grouped.get(key)
    ]


# ---------------------------------------------------------------------------
# 手牌静态检查（规则相关）
# ---------------------------------------------------------------------------

def _hand_counts(tiles: Sequence[str]) -> Counter[str]:
    return Counter(tiles)


def hainan_hand_facts(hand: Sequence[str]) -> list[dict[str, Any]]:
    """海南麻将：只给出可从手牌直接确定的事实（不做听牌/番种结论）。"""
    if not hand:
        return []
    counts = _hand_counts(hand)
    pairs = sum(1 for c in counts.values() if c == 2)
    triplets = sum(1 for c in counts.values() if c == 3)
    quads = sum(1 for c in counts.values() if c >= 4)
    honors = sum(1 for t in hand if tile_suit(t) in ("风", "箭"))
    yaojiu = sum(1 for t in hand if tile_rank(t) in (1, 9))
    return [
        {"name": "手牌张数", "ok": None, "detail": f"{len(hand)} 张"},
        {"name": "对子 / 刻子 / 四张", "ok": None,
         "detail": f"对子 {pairs} 组、刻子 {triplets} 组、四张 {quads} 组"},
        {"name": "字牌 / 幺九", "ok": None, "detail": f"字牌 {honors} 张、幺九 {yaojiu} 张"},
        {"name": "胡牌前提", "ok": None,
         "detail": "有番才能胡；番种判定与听牌枚举尚未接入，当前只显示牌张事实。"},
    ]


def qiqihar_ting_checks(
    hand: Sequence[str],
    melds: Sequence[Mapping[str, Any]] = (),
    rules: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    """齐齐哈尔麻将：按规则库默认口径检查听牌准入条件（静态检查）。

    检查项：开门、带幺九（红中可代）、有刻牌（一对红中可代）、不能手把一、
    花色（清一色限制，默认按“允许清一色 +2 番”仅作提示）。
    """
    if not hand:
        return []
    meld_list = [m for m in melds if isinstance(m, Mapping)]
    meld_types = [str(m.get("type") or "") for m in meld_list]
    meld_tiles = [str(t) for m in meld_list for t in (m.get("tiles") or [])]
    all_tiles = list(hand) + meld_tiles
    counts = _hand_counts(all_tiles)

    open_door = any(t in ("chi", "peng", "ming_gang") for t in meld_types)
    has_yaojiu = any(tile_rank(t) in (1, 9) for t in all_tiles) or "红中" in all_tiles
    has_ke = (
        any(c >= 3 for c in counts.values())
        or counts.get("红中", 0) >= 2
        or any(t in ("peng", "ming_gang", "an_gang", "bu_gang") for t in meld_types)
    )
    not_shoubayi = len(hand) >= 4
    number_suits = sorted({tile_suit(t) for t in all_tiles if tile_suit(t) in ("万", "筒", "条")})

    checks = [
        {
            "name": "开门（吃 / 碰 / 明杠）",
            "ok": bool(open_door),
            "detail": "已开门" if open_door else "未开门：暗杠不算开门；七小对 / 天胡例外",
        },
        {
            "name": "带幺九（红中可代）",
            "ok": bool(has_yaojiu),
            "detail": "手牌/副露含幺九或红中" if has_yaojiu else "缺少幺九与红中；飘胡 / 七小对例外",
        },
        {
            "name": "有刻牌（一对红中可代）",
            "ok": bool(has_ke),
            "detail": "满足刻牌条件" if has_ke else "没有刻子且红中不足一对；一条龙可免刻",
        },
        {
            "name": "不能手把一",
            "ok": bool(not_shoubayi),
            "detail": f"本家手牌 {len(hand)} 张" + ("（≥4 张）" if not_shoubayi else "（少于 4 张；飘胡除外）"),
        },
        {
            "name": "花色（清一色限制存在规则差异）",
            "ok": None,
            "detail": (
                "涉及花色：" + "、".join(number_suits)
                + "；默认允许清一色 +2 番，经典规则要求两门以上"
            ) if number_suits else "暂无花色信息",
        },
    ]
    return checks


# ---------------------------------------------------------------------------
# HUD 视图
# ---------------------------------------------------------------------------

def _hidden_inference_block(
    remaining: Mapping[str, int],
    players: Sequence[str] = ("下家", "对家", "上家"),
) -> dict[str, Any]:
    from .hand_analysis import infer_hidden_tiles

    by_player = {}
    for name in players:
        by_player[name] = infer_hidden_tiles(remaining, hand_size=13, top_n=6)
    sample = by_player[players[0]] if players else infer_hidden_tiles(remaining, hand_size=13, top_n=6)
    return {
        "method": sample.get("method"),
        "note": sample.get("note"),
        "unseen_total": sample.get("unseen_total", 0),
        "hand_size": 13,
        "by_player": by_player,
    }


def build_glasses_view(
    doc: Any,
    rules: Mapping[str, Any],
    analysis: Mapping[str, Any],
    own_hand: Sequence[str],
    t: float,
    meta: Mapping[str, Any],
    auto_result: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """把真实事件/自动识别结果整理成智能眼镜 HUD 所需的数据结构。

    - ``auto_result`` 为自动识别结果（vision_auto）时，本家手牌、桌面可见牌、
      记牌器、手牌分析与暗牌推断全部来自自动识别；
    - 没有自动识别结果时退回手动录入的 ``own_hand`` 与事件（真实事件同步）。
    """
    from .hand_analysis import analyze_hand

    auto = dict(auto_result or {})
    auto_available = bool(auto.get("ok"))
    auto_hand = [str(x) for x in (auto.get("hand_tiles") or [])] if auto_available else []
    auto_hand_rows = list(auto.get("hand") or []) if auto_available else []
    auto_table = list(auto.get("table") or []) if auto_available else []
    auto_table_by_zone = dict(auto.get("table_by_zone") or {}) if auto_available else {}

    events = visible_events_up_to(doc, t)
    manual_hand = list(own_hand or [])
    if auto_hand:
        effective_own = auto_hand
        hand_source = "auto"
    else:
        effective_own = manual_hand
        hand_source = "manual" if manual_hand else "none"

    # 用户已按顺序标记时，牌河与记牌以标记为准（自动识别的桌面牌只作参考，不参与记牌）
    if events:
        counter = compute_tile_counter(rules, events, effective_own)
        river_source = "marked"
        extra_visible = []
    elif auto_available:
        extra_visible = [str(row.get("tile")) for row in auto_table if row.get("tile")]
        counter = compute_tile_counter(rules, [], effective_own, extra_visible)
        river_source = "auto"
    else:
        extra_visible = []
        counter = compute_tile_counter(rules, [], effective_own)
        river_source = "none"
    remaining = {row["tile"]: int(row["remaining"]) for row in counter}
    unseen_total = sum(remaining.values())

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

    state = analysis.get("state") or {}
    records = list(analysis.get("records") or [])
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
            zone_counts = "、".join(
                f"{z} {len(auto_table_by_zone.get(z) or [])} 张" for z in ("上家", "对家", "下家", "我")
                if auto_table_by_zone.get(z)
            ) or "无"
            notes.append(
                f"自动识别（ONNX）：本家手牌 {len(effective_own)} 张（平均置信度 {conf:.2f}）{extra}；"
                f"桌面可见牌 {len(auto_table)} 张（{zone_counts}）；未见牌 {unseen_total} 张。"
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
            if corr_n or learned_n or ltotal:
                parts: list[str] = []
                if corr_n:
                    parts.append(f"用户纠正记忆 {corr_n} 处")
                if learned_n:
                    parts.append(f"纠正样本自动纠正 {learned_n} 处")
                if ltotal:
                    parts.append(f"本视频学习库已记住 {ltotal} 条纠正")
                notes.append("自我纠正学习：" + "、".join(parts) + "。")
            if river_source == "marked":
                notes.append(
                    "已按你的顺序标记作为牌河与记牌依据：自动识别的桌面牌已隐藏、不参与记牌，"
                    "避免重复/误检干扰；手牌仍由自动识别提供（可纠错并记住）。"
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
            notes.append(
                "自动识别基于本地视觉模型：本家手牌较可靠，桌面牌被手遮挡/倾斜/过小时会漏检，"
                "区域归属为画面位置推断；可用【录入】修正或作为兜底。"
            )
            tracks = list(auto.get("table_tracks") or [])
            if tracks:
                locked_n = sum(1 for r in tracks if r.get("locked") and not r.get("tentative"))
                uncertain_n = sum(
                    1 for r in tracks if not r.get("locked") and not r.get("tentative") and not r.get("occluded")
                )
                notes.append(
                    f"牌桌记忆：已记住 {locked_n} 张桌面牌（锁定后不再重新识别、不会改牌名/改归属）"
                    + (f"，另有 {uncertain_n} 张待确认" if uncertain_n else "")
                    + "；新上桌的牌按轮转顺序推断是谁打的（庄家先出、逆时针），牌被吃碰杠拿走会自动换下一位。"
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

    # 对手信息：已按顺序标记时，用标记出的牌河做推演（危险牌/听牌风险/标签）；
    # 纯自动模式才展示各区域可见牌 + 暗牌推断
    if river_source == "marked":
        opponents = []
        for p in players:
            name = p.get("name")
            if p.get("is_observer") or name not in marked_rivers:
                continue
            slot = marked_rivers.get(name) or {}
            discards = list(slot.get("discards") or [])
            opp_inf = hidden_inference["by_player"].get(name) or {}
            opponents.append({
                "name": name,
                "discard_count": len(discards),
                "hand_count": int(p.get("hand_count") or 0),
                "visible_tiles": discards,
                "last_discard": discards[-1] if discards else None,
                "danger_tiles": list(p.get("danger_tiles") or []),
                "tenpai_hint": p.get("tenpai_hint") or "—",
                "tags": list(p.get("tags") or []),
                "hidden_top": list(opp_inf.get("top") or [])[:4],
            })
    elif auto_available:
        opponents = []
        for zone in ("下家", "对家", "上家"):
            tiles = list(auto_table_by_zone.get(zone) or [])
            opp_inf = hidden_inference["by_player"].get(zone) or {}
            opponents.append({
                "name": zone,
                "discard_count": len(tiles),
                "hand_count": 13,
                "visible_tiles": tiles,
                "last_discard": tiles[-1] if tiles else None,
                "danger_tiles": [],
                "tenpai_hint": "自动识别中",
                "tags": [],
                "hidden_top": list(opp_inf.get("top") or [])[:4],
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
            "label": (
                "自动识别 · 本地 ONNX 视觉模型（本家手牌 + 桌面可见牌）"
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
                sum(1 for e in events if e.action == "discard")
                if river_source == "marked"
                else (len(auto_table) if auto_available else state.get("discard_count", 0))
            ),
            "conservation_ok": state.get("conservation_ok", True),
        },
        "records": records,
        "river_source": river_source,
        "marked_rivers": marked_rivers,
        "latest_event": analysis.get("latest_event"),
        "tile_counter": counter,
        "tile_groups": group_tile_counter(counter),
        "own_hand": effective_own,
        "own_hand_rows": auto_hand_rows if hand_source == "auto" else [],
        "checks": checks,
        "hand_analysis": hand_analysis,
        "hidden_inference": hidden_inference,
        "table_tiles": auto_table if auto_available else [],
        "table_by_zone": auto_table_by_zone if auto_available else {},
        "opponents": opponents,
        "notes": notes,
    }


def normalize_hand_input(text_or_list: Any, rules: Mapping[str, Any]) -> list[str]:
    """把录入的本家手牌（字符串或列表）规范化并校验属于当前牌池。"""
    spec = get_tile_spec(rules)
    if isinstance(text_or_list, str):
        cleaned = text_or_list.replace("，", " ").replace(",", " ").replace("、", " ").replace("\n", " ")
        tokens = [tok for tok in cleaned.split() if tok]
    elif isinstance(text_or_list, (list, tuple)):
        tokens = [str(tok) for tok in text_or_list if str(tok).strip()]
    else:
        raise ValueError("手牌格式应为空格分隔的牌名或牌名列表")
    if not tokens:
        return []
    try:
        return parse_tiles(tokens, allowed_tiles=spec.tiles)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc


def build_event_from_payload(payload: Mapping[str, Any], rules: Mapping[str, Any]) -> Event:
    """根据 HUD 录入表单构造 Event（不生成模拟数据，只接受用户输入）。"""
    from .rules import validate_event_errors

    player = str(payload.get("player") or "").strip()
    action = str(payload.get("action") or "").strip()
    tile_raw = payload.get("tile")
    tile = str(tile_raw).strip() if tile_raw not in (None, "") else None
    from_player = payload.get("from_player") or None
    if from_player is not None:
        from_player = str(from_player).strip() or None
    t = float(payload.get("t", 0.0) or 0.0)

    if action not in ("discard", "chi", "peng", "ming_gang", "an_gang", "bu_gang", "zimo", "dianpao", "hu"):
        raise ValueError(
            f"不支持的录入动作：{action}（支持出牌/吃/碰/明杠/暗杠/补杠/自摸/点炮/胡）"
        )
    tiles: list[str] = []
    if action == "chi":
        raw_tiles = payload.get("tiles")
        if isinstance(raw_tiles, str):
            tokens = raw_tiles.replace(",", " ").replace("，", " ").split()
        elif isinstance(raw_tiles, (list, tuple)):
            tokens = [str(x).strip() for x in raw_tiles if str(x).strip()]
        else:
            tokens = []
        if len(tokens) != 3:
            raise ValueError("吃需要填写三张牌（如：3万 4万 5万）")
        from .rules import get_tile_spec

        try:
            tiles = parse_tiles(tokens, allowed_tiles=get_tile_spec(rules).tiles)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        if tile is None:
            tile = tiles[1] if len(tiles) == 3 else tiles[0]
        if from_player is None:
            from_player = "上家"
    else:
        if tile is None:
            raise ValueError("请选择一张牌")
        if action in ("peng",):
            tiles = [tile] * 3
        elif action in ("ming_gang", "an_gang", "bu_gang"):
            tiles = [tile] * 4
        else:
            tiles = [tile]
    event = Event(
        timestamp=max(0.0, t),
        player=player,
        action=action,
        tile=tile,
        tiles=tiles,
        from_player=from_player,
        source="manual",
        confirmed=True,
        note="智能眼镜手动录入",
    )
    errors = validate_event_errors(event, rules)
    if errors:
        raise ValueError("；".join(errors))
    return event
