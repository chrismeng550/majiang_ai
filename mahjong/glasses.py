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

import os
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from . import rule_db
from .events import PLAYERS, Event
from .rules import get_tile_spec
from .tiles import parse_tiles, tile_rank, tile_suit
from .turn_order import order_check_from_view
from .view_rivers import (  # noqa: F401
    _latest_event_for_view, _turn_for_view, _turn_notes, build_rivers,
)
from .view_counter import (  # noqa: F401
    GROUP_ORDER, MELD_ACTIONS, VISIBLE_ACTIONS, _hand_counts, _suit_group,
    compute_tile_counter, find_mark_issues, group_tile_counter, hainan_hand_facts,
    marks_before_deal, qiqihar_ting_checks,
)
from .view_hand import order_own_hand_for_display  # noqa: F401
from .view_format import (  # noqa: F401
    FINISHED, PHASE_LABELS, PLAYING, UNKNOWN_ZONE, UNOWNED_ZONE, WAITING,
    _hidden_inference_block, assemble_own_hand_source, visible_events_up_to,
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



def build_glasses_view(
    doc: Any,
    rules: Mapping[str, Any],
    analysis: Mapping[str, Any],
    own_hand: Sequence[str],
    t: float,
    meta: Mapping[str, Any],
    auto_result: Optional[Mapping[str, Any]] = None,
    owner_enabled: bool = True,
) -> dict[str, Any]:
    """把真实事件/自动识别结果整理成智能眼镜 HUD 所需的数据结构。

    - ``auto_result`` 为自动识别结果（vision_auto）时，本家手牌、桌面可见牌、
      记牌器、手牌分析与暗牌推断全部来自自动识别；
    - 没有自动识别结果时退回手动录入的 ``own_hand`` 与事件（真实事件同步）。

    牌河与记牌 = 用户标记的出牌 + 自动识别并判定了归属的桌面牌；一张牌如果已经被标记覆盖
    （牌桌记忆里的 ``marked``），只按标记算一次。归属拿不准的桌面牌列在 ``pending`` 里等用户点。
    """
    from .hand_analysis import analyze_hand
    from .view_assemble import (
        assemble_auto_inputs, assemble_rivers_and_counter, assemble_hand_and_state,
        assemble_notes, assemble_opponents, assemble_view_result,
    )

    _ai = assemble_auto_inputs(auto_result, owner_enabled)
    auto = _ai["auto"]
    auto_available = _ai["auto_available"]
    auto_hand = _ai["auto_hand"]
    auto_hand_rows = _ai["auto_hand_rows"]
    auto_table_all = _ai["auto_table_all"]
    auto_melds = _ai["auto_melds"]
    auto_table = _ai["auto_table"]
    auto_river_src = _ai["auto_river_src"]
    turn = _ai["turn"]
    region = _ai["region"]
    hand_locked = _ai["hand_locked"]

    events = visible_events_up_to(doc, t)
    manual_hand, effective_own, hand_source = assemble_own_hand_source(auto_hand, own_hand)

    _rc = assemble_rivers_and_counter(
        events, auto, auto_river_src, auto_table_all, auto_melds,
        effective_own, rules, doc, owner_enabled,
    )
    spec = _rc["spec"]
    auto_unmarked = _rc["auto_unmarked"]
    extra_visible = _rc["extra_visible"]
    rivers = _rc["rivers"]
    pending = _rc["pending"]
    order_check = _rc["order_check"]
    auto_table_by_zone = _rc["auto_table_by_zone"]
    counter = _rc["counter"]
    river_source = _rc["river_source"]
    remaining = _rc["remaining"]
    unseen_total = _rc["unseen_total"]
    mark_issues = _rc["mark_issues"]
    marked_rivers = _rc["marked_rivers"]

    _hs = assemble_hand_and_state(
        analysis, events, auto_table, effective_own, manual_hand,
        rules, meta, mark_issues, remaining, analyze_hand,
    )
    state = _hs["state"]
    records = _hs["records"]
    observer = _hs["observer"]
    players = _hs["players"]
    phase = _hs["phase"]
    my_melds = _hs["my_melds"]
    rule_meta = _hs["rule_meta"]
    checks = _hs["checks"]
    hand_analysis = _hs["hand_analysis"]
    hidden_inference = _hs["hidden_inference"]

    notes = assemble_notes(
        phase, auto, auto_available, auto_melds, auto_table, effective_own,
        manual_hand, rivers, pending, order_check, remaining, unseen_total,
        mark_issues, records, state, players, observer, hand_locked, region,
        turn, events, meta, owner_enabled, hand_analysis,
    )

    opponents = assemble_opponents(river_source, players, observer, rivers, hidden_inference)

    view = assemble_view_result(
        meta, t, phase, auto, auto_available, auto_table, auto_melds,
        auto_hand_rows, hand_source, hand_locked, region, state, records,
        river_source, marked_rivers, counter, effective_own, checks,
        hand_analysis, hidden_inference, auto_table_by_zone,
        turn, order_check, opponents, notes, analysis, owner_enabled, rule_meta,
        mark_issues, observer, pending, rivers, unseen_total,
    )

    # owner 归属显示数据层（Qwen 1810 第十五轮，影子转显示）：仅当 worker 侧开了
    # MAHJONG_OWNER_DISPLAY 且有影子快照（auto["owner_display_inputs"]，默认关时该键不存在）
    # 且归属功能开着才产 —— 默认关 view 键集合逐字节不变。纯显示：不参与本视图任何判定，
    # 追加 notes 尾行 + 结构化键 owner_display_v1（schema 冻结于接口文档）。
    _od_inputs = auto.get("owner_display_inputs") if auto_available else None
    if owner_enabled and isinstance(_od_inputs, Mapping):
        from .owner_display import build_owner_display
        _od = build_owner_display(_od_inputs, t_view=float(t))
        if _od is not None:
            view["owner_display_v1"] = _od
            view["notes"] = list(view["notes"]) + [str(_od.get("summary_note") or "")]
    # 副露候选显示（DD 第十六轮，MAHJONG_MELD_SIDEBAND，schema 冻结于
    # docs/副露候选HUD显示接口_v2.md）：仅当 worker 侧开了开关（auto 带
    # meld_sideband_inputs，默认关时该键不存在）才产 —— 默认关 view 键集合逐字节
    # 不变。纯显示：candidate=虚线框问号 / solid=实判 / an_gang 永不实判（红线在
    # build_candidate_view 落死），不参与本视图任何判定；notes 尾行 + 结构化键。
    _msb_inputs = auto.get("meld_sideband_inputs") if auto_available else None
    if isinstance(_msb_inputs, Mapping):
        from .meld_sideband import build_candidate_view
        _msb_view = build_candidate_view(_msb_inputs, t_view=float(t))
        if _msb_view is not None:
            view["meld_candidate_display_v2"] = _msb_view
            view["notes"] = list(view["notes"]) + [str(_msb_view.get("summary_note") or "")]
    # RT 第十六轮：死牌冻结显示表 HUD 消费（默认关）。auto["dead_freeze_rows"] 仅在
    # live 侧 MAHJONG_DEAD_FREEZE_VIEW=1 时由 _apply_river_tail_view 塞入 res；
    # 默认关时键不存在、view 键集合逐字节不变。纯显示增量：不参与本视图任何判定。
    # （并行披露：本块曾随 RT R16 交付后被 git restore 误回滚丢失一次，按留痕重放恢复。）
    _dfr = auto.get("dead_freeze_rows") if auto_available else None
    if isinstance(_dfr, Mapping) and _dfr.get("enabled"):
        view["dead_freeze_v2"] = {
            "enabled": True, "mode": _dfr.get("mode") or "v1",
            "frozen_n": int(_dfr.get("frozen_n") or 0),
            "added_n": int(_dfr.get("added_n") or 0), "removed_n": int(_dfr.get("removed_n") or 0),
            "refill_n": int(_dfr.get("refill_n") or 0),
            "rows": [{"tile": str(r.get("tile") or "?"), "seq": r.get("seq"),
                      "box": r.get("box"), "first_t": r.get("first_t"),
                      "dead_refill": bool(r.get("dead_refill"))} for r in (_dfr.get("rows") or [])],
        }
    # 中央二次识别显示（DS 第十六轮，MAHJONG_CENTRAL_REZOOM+REZOOM_DEBUG_VIEW）：worker 侧
    # res["rezoom_debug"]（行键→投票结果+投票史）经 auto 透传，纯增量键 rezoom_v1 + notes
    # 尾行，判定零碰；默认关时该键不存在、view 键集合逐字节不变。
    _rz_dbg = auto.get("rezoom_debug") if auto_available else None
    if isinstance(_rz_dbg, Mapping) and _rz_dbg:
        _rz_rows = [
            {"row_key": str(k), "tile": str(v.get("tile") or ""), "n_votes": int(v.get("n_votes") or 0),
             "changed": bool(v.get("changed")), "vote_hist": list(v.get("vote_hist") or [])}
            for k, v in _rz_dbg.items()
        ]
        _rz_changed = sum(1 for r in _rz_rows if r["changed"])
        view["rezoom_v1"] = {
            "version": "rezoom_v1",
            "rows": _rz_rows,
            "summary_note": f"二次识别: {len(_rz_rows)} 行, 改判 {_rz_changed} 行",
        }
        view["notes"] = list(view["notes"]) + [str(view["rezoom_v1"]["summary_note"])]
    return view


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

    if action not in ("draw", "discard", "chi", "peng", "ming_gang", "an_gang", "bu_gang", "zimo", "dianpao", "hu"):
        raise ValueError(
            f"不支持的录入动作：{action}（支持摸牌/出牌/吃/碰/明杠/暗杠/补杠/自摸/点炮/胡）"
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
