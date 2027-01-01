# -*- coding: utf-8 -*-
"""新2 C 线第三轮自检：A 级候选生成器（影子接线，MAHJONG_GANG_CANDIDATE_SHADOW 默认关）全路径。

运行：.venv/Scripts/python.exe -X utf8 outputs/新2/selftest_gang_generator.py
退出码 0 = 全过；非 0 = 断言失败（打印失败项）。
覆盖：开关语义 / 手牌 -4 暗杠 / 手牌弱证据 / 帧缺失边界 / 副露带 4 张去重 / 碰→4 升级 A 级 /
      组关闭与重开 / 账本流（重复碰矛盾、claimed 明杠、他家暗杠未知不编造、先验碰加杠）/
      账本去重 / 帧+账本合并成 A 级 / 字段对齐 / 未知牌名不编造 / 确定性 / ceid 递增 / run_shadow。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mahjong import gang_candidate as GC  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402

FAILED: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}{(' :: ' + detail) if detail else ''}")
    if not cond:
        FAILED.append(name)


# ---- 合成几何：给某一家副露带生成 n 个分散的框（中心距 90px > 1 张牌 → 去重后互异）----
_ZONE_PTS: dict[tuple[str, int], list[tuple[int, int]]] = {}


def zone_boxes(player: str, n: int = 5, tile_w: int = 80, tile_h: int = 50) -> list[list[float]]:
    key = (player, n)
    if key not in _ZONE_PTS:
        pts: list[tuple[int, int]] = []
        for y in range(40, 1040, 10):
            for x in range(40, 1880, 10):
                box = [x - tile_w // 2, y - tile_h // 2, x + tile_w // 2, y + tile_h // 2]
                if meld_zone_of_box(box, 1920, 1080) != player:
                    continue
                if all(abs(x - px) > 85 or abs(y - py) > 85 for px, py in pts):
                    pts.append((x, y))
                    if len(pts) >= n:
                        break
            if len(pts) >= n:
                break
        _ZONE_PTS[key] = pts
    return [[float(x - tile_w // 2), float(y - tile_h // 2),
             float(x + tile_w // 2), float(y + tile_h // 2)] for x, y in _ZONE_PTS[key]]


def rows_at(player: str, tile: str, n: int = 4, *, first_t: float | None = None) -> list[dict]:
    boxes = zone_boxes(player, max(n, 4))
    out = []
    for i in range(n):
        r = {"tile": tile, "box": boxes[i]}
        if first_t is not None:
            r["first_t"] = first_t + 0.1 * i
        out.append(r)
    return out


def main() -> int:
    # ---- 1. 开关语义 ----
    check("shadow_enabled default off", GC.shadow_enabled({}) is False)
    for v in ("0", "false", "off", "no", ""):
        check(f"shadow_enabled {v!r} off", GC.shadow_enabled({GC.SHADOW_FLAG: v}) is False)
    for v in ("1", "true", "on", "yes"):
        check(f"shadow_enabled {v!r} on", GC.shadow_enabled({GC.SHADOW_FLAG: v}) is True)

    # 默认关 run_shadow：空结果且不消费帧
    g_off = GC.GangCandidateGenerator()
    frames = [{"t": 1.0, "hand": ["5万"] * 4 + ["2条"], "rows": []},
              {"t": 1.5, "hand": ["2条"], "rows": []}]
    off = GC.run_shadow(frames, env={})
    check("run_shadow default-off returns empty", off["enabled"] is False
          and off["candidates"] == [] and off["summary"]["n_candidates"] == 0)
    check("run_shadow default-off consumes no frame", g_off._n_frames == 0)

    # ---- 2. 手牌同牌 -4 → 暗杠候选（B：1 strong）----
    g = GC.GangCandidateGenerator()
    g.observe_frame(1.0, hand_tiles=["5万", "5万", "5万", "5万", "2条", "3条", "7筒"])
    new = g.observe_frame(1.5, hand_tiles=["2条", "3条", "7筒"])
    check("hand -4 emits 1 candidate", len(new) == 1, str(len(new)))
    c = new[0]
    check("hand -4 tier B (strong=hand_same_tile_drop4)", c["gang_tier"] == "B", c["grade_reason"])
    check("hand -4 evidence codes", set(c["evidence_codes"]) == {"hand_same_tile_drop4", "hand_total_drop_ge3"},
          str(c["evidence_codes"]))
    check("hand -4 kind an_gang", c["gang_kind"] == "an_gang", c["gang_kind"])
    check("hand -4 posterior is the exact tile", c["posterior"] == {"5万": 1.0}, str(c["posterior"]))
    check("hand -4 tile_unknown False", c["tile_unknown"] is False)
    check("hand -4 source hand_multiset", c["source"] == "hand_multiset", c["source"])
    check("hand -4 gang_source hand_self_drawn", c["gang_source"] == "hand_self_drawn", c["gang_source"])
    check("hand -4 hand_provenance True", c["hand_provenance"] is True)

    # 冷却：同牌 10s 内再触发被抑制；不同牌不受影响
    g.observe_frame(2.0, hand_tiles=["2条", "3条", "7筒", "9筒", "9筒", "9筒", "9筒"])
    n2 = g.observe_frame(2.5, hand_tiles=["2条", "3条", "7筒"])
    check("different tile drop4 triggers", len(n2) == 1 and n2[0]["posterior"] == {"9筒": 1.0}, str(n2)[:120])
    g.observe_frame(3.0, hand_tiles=["2条", "3条", "7筒", "9筒", "9筒", "9筒", "9筒"])
    n3 = g.observe_frame(3.5, hand_tiles=["2条", "3条", "7筒"])
    check("same tile drop4 within cooldown suppressed", n3 == [], str(n3)[:120])

    # ---- 3. 仅弱证据（手牌总降>=3 但非同牌 -4）→ C ----
    g2 = GC.GangCandidateGenerator()
    g2.observe_frame(1.0, hand_tiles=["1万", "2万", "3万", "4万", "5万", "6万"])
    weak = g2.observe_frame(1.5, hand_tiles=["1万", "2万", "9筒"])
    check("weak-only emits 1 candidate", len(weak) == 1, str(len(weak)))
    cw = weak[0]
    check("weak-only tier C", cw["gang_tier"] == "C", cw["grade_reason"])
    check("weak-only posterior unknown (no fabrication)", cw["posterior"] == {} and cw["tile_unknown"] is True)
    check("weak-only confirmed_names 0", cw["confirmed_names"] == 0)
    g2.finalize(2.0)
    check("weak-only dropped after finalize", cw["status"] == "dropped" and cw["closed_reason"], cw["closed_reason"])

    # ---- 4. 手牌缺失/抖空帧不更新基线（不把整副消失误判 -4）----
    g3 = GC.GangCandidateGenerator()
    g3.observe_frame(1.0, hand_tiles=["1万", "1万", "1万", "1万", "2条"])
    check("hand None frame keeps baseline", g3.observe_frame(1.5, hand_tiles=None) == [])
    check("hand empty frame keeps baseline", g3.observe_frame(1.6, hand_tiles=[]) == [])
    drop = g3.observe_frame(2.0, hand_tiles=["2条"])
    check("baseline kept across None/empty then -4 triggers", len(drop) == 1
          and drop[0]["posterior"] == {"1万": 1.0}, str(drop)[:120])

    # ---- 5. 副露带 4 张（去重框）→ B；重复框不去重时不得触发 ----
    g4 = GC.GangCandidateGenerator()
    dup_rows = [{"tile": "白板", "box": zone_boxes("上家", 4)[0]}] * 4
    n_dup = g4.observe_frame(5.0, hand_tiles=None, rows=dup_rows)
    check("4 identical boxes dedupe to 1 -> no trigger", n_dup == [], str(n_dup)[:120])
    three_plus_dup = rows_at("上家", "白板", 3) + [{"tile": "白板", "box": zone_boxes("上家", 4)[0]}]
    n_3dup = g4.observe_frame(5.5, hand_tiles=None, rows=three_plus_dup)
    check("3 unique + duplicate -> still 3 -> no 4-trigger", n_3dup == [], str(n_3dup)[:120])

    g5 = GC.GangCandidateGenerator()
    r4 = rows_at("上家", "白板", 4)
    c4 = g5.observe_frame(6.0, hand_tiles=None, rows=r4)
    check("4 distinct boxes in meld zone -> 1 candidate", len(c4) == 1, str(len(c4)))
    c = c4[0]
    check("group4 tier B", c["gang_tier"] == "B" and c["evidence_codes"] == ["meld_zone_group4"], c["grade_reason"])
    check("group4 kind ming_gang_unknown_source", c["gang_kind"] == "ming_gang_unknown_source", c["gang_kind"])
    check("group4 gang_source unknown_no_discard_evidence",
          c["gang_source"] == "unknown_no_discard_evidence", c["gang_source"])
    check("group4 posterior has detected tile", c["posterior"] == {"白板": 1.0})
    # 持续存在：不重复产候选，obs_frames 累加
    c_frames = []
    for k in range(1, 4):
        c_frames += g5.observe_frame(6.0 + 0.3 * k, hand_tiles=None, rows=r4)
    check("persisting group emits no duplicate", c_frames == [], str(c_frames)[:120])
    check("persisting group obs_frames grows", c4[0]["obs_frames"] == 4, str(c4[0]["obs_frames"]))
    check("persisting group t_last updated", c4[0]["t_last"] == 6.9, str(c4[0]["t_last"]))

    # ---- 6. 碰→4 升级（同组先 3 后 4）→ 2 strong → A ----
    g6 = GC.GangCandidateGenerator()
    check("peng 3 group alone emits nothing", g6.observe_frame(10.0, hand_tiles=None,
                                                               rows=rows_at("下家", "北风", 3)) == [])
    up = g6.observe_frame(10.5, hand_tiles=None, rows=rows_at("下家", "北风", 4))
    check("peng->4 emits 1 candidate", len(up) == 1, str(len(up)))
    cu = up[0]
    check("peng->4 tier A (2 strong)", cu["gang_tier"] == "A", cu["grade_reason"])
    check("peng->4 evidence codes", set(cu["evidence_codes"]) == {"meld_zone_group4", "peng_upgrade_3to4"},
          str(cu["evidence_codes"]))
    check("peng->4 kind bu_gang", cu["gang_kind"] == "bu_gang", cu["gang_kind"])
    check("peng->4 gang_source peng_upgrade", cu["gang_source"] == "peng_upgrade", cu["gang_source"])
    g6.finalize(12.0)
    check("A settled after finalize", cu["status"] == "settled")

    # ---- 7. 组消失 > gap 后再出现 → 新候选（不无限复用） ----
    g7 = GC.GangCandidateGenerator()
    first = g7.observe_frame(20.0, hand_tiles=None, rows=rows_at("对家", "发财", 4))
    g7.observe_frame(26.0, hand_tiles=None, rows=[])     # gap 6s > 5s -> close
    second = g7.observe_frame(27.0, hand_tiles=None, rows=rows_at("对家", "发财", 4))
    check("group re-trigger after gap emits new candidate", len(first) == 1 and len(second) == 1
          and first[0]["ceid"] != second[0]["ceid"])

    # ---- 8. 账本流：同刻碰矛盾 + 轨迹跨度矛盾 → C ----
    ledger_p0 = {
        "melds": [
            {"id": 2, "t": 98.766, "player": "下家", "action": "peng", "tile": "南风",
             "tiles": ["南风", "南风", "南风"], "track_ids": [48, 50, 49], "from_track_id": None},
            {"id": 5, "t": 98.766, "player": "下家", "action": "gang", "tile": "南风",
             "tiles": ["南风", "南风", "南风", "南风"], "track_ids": [81, 52, 61, 104],
             "from_track_id": None},
        ],
        "claimed": [],
        "slots": {
            "52": {"tile": "南风", "first_t": 98.766},
            "61": {"tile": "南风", "first_t": 101.969},
            "104": {"tile": "南风", "first_t": 112.625},
        },
    }
    g8 = GC.GangCandidateGenerator()
    ev8 = g8.observe_ledger(ledger_p0)
    check("ledger gang emits 1 candidate", len(ev8) == 1, str(len(ev8)))
    cl = ev8[0]
    check("ledger contradiction tier C", cl["gang_tier"] == "C", cl["grade_reason"])
    check("ledger contradiction codes", set(cl["evidence_codes"]) ==
          {"same_time_peng_duplicate", "track_first_t_span_large"}, str(cl["evidence_codes"]))
    check("ledger duplicate -> gang_source duplicate_of_peng",
          cl["gang_source"] == "duplicate_of_peng", cl["gang_source"])
    check("ledger-gang poch kind", cl["gang_kind"] == "ming_gang_unknown_source", cl["gang_kind"])

    # 同账本重复喂 → 去重
    check("same ledger meld deduped on re-observe", g8.observe_ledger(ledger_p0) == [])

    # ---- 9. 账本流：claimed 明杠 → B（1 strong）----
    ledger_p1 = {
        "melds": [
            {"id": 1, "t": 78.875, "player": "上家", "action": "ming_gang", "tile": "白板",
             "tiles": ["白板", "白板", "白板", "白板"], "track_ids": [41, 43],
             "from_track_id": 7},
        ],
        "claimed": [{"track_id": 7, "tile": "白板", "claimed_by": "上家"}],
        "slots": {"41": {"first_t": 78.875}, "43": {"first_t": 78.875}},
    }
    g9 = GC.GangCandidateGenerator()
    ev9 = g9.observe_ledger(ledger_p1)
    c9 = ev9[0]
    check("claimed ming_gang tier B", c9["gang_tier"] == "B", c9["grade_reason"])
    check("claimed evidence + small-span weak", set(c9["evidence_codes"]) ==
          {"claimed_discard_evidence", "track_first_t_span_small"}, str(c9["evidence_codes"]))
    check("claimed kind ming_gang", c9["gang_kind"] == "ming_gang", c9["gang_kind"])
    check("claimed gang_source claimed_discard", c9["gang_source"] == "claimed_discard", c9["gang_source"])
    eff = GC.gang_ledger_effect(c9["gang_source"])
    check("claimed ledger effect keeps 1 discard", eff["discard_kept"] is True and eff["rows"] == 1, str(eff))

    # ---- 10. 他家暗杠：牌名未知，不编造 ----
    ledger_other = {
        "melds": [{"id": 3, "t": 50.0, "player": "对家", "action": "an_gang", "tile": "5万",
                   "tiles": ["5万", "5万", "5万", "5万"], "track_ids": [], "from_track_id": None}],
        "claimed": [], "slots": {},
    }
    g10 = GC.GangCandidateGenerator()
    c10 = g10.observe_ledger(ledger_other)[0]
    check("other-player an_gang posterior empty", c10["posterior"] == {} and c10["tile_unknown"] is True)
    check("other-player an_gang no name leak", c10["confirmed_names"] == 0 and "5万" not in json.dumps(
        {k: v for k, v in c10.items() if k in ("posterior", "tile_hint", "confirmed_names")}, ensure_ascii=False))
    check("other-player an_gang kind an_gang", c10["gang_kind"] == "an_gang", c10["gang_kind"])
    eff10 = GC.gang_ledger_effect(c10["gang_source"])
    check("an_gang ledger effect 0 discard", eff10["discard_kept"] is False and eff10["rows"] == 0, str(eff10))

    # ---- 11. 账本流：先验碰 → 4 张加杠 ----
    ledger_up = {
        "melds": [
            {"id": 21, "t": 30.0, "player": "我", "action": "peng", "tile": "2万",
             "tiles": ["2万", "2万", "2万"], "track_ids": [201, 202, 203], "from_track_id": None},
            {"id": 22, "t": 32.5, "player": "我", "action": "bu_gang", "tile": "2万",
             "tiles": ["2万", "2万", "2万", "2万"], "track_ids": [201, 202, 203, 204],
             "from_track_id": None},
        ],
        "claimed": [], "slots": {},
    }
    g11 = GC.GangCandidateGenerator()
    c11 = g11.observe_ledger(ledger_up)[0]
    check("prior peng -> peng_upgrade strong", c11["gang_tier"] == "B"
          and c11["evidence_codes"] == ["peng_upgrade_3to4"], c11["grade_reason"])
    check("prior peng kind bu_gang", c11["gang_kind"] == "bu_gang", c11["gang_kind"])
    check("prior peng gang_source peng_upgrade", c11["gang_source"] == "peng_upgrade", c11["gang_source"])

    # ---- 12. 帧+账本合并：帧组4 + 账本 claimed → 2 strong → A ----
    g12 = GC.GangCandidateGenerator()
    f12 = g12.observe_frame(78.5, hand_tiles=None, rows=rows_at("上家", "白板", 4))
    check("frame group4 before ledger -> B", len(f12) == 1 and f12[0]["gang_tier"] == "B")
    m12 = g12.observe_ledger(ledger_p1)
    check("ledger merge keeps single candidate", len(g12._candidates) == 1 and m12 and m12[0] is f12[0],
          str(len(g12._candidates)))
    cm = f12[0]
    check("merged evidence = 2 strong + weak", set(cm["evidence_codes"]) ==
          {"meld_zone_group4", "claimed_discard_evidence", "track_first_t_span_small"},
          str(cm["evidence_codes"]))
    check("merged tier A", cm["gang_tier"] == "A", cm["grade_reason"])
    check("merged kind ming_gang / source claimed_discard",
          cm["gang_kind"] == "ming_gang" and cm["gang_source"] == "claimed_discard",
          f"{cm['gang_kind']}/{cm['gang_source']}")
    check("merged flagged ledger_merged", cm["ledger_merged"] is True)
    check("merged t_last covers ledger t", cm["t_last"] == 78.875, str(cm["t_last"]))

    # ---- 13. 字段对齐 + 未知不编造 + ceid 递增 ----
    fields = set(GC.CANDIDATE_EVENT_FIELDS)
    ok_fields = True
    ok_unknown = True
    ok_ceid = True
    for gen_ in (g, g5, g6, g8, g9, g10, g12):
        ceids = [int(x["ceid"]) for x in gen_._candidates]
        if any(b <= a for a, b in zip(ceids, ceids[1:])):
            ok_ceid = False
        for ev in gen_._candidates:
            if not fields <= set(ev.keys()):
                ok_fields = False
            if bool(ev.get("posterior")) == bool(ev.get("tile_unknown")):
                ok_unknown = False
            if ev["kind"] != "meld_claim":
                ok_fields = False
    check("all candidates superset of CandidateEvent fields", ok_fields)
    check("tile_unknown iff posterior empty", ok_unknown)
    check("ceid strictly increasing per generator", ok_ceid)

    # ---- 14. 确定性：同输入两遍 → sha256 相同 ----
    def run_once():
        gg = GC.GangCandidateGenerator()
        gg.observe_frame(1.0, hand_tiles=["5万"] * 4 + ["2条", "3条"])
        gg.observe_frame(1.5, hand_tiles=["2条", "3条"])
        gg.observe_frame(10.0, hand_tiles=None, rows=rows_at("下家", "北风", 3))
        gg.observe_frame(10.5, hand_tiles=None, rows=rows_at("下家", "北风", 4))
        gg.observe_ledger(ledger_p1)
        return gg.finalize(12.0)

    d1, d2 = run_once(), run_once()
    check("deterministic sha256 across two runs", d1["sha256"] == d2["sha256"] and len(d1["sha256"]) == 64)
    check("deterministic candidate JSON equal",
          json.dumps(d1["candidates"], sort_keys=True, ensure_ascii=False)
          == json.dumps(d2["candidates"], sort_keys=True, ensure_ascii=False))

    # ---- 15. run_shadow 开：启用并产候选 ----
    sh = GC.run_shadow(
        [{"t": 1.0, "hand": ["5万"] * 4 + ["2条"], "rows": []},
         {"t": 1.5, "hand": ["2条"], "rows": []}],
        env={GC.SHADOW_FLAG: "1"},
    )
    check("run_shadow enabled on flag", sh["enabled"] is True and sh["summary"]["n_candidates"] == 1
          and sh["summary"]["tiers"]["B"] == 1, json.dumps(sh["summary"], ensure_ascii=False))

    # ---- 16. DD 联调辅助函数（同刻窗 / 先验碰 / 轨迹跨度 / 全证据入口）----
    m_peng = {"id": 1, "t": 10.0, "player": "我", "action": "peng", "tile": "5筒"}
    m_gang_same_t = {"id": 2, "t": 10.6, "player": "我", "action": "ming_gang", "tile": "5筒"}
    m_gang_late = {"id": 3, "t": 15.0, "player": "我", "action": "ming_gang", "tile": "5筒"}
    melds3 = [m_peng, m_gang_same_t, m_gang_late]
    check("same_time_peng_duplicate within 1s", GC.same_time_peng_duplicate(m_gang_same_t, melds3) is True)
    check("same_time_peng_duplicate outside 1s", GC.same_time_peng_duplicate(m_gang_late, melds3) is False)
    check("prior_peng_same_tile for later gang", GC.prior_peng_same_tile(m_gang_late, melds3) is True)
    check("prior_peng_same_tile false for same-time", GC.prior_peng_same_tile(m_gang_same_t, melds3) is False)
    check("track_first_t_span <2 slots -> None", GC.track_first_t_span([1, 2], {"1": {"first_t": 1.0}}) is None)
    check("track_first_t_span value", GC.track_first_t_span(
        [1, 2, 3], {"1": {"first_t": 1.0}, "2": {"first_t": 1.2}, "3": {"first_t": 4.0}}) == 3.0)
    full = GC.gang_source_for_ledger_meld(
        m_gang_late, melds3, slots={"1": {"first_t": 15.0}, "2": {"first_t": 15.1}},
        claimed_tiles=[])
    check("gang_source_for_ledger_meld late -> peng_upgrade",
          full["gang_source"] == "peng_upgrade" and full["gang_ledger_effect"]["rows"] == 0
          and "peng_upgrade_3to4" in full["evidence_codes"], json.dumps(full, ensure_ascii=False))
    full2 = GC.gang_source_for_ledger_meld(
        m_gang_same_t, melds3, slots={}, claimed_tiles=["5筒"])
    check("gang_source_for_ledger_meld same-t dup wins",
          full2["gang_source"] == "duplicate_of_peng" and full2["tier"] == "C", json.dumps(full2, ensure_ascii=False))

    print(f"\nTOTAL FAILED = {len(FAILED)}")
    for f in FAILED:
        print("  FAILED:", f)
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
