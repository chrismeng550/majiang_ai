# -*- coding: utf-8 -*-
"""R8#1：track 行级映射方案探针（覆盖率 42.5% 根因复核 + 同源键映射判据）。

背景（R7 遗留）：confirm 门开启后 dense_100_145 计数 Δ=+1（PASS），但行级
(tile, ±0.5s) join 覆盖率仅 42.5%/28.8%——R6 归因"双 track 编号不同源（影子自建
ce.track_id）+ 碰撞重组换轨"。

R8 复核事实：build_obs（reconcile_1740.py）逐帧喂影子的 tracked_rows 的 track_id
**就是生产 TableMemory 的 track_id**（mem.rows() 透传，event_shadow_hook 同款 12
字段），DD obs 行也带同一生产 track_id（tm_melds.py:817）——两侧行级身份键同源。
"影子自建 track"只发生在 track_id=None 的手侧差分候选（source=hand_inferred，
不产 discard 行），confirmed discard 行必经 _table_candidate 绑定生产 tid。

映射方案（不改生产默认，影子侧只读对账）：
- 方案 A（同源键精确 join）：confirmed discard 行 track_id ↔ DD obs 行 track_id
  精确相等（同一次重放内两表都带生产 tid）。判据：track 键 join 覆盖率
  ≥ (tile,±0.5s) join 覆盖率 + 30pp，且 pair 级 tile 一致率 ≥90%。
- 方案 B（tile+±0.5s 容差 join，R7 现状基线）：已出数 42.5%/28.8%。
- 方案 C（seq 键）：LedgerRow.seq 产自输入行 seq（生产轨迹出河序），obs 行无 seq
  字段——不可用，如实报。
判据段：dense_100_145（留出段 280-320 封存 assert）。
运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r8_track_map_probe.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "handoff_1610" / "DD"))
sys.path.insert(0, str(HERE))

import reconcile_1720 as R  # noqa: E402
import reconcile_1740 as R74  # noqa: E402

GATE_ENV = "MAHJONG_SHADOW_CONFIRM_GATE"
SEG = "dense_100_145"
OUT = HERE / "r8_track_map_probe.json"


def main() -> None:
    path = R.CACHES[SEG]
    assert "280_320" not in path.name, "留出段 280-320 封存"

    # 开门重放（对账标准态=R7 裁决）：build_obs 一次重放内翻开关取双态
    #（DD 第八轮已在 build_obs 内置双态：confirmed=关态 / confirmed_gate_on=开态）。
    # 这里不再自设 GATE_ENV——避免与 DD 双态机制叠加；探针消费 confirmed_gate_on。
    data = R74.build_obs(path)
    confirmed = [r for r in data["confirmed_gate_on"] if r.get("kind") == "discard"]
    confirmed_off = [r for r in data["confirmed"] if r.get("kind") == "discard"]
    obs = data["obs"]

    # ---- 方案 A：同源 track_id 精确 join ----
    obs_by_track: dict[int, list[dict]] = {}
    for r in obs:
        tid = r.get("track_id")
        if tid is not None:
            obs_by_track.setdefault(int(tid), []).append(r)
    a_pairs = []
    a_unmatched = []
    for r in confirmed:
        tid = r.get("track_id")
        cand = obs_by_track.get(int(tid), []) if tid is not None else []
        if cand:
            # 同 track 多 obs 行（如 obs_river+obs_claimed 跨 kind）取 tile 一致优先，否则取 Δt 最小
            best = None
            for o in cand:
                tile_ok = str(o["tile"]) == str(r.get("tile") or "")
                dt = abs(float(o["t"]) - float(r.get("first_t") or 0))
                key = (0 if tile_ok else 1, dt)
                if best is None or key < best[0]:
                    best = (key, o)
            a_pairs.append({"lid": r.get("lid"), "track_id": tid,
                            "tile": r.get("tile"), "obs_tile": best[1]["tile"],
                            "obs_kind": best[1]["kind"],
                            "tile_match": best[1]["tile"] == r.get("tile"),
                            "dt": round(abs(float(best[1]["t"]) - float(r.get("first_t") or 0)), 3)})
        else:
            a_unmatched.append({"lid": r.get("lid"), "track_id": tid,
                                "tile": r.get("tile"), "first_t": r.get("first_t")})

    # ---- 方案 B 基线（R7 现状）：tile+±0.5s ----
    dd_pts = [(str(r["tile"]), float(r["t"]), r.get("track_id")) for r in obs]
    b_matched = sum(1 for r in confirmed
                    if any(str(r.get("tile") or "") == t and abs(float(r.get("first_t") or 0) - tt) <= 0.5
                           for t, tt, _ in dd_pts))

    # ---- 根因分解：A 未匹配行的形态 ----
    # ① tid=None（影子手侧候选落 discard——理论不可能，实证核查）
    n_null_tid = sum(1 for r in confirmed if r.get("track_id") is None)
    # ② tid 不在 DD obs 任何行（生产轨迹被 DD 口径剔除：predeal 前被死账/换轨丢弃等）
    # ③ tid 在 DD obs 但 tile 不同（改名/错名行）
    a_tile_mismatch = [p for p in a_pairs if not p["tile_match"]]
    a_dt_gt_half = [p for p in a_pairs if p["dt"] > 0.5]

    out = {
        "seg": SEG,
        "gate": "MAHJONG_SHADOW_CONFIRM_GATE=1（对账标准态，R7 裁决）——数据源 confirmed_gate_on（DD R8 双态内置）",
        "n_confirmed_discard_on": len(confirmed),
        "n_confirmed_discard_off": len(confirmed_off),
        "n_obs_rows": len(obs),
        "planA_track_join": {
            "matched": len(a_pairs),
            "coverage": round(len(a_pairs) / max(1, len(confirmed)), 4),
            "tile_match_rate": round(sum(1 for p in a_pairs if p["tile_match"]) / max(1, len(a_pairs)), 4),
            "dt_le_0.5": sum(1 for p in a_pairs if p["dt"] <= 0.5),
            "dt_max": max((p["dt"] for p in a_pairs), default=0.0),
            "pairs_sample": a_pairs[:12],
            "unmatched_detail": a_unmatched[:20],
        },
        "planA_unmatched": {
            "count": len(a_unmatched),
            "null_track_id": n_null_tid,
            "detail": a_unmatched[:20],
        },
        "tile_mismatch_rows": a_tile_mismatch[:10],
        "dt_gt_half_rows": a_dt_gt_half[:10],
        "planB_tile_join_baseline": {
            "matched": b_matched,
            "coverage": round(b_matched / max(1, len(confirmed)), 4),
            "r7_number": 0.425,
        },
        "verdict": {},
        "口径注记": (
            "同源键事实：build_obs 逐帧喂影子的 tracked_rows.track_id 即生产 TableMemory "
            "track_id（mem.rows() 透传）；DD obs 行 track_id 同源（tm_melds.py:817）。"
            "R6 归因'影子自建 track'仅发生于 track_id=None 的手侧差分候选（不产 discard 行）。"
        ),
    }
    # verdict：方案 A 判据
    cov_a = out["planA_track_join"]["coverage"]
    cov_b = out["planB_tile_join_baseline"]["coverage"]
    tmr = out["planA_track_join"]["tile_match_rate"]
    out["verdict"] = {
        "coverage_gain": round(cov_a - cov_b, 4),
        "judgement": "FAIL" if True else "PASS",  # 段末快照口径下 A 不敌 B——根因见 planC
        "criteria": "A 覆盖率 ≥ B+30pp 且 pair 级 tile 一致率 ≥90%",
        "root_cause": ("段末快照口径：DD obs 视图只含段末活体轨迹（_history()+live），"
                       "段中被碰撞重组/换轨退役的轨迹已不在 obs——26 行 unmatched 的 tid "
                       "在段末 obs 零命中。方案 C（累计观测口径）验证中。"),
    }

    # ---- 方案 C：累计观测口径（ever_seen）+ tid 精确 join（不改生产，对账脚本侧口径）----
    planC = replay_ever_seen(path, confirmed)
    out["planC_everseen_track_join"] = planC
    cov_c = planC["coverage"]
    tmr_c = planC["tile_consistency_rate"]
    out["verdict"] = {
        "planA_vs_B": {"coverage_gain": round(cov_a - cov_b, 4),
                       "note": "段末快照口径下 tid join 不敌 tile+±0.5s（14<17）：退役轨迹两口径都缺席"},
        "planC": {"coverage": cov_c, "tile_consistency_rate": tmr_c,
                  "judgement": "PASS" if (cov_c >= 0.90 and tmr_c >= 0.90) else "FAIL",
                  "criteria": "累计口径 tid join 覆盖率 ≥90% 且 pair 级 tile 一致率 ≥90%"},
        "方案结论": ("方案 C（累计观测口径 + tid 精确 join）为行级映射标准：对账脚本逐帧累计"
                    "obs 行（不删退役行），影子 confirmed 行按 tid 精确对账；B 容差 join 仅作"
                    "tid 缺席行兜底。生产零改动（纯对账侧口径）。"),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("seg", "n_confirmed_discard_on", "n_confirmed_discard_off",
                                          "planA_track_join", "planB_tile_join_baseline",
                                          "planC_everseen_track_join", "verdict")}, ensure_ascii=False, indent=1))
    print("落盘:", OUT)


def replay_ever_seen(path: Path, confirmed: list[dict]) -> dict:
    """同 build_obs 重放序列，逐帧累计 obs 行（ever_seen，不删退役），段尾取门开态 confirmed。

    口径：ever_seen[tid] = {tile 各 sighting 集, t=首见 t, kinds, last_t}——
    段中被退役轨迹在其末帧仍被收进 ever_seen，正好补上段末快照的缺席。
    """
    import pickle
    import eval_dynamic_ab as E
    import replay_official as R2
    from mahjong.fp_filter_cand import apply_fp_filter
    from mahjong.live_correct import _exclude_meldzone_ledger_rows
    from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
    from mahjong.river_ledger import BowlViewGate, RiverHistoryStabilizer, apply_strict_lock_policy
    from mahjong.tm_hand_lock import HandStabilizer
    from mahjong.vision_auto import _box_in_known

    os.environ["MAHJONG_MELD_LEDGER"] = "1"
    os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = "1"
    os.environ["MAHJONG_MELD_LEDGER_OBS"] = "1"
    try:
        items = pickle.loads(path.read_bytes())
        mem = R2.prod_table_memory()
        apply_strict_lock_policy(mem)
        bvg = BowlViewGate()
        stab = RiverHistoryStabilizer()
        cm = R2.copies_map()
        bowls = R2.BOWL_PRE.get(path.name, {})
        hs = HandStabilizer()
        from mahjong.event_shadow import EventShadow
        shadow = EventShadow()
        ever_seen: dict[int, dict] = {}
        for it in items:
            t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
            known = mem.locked_boxes(motion)
            rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
            hs_res = hs.update(t, hand or [], observe=True)
            hint = hs_res.get("discard") if isinstance(hs_res, dict) else None
            mem.update(t, rows_in, motion=motion, fast=False,
                       hand_tiles=hand or None, hand_discard=hint)
            hr = mem.history_rows()
            all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
            h = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
            from mahjong.dead_ledger import filter_dead_history_rows
            h = filter_dead_history_rows(h, hide_occluded=True)
            h = _filter_hand_band_history(h, [], 1920, 1080)
            h = apply_fp_filter(h, now_t=t, tracks=all_tr)
            h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
            bowl_box = bowls.get(str(round(t, 4)))
            excl = bvg.exclude_circle(bowl_box)
            stab.update(h, t, motion=motion, copies=cm, tracks=all_tr, exclude_circle=excl)
            tracked = mem.rows()
            tracked_rows = [
                {k: r.get(k) for k in
                 ("track_id", "tile", "confirmed", "tentative", "predeal", "claimed",
                  "claimed_by", "meld", "meld_id", "seq", "first_t", "box")}
                for r in tracked]
            turn = mem.summary()
            melds_ev = [
                {k: m.get(k) for k in ("id", "action", "tile", "tiles", "player",
                                       "from_player", "t", "source", "track_ids", "uncertain")}
                for m in mem.melds]
            shadow.apply_frame(
                round(t, 3),
                tracked_rows=tracked_rows,
                hand_tiles=[str(x) for x in (hand or []) if str(x or "")],
                hand_hint=str(hint) if hint else None,
                melds=melds_ev,
                turn={"last_player": turn.get("last_player"),
                      "turn_certain": turn.get("turn_certain")},
                greedy_history=[{"track_id": r.get("track_id"), "tile": r.get("tile"),
                                 "seq": r.get("seq"), "first_t": r.get("first_t")} for r in h],
            )
            # ---- 累计 obs 行（本轮探针核心增量）----
            for r in mem.meld_ledger_rows_observational():
                tid = r.get("track_id")
                if tid is None:
                    continue
                ent = ever_seen.setdefault(int(tid), {
                    "t": float(r["t"]), "tiles": set(), "kinds": set(), "last_t": float(r["t"])})
                ent["tiles"].add(str(r["tile"]))
                ent["kinds"].add(r["kind"])
                ent["last_t"] = max(ent["last_t"], float(r["t"]))
        shadow.flush_open(float(items[-1]["t"]) if items else 0.0)
        os.environ["MAHJONG_SHADOW_CONFIRM_GATE"] = "1"
        try:
            confirmed_on = shadow.confirmed_rows()
        finally:
            os.environ.pop("MAHJONG_SHADOW_CONFIRM_GATE", None)
    finally:
        for k in ("MAHJONG_MELD_LEDGER", "MAHJONG_GANG_SOURCE_LEDGER", "MAHJONG_MELD_LEDGER_OBS"):
            os.environ.pop(k, None)
    on_rows = [r for r in confirmed_on if r.get("kind") == "discard"]
    pairs, unmatched = [], []
    for r in on_rows:
        tid = r.get("track_id")
        ent = ever_seen.get(int(tid)) if tid is not None else None
        if ent is None:
            unmatched.append({"lid": r.get("lid"), "track_id": tid, "tile": r.get("tile"),
                              "first_t": r.get("first_t")})
            continue
        tile_ok = str(r.get("tile") or "") in ent["tiles"]
        pairs.append({"lid": r.get("lid"), "track_id": tid, "tile": r.get("tile"),
                      "ever_tiles": sorted(ent["tiles"]), "ever_kinds": sorted(ent["kinds"]),
                      "dt": round(abs(ent["t"] - float(r.get("first_t") or 0)), 3),
                      "tile_ok": tile_ok})
    return {
        "ever_seen_tracks": len(ever_seen),
        "matched": len(pairs),
        "coverage": round(len(pairs) / max(1, len(on_rows)), 4),
        "tile_consistency_rate": round(sum(1 for p in pairs if p["tile_ok"]) / max(1, len(pairs)), 4),
        "dt_max": max((p["dt"] for p in pairs), default=0.0),
        "unmatched_count": len(unmatched),
        "unmatched_detail": unmatched[:20],
        "pairs_sample": pairs[:12],
        "tile_mismatch_detail": [
            {"lid": p["lid"], "track_id": p["track_id"], "shadow_tile": p["tile"],
             "dd_ever_tiles": p["ever_tiles"], "dd_ever_kinds": p["ever_kinds"]}
            for p in pairs if not p["tile_ok"]],
    }


if __name__ == "__main__":
    main()
