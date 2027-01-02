# -*- coding: utf-8 -*-
"""DD 1740 判据 1-4 复算：observational 只读视图 × Qwen 影子全量口径 + owner 对账接口。

口径（reconcile_plan_1730.md 批准后落地，方案二修正版=DD 侧 observational 视图施工，
与派工单第四轮任务 3 一致）：
- DD 侧：meld_ledger_rows_observational()（MAHJONG_MELD_LEDGER_OBS=1，观测口径）——
  obs_river 行 ↔ 影子 discard 行；obs_tentative/obs_claimed 等其余行 ↔ 影子 unknown 行。
- 影子侧：shadow_tables_<seg>.json 的 ledger_rows 全量（Qwen v2 冻结快照态）。
- 判据 1 吸收层：守恒账 absorbed 行 == 影子 meld 行（dense_100_145 原判据延续）。
- 判据 2 入河层：obs_river 行数 vs 影子 discard 行数，|Δ| ≤ max(5, 5%)。
- 判据 3 守恒等值：obs 全行数（obs_river+obs_claimed）vs 影子 discard+meld，同容差。
- 判据 4 原因码映射：obs reason_code × 影子 reason_code 按 reason_codes v1.1 §3 表，
  映射不到的行单独列表（不静默）。
- owner 对账接口（任务 4）：DD obs 行 owner × 影子 resolution owner 按
  (tile, |Δt|≤1.0s) join → agree/disagree/dd_unknown/sh_unknown 四栏计数。

留出段纪律：280_320 封存（assert 拒载）。
运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1610/DD/reconcile_1740.py [段名...]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import reconcile_1720 as R  # noqa: E402  （复用缓存重放与影子装载）

# reason_codes v1.1 §3：DD obs reason_code → 影子 v2 reason_code 候选（多对一映射）
REASON_MAP = {
    "owner_unresolved": {"meld_prev_owner_unknown", "hand_inferred_no_track",
                         "expired_unsettled", "hint_unmatched", "hint_expired_f8", ""},
    "tentative_unconfirmed": {"expired_unsettled", "no_tile_evidence", "hand_inferred_no_track"},
    "from_player_unknown": {"meld_prev_owner_unknown"},
    "no_prev_evidence": {"meld_no_prev_track"},
    None: set(),  # 已识别归属行不需要映射
}
OBS_KIND_TO_SH_KIND = {
    "obs_river": "discard",
    "obs_claimed": "meld",      # 被拿走弃牌 ↔ 影子 meld 吸收
    "obs_meld_member": "meld",
    "obs_tentative": "unknown",
    "obs_predeal": None,        # 影子无对应（影子侧不收 predeal），单独计数
}


def build_obs(cache_path: Path) -> dict:
    """重放整段后同时取守恒账行、观测行与 DS confirmed_rows()（同一 mem 态）。

    内联与 reconcile_1720.dd_ledger_rows 相同的重放序列；每帧把与 EventShadowHook.on_frame
    同证据面的数据喂给 EventShadow.apply_frame（DD R5 复算：方案甲=DS confirmed_rows 数据源），
    段尾 flush_open + confirmed_rows()。
    """
    import os
    import pickle

    os.environ["MAHJONG_MELD_LEDGER"] = "1"
    os.environ["MAHJONG_GANG_SOURCE_LEDGER"] = "1"
    os.environ["MAHJONG_MELD_LEDGER_OBS"] = "1"
    os.environ["MAHJONG_SHADOW_CONFIRM_GATE"] = "0"
    try:
        import eval_dynamic_ab as E
        import replay_official as R2
        from mahjong.event_shadow import EventShadow
        from mahjong.fp_filter_cand import apply_fp_filter
        from mahjong.live_correct import _exclude_meldzone_ledger_rows
        from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
        from mahjong.river_ledger import BowlViewGate, RiverHistoryStabilizer, apply_strict_lock_policy
        from mahjong.tm_hand_lock import HandStabilizer
        from mahjong.vision_auto import _box_in_known

        items = pickle.loads(cache_path.read_bytes())
        mem = R2.prod_table_memory()
        apply_strict_lock_policy(mem)
        bvg = BowlViewGate()
        stab = RiverHistoryStabilizer()
        cm = R2.copies_map()
        bowls = R2.BOWL_PRE.get(cache_path.name, {})
        hs = HandStabilizer()
        shadow = EventShadow()   # DD R5：方案甲数据源（DS 施工的确认入河口径视图）
        # DD 第九轮任务1：方案C累计观测口径（ever_seen，DS R8 r8_track_map_plan.md 裁定的
        # 行级映射标准）——逐帧累计 obs 行按 tid 聚合不删退役轨迹，补段末快照缺席（26/40 根因）。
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
            h = stab.update(h, t, motion=motion, copies=cm, tracks=all_tr, exclude_circle=excl)
            # ---- 影子逐帧证据面（同 EventShadowHook.on_frame 字段构造，纯读 mem）----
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
            # ---- 方案C累计：逐帧 obs 行按 tid 聚合（不删退役轨迹，对账脚本侧口径）----
            for orow in mem.meld_ledger_rows_observational():
                otid = orow.get("track_id")
                if otid is None:
                    continue
                ent = ever_seen.setdefault(int(otid), {
                    "t": float(orow["t"]), "tiles": set(), "kinds": set(),
                    "last_t": float(orow["t"])})
                ent["tiles"].add(str(orow["tile"]))
                ent["kinds"].add(orow["kind"])
                ent["last_t"] = max(ent["last_t"], float(orow["t"]))
        shadow.flush_open(float(items[-1]["t"]) if items else 0.0)
        cons = mem.meld_ledger_rows()
        obs = mem.meld_ledger_rows_observational()
        confirmed = shadow.confirmed_rows()
        # DD 第八轮任务1：DS confirm 门开态（MAHJONG_SHADOW_CONFIRM_GATE=1，对账标准态）。
        # 门在 confirmed_rows() 调用时读取 env（纯读视图收窄，不改五表不重放）——
        # 同一 mem/shadow 态上翻开关直接取第二态，重放只跑一次。
        os.environ["MAHJONG_SHADOW_CONFIRM_GATE"] = "1"
        confirmed_gate_on = shadow.confirmed_rows()
        os.environ["MAHJONG_SHADOW_CONFIRM_GATE"] = "0"
        melds = [dict(m) for m in mem.melds]
    finally:
        os.environ.pop("MAHJONG_MELD_LEDGER", None)
        os.environ.pop("MAHJONG_GANG_SOURCE_LEDGER", None)
        os.environ.pop("MAHJONG_MELD_LEDGER_OBS", None)
        os.environ.pop("MAHJONG_SHADOW_CONFIRM_GATE", None)
    return {"cons": cons, "obs": obs, "confirmed": confirmed,
            "confirmed_gate_on": confirmed_gate_on, "melds": melds,
            "ever_seen": ever_seen, "n_frames": len(items)}


def main() -> None:
    names = sys.argv[1:] or ["dense_100_145"]
    out = {}
    for name in names:
        path = R.CACHES[name]
        assert "280_320" not in path.name, "留出段 280-320 封存"
        shadow = R.load_shadow_tables(name)
        sh_rows = shadow.get("ledger_rows") or []
        sh_discard = [r for r in sh_rows if r.get("kind") == "discard"]
        sh_meld = [r for r in sh_rows if r.get("kind") == "meld"]
        sh_unknown = [r for r in sh_rows if r.get("kind") == "unknown"]
        data = build_obs(path)
        obs = data["obs"]
        cons = data["cons"]
        confirmed = data["confirmed"]   # DS R5 confirmed_rows()（方案甲数据源）
        confirmed_gate_on = data["confirmed_gate_on"]  # DD 第八轮：门开态（对账标准态）
        confirmed_discard_rows = [r for r in confirmed if r.get("kind") == "discard"]
        # confirmed 子集分面（DS 口径：discard=settled 落定 / unknown=confirmed_names>0）
        cf_discard = [r for r in confirmed if r.get("kind") == "discard"]
        cf_unknown = [r for r in confirmed if r.get("kind") == "unknown"]
        cf_on_discard = [r for r in confirmed_gate_on if r.get("kind") == "discard"]
        cf_on_unknown = [r for r in confirmed_gate_on if r.get("kind") == "unknown"]
        by_kind = {}
        for r in obs:
            by_kind.setdefault(r["kind"], []).append(r)
        obs_river = by_kind.get("obs_river", [])
        obs_claimed = by_kind.get("obs_claimed", [])
        obs_tent = by_kind.get("obs_tentative", [])
        cons_absorbed = [r for r in cons if r["kind"] == "absorbed"]

        # 判据 1 吸收层：守恒账 absorbed == 影子 meld 行（v1 表 meld 行=claim 型副露全量）
        c1_dd, c1_sh = len(cons_absorbed), len(sh_meld)
        c1 = "PASS" if c1_dd == c1_sh else "DIFF"
        # DD 第九轮任务2：判据 1 差行按行数归一——GANG_SOURCE_LEDGER=1 下 DD 杠类
        # 4 张组产 gang_skipped 审计行（0 笔打牌），影子侧 v1 表 meld 行含全部 claim 型副露
        # （含杠类）。归一式：DD absorbed + DD gang_skipped == 影子 meld（行数对齐）。
        cons_gang_skipped = [r for r in cons if r["kind"] == "gang_skipped"]
        c1_dd_normalized = c1_dd + len(cons_gang_skipped)
        c1_normalized = "PASS" if c1_dd_normalized == c1_sh else "FAIL"
        # 判据 2 入河层（方案甲主判据）：obs_river vs DS confirmed_rows 的 discard 面
        c2_dd, c2_sh = len(obs_river), len(cf_discard)
        c2_tol = max(5, round(0.05 * max(c2_dd, c2_sh)))
        c2_delta = c2_dd - c2_sh
        c2 = "PASS" if abs(c2_delta) <= c2_tol else "FAIL"
        # 判据 3 守恒等值（方案甲）：obs_river+obs_claimed vs cf_discard+sh_meld
        c3_dd, c3_sh = len(obs_river) + len(obs_claimed), len(cf_discard) + len(sh_meld)
        c3_tol = max(5, round(0.05 * max(c3_dd, c3_sh)))
        c3_delta = c3_dd - c3_sh
        c3 = "PASS" if abs(c3_delta) <= c3_tol else "FAIL"
        # DD 第八轮任务1：门开态（MAHJONG_SHADOW_CONFIRM_GATE=1，对账标准态）复算判据 2/3。
        # 分母不改纪律：门只收窄影子侧（confirmed_names≥2 的"2 帧一致"对齐门），DD obs 侧分母不动。
        c2g_dd, c2g_sh = len(obs_river), len(cf_on_discard)
        c2g_tol = max(5, round(0.05 * max(c2g_dd, c2g_sh)))
        c2g_delta = c2g_dd - c2g_sh
        c2g = "PASS" if abs(c2g_delta) <= c2g_tol else "FAIL"
        c3g_dd, c3g_sh = len(obs_river) + len(obs_claimed), len(cf_on_discard) + len(sh_meld)
        c3g_tol = max(5, round(0.05 * max(c3g_dd, c3g_sh)))
        c3g_delta = c3g_dd - c3g_sh
        c3g = "PASS" if abs(c3g_delta) <= c3g_tol else "FAIL"
        # DD 第九轮任务1：方案C累计观测 tid join 复算行级覆盖（替代 ±0.5s 容差旧口径）。
        # 依据 DS R8 r8_track_map_plan.md：两侧行级 tid 天然同源（build_obs 喂影子 tid=生产
        # TableMemory tid）；42.5% 旧口径真根因=段末快照漏退役轨迹（26/40）+容差机械误差。
        # 分桶：planC_matched（tile 一致）/ shadow_confirmed_dd_tentative（DD 侧该 tid 仅
        # tentative 观测，影子在其上落定——两侧确认门槛差真值残留）/ unmatched（应 0）。
        ever_seen = data["ever_seen"]
        pc_matched, pc_tentative_bucket, pc_unmatched = [], [], []
        for r in cf_on_discard:
            tid = r.get("track_id")
            ent = ever_seen.get(int(tid)) if tid is not None else None
            if ent is None:
                pc_unmatched.append({"lid": r.get("lid"), "track_id": tid,
                                     "tile": r.get("tile"), "first_t": r.get("first_t")})
                continue
            if "obs_tentative" in ent["kinds"] and ent["kinds"] <= {"obs_tentative", "obs_river"} \
                    and str(r.get("tile") or "") not in ent["tiles"]:
                pc_tentative_bucket.append({
                    "lid": r.get("lid"), "track_id": tid, "shadow_tile": r.get("tile"),
                    "dd_ever_tiles": sorted(ent["tiles"]), "dd_ever_kinds": sorted(ent["kinds"])})
                continue
            pc_matched.append({"lid": r.get("lid"), "track_id": tid, "tile": r.get("tile"),
                               "ever_tiles": sorted(ent["tiles"]),
                               "tile_ok": str(r.get("tile") or "") in ent["tiles"]})
        pc_total = len(cf_on_discard)
        pc_cov = round((len(pc_matched) + len(pc_tentative_bucket)) / max(1, pc_total), 4)
        pc_tile_rate = round(sum(1 for p in pc_matched if p["tile_ok"]) / max(1, len(pc_matched)), 4)
        # 判据 4 原因码映射：obs 行 reason_code 全部可映射到影子候选集合（未映射单独列表）
        unmapped = []
        for r in obs:
            rc = r.get("reason_code")
            if rc is None:
                continue
            if rc not in REASON_MAP:
                unmapped.append({"kind": r["kind"], "reason_code": rc})
        c4 = "PASS" if not unmapped else f"UNMAPPED={len(unmapped)}"
        # owner 对账接口（任务 4）：(tile, |Δt|≤1.0s) join
        sh_res_by_tile_t = [(str(r.get("tile") or ""), float(r.get("first_t") or 0.0),
                             str(r.get("owner") or "")) for r in sh_rows]
        agree = disagree = dd_unknown = sh_unknown_join = 0
        details = []
        known_rows_detail = []
        for r in obs_river + obs_claimed:
            if r["owner"] is None:
                dd_unknown += 1
                continue
            join = [s for s in sh_res_by_tile_t
                    if s[0] == r["tile"] and abs(s[1] - float(r["t"])) <= 1.0 and s[2]]
            if not join:
                sh_unknown_join += 1
                known_rows_detail.append({"tile": r["tile"], "t": r["t"], "dd_owner": r["owner"],
                                          "kind": r["kind"], "join": "shadow_owner_empty"})
                continue
            sh_owner = join[0][2]
            if sh_owner == r["owner"]:
                agree += 1
            else:
                disagree += 1
                details.append({"tile": r["tile"], "t": r["t"], "dd": r["owner"], "sh": sh_owner})
            known_rows_detail.append({"tile": r["tile"], "t": r["t"], "dd_owner": r["owner"],
                                      "kind": r["kind"], "join": sh_owner})
        seg_out = {
            "n_frames": data["n_frames"],
            "cons": {"absorbed": len(cons_absorbed),
                     "river": sum(1 for r in cons if r["kind"] == "river")},
            "obs_kind_counts": {k: len(v) for k, v in sorted(by_kind.items())},
            "shadow": {"discard": len(sh_discard), "meld": len(sh_meld), "unknown": len(sh_unknown)},
            "ds_confirmed_rows": {"discard": len(cf_discard), "unknown": len(cf_unknown),
                                  "total": len(confirmed)},
            # DD 第八轮：门开态（对账标准态）——视图收窄只影响影子侧，DD obs 分母不变
            "ds_confirmed_rows_gate_on": {"discard": len(cf_on_discard),
                                          "unknown": len(cf_on_unknown),
                                          "total": len(confirmed_gate_on)},
            "criteria": {
                "c1_absorbed_layer": {"dd": c1_dd, "shadow": c1_sh, "verdict": c1,
                                      "note": "影子侧=v1 表 meld 行（claim 型副露全量）",
                                      # DD 第九轮任务2：按行数归一（absorbed+gang_skipped vs meld）
                                      "dd_normalized": c1_dd_normalized,
                                      "gang_skipped_rows": len(cons_gang_skipped),
                                      "normalized_verdict": c1_normalized,
                                      "normalized_note": "GANG_SOURCE_LEDGER=1 下 DD 杠类 0 笔审计行"
                                                         " gang_skipped 单独计数，归一式 "
                                                         "absorbed+gang_skipped==meld（行数对齐）"},
                "c2_river_layer": {"dd": c2_dd, "shadow": c2_sh, "delta": c2_delta,
                                   "tol": c2_tol, "verdict": c2,
                                   "note": "方案甲主判据：影子侧=DS confirmed_rows discard 面"},
                "c3_conservation_obs": {"dd": c3_dd, "shadow": c3_sh, "delta": c3_delta,
                                        "tol": c3_tol, "verdict": c3,
                                        "note": "方案甲：cf_discard+sh_meld"},
                "c4_reason_map": {"unmapped": unmapped, "verdict": c4},
            },
            # DD 第八轮任务1：门开态判据 2/3（对账标准态）
            "criteria_gate_on": {
                "c2_river_layer": {"dd": c2g_dd, "shadow": c2g_sh, "delta": c2g_delta,
                                   "tol": c2g_tol, "verdict": c2g,
                                   "note": "MAHJONG_SHADOW_CONFIRM_GATE=1：影子侧=confirm 门开态"
                                           " discard 面（confirmed_names≥2 对齐 DD 2帧一致门）"},
                "c3_conservation_obs": {"dd": c3g_dd, "shadow": c3g_sh, "delta": c3g_delta,
                                        "tol": c3g_tol, "verdict": c3g,
                                        "note": "门开态：cf_on_discard+sh_meld"},
                "denominator_note": "分母不改纪律：门只收窄影子侧视图，DD obs 侧分母不动",
            },
            # DD 第九轮任务1：方案C行级映射（累计观测 tid join，替代 ±0.5s 容差旧口径）
            "planC_row_mapping": {
                "source": "DS R8 r8_track_map_plan.md（行级映射标准，两侧行级 tid 同源）",
                "total_confirmed_gate_on": pc_total,
                "planC_matched": len(pc_matched),
                "planC_tile_match": sum(1 for p in pc_matched if p["tile_ok"]),
                "shadow_confirmed_dd_tentative": len(pc_tentative_bucket),
                "unmatched": len(pc_unmatched),
                "coverage": pc_cov,
                "tile_consistency_rate": pc_tile_rate,
                "tile_consistency_excl_tentative_bucket": round(
                    sum(1 for p in pc_matched if p["tile_ok"]) / max(1, len(pc_matched)), 4),
                "criteria": {"coverage_pass": pc_cov >= 0.90,
                             "unmatched_zero": len(pc_unmatched) == 0,
                             "note": "覆盖率≥90% PASS；unmatched>0 即映射缺陷显式 FAIL；"
                                     "tentative 桶 5 行型=两侧确认门槛差真值残留（DS R8 §3 定性），"
                                     "归属指标分母是否计入留 GT OPEN 后 C1 复判裁决"},
                "tentative_bucket_detail": pc_tentative_bucket[:10],
                "unmatched_detail": pc_unmatched[:10],
            },
            "owner_reconciliation": {"agree": agree, "disagree": disagree,
                                     "dd_unknown": dd_unknown, "shadow_unjoined": sh_unknown_join,
                                     "disagree_detail": details[:20],
                                     # DD 1740-R3 任务3：双指标拆分——
                                     # known 率 = DD obs 行 owner 有值占比（DD 侧归属能力度量）
                                     # agree 率 = join 到影子 owner 行中一致占比（双源一致度量）
                                     "denominator_note": "known 率分母=obs_river+obs_claimed 全行；"
                                                         "agree 率分母=join 到影子 owner 有值的行",
                                     "dd_unknown_river": sum(1 for r in obs_river if r["owner"] is None),
                                     "dd_unknown_claimed": sum(1 for r in obs_claimed if r["owner"] is None),
                                     "known_denominator": len(obs_river) + len(obs_claimed),
                                     "known_rate": round((len(obs_river) + len(obs_claimed) - dd_unknown)
                                                         / max(1, len(obs_river) + len(obs_claimed)), 4),
                                     "agree_denominator": agree + disagree,
                                     "agree_rate": round(agree / max(1, agree + disagree), 4),
                                     "known_rows_detail": known_rows_detail[:10]},
        }
        # 归因附表：影子 confirmed discard vs DD obs 双向 join（R3 深化）
        dd_obs_pts = [(str(r["tile"]), float(r["t"])) for r in obs]
        cf_discard_all = confirmed_discard_rows
        sh_no_match = [r for r in cf_discard_all
                       if not any(t == str(r.get("tile") or "")
                                  and abs(tt - float(r.get("first_t") or 0)) <= 0.5
                                  for t, tt in dd_obs_pts)]
        cf_pts = [(str(r.get("tile") or ""), float(r.get("first_t") or 0)) for r in cf_discard_all]
        dd_only = [r for r in obs_river
                   if not any(t == str(r["tile"]) and abs(tt - float(r["t"])) <= 0.5
                              for t, tt in cf_pts)]
        # DD 第八轮：门开态归因（同口径，换 cf_on_discard 数据源）
        sh_on_no_match = [r for r in cf_on_discard
                          if not any(t == str(r.get("tile") or "")
                                     and abs(tt - float(r.get("first_t") or 0)) <= 0.5
                                     for t, tt in dd_obs_pts)]
        cf_on_pts = [(str(r.get("tile") or ""), float(r.get("first_t") or 0)) for r in cf_on_discard]
        dd_on_only = [r for r in obs_river
                      if not any(t == str(r["tile"]) and abs(tt - float(r["t"])) <= 0.5
                                 for t, tt in cf_on_pts)]
        seg_out["attribution"] = {
            "shadow_discard_no_dd_match": len(sh_no_match),
            "shadow_no_match_10s_bins": {str(k): v for k, v in sorted(
                Counter(int(float(r.get("first_t") or 0) // 10) * 10 for r in sh_no_match).items())},
            "dd_river_no_confirmed_match": len(dd_only),
            # 门开态归因（DD 第八轮）
            "gate_on_shadow_discard_no_dd_match": len(sh_on_no_match),
            "gate_on_dd_river_no_confirmed_match": len(dd_on_only),
            # DD 1740-R4 任务1（大脑裁决：甲-2 双向覆盖率只作辅助并报，不替代判据 2 分母）：
            # confirmed→obs 覆盖率 = 影子 confirmed discard 行在 (tile,±0.5s) 上能匹配到
            # DD obs 任意行的比例（影子行被 DD 口径覆盖的程度）；
            # obs→confirmed 覆盖率 = DD obs_river 行能匹配到影子 confirmed discard 的比例
            # （DD 行被影子口径覆盖的程度）。两率与判据 2 Δ 并列展示，不参与 PASS/FAIL 判定。
            "coverage_confirmed_to_obs": {
                "matched": len(cf_discard_all) - len(sh_no_match),
                "total": len(cf_discard_all),
                "rate": round((len(cf_discard_all) - len(sh_no_match)) / max(1, len(cf_discard_all)), 4)},
            "coverage_obs_to_confirmed": {
                "matched": len(obs_river) - len(dd_only),
                "total": len(obs_river),
                "rate": round((len(obs_river) - len(dd_only)) / max(1, len(obs_river)), 4)},
            # DD 第八轮：门开态（对账标准态）覆盖率并报——同 (tile,±0.5s) 口径，换 confirmed_gate_on 数据源
            "coverage_gate_on_confirmed_to_obs": {
                "matched": len(cf_on_discard) - len(sh_on_no_match),
                "total": len(cf_on_discard),
                "rate": round((len(cf_on_discard) - len(sh_on_no_match))
                              / max(1, len(cf_on_discard)), 4)},
            "coverage_gate_on_obs_to_confirmed": {
                "matched": len(obs_river) - len(dd_on_only),
                "total": len(obs_river),
                "rate": round((len(obs_river) - len(dd_on_only)) / max(1, len(obs_river)), 4)},
            "note": ("两套 track 编号不同源（影子自建 ce.track_id）；默认关态影子 confirmed discard "
                     "79>DD 段尾 63（影子侧存在 DD 已废弃轨迹，归因 R3/R4 维持）。DD 第八轮：DS R7 "
                     "confirm 门（MAHJONG_SHADOW_CONFIRM_GATE=1，confirmed_names≥2 对齐 DD 2帧一致门）"
                     "开门后影子 discard 收窄至门开态新数，判据 2 门开态复算以此为准（对账标准态）；"
                     "覆盖率与 Δ 并列展示不参与判定；判据 2 分母不改（方案丙已否决，不许口径差结案）"),
        }
        out[name] = seg_out
        print(f"== {name}")
        print(f"   守恒账 absorbed={seg_out['cons']['absorbed']} river={seg_out['cons']['river']}")
        print(f"   观测视图 kind 计数: {seg_out['obs_kind_counts']}")
        print(f"   影子全量(v1) discard={len(sh_discard)} meld={len(sh_meld)} unknown={len(sh_unknown)}")
        print(f"   DS confirmed_rows: discard={len(cf_discard)} unknown={len(cf_unknown)} 总={len(confirmed)}")
        print(f"   DS confirmed_rows(GATE=1 对账标准态): discard={len(cf_on_discard)}"
              f" unknown={len(cf_on_unknown)} 总={len(confirmed_gate_on)}")
        print(f"   判据1 吸收层: DD {c1_dd} vs SH {c1_sh} → {c1}")
        print(f"   判据1 归一(行数): DD absorbed+gang_skipped {c1_dd_normalized}"
              f"（gang_skipped={len(cons_gang_skipped)}） vs SH {c1_sh} → {c1_normalized}")
        print(f"   判据2 入河层(方案甲): DD {c2_dd} vs confirmed {c2_sh} Δ={c2_delta} tol={c2_tol} → {c2}")
        print(f"   判据2 门开态(对账标准态): DD {c2g_dd} vs gate_discard {c2g_sh} Δ={c2g_delta}"
              f" tol={c2g_tol} → {c2g}")
        print(f"   判据3 守恒等值(方案甲): DD {c3_dd} vs {c3_sh} Δ={c3_delta} tol={c3_tol} → {c3}")
        print(f"   判据3 门开态(对账标准态): DD {c3g_dd} vs {c3g_sh} Δ={c3g_delta} tol={c3g_tol} → {c3g}")
        print(f"   判据4 原因码: {c4}")
        att = seg_out["attribution"]
        print(f"   覆盖率(辅助): confirmed→obs {att['coverage_confirmed_to_obs']['matched']}/"
              f"{att['coverage_confirmed_to_obs']['total']}={att['coverage_confirmed_to_obs']['rate']}  "
              f"obs→confirmed {att['coverage_obs_to_confirmed']['matched']}/"
              f"{att['coverage_obs_to_confirmed']['total']}={att['coverage_obs_to_confirmed']['rate']}")
        print(f"   覆盖率(GATE=1 门开态): confirmed→obs {att['coverage_gate_on_confirmed_to_obs']['matched']}/"
              f"{att['coverage_gate_on_confirmed_to_obs']['total']}={att['coverage_gate_on_confirmed_to_obs']['rate']}  "
              f"obs→confirmed {att['coverage_gate_on_obs_to_confirmed']['matched']}/"
              f"{att['coverage_gate_on_obs_to_confirmed']['total']}={att['coverage_gate_on_obs_to_confirmed']['rate']}")
        print(f"   行级映射(方案C 累计观测 tid join): 覆盖 {len(pc_matched)+len(pc_tentative_bucket)}/{pc_total}"
              f"={pc_cov}  tile一致 {sum(1 for p in pc_matched if p['tile_ok'])}/{len(pc_matched)}={pc_tile_rate}"
              f"  tentative桶={len(pc_tentative_bucket)}  unmatched={len(pc_unmatched)}")
        print(f"   owner 对账: agree={agree} disagree={disagree} dd_unknown={dd_unknown} "
              f"sh_unjoined={sh_unknown_join}")
        print(f"   归因: 影子 discard 无 DD 匹配 {seg_out['attribution']['shadow_discard_no_dd_match']} 行"
              f"（影子口径更宽）")
        if details:
            for d in details[:5]:
                print(f"      disagree: {d}")
    dst = HERE / "reconcile_1740.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("落盘:", dst)


if __name__ == "__main__":
    main()
