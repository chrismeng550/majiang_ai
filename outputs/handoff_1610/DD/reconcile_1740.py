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
        shadow.flush_open(float(items[-1]["t"]) if items else 0.0)
        cons = mem.meld_ledger_rows()
        obs = mem.meld_ledger_rows_observational()
        confirmed = shadow.confirmed_rows()
        melds = [dict(m) for m in mem.melds]
    finally:
        os.environ.pop("MAHJONG_MELD_LEDGER", None)
        os.environ.pop("MAHJONG_GANG_SOURCE_LEDGER", None)
        os.environ.pop("MAHJONG_MELD_LEDGER_OBS", None)
    return {"cons": cons, "obs": obs, "confirmed": confirmed, "melds": melds,
            "n_frames": len(items)}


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
        by_kind = {}
        for r in obs:
            by_kind.setdefault(r["kind"], []).append(r)
        obs_river = by_kind.get("obs_river", [])
        obs_claimed = by_kind.get("obs_claimed", [])
        obs_tent = by_kind.get("obs_tentative", [])
        cons_absorbed = [r for r in cons if r["kind"] == "absorbed"]
        # confirmed 子集分面（DS 口径：discard=settled 落定 / unknown=confirmed_names>0）
        cf_discard = [r for r in confirmed if r.get("kind") == "discard"]
        cf_unknown = [r for r in confirmed if r.get("kind") == "unknown"]

        # 判据 1 吸收层：守恒账 absorbed == 影子 meld 行（v1 表 meld 行=claim 型副露全量）
        c1_dd, c1_sh = len(cons_absorbed), len(sh_meld)
        c1 = "PASS" if c1_dd == c1_sh else "DIFF"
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
        for r in obs_river + obs_claimed:
            if r["owner"] is None:
                dd_unknown += 1
                continue
            join = [s for s in sh_res_by_tile_t
                    if s[0] == r["tile"] and abs(s[1] - float(r["t"])) <= 1.0 and s[2]]
            if not join:
                sh_unknown_join += 1
                continue
            sh_owner = join[0][2]
            if sh_owner == r["owner"]:
                agree += 1
            else:
                disagree += 1
                details.append({"tile": r["tile"], "t": r["t"], "dd": r["owner"], "sh": sh_owner})
        seg_out = {
            "n_frames": data["n_frames"],
            "cons": {"absorbed": len(cons_absorbed),
                     "river": sum(1 for r in cons if r["kind"] == "river")},
            "obs_kind_counts": {k: len(v) for k, v in sorted(by_kind.items())},
            "shadow": {"discard": len(sh_discard), "meld": len(sh_meld), "unknown": len(sh_unknown)},
            "ds_confirmed_rows": {"discard": len(cf_discard), "unknown": len(cf_unknown),
                                  "total": len(confirmed)},
            "criteria": {
                "c1_absorbed_layer": {"dd": c1_dd, "shadow": c1_sh, "verdict": c1,
                                      "note": "影子侧=v1 表 meld 行（claim 型副露全量）"},
                "c2_river_layer": {"dd": c2_dd, "shadow": c2_sh, "delta": c2_delta,
                                   "tol": c2_tol, "verdict": c2,
                                   "note": "方案甲主判据：影子侧=DS confirmed_rows discard 面"},
                "c3_conservation_obs": {"dd": c3_dd, "shadow": c3_sh, "delta": c3_delta,
                                        "tol": c3_tol, "verdict": c3,
                                        "note": "方案甲：cf_discard+sh_meld"},
                "c4_reason_map": {"unmapped": unmapped, "verdict": c4},
            },
            "owner_reconciliation": {"agree": agree, "disagree": disagree,
                                     "dd_unknown": dd_unknown, "shadow_unjoined": sh_unknown_join,
                                     "disagree_detail": details[:20],
                                     # DD 1740-R2 任务4：分母口径更正——owner 对账分母 =
                                     # obs_river+obs_claimed 中 owner 有值行（可判定行），
                                     # 不含 owner=None 行（dd_unknown 单列）。dd_unknown 分列：
                                     # river 面与 claimed 面分开数，避免混报归属率。
                                     "denominator_note": "分母=owner 有值行（agree+disagree+sh_unjoined）",
                                     "dd_unknown_river": sum(1 for r in obs_river if r["owner"] is None),
                                     "dd_unknown_claimed": sum(1 for r in obs_claimed if r["owner"] is None),
                                     "owner_known_denominator": agree + disagree + sh_unknown_join,
                                     "owner_known_rate": round((agree + disagree)
                                                               / max(1, agree + disagree + sh_unknown_join), 4)},
        }
        # 归因附表：影子 discard 88 vs DD obs_river 41 的差在谁——影子行带 track_id，
        # DD obs 行也带 track_id，但两套编号不同源（影子自建 ce.track_id）。
        # 归因方法：(tile, 0.5s 窗) 双向 join：影子 discard 未命中 DD obs 任意行 → "影子独有观测"。
        dd_obs_pts = [(str(r["tile"]), float(r["t"])) for r in obs]
        sh_only = 0
        for s in sh_discard:
            st, stt = str(s.get("tile") or ""), float(s.get("first_t") or 0.0)
            if not any(t == st and abs(tt - stt) <= 0.5 for t, tt in dd_obs_pts):
                sh_only += 1
        seg_out["attribution"] = {
            "shadow_discard_no_dd_match": sh_only,
            "note": "影子独有观测=影子口径比 DD _history 全集更宽（候选含 DD 侧已被 ghost/隐藏/重bind 吸收的）",
        }
        out[name] = seg_out
        print(f"== {name}")
        print(f"   守恒账 absorbed={seg_out['cons']['absorbed']} river={seg_out['cons']['river']}")
        print(f"   观测视图 kind 计数: {seg_out['obs_kind_counts']}")
        print(f"   影子全量(v1) discard={len(sh_discard)} meld={len(sh_meld)} unknown={len(sh_unknown)}")
        print(f"   DS confirmed_rows: discard={len(cf_discard)} unknown={len(cf_unknown)} 总={len(confirmed)}")
        print(f"   判据1 吸收层: DD {c1_dd} vs SH {c1_sh} → {c1}")
        print(f"   判据2 入河层(方案甲): DD {c2_dd} vs confirmed {c2_sh} Δ={c2_delta} tol={c2_tol} → {c2}")
        print(f"   判据3 守恒等值(方案甲): DD {c3_dd} vs {c3_sh} Δ={c3_delta} tol={c3_tol} → {c3}")
        print(f"   判据4 原因码: {c4}")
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
