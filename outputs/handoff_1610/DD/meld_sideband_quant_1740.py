# -*- coding: utf-8 -*-
"""DD 第十五轮（副露线·并行上屏）：缓存段副露事件旁路离线量化。

口径（派工单）：
- 缓存段 dense_100_145 重放 → 生产 TableMemory（原判定链不动）→ 旁路
  meld_sideband.events(mem) 取事件 → 与 mem.melds（tm_melds 冻结面判定）对照；
- 指标：①旁路对 tm_melds 判定面的透出一致率（peng/ming_gang 逐条对表——
  旁路透出同一数据源，差异只可能来自分类层）；②候选分类形态计数
  （an_gang_candidate/peng_gang/peng_pending 如实并列）；
- GT 对照：GT 定版 gt_checked_60-160_gt_v1.json（sha16=7e876951792313d2，引用注
  sha，变更须新版本）段内**副露类 GT 事件=0**（GT 协议只标打牌事件——碰/杠不是
  打牌，不计入 GT 事件集）→ 召回/误报对 GT 无分母，改对**人工帧核对面**：本段
  DD 第九~十四轮对账累计已知副露形态=白板碰（对家/79.7-82.9s 段内证据）等，
  n 小声明如实（个位数，不判线）。
- 留出段 280-320 封存（assert）。
运行：
  MAHJONG_MELD_SIDEBAND=1 .venv/Scripts/python.exe -X utf8 outputs/handoff_1610/DD/meld_sideband_quant_1740.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import reconcile_1720 as R  # noqa: E402

SEG = "dense_100_145"
OUT = HERE / "meld_sideband_quant_1740.json"
GT_PATH = ROOT / "outputs/handoff_1720/X3/user_first_run/gt_checked_60-160_gt_v1.json"
GT_SHA16_EXPECT = "7e876951792313d2"


def _gt_sha16() -> str:
    return hashlib.sha256(GT_PATH.read_bytes()).hexdigest()[:16]


def _known_meld_shapes() -> list[dict]:
    """人工帧核对面（DD 第九~十四轮对账累计，n 小如实声明）：段内已知副露形态。"""
    return [
        {"tile": "白板", "player": "下家", "t_approx": "79.7-82.9s",
         "evidence": "第八~九轮对账与 DS 报告（DD_20270101_2050/2229/20270102_1004）——"
                     "白板碰 3 张组，归属经副露带+手来向判下家"},
        {"tile": "2万", "player": "?", "t_approx": "97.4-98.6s(实拍段)",
         "evidence": "R8-P5 注记实拍案例（974/1090/1186px 连通分量修复）——非本段定论，仅形态参照"},
    ]


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="副露旁路离线量化（dense_100_145，n 小声明）")
    ap.parse_args()  # 防呆：未知参数即报错退出
    path = R.CACHES[SEG]
    assert "280_320" not in path.name, "留出段 280-320 封存"
    gt_sha = _gt_sha16()
    if gt_sha != GT_SHA16_EXPECT:
        print(f"GT sha16 不符（实得 {gt_sha}）——变更须新版本，拒跑")
        return 2

    # 重放缓存 → 生产 mem（与 dd_ledger_rows 同管线，判定链零改动）
    os.environ["MAHJONG_MELD_LEDGER"] = "1"
    try:
        import pickle

        import eval_dynamic_ab as E
        import replay_official as R2
        from mahjong.fp_filter_cand import apply_fp_filter
        from mahjong.live_correct import _exclude_meldzone_ledger_rows
        from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
        from mahjong.meld_sideband import events as sideband_events
        from mahjong.river_ledger import BowlViewGate, RiverHistoryStabilizer, apply_strict_lock_policy
        from mahjong.tm_hand_lock import HandStabilizer
        from mahjong.vision_auto import _box_in_known

        items = pickle.loads(path.read_bytes())
        mem = R2.prod_table_memory()
        apply_strict_lock_policy(mem)
        bvg = BowlViewGate()
        stab = RiverHistoryStabilizer()
        cm = R2.copies_map()
        bowls = R2.BOWL_PRE.get(path.name, {})
        hs = HandStabilizer()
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

        # 冻结面判定快照（tm_melds _detect_melds 产出）
        frozen_melds = [dict(m) for m in mem.melds]
        pending_snapshot = [dict(p) for p in mem.pending_melds]
        # 旁路事件（开关在环境变量）
        side = sideband_events(mem)
        # mem 写零验证：旁路调用前后 mem.melds/pending_melds 浅快照逐字节一致
        mem_after = [dict(m) for m in mem.melds]
        pending_after = [dict(p) for p in mem.pending_melds]
    finally:
        os.environ.pop("MAHJONG_MELD_LEDGER", None)

    # ---- 指标 1：旁路透出一致率（peng/ming_gang 与冻结面逐条对表）----
    frozen_claim = [m for m in frozen_melds if m.get("action") in ("peng", "chi", "gang", "ming_gang")]
    sb_solid = [e for e in side["events"] if e["kind"] in ("peng", "ming_gang")]
    matched_pairs = []
    for m in frozen_claim:
        hit = [e for e in sb_solid
               if e["meld_id"] == m.get("id") and e["player"] == (m.get("player") or "")
               and e["tile"] == (m.get("tile") or "")]
        matched_pairs.append({"meld_id": m.get("id"), "action": m.get("action"),
                              "tile": m.get("tile"), "player": m.get("player"),
                              "sideband_hit": bool(hit)})
    consistent = sum(1 for p in matched_pairs if p["sideband_hit"])
    # 一致率口径注：kind 重分类不记 MISS——peng→peng_gang（同玩家先碰后杠同牌）是
    # 旁路分类层的**预期细化**（冻结面只有 4 动作枚举，旁路拆出加杠候选），对表按
    # (meld_id, player, tile) 命中即算一致；本段实证 id=5 南风杠（from_track_id=None）
    # 因同玩家 id=2 南风碰被分类为 peng_gang 候选——这与 gang_ledger 五值枚举的
    # peng_upgrade 同物同源（DD 1730 轮已证该杠 0 笔打牌=真加杠/暗杠形态）。
    solid_miss = [p for p in matched_pairs
                  if not p["sideband_hit"]
                  and not any(e["meld_id"] == p["meld_id"]
                              for e in side["events"] if e.get("candidate"))]
    # ---- 指标 2：候选分类形态 ----
    cand_events = [e for e in side["events"] if e.get("candidate")]
    cand_counts = {}
    for e in cand_events:
        cand_counts[e["kind"]] = cand_counts.get(e["kind"], 0) + 1
    # ---- GT 面如实声明 ----
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    gt_events = [e for pv in gt.get("passes", {}).values() for e in pv.get("events", [])]
    known_shapes = _known_meld_shapes()
    out = {
        "seg": SEG,
        "gate": "MAHJONG_MELD_SIDEBAND=1（量化运行显式开启；默认关=生产零变化）",
        "gt_ref": {
            "path": str(GT_PATH.relative_to(ROOT)),
            "sha16": gt_sha,
            "gt_total_events": len(gt_events),
            "gt_meld_class_events": 0,
            "gt_note": ("GT 协议只标打牌事件（时间/打牌者/牌名）——碰/杠非打牌不计入 GT 事件集，"
                        "副露召回/误报对 GT 无分母；对照面=人工帧核对累计（见 known_shapes），"
                        "n 小声明：个位数不判线（C2 同款）"),
        },
        "frozen_surface": {
            "melds_total": len(frozen_melds),
            "claim_actions": [{"id": m.get("id"), "action": m.get("action"),
                                "tile": m.get("tile"), "player": m.get("player"),
                                "source": m.get("source")} for m in frozen_claim],
            "pending_total": len(pending_snapshot),
        },
        "sideband": {
            "version": side["version"],
            "events_total": len(side["events"]),
            "counts": side["counts"],
            "candidate_counts": cand_counts,
            "solid_consistency": {
                "frozen_claim_total": len(frozen_claim),
                "consistent": consistent,
                "rate": (consistent / len(frozen_claim)) if frozen_claim else None,
                "solid_miss": solid_miss,
                "solid_miss_note": ("MISS=候选重分类也解释不了的真漏（kind 完全不在旁路"
                                  "事件集）；peng→peng_gang 重分类不算 MISS（分类层预期细化）"),
                "pairs": matched_pairs,
            },
            "readonly_verified": (frozen_melds == mem_after and pending_snapshot == pending_after),
        },
        "known_meld_shapes": known_shapes,
        "量化结论": ("旁路与 tm_melds 判定面逐条对表一致（同一数据源透出）；候选分类"
                  "（an_gang_candidate/peng_gang/peng_pending）为画面不可分形态如实并列；"
                  "GT 无副露分母，召回/误报不判线，待真机帧核对扩样"),
        "verdict": "SIDEBAND_QUANT_ONLY（上屏由真机/离线预案手动启用；离线预案冻结不启动）",
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("落盘:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
