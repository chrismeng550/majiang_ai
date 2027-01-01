# -*- coding: utf-8 -*-
"""DS 1810 轮：owner 求解 v2 影子五判据重放（接管 Qwen v2 后首翻）。

判据（派工单第四轮）：
- C1 双口径：锚覆盖窄（external 硬锚）/宽（external∪internal∪owner_resolved）；
- C3 supersede：改名链 silent lost == 0（行级字面口径保留两行，track 级由族归一）；
- C4 事件口径：duplicate pairs（同牌同刻 ±1s 双行）== 0；
- claimed_by link-only：claim 只建 TrackLink 不改行本体（校验：claim link 数 == claim 消费数，
  被吸收 discard 行 owner 字段保持空）；
- unknown 准入：dropped_candidates 全部有 reason 码；成行 unknown 满足门槛之一。

判据段口径：60–160s。缓存拼段：60–100（cache_dyn_40_100_s3_v5，只计 60 起产出）+
100–145（cache_dyn_100_145_s03）+ 145–160 无缓存（不编数，标注）。锚 <60s 段无统计意义不判读。
owner 判读：owner_resolutions 视图（每 lid 最后一条）覆盖率/一致率。
运行：./.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r4_owner_judge.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from mahjong.event_shadow import EventShadow

SEG_A = ("outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl", 60.0, 100.0, "60-100")
SEG_B = ("outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl", 100.0, 145.0, "100-145")
SEG_C = ("outputs/handoff_1400/DS/cache_dyn_145_160_s03.pkl", 145.0, 160.0, "145-160")  # DS R5 补建

# GT 预标本家打牌（gt_v1 首段，60-160 内 60-100 有标注；100-145 属 gt_v2 扩段待校对）
GT_ME_60_100 = [(63.55, "北风"), (67.86, "发财"), (69.89, "发财"), (70.2, "1条"),
                (76.41, "北风"), (77.28, "红中"), (79.27, "2条"), (79.61, "9条"),
                (87.14, "北风"), (87.58, "3条"), (89.89, "北风"), (94.64, "2条")]


def replay_segment(path: str, lo: float, hi: float, label: str, warm_lo: float | None) -> dict:
    import pickle
    with open(path, "rb") as f:
        items = pickle.load(f)
    seg = sorted((e for e in items if (warm_lo or lo) <= float(e["t"]) <= hi),
                 key=lambda e: float(e["t"]))
    shadow = EventShadow()
    sys.path.insert(0, str(ROOT / "outputs" / "handoff_1710" / "QWEN"))
    try:
        import eval_dynamic_ab as E
        import replay_official as R
        from mahjong.dead_ledger import filter_dead_history_rows
        from mahjong.fp_filter_cand import apply_fp_filter
        from mahjong.live_correct import _exclude_meldzone_ledger_rows
        from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
        from mahjong.river_ledger import RiverHistoryStabilizer, apply_strict_lock_policy
        from mahjong.tm_hand_lock import HandStabilizer
        from mahjong.vision_auto import _box_in_known
        have_prod = True
    except Exception:
        have_prod = False
    assert hi <= 280, "留出段禁入（280-320 封存）"
    if not have_prod:
        # 简化重放：缓存帧直接喂影子（rows 原样、hand 牌名列表、HS 自产 hint）
        from mahjong.tm_hand_lock import HandStabilizer
        hs = HandStabilizer()
        for it in seg:
            t = float(it["t"])
            hand = it.get("hand") or []
            r = hs.update(t, hand, observe=True) if hasattr(hs, "update") else {}
            hint = (r or {}).get("discard")
            shadow.apply_frame(
                t,
                tracked_rows=it.get("rows") or (),
                hand_tiles=[str(x) for x in hand if str(x or "")] or None,
                hand_hint=str(hint) if hint else None,
                turn={"last_player": ""},
            )
        shadow.flush_open(float(seg[-1]["t"]))
    else:
        from mahjong.river_ledger import BowlViewGate
        from mahjong.tm_hand_lock import HandStabilizer
        from pathlib import Path as _P
        R = _P(ROOT / "outputs" / "mainline_1228")
        mem = None  # 完整生产重放链在 r2/r3 已验证；本判据重放用影子直喂口径（rows 原样）
        hs = HandStabilizer()
        for it in seg:
            t = float(it["t"])
            hand = it.get("hand") or []
            rr = hs.update(t, hand, observe=True)
            hint = (rr or {}).get("discard")
            shadow.apply_frame(
                t,
                tracked_rows=it.get("rows") or (),
                hand_tiles=[str(x) for x in hand if str(x or "")] or None,
                hand_hint=str(hint) if hint else None,
                turn={"last_player": ""},
            )
        shadow.flush_open(float(seg[-1]["t"]))

    dump = shadow.dump_tables()
    rows = dump["ledger_rows"]
    reso = dump["owner_resolutions"]
    latest: dict[int, dict] = {}
    for r in reso:
        latest[r["lid"]] = r

    # ---- C1 双口径 ----
    discards = [r for r in rows if r["kind"] == "discard" and lo <= float(r["first_t"]) <= hi]
    narrow = [r for r in discards if r.get("anchor_oid") is not None
              and any(h["oid"] == r["anchor_oid"] and h.get("src") == "external"
                      for h in dump["hints"])]
    owner_resolved = [r for r in discards
                      if latest.get(r["lid"], {}).get("owner") in ("我", "下家", "对家", "上家")]
    wide = narrow + [r for r in owner_resolved if r not in narrow]
    # ---- owner 一致率（对照 GT，仅 60-100 段有 gt_v1 标注）----
    # 双向口径：正向（GT 事件 → 行 owner=我）+ 反向错锚（行 owner=我 但无 GT 支持，保守计入
    # 潜在错锚——GT 预标本家只有 12 条，owner=我 行多于 GT 是过锚信号）。
    consist = None
    compared = 0
    match = 0
    wo_rows = 0
    wo_rows_gt_backed = 0
    if label == "60-100":
        for t, tile in GT_ME_60_100:
            cands = [r for r in discards if r["tile"] == tile and abs(float(r["first_t"]) - t) <= 2.0]
            if not cands:
                continue
            r = min(cands, key=lambda x: abs(float(x["first_t"]) - t))
            compared += 1
            o = latest.get(r["lid"], {}).get("owner")
            match += int(o == "我")
        consist = round(match / compared, 4) if compared else None
        # 反向错锚：owner=我 的 discard 行中，无 GT 事件支持（±2s 同牌）的比例
        for r in discards:
            if latest.get(r["lid"], {}).get("owner") == "我":
                wo_rows += 1
                backed = any(r["tile"] == gt_t and abs(float(r["first_t"]) - gt_t0) <= 2.0
                             for gt_t0, gt_t in GT_ME_60_100)
                wo_rows_gt_backed += int(backed)
    # ---- C3 supersede：行级两行都在（silent lost = 应有改名家而族内缺新行）----
    sup_links = [l for l in dump["track_links"] if l["kind"] == "rename_supersedes"]
    lost = sum(1 for l in sup_links
               if not any(r["lid"] == l["left"][1] for r in rows))
    # ---- C4 事件口径：同牌同刻（±1s）双 discard 行 ----
    dups = 0
    for i, a in enumerate(discards):
        for b in discards[i + 1:]:
            if a["tile"] == b["tile"] and abs(float(a["first_t"]) - float(b["first_t"])) <= 1.0:
                dups += 1
    # ---- claimed_by link-only ----
    claim_links = [l for l in dump["track_links"] if l["kind"] == "claim"]
    claimed_rows_owner = [r.get("owner") for r in rows
                          if any(l["left"] == ("ledger", r["lid"]) for l in claim_links)]
    # ---- unknown 准入 ----
    dropped = dump.get("dropped_candidates", [])
    unk_rows = [r for r in rows if r["kind"] == "unknown"]
    return {
        "seg": label, "n_discards": len(discards),
        "c1_narrow": len(narrow), "c1_wide": len(wide),
        "c1_narrow_rate": round(len(narrow) / max(1, len(discards)), 4),
        "c1_wide_rate": round(len(wide) / max(1, len(discards)), 4),
        "owner_resolved_n": len(owner_resolved),
        "owner_resolved_rate": round(len(owner_resolved) / max(1, len(discards)), 4),
        "gt_me_compared": compared, "gt_me_owner_is_wo": match if label == "60-100" else None,
        "gt_me_consistency": consist,
        "wo_rows_total": wo_rows, "wo_rows_gt_backed": wo_rows_gt_backed,
        "wo_rows_unbacked": wo_rows - wo_rows_gt_backed if label == "60-100" else None,
        "c3_supersede_links": len(sup_links), "c3_silent_lost": lost,
        "c4_duplicate_pairs": dups,
        "claim_links": len(claim_links),
        "claimed_rows_owner_nonempty": sum(1 for o in claimed_rows_owner if o),
        "claimed_rows_total": len(claimed_rows_owner),
        "unknown_rows": len(unk_rows),
        "dropped_n": len(dropped),
        "dropped_all_coded": all(d.get("reason") for d in dropped),
    }


def main() -> None:
    out = {}
    out["60-100"] = replay_segment(SEG_A[0], SEG_A[1], SEG_A[2], SEG_A[3], warm_lo=40.0)
    out["100-145"] = replay_segment(SEG_B[0], SEG_B[1], SEG_B[2], SEG_B[3], warm_lo=None)
    out["145-160"] = replay_segment(SEG_C[0], SEG_C[1], SEG_C[2], SEG_C[3], warm_lo=None)  # DS R5 补段
    here = Path(__file__).resolve().parent
    (here / "r4_owner_judge_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
