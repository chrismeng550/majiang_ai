# -*- coding: utf-8 -*-
"""Step5B-R2 链断残余审计（只读、确定性回放）。

在回放缓存上用 R2 最终配置回放，逐帧记录每条轨迹的归属状态，
统计相邻帧（<=1.8s）中「确定(zone 四家且 unc=False) → 不确定/留空」的转换，
按转换后 zone_source 归因：meld_zone卡死 / claim接棒 / collision / pending /
origin_conflict / 弱origin降级 / 身份交换 / 其它。
写出 outputs/pkg_step5/chain_break_audit.json。
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import ab_step5b as ab  # noqa: E402
from mahjong.table_memory import TableMemory  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.tiles import BASIC_TILE_NAMES  # noqa: E402

ZONES = {"我", "下家", "对家", "上家"}
COPIES = {t: 4 for t in BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]


def _stable(mem: TableMemory) -> dict:
    """当前帧每条轨迹的归属快照。"""
    out = {}
    for r in mem.rows():
        tid = r.get("track_id")
        if tid is None:
            continue
        zone = str(r.get("zone") or "")
        certain = zone in ZONES and not bool(r.get("zone_uncertain"))
        out[tid] = {
            "tile": r.get("tile"),
            "zone": zone,
            "certain": certain,
            "src": str(r.get("zone_source") or ""),
            "collision": bool(r.get("collision")),
            "pending": bool(r.get("pending_association")),
            "origin_zone": str(r.get("origin_zone") or ""),
            "origin_conf": float(r.get("origin_conf") or 0.0),
        }
    return out


def _reason(before: dict, after: dict) -> str:
    """归因一条确定→不确定的转换。"""
    # 身份交换：原 tid 消失但同位置出现新 tid（由调用方在别处统计，这里按 after 特征）
    if after["collision"]:
        return "collision"
    if after["pending"]:
        return "pending"
    if after["src"] == "origin_conflict":
        return "origin_conflict"
    if after["src"] == "hand_conflict":
        return "hand_conflict"
    if after["src"] == "meld_zone" or after["zone"] == "" and after["src"] in ("turn", "det"):
        # 副露带候补卡死：下一步无法确认归属
        return "meld_zone_or_unknown"
    if after["origin_zone"] and after["origin_conf"] < 0.72:
        return "weak_origin_downgrade"
    return f"other:{after['src']}"


def audit() -> dict:
    recs = [json.loads(l) for l in open(ROOT / "outputs/pkg_step4/replay_detection_cache.jsonl",
                                        encoding="utf-8")]
    origin = ab._load_origin()
    result: dict[str, dict] = {}
    for seg in ("40-100s", "280-320s"):
        mem = TableMemory(
            COPIES, turn_order=("我", "下家", "对家", "上家"), start_player="我",
            lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
            quality_weighting=True, live_tracking=True, live_turn_recovery=True,
            turn_recover_streak=2, assoc_margin=0.20, occlude_after=4,
            live_meld_turn=True, live_ambiguity_pass=True,
            origin_weak_mode=True, meld_recall_v2=True,
            meld_zone_lookup=lambda b: meld_zone_of_box(b, 1920, 1080),
        )
        frames: list[tuple[float, dict]] = []
        for rec in recs:
            if rec["seg"] != seg:
                continue
            rows = ab._enrich(rec.get("rows") or [], rec["seg"], float(rec["t"]), origin)
            mem.update(float(rec["t"]), rows, fast=False, hand_tiles=HAND)
            frames.append((float(rec["t"]), _stable(mem)))

        reasons: Counter[str] = Counter()
        cases: list[dict] = []
        for (ta, sa), (tb, sb) in zip(frames, frames[1:]):
            if tb - ta > 1.8:
                continue
            for tid, before in sa.items():
                if not before["certain"]:
                    continue
                after = sb.get(tid)
                if after is None:
                    continue  # 身份交换/消失由 track_switches 指标覆盖，不计入归属链断
                if after["certain"]:
                    continue
                reason = _reason(before, after)
                reasons[reason] += 1
                if len(cases) < 30:
                    cases.append({
                        "t_from": round(ta, 2), "t_to": round(tb, 2), "tid": tid,
                        "tile": before["tile"], "zone_from": before["zone"],
                        "zone_to": after["zone"], "src_from": before["src"],
                        "src_to": after["src"], "reason": reason,
                    })
        result[seg] = {
            "breaks": sum(reasons.values()),
            "reasons": dict(reasons.most_common()),
            "cases": cases,
        }
    return result


if __name__ == "__main__":
    out = audit()
    p = HERE / "chain_break_audit.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", p)
    for seg, m in out.items():
        print(seg, "breaks", m["breaks"], "reasons", m["reasons"])
