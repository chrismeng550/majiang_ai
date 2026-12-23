# -*- coding: utf-8 -*-
"""Step5B-R2 确定性 A/B：同一检测缓存 + A 的 origin v2 证据，只切 R2 开关。

对比：
  base = R1 配置（live_meld_turn / live_ambiguity_pass 开；origin_weak_mode 关；meld_recall_v2 关）
  fix  = R2 配置（再加 origin_weak_mode=True + meld_recall_v2=True）
指标：扩建 GT 上的 owner_top1 / wrong_owner_rate / owner_unknown_rate / chain_break_count，
      以及 melds / pending_melds 锚点数量。零 ONNX、零视频解码。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live_audit"))
from track_metrics_lib import load_owner_gt, compute_owner_metrics  # noqa: E402
from mahjong.table_memory import TableMemory  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.tiles import BASIC_TILE_NAMES  # noqa: E402

COPIES = {t: 4 for t in BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]
CACHE = ROOT / "outputs" / "pkg_step4" / "replay_detection_cache.jsonl"
ORIGIN_CSV = HERE / "origin_diagnosis.csv"
GT = HERE / "owner_events_gt.jsonl"


def _load_origin():
    """读取 A 的 origin 诊断 CSV（dense_post_v2 优先、dense_paused_v2 兜底），按 (seg,t) 索引。"""
    if not ORIGIN_CSV.exists():
        return {}
    out: dict[tuple[str, float], list[dict]] = {}
    for r in csv.DictReader(ORIGIN_CSV.open(encoding="utf-8-sig")):
        seg, t = r["seg"], round(float(r["t"]), 1)
        for win in ("dense_post", "dense_paused"):
            if r.get(f"{win}_v2_usable") == "True":
                out.setdefault((seg, t), []).append({
                    "tile": r["tile"], "cx": float(r["cx"]), "cy": float(r["cy"]),
                    "player": r.get(f"{win}_v2_player") or "",
                    "conf": float(r.get(f"{win}_v2_conf") or 0.0),
                    "samples": int(float(r.get(f"{win}_v2_samples") or 0)),
                    "ambiguous": r.get(f"{win}_v2_ambiguous") == "True",
                })
                break
    return out


def _enrich(rows: list[dict], seg: str, t: float, origin: dict) -> list[dict]:
    """把 origin 证据按 (时间, 位置<=12px, 牌名) 附到缓存行上（复制，不改原缓存）。"""
    cands = origin.get((seg, round(t, 1))) or []
    if not cands:
        return rows
    out = []
    for r in rows:
        box = r.get("box") or [0, 0, 0, 0]
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        best = None
        for o in cands:
            if o["tile"] != r.get("tile"):
                continue
            d = ((o["cx"] - cx) ** 2 + (o["cy"] - cy) ** 2) ** 0.5
            if d <= 12.0 and (best is None or d < best[0]):
                best = (d, o)
        rr = dict(r)
        if best is not None:
            o = best[1]
            rr["origin_zone"] = o["player"]
            rr["origin_conf"] = o["conf"]
            rr["origin_samples"] = o["samples"]
            rr["origin_ambiguous"] = o["ambiguous"]
        out.append(rr)
    return out


def _hand_diff_discard(prev_hand: list, cur_hand: list) -> str | None:
    """R3 回放接线：用缓存里的逐帧手牌做张数差检测——上一帧有、这一帧少了恰好一张 → 该张是出牌。
    （近似 live_server 手牌稳定器的 hand_discard；常量手牌会让“我”锚点在回放里永远不触发。）"""
    if prev_hand is None or cur_hand is None:
        return None
    from collections import Counter
    pc, cc = Counter(prev_hand), Counter(cur_hand)
    missing = pc - cc
    extra = cc - pc
    if len(cur_hand) == len(prev_hand) - 1 and sum(missing.values()) == 1 and not extra:
        return next(iter(missing))
    return None


def run(flags: dict) -> dict:
    recs = [json.loads(l) for l in CACHE.read_text(encoding="utf-8").splitlines() if l.strip()]
    origin = _load_origin()
    mem = TableMemory(
        COPIES, turn_order=("我", "下家", "对家", "上家"), start_player="我",
        lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
        quality_weighting=True, live_tracking=True, live_turn_recovery=True,
        turn_recover_streak=2, assoc_margin=0.20, occlude_after=4,
        live_meld_turn=True, live_ambiguity_pass=True,
        meld_zone_lookup=lambda b: meld_zone_of_box(b, 1920, 1080),
        **flags,
    )
    dumps: dict[str, list] = {"40-100s": [], "280-320s": []}
    anchor_hits = {"confirmed": [], "pending": []}
    prev_hand: list | None = None
    last_seg: str | None = None
    for rec in recs:
        seg, t = rec["seg"], float(rec["t"])
        rows = _enrich(rec.get("rows") or [], seg, t, origin)
        cur_hand = rec.get("hand") or None
        if seg != last_seg:
            prev_hand = None   # 跨段（内存会整桌重置）不延续手牌差分
        last_seg = seg
        hand_tiles = cur_hand if cur_hand else HAND
        hand_discard = _hand_diff_discard(prev_hand, cur_hand)
        mem.update(t, rows, fast=False, hand_tiles=hand_tiles, hand_discard=hand_discard)
        if cur_hand:
            prev_hand = cur_hand
        for m in mem.melds:
            k = (m["player"], m["tile"], round(float(m["t"]), 1))
            if k not in anchor_hits["confirmed"]:
                anchor_hits["confirmed"].append(k)
        for p in mem.pending_melds:
            k = (p["player"], p["tile"], round(float(p["t"]), 1))
            if k not in anchor_hits["pending"]:
                anchor_hits["pending"].append(k)
        dumps[seg].append({
            "t": t, "input_t": t, "fast": False,
            "rows": [{
                "tile": r["tile"], "zone": r["zone"], "unc": r["zone_uncertain"],
                "tid": r["track_id"],
                "cx": (r["box"][0] + r["box"][2]) / 2, "cy": (r["box"][1] + r["box"][3]) / 2,
                "src": r.get("source"), "hits": r.get("hits"), "ft": r.get("first_t"),
            } for r in mem.rows()],
        })
    og = load_owner_gt(GT)
    out = {}
    for seg, dump in dumps.items():
        lo, hi = (40.0, 100.0) if seg == "40-100s" else (280.0, 320.0)
        m = compute_owner_metrics(og, dump, (lo, hi))
        out[seg] = {
            "owner_top1": m["owner_top1"], "wrong_owner_rate": m["wrong_owner_rate"],
            "owner_unknown_rate": m["owner_unknown_rate"],
            "owner_empty_rate": m["owner_empty_rate"],
            "owner_uncertain_rate": m["owner_uncertain_rate"],
            "certain_rate": m.get("certain_rate"), "per_player": m.get("per_player"),
            "chain_break_count": m["chain_break_count"],
            "matched": m["matched"], "evaluable": m["evaluable"],
        }
    out["melds"] = [list(x) for x in anchor_hits["confirmed"]]
    out["pending_melds"] = [list(x) for x in anchor_hits["pending"]]
    return out


def main() -> None:
    base = run({"origin_weak_mode": False, "meld_recall_v2": False, "meld_pending_pairs": False})
    fix = run({"origin_weak_mode": True, "meld_recall_v2": True, "meld_pending_pairs": True})
    out = {"base": base, "fix": fix}
    path = HERE / "ab_step5b_r2.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
