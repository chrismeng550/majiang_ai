# -*- coding: utf-8 -*-
"""DD R16（第十二轮）：在线归属链离线验证 —— 驱动真实 TableMemory(ownership=True) 回放缓存。

不碰生产：只 import 驱动，读 history_rows 的 owner 字段（zone/owner_source/owner_conf/owner_unknown/
origin_*）。归属一律锚 **seq 槽位**（blink 换 track_id 不影响）。缓存无 origin 数据 → owner 主要来自
在线轮转链（owner_source=turn/turn_recovered）+ collision 标记；本脚本量化其落定/改写/跨相位稳定性。

红线：绝不读 cache_dyn_280_320；零 1x/ONNX/视频/LiveServer；不造假 GT。
纯函数（settle_info / aggregate / align_slots / cross_phase / anatomy）可单测。
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "outputs" / "pkg_live"), str(ROOT / "outputs" / "mainline_1228")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ZONES = ("我", "下家", "对家", "上家")
PKG = ROOT / "outputs" / "pkg_live"
OUT = Path(__file__).resolve().parent
DENSE = "cache_dyn_40_100_s3.pkl"
SPARSE = "cache_dyn_40_100.pkl"
PHASES = [40.0, 50.0, 60.0]
_SETTLE_SOURCES = ("turn", "turn_recovered", "hand", "meld_takeover", "origin")  # 视为"已落定"的来源


def _center(box):
    return (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5


def _is_settled(zone: str, owner_conf: float, owner_unknown: bool) -> bool:
    return (not owner_unknown) and float(owner_conf) > 0.0 and zone in ZONES


# ---------- 纯函数 ----------

def settle_info(timeline: Sequence[tuple]) -> dict | None:
    """timeline: [(t, zone, owner_source, owner_conf, owner_unknown), ...] 按 t 升序。
    返回首次落定 + 落定后改写/回落统计；从未落定返回 None。"""
    settled = None
    for (t, zone, src, conf, unk) in timeline:
        if _is_settled(zone, conf, unk):
            settled = (t, zone, src)
            break
    if settled is None:
        return None
    st_t, st_zone, st_src = settled
    rewrites = []
    unsettled_after = 0
    for (t, zone, src, conf, unk) in timeline:
        if t < st_t - 1e-9:
            continue
        if not _is_settled(zone, conf, unk):
            if t > st_t + 1e-9:
                unsettled_after += 1
            continue
        if zone != st_zone:
            rewrites.append({"t": round(t, 3), "to": zone, "source": src})
    return {"settle_t": round(st_t, 3), "settled_owner": st_zone, "settle_source": st_src,
            "n_rewrite": len(rewrites), "rewrites": rewrites, "unsettled_after": unsettled_after}


def aggregate(settles: Sequence[dict | None], sources_at_settle: Sequence[str],
              origin_amb: Sequence[bool], owner_amb: Sequence[bool]) -> dict:
    n = len(settles) or 1
    settled = [s for s in settles if s]
    rewritten = [s for s in settled if s["n_rewrite"] > 0]
    unsettled_after = [s for s in settled if s["unsettled_after"] > 0]
    return {
        "n_slots": len(settles),
        "settle_rate": round(len(settled) / n, 4),
        "post_settle_rewrite_rate": round(len(rewritten) / len(settled), 4) if settled else 0.0,
        "unsettled_after_rate": round(len(unsettled_after) / len(settled), 4) if settled else 0.0,
        "owner_source_dist": dict(Counter(sources_at_settle)),
        "owner_ambiguous_rate": round(sum(owner_amb) / n, 4),
        "origin_ambiguous_rate": round(sum(origin_amb) / n, 4),
        "rewrite_examples": [s for s in rewritten][:12],
    }


def align_slots(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]],
                *, pos_tol: float = 90.0) -> list[tuple[int, int]]:
    """跨相位槽位对齐：同 tile 且 first_box 中心距 ≤ pos_tol，一对一贪心。"""
    ca = {i: _center(s["first_box"]) for i, s in enumerate(a) if s.get("first_box") and len(s["first_box"]) >= 4}
    cb = {j: _center(s["first_box"]) for j, s in enumerate(b) if s.get("first_box") and len(s["first_box"]) >= 4}
    cands = []
    for i, pi in ca.items():
        for j, pj in cb.items():
            if a[i].get("tile") and b[j].get("tile") and a[i]["tile"] != b[j]["tile"]:
                continue
            d = math.hypot(pi[0] - pj[0], pi[1] - pj[1])
            if d <= pos_tol:
                cands.append((d, i, j))
    cands.sort()
    ui, uj, out = set(), set(), []
    for _d, i, j in cands:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); out.append((i, j))
    return out


def cross_phase_consistency(phase_slots: Mapping[float, Sequence[Mapping[str, Any]]]) -> dict:
    """同局不同起始相位：按 (tile,位置) 对齐，比较 settled_owner 一致率。"""
    keys = sorted(phase_slots)
    pairs = {}
    all_match = all_tot = 0
    for x in range(len(keys)):
        for y in range(x + 1, len(keys)):
            ka, kb = keys[x], keys[y]
            m = align_slots(list(phase_slots[ka]), list(phase_slots[kb]))
            mt = tt = 0
            for i, j in m:
                sa, sb = phase_slots[ka][i], phase_slots[kb][j]
                if sa.get("settled_owner") and sb.get("settled_owner"):
                    tt += 1
                    mt += int(sa["settled_owner"] == sb["settled_owner"])
            pairs[f"{ka}|{kb}"] = {"aligned": len(m), "both_settled": tt,
                                   "consistency": round(mt / tt, 4) if tt else None}
            all_match += mt; all_tot += tt
    return {"phases": keys, "pairs": pairs,
            "overall_consistency": round(all_match / all_tot, 4) if all_tot else None,
            "compared": all_tot}


def anatomy(settles: Sequence[dict | None], timelines: Sequence[Sequence[tuple]],
            slots_meta: Sequence[Mapping[str, Any]]) -> dict:
    """不一致/未落定槽位归因。"""
    reasons = Counter()
    for s, tl, meta in zip(settles, timelines, slots_meta):
        if s is None:
            reasons["从未落定(owner 一直 unknown/未确认)"] += 1
            continue
        if s["n_rewrite"] > 0:
            srcs = Counter(r["source"] for r in s["rewrites"])
            if any(x in ("turn", "turn_recovered") for x in srcs):
                reasons["落定后被轮转改写(疑似 meld 未接管/锚错)"] += 1
            else:
                reasons["落定后被其它来源改写"] += 1
        if s["unsettled_after"] > 0:
            reasons["落定后回落 unknown(collision/歧义)"] += 1
        if meta.get("blink"):
            reasons["blink 换 track_id(seq 仍稳)"] += 1
    return {"n_slots": len(settles), "reason_breakdown": dict(reasons)}


# ---------- 驱动 ----------

def replay_phase(cache_name: str, start_t: float, *, ownership: bool = True) -> list[dict]:
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    import eval_dynamic_ab as E
    from mahjong.vision_auto import _box_in_known
    from mahjong.table_regions import meld_zone_of_box
    items = pickle.loads((PKG / cache_name).read_bytes())
    items = [it for it in items if float(it["t"]) >= start_t - 1e-9]
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
                        ownership=ownership)
    tl: dict[int, list] = defaultdict(list)
    meta: dict[int, dict] = {}
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        ri = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, ri, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        for r in mem.history_rows():
            seq = r.get("seq")
            if not isinstance(seq, int):
                continue
            zone = str(r.get("zone") or "")
            src = str(r.get("owner_source") or r.get("zone_source") or "")
            conf = float(r.get("owner_conf") or 0.0)
            unk = bool(r.get("owner_unknown"))
            tl[seq].append((t, zone, src, conf, unk))
            if seq not in meta:
                meta[seq] = {"seq": seq, "tile": str(r.get("tile") or ""),
                             "first_box": list(r.get("box") or []), "track_ids": set()}
            tid = r.get("track_id")
            if tid is not None:
                meta[seq]["track_ids"].add(int(tid))
    slots = []
    for seq in sorted(tl):
        timeline = sorted(tl[seq], key=lambda x: x[0])
        s = settle_info(timeline)
        m = meta[seq]
        slots.append({
            "seq": seq, "tile": m["tile"], "first_box": m["first_box"],
            "blink": len(m["track_ids"]) > 1, "n_track_ids": len(m["track_ids"]),
            "settled_owner": (s or {}).get("settled_owner"),
            "settle_source": (s or {}).get("settle_source"),
            "settle": s, "timeline": timeline,
            "owner_ambiguous": bool(s is None),
            "origin_ambiguous": any(bool(x[2] == "origin_ambiguous") for x in timeline),
        })
    return slots


def evaluate(cache_name: str) -> dict:
    per_phase = {}
    for ph in PHASES:
        slots = replay_phase(cache_name, ph)
        settles = [s["settle"] for s in slots]
        sources = [s["settle_source"] for s in slots if s["settle"]]
        oamb = [s["owner_ambiguous"] for s in slots]
        gamb = [s["origin_ambiguous"] for s in slots]
        agg = aggregate(settles, sources, oamb, gamb)
        anat = anatomy(settles, [s["timeline"] for s in slots], slots)
        per_phase[ph] = {"n_slots": len(slots), "metrics": agg, "anatomy": anat}
    cs = cross_phase_consistency({ph: [s for s in replay_phase(cache_name, ph)] for ph in PHASES})
    return {"cache": cache_name, "per_phase": {str(k): v for k, v in per_phase.items()}, "cross_phase": cs}


def main() -> None:
    ap = argparse.ArgumentParser(description="DD R16 在线归属链离线验证")
    ap.add_argument("--out", default=str(OUT / "owner_chain_result.json"))
    args = ap.parse_args()
    result = {"phases": PHASES, "ownership": True, "note": "缓存无 origin 数据→owner 主要来自在线轮转链", "caches": {}}
    for cache in (DENSE, SPARSE):
        r = evaluate(cache)
        result["caches"][cache] = r
        for ph, v in r["per_phase"].items():
            m = v["metrics"]
            print(f"[{cache} phase={ph}] slots={m['n_slots']} settle={m['settle_rate']} "
                  f"rewrite={m['post_settle_rewrite_rate']} unsettled_after={m['unsettled_after_rate']} "
                  f"src={m['owner_source_dist']}", flush=True)
        print(f"[{cache}] CROSS-PHASE consistency={r['cross_phase']['overall_consistency']} "
              f"(compared {r['cross_phase']['compared']}) pairs="
              f"{ {k: v['consistency'] for k,v in r['cross_phase']['pairs'].items()} }", flush=True)
        print(f"[{cache}] anatomy phase40={r['per_phase']['40.0']['anatomy']['reason_breakdown']}", flush=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
