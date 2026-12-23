# -*- coding: utf-8 -*-
"""Step 5A-R3：手牌出牌证据（hand_discard）离线评估。

输入：
  outputs/pkg_step5/hand_frames_cache.jsonl  密集手牌观测（每 0.3s 一帧：hand 行 tile/conf/box）
  outputs/pkg_step5/hand_discard_gt.jsonl    “我打出的牌”真值（33 条记录 / 21 个时刻簇）
  outputs/pkg_step5/origin_gt.jsonl          用于判定误报是否落在别家出牌事件上

评估两种观测节奏：
  dense  每帧都观测（未锁定/全量帧；衡量证据层本身质量）
  live   模拟线上：手牌锁定后仅在每隔 HAND_RECHECK_GAP(3.5s) 的复核帧观测，其余帧 skip_hand

评估口径：
  GT 簇（|Δt|<=1.0s 的记录归为一簇）：严格口径只用 scoring=include 的 19 簇（单牌事件），
  另报含 ambiguous 多牌帧的 21 簇；
  命中：|t_pred - t_gt| <= WIN（默认 1.5s）且牌名属于该簇的牌名集合；
  漏报：簇未被任何预测命中；误报：预测未命中任何簇（再按 origin_gt 判断是否落在别家/unknown 事件）。
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "pkg_step5"
CACHE = OUT / "hand_frames_cache.jsonl"
GT = OUT / "hand_discard_gt.jsonl"
ORIGIN = OUT / "origin_gt.jsonl"


def load_frames() -> dict[str, list[dict]]:
    by_seg: dict[str, list[dict]] = defaultdict(list)
    for line in CACHE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            by_seg[r["seg"]].append(r)
    for v in by_seg.values():
        v.sort(key=lambda x: x["t"])
    return dict(by_seg)


def load_gt() -> list[dict]:
    return [json.loads(l) for l in GT.read_text(encoding="utf-8").splitlines() if l.strip()]


def gt_clusters(rows: list[dict], include_ambiguous: bool = False) -> list[dict]:
    by_gid: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_gid[int(r["gid"])].append(r)
    out = []
    for gid, rs in sorted(by_gid.items()):
        if not include_ambiguous and not any(r["scoring"] == "include" for r in rs):
            continue
        ts = sorted(float(r["t"]) for r in rs)
        prim = next((r for r in rs if r["scoring"] == "include"), rs[0])
        out.append({
            "gid": gid, "t": sum(ts) / len(ts), "t_lo": ts[0], "t_hi": ts[-1],
            "tiles": {str(r["tile"]) for r in rs},
            "primary": str(prim["tile"]), "seg": rs[0]["seg"],
            "sources": [r["source"] for r in rs],
        })
    return out


def load_origin() -> list[dict]:
    return [json.loads(l) for l in ORIGIN.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------------------------------------------------------------------------
# 基线：复刻 live_server 当前手牌证据链（TileVoter + HandStabilizer + HandLock）
# ---------------------------------------------------------------------------

def sim_baseline(frames: list[dict], cadence: str = "dense", recheck_gap: float = 3.5,
                 collect_states: bool = False) -> dict:
    from mahjong.table_memory import HandLock, HandStabilizer
    from mahjong.tile_vote import TileVoter

    stab = HandStabilizer()
    lock = HandLock()
    voter = TileVoter()
    last_full = -1e9
    events = []
    states = []
    for fr in frames:
        t = float(fr["t"])
        rows = copy.deepcopy(fr.get("hand") or [])
        if cadence == "live" and lock.locked and (t - last_full) < recheck_gap:
            # 跳过手牌识别：回填锁定手牌，observe=False
            hs = stab.update(t, list(lock.tiles), observe=False)
            if collect_states:
                states.append({"t": t, "skipped": True, "locked": lock.locked,
                               "stable": list(stab.current), "pending": stab._pending,
                               "hand_n": len(rows), "rows": rows})
            continue
        last_full = t
        if rows:
            voter.vote(t, rows)
        tiles = [str(r.get("tile") or "") for r in rows]
        hs = stab.update(t, tiles, observe=True)
        hl = lock.update(t, rows, allow_relock=True)
        discard = None
        if lock.locked:
            if hl.get("just_locked") or hl.get("relocked"):
                stab.reset(lock.tiles)
            else:
                added = [str(x) for x in (hs.get("added") or [])]
                disc = hs.get("discard")
                if added and (not hs.get("removed") or disc):
                    for a in added:
                        lock.apply_draw(t, a)
                if disc and lock.apply_discard(t, disc):
                    stab.reset(lock.tiles)
                discard = disc
            stable_tiles = list(lock.tiles)
        else:
            discard = hs.get("discard")
            stable_tiles = list(hs.get("tiles") or [])
        if discard:
            events.append({
                "t": round(t, 3), "tile": str(discard), "seg": fr["seg"],
                "locked": bool(lock.locked), "raw_n": len(tiles),
                "hand_tiles": list(stable_tiles),
                "removed": list(hs.get("removed") or []),
                "added": list(hs.get("added") or []),
            })
        if collect_states:
            states.append({
                "t": t, "skipped": False, "locked": bool(lock.locked),
                "stable": list(stab.current), "pending": stab._pending,
                "hand_n": len(rows), "rows": rows, "discard": discard,
                "hl_tiles": list(lock.tiles),
            })
    return {"events": events, "states": states}


def sim_v2(frames: list[dict], cadence: str = "dense", recheck_gap: float = 3.5,
           collect_states: bool = False) -> dict:
    """v2 证据层：TileVoter → _filter_hand_rows → HandEvidenceTracker（+ HandLock 同步）。"""
    from mahjong import live_server as LS
    from mahjong.table_memory import HandLock
    from mahjong.tile_vote import TileVoter

    tracker = LS.HandEvidenceTracker()
    lock = HandLock()
    voter = TileVoter()
    last_full = -1e9
    events = []
    states = []
    extra_obs = 0
    for fr in frames:
        t = float(fr["t"])
        rows = copy.deepcopy(fr.get("hand") or [])
        # 与 live_server._auto_worker 的 need_hand 一致：锁定后每 HAND_RECHECK_GAP 秒复核一次；
        # v2 在待确认变化/摸牌待打期间，允许每 HAND_V2_RECHECK_GAP_S 秒提前复核一次。
        forced = (LS._hand_v2_enabled() and tracker.change_pending()
                  and (t - last_full) >= LS.HAND_V2_RECHECK_GAP_S)
        if (cadence == "live" and lock.locked and (t - last_full) < recheck_gap
                and not forced):
            hs = tracker.update(t, [], observe=False)
            lock.update(t, [], allow_relock=True)
            if collect_states:
                states.append({"t": t, "skipped": True, "locked": lock.locked,
                               "stable": list(tracker.current), "reason": hs.get("reason"),
                               "hand_n": len(rows), "rows": rows})
            continue
        if cadence == "live" and lock.locked:
            extra_obs += 1
        if rows:
            last_full = t
        if rows:
            voter.vote(t, rows)
        filtered = LS._filter_hand_rows(rows, tracker.band())[0]
        hs = tracker.update(t, filtered, observe=True)
        if hs.get("reason") == "state_reset":
            lock.reset(hs.get("tiles") or [], locked=True)
            hl = {"locked": True, "just_locked": False, "relocked": False}
        else:
            lock_rows = filtered if (hs.get("full") or not lock.locked) else []
            hl = lock.update(t, lock_rows, allow_relock=True)
        discard = None if lock.locked else hs.get("discard")
        if lock.locked:
            if hl.get("just_locked") or hl.get("relocked"):
                tracker.reset(lock.tiles)
            else:
                added = [str(x) for x in (hs.get("added") or [])]
                disc = hs.get("discard")
                if added and (not hs.get("removed") or disc):
                    for a in added:
                        lock.apply_draw(t, a)
                if disc and lock.apply_discard(t, disc):
                    tracker.reset(lock.tiles)
            # 与 live_server._run 一致：hs["discard"] 无论是否重锁都会传给 memory.update
            discard = hs.get("discard")
            stable_tiles = list(lock.tiles)
        else:
            discard = hs.get("discard")
            stable_tiles = list(hs.get("tiles") or [])
        if discard:
            events.append({
                "t": round(t, 3), "tile": str(discard), "seg": fr["seg"],
                "locked": bool(lock.locked), "raw_n": len(rows),
                "hand_tiles": list(stable_tiles),
                "removed": list(hs.get("removed") or []),
                "added": list(hs.get("added") or []),
                "quality": float(hs.get("quality") or 0.0),
                "reason": hs.get("reason", ""),
                "rejected_rows": int(hs.get("rejected_rows") or 0),
                "full_n": int(hs.get("full_n") or 0),
            })
        if collect_states:
            states.append({
                "t": t, "skipped": False, "locked": bool(lock.locked),
                "stable": list(tracker.current), "pending": tracker._pending,
                "hand_n": len(rows), "filtered_n": len(filtered), "rows": rows,
                "discard": discard, "reason": hs.get("reason"),
                "hl_tiles": list(lock.tiles),
            })
    return {"events": events, "states": states, "observed": extra_obs}


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------

def evaluate(events: list[dict], clusters: list[dict], win: float = 1.5) -> dict:
    matched_ev = {}
    for i, ev in enumerate(events):
        for c in clusters:
            if abs(ev["t"] - c["t"]) <= win and ev["tile"] in c["tiles"]:
                matched_ev[i] = c["gid"]
                break
    # 每个簇取一个命中（时间最近/牌名等于 primary 优先）
    cluster_hit: dict[int, dict] = {}
    for i, gid in matched_ev.items():
        ev = events[i]
        c = next(c for c in clusters if c["gid"] == gid)
        cur = cluster_hit.get(gid)
        score = (ev["tile"] == c["primary"], -abs(ev["t"] - c["t"]))
        if cur is None or score > cur[0]:
            cluster_hit[gid] = (score, ev)
    hits = {gid: v[1] for gid, v in cluster_hit.items()}
    correct_tile = sum(1 for gid, ev in hits.items()
                       if ev["tile"] == next(c for c in clusters if c["gid"] == gid)["primary"])
    fp = [ev for i, ev in enumerate(events) if i not in matched_ev]
    tp_events = [ev for i, ev in enumerate(events) if i in matched_ev]
    return {
        "events": len(events),
        "gt_clusters": len(clusters),
        "hit_clusters": len(hits),
        "recall": round(len(hits) / len(clusters), 3) if clusters else None,
        "tile_correct_on_hit": correct_tile,
        "tile_acc_on_hit": round(correct_tile / len(hits), 3) if hits else None,
        "tp_events": len(tp_events),
        "fp_events": len(fp),
        "precision_event": round(len(tp_events) / len(events), 3) if events else None,
        "hits": sorted(hits.keys()),
        "missed": [c["gid"] for c in clusters if c["gid"] not in hits],
        "fp": fp,
        "cluster_hit_events": {str(k): v for k, v in hits.items()},
    }


def classify_fp(events: list[dict], origin: list[dict], win: float = 1.5) -> dict:
    other = 0
    unk = 0
    none = 0
    for ev in events:
        near = [o for o in origin if abs(float(o["t"]) - ev["t"]) <= win]
        if any(o["true_player"] not in ("unknown", "我") for o in near):
            other += 1
        elif any(o["true_player"] == "unknown" for o in near):
            unk += 1
        else:
            none += 1
    return {"near_other_player": other, "near_unknown": unk, "no_origin_event": none}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--detail", action="store_true")
    args = ap.parse_args()
    by_seg = load_frames()
    gt_rows = load_gt()
    origin = load_origin()
    out = {}
    for cadence in ("dense", "live"):
        all_ev = []
        for seg, frames in by_seg.items():
            r = sim_baseline(frames, cadence=cadence)
            all_ev.extend(r["events"])
        cl19 = gt_clusters(gt_rows, include_ambiguous=False)
        cl21 = gt_clusters(gt_rows, include_ambiguous=True)
        e19 = evaluate(all_ev, cl19)
        e21 = evaluate(all_ev, cl21)
        e19["fp_class"] = classify_fp(e19["fp"], origin)
        e19_r = evaluate(all_ev, cl19, win=3.0)
        e19_r["fp_class"] = classify_fp(e19_r["fp"], origin)
        out["baseline_" + cadence] = {"eval_19": e19, "eval_21": e21, "eval_19_w3": e19_r, "events": all_ev}
        all_ev2 = []
        for seg, frames in by_seg.items():
            r = sim_v2(frames, cadence=cadence)
            all_ev2.extend(r["events"])
        e19b = evaluate(all_ev2, cl19)
        e21b = evaluate(all_ev2, cl21)
        e19b["fp_class"] = classify_fp(e19b["fp"], origin)
        e19b_r = evaluate(all_ev2, cl19, win=3.0)
        e19b_r["fp_class"] = classify_fp(e19b_r["fp"], origin)
        out["v2_" + cadence] = {"eval_19": e19b, "eval_21": e21b, "eval_19_w3": e19b_r, "events": all_ev2}
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        for name in ("baseline_dense", "baseline_live", "v2_dense", "v2_live"):
            for key in ("eval_19", "eval_19_w3", "eval_21"):
                e = out[name][key]
                print(f"[{name}/{key}] events={e['events']} gt={e['gt_clusters']} hit={e['hit_clusters']} "
                      f"recall={e['recall']} prec_ev={e['precision_event']} tile_acc={e['tile_acc_on_hit']} "
                      f"missed={e['missed']}")
            print(f"[{name}] fp_class={out[name]['eval_19']['fp_class']}")
    if args.detail:
        for name in ("baseline_dense", "baseline_live", "v2_dense", "v2_live"):
            print(f"===== {name} events =====")
            for ev in out[name]["events"]:
                print(" ", ev["t"], ev["tile"], "raw_n", ev["raw_n"], "locked", ev["locked"],
                      "removed", ev["removed"], "added", ev["added"],
                      "q", ev.get("quality"), "reason", ev.get("reason"))
            print(f"===== {name} fp =====")
            for ev in out[name]["eval_19"]["fp"]:
                print(" ", ev)


if __name__ == "__main__":
    main()
