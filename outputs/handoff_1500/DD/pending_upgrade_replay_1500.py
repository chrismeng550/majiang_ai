# -*- coding: utf-8 -*-
"""DD R22（1500）阶段①：候选 2（pending 双证据）升级规则离线重放。

设计规则（recall_design.md 候选 2）：
  pending 存续 ≥2 帧（≈2 次观测间隔） && 其后桌面新出现未归属槽位
  && 该槽位分类多数票 == pending_removed 名 → 升级为 discard 证据。

重放口径：
- 每个相位独立跑一遍生产同款 HandStabilizer（1400 anatomy 同款），记录挂起/撤销明细：
  pending 首次出现的 t、removed 名（Counter(old)-Counter(pending_tiles)）、
  pending 存续帧数（连续 held 帧数）、被撤销/被打断的原因。
- 升级判定对每个「pending 存续 ≥2 帧」的挂起事件：
  在 (t_pending_start, t_pending_start + 5s] 窗口内，找回放 TableMemory 中
  「首次上桌（first_t）在挂起开始之后 && 未归属/或属主未锁」的槽位，
  其分类多数票（votes 最高名）== removed 名 → 记一次升级。
- 误升级率 = 升级名 ≠ 该槽终锁名 的比例（错锚率直接上界）。
- 确认时延 = 升级确认 t − pending 挂起开始 t。

红线：assert "280_320" not in cache_name；零生产改动；不造假 GT。
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(ROOT), str(ROOT / "outputs" / "pkg_live"), str(ROOT / "outputs" / "handoff_1350" / "DD")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import owner_chain_eval as OCE
import eval_dynamic_ab as E
from mahjong.vision_auto import _box_in_known
from mahjong.tm_hand_lock import HandStabilizer

PKG = ROOT / "outputs" / "pkg_live"
PHASES = [40.0, 50.0, 60.0]
HAND_WINDOW = 5.0          # tm_turn.py hand_window 同款时效
MIN_PENDING_FRAMES = 2     # pending 存续 ≥2 帧才可升级


def replay_phase(cache_name: str, start_t: float):
    """一次回放同时产出：a) pending 事件明细；b) 槽位多数票与终锁名。"""
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    _old = os.environ.get("MAHJONG_HAND_LABEL_HINT")
    os.environ["MAHJONG_HAND_LABEL_HINT"] = "0"   # B 臂口径：回填关（多数票不受回填污染）
    try:
        mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                            strong_refresh_conf=0.90, strong_refresh_any_conf=0.97, ownership=True)
    finally:
        if _old is None:
            os.environ.pop("MAHJONG_HAND_LABEL_HINT", None)
        else:
            os.environ["MAHJONG_HAND_LABEL_HINT"] = _old
    items = pickle.loads((PKG / cache_name).read_bytes())
    items = [it for it in items if float(it["t"]) >= start_t - 1e-9]
    hs = HandStabilizer()
    # ---- pending 事件追踪（生产 HandStabilizer 外部只读观测）----
    pending_events = []   # {"t_start","t_end","n_frames","removed","added","outcome"}
    cur_pending = None    # {"t_start","n_frames","removed","added"}
    prev_held = False     # 生产语义：HandStabilizer 的 pending 是跨帧状态机——上一帧 held=True
                          # 且本帧 removed 相同 → 存续帧数 +1（非「同帧挂起」重复计数）
    # ---- 槽位票池追踪（多数票来源）----
    votes_by_track = defaultdict(lambda: defaultdict(float))   # track_id -> {tile: weight}
    track_meta = {}       # track_id -> {"first_t","label_final","seq","box"}
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it.get("hand"), it.get("motion")
        hand = hand or []
        # --- HandStabilizer 逐步，记录 pending 生命周期 ---
        old = list(hs.current)
        res = hs.update(t, hand, observe=True)
        tiles = [str(x) for x in hand]
        if tiles and old and tiles != old:
            removed = sorted((Counter(old) - Counter(tiles)).elements())
            added = sorted((Counter(tiles) - Counter(old)).elements())
            net = len(tiles) - len(old)
            shrinks = (net < 0 and len(removed) >= 1) or (net == 0 and len(removed) == 1 and len(added) == 1)
            same_removed = (prev_held and cur_pending is not None and removed == cur_pending["removed"])
            if res.get("held") and shrinks and same_removed:
                cur_pending["n_frames"] += 1        # 上一帧已挂同一名：存续 +1
            elif res.get("held") and shrinks and cur_pending is None:
                cur_pending = {"t_start": t, "n_frames": 1, "removed": removed, "added": added}
            elif cur_pending is not None:
                # pending 结束：确认（discard）/ 撤销（复原）/ 被打断
                outcome = "confirmed" if res.get("discard") else (
                    "restored" if tiles == old else "interrupted")
                cur_pending.update({"t_end": t, "outcome": outcome})
                pending_events.append(dict(cur_pending))
                cur_pending = None
        prev_held = bool(res.get("held"))
        if res.get("discard") and cur_pending is not None:
            cur_pending.update({"t_end": t, "outcome": "confirmed"})
            pending_events.append(dict(cur_pending))
            cur_pending = None
        if not res.get("held") and cur_pending is not None:
            # _accept 后 held=False：变长 accept（打断）或确认
            outcome = "confirmed" if res.get("discard") else "interrupted"
            cur_pending.update({"t_end": t, "outcome": outcome})
            pending_events.append(dict(cur_pending))
            cur_pending = None
        prev_tiles = tiles
        # --- TableMemory 正常回放，收集票池 ---
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        ri = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, ri, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        for tr in mem._tracks.values():
            tid = tr.track_id
            for tile, w in tr.votes.items():
                votes_by_track[tid][tile] += float(w)
            if tid not in track_meta:
                track_meta[tid] = {"first_t": float(tr.first_t), "label_final": str(tr.label or ""),
                                   "seq": tr.seq, "box": list(tr.box or [])}
            else:
                track_meta[tid]["label_final"] = str(tr.label or "")
    return pending_events, votes_by_track, track_meta


def eval_phase(cache_name: str, ph: float) -> dict:
    events, votes_by_track, track_meta = replay_phase(cache_name, ph)
    # 升级判定：pending 存续 ≥ MIN_PENDING_FRAMES 且 outcome != confirmed（已确认的不需要升级）
    upgrades, eligible = [], 0
    for ev in events:
        if ev["n_frames"] < MIN_PENDING_FRAMES:
            continue
        if ev.get("outcome") == "confirmed":
            continue   # 常规检出已覆盖
        eligible += 1
        removed_name = ev["removed"][0] if ev["removed"] else ""
        if not removed_name:
            continue
        t0 = ev["t_start"]
        # 窗口内新出现的槽位：first_t > t0 - 0.5（允许半秒对齐误差）且 first_t <= t0 + HAND_WINDOW
        best = None
        for tid, meta in track_meta.items():
            ft = meta["first_t"]
            if not (t0 - 0.5 <= ft <= t0 + HAND_WINDOW):
                continue
            vt = votes_by_track.get(tid) or {}
            if not vt:
                continue
            top_tile, top_w = sorted(vt.items(), key=lambda kv: -kv[1])[0]
            total = sum(vt.values())
            if top_tile != removed_name or total <= 0:
                continue
            share = top_w / total
            if best is None or share > best["share"]:
                best = {"track_id": tid, "seq": meta["seq"], "share": round(share, 3),
                        "first_t": round(ft, 3), "confirm_delay": round(ft - t0, 3),
                        "label_final": meta["label_final"]}
        if best is not None:
            upgrades.append({"t": round(t0, 3), "removed": removed_name, "n_pending_frames": ev["n_frames"],
                             "outcome": ev.get("outcome"), **best})
    # 误升级率：升级名 ≠ 终锁名（多数票中途胜出但终局被纠正 = 错锚上界）
    wrong = [u for u in upgrades if u["label_final"] and u["label_final"] != u["removed"]]
    return {
        "phase": ph, "n_pending_events": len(events),
        "n_eligible_pending": eligible, "n_upgrades": len(upgrades),
        "upgrade_rate_of_eligible": round(len(upgrades) / eligible, 4) if eligible else 0.0,
        "n_wrong_upgrade": len(wrong),
        "wrong_upgrade_rate": round(len(wrong) / len(upgrades), 4) if upgrades else 0.0,
        "upgrades": upgrades,
        "wrong_detail": [{"t": u["t"], "removed": u["removed"], "final": u["label_final"],
                          "share": u["share"]} for u in wrong],
        "confirm_delays": [u["confirm_delay"] for u in upgrades],
    }


def main():
    out = {"hand_window": HAND_WINDOW, "min_pending_frames": MIN_PENDING_FRAMES, "caches": {}}
    for cache in (OCE.DENSE, OCE.SPARSE):
        per = {}
        for ph in PHASES:
            per[str(ph)] = eval_phase(cache, ph)
            r = per[str(ph)]
            print(f"[{cache} ph{ph}] pending={r['n_pending_events']} eligible={r['n_eligible_pending']} "
                  f"upgrades={r['n_upgrades']} wrong={r['n_wrong_upgrade']} "
                  f"wrong_rate={r['wrong_upgrade_rate']} delays={r['confirm_delays']}", flush=True)
        tot_up = sum(r["n_upgrades"] for r in per.values())
        tot_wrong = sum(r["n_wrong_upgrade"] for r in per.values())
        out["caches"][cache] = {"per_phase": per,
                                "total_upgrades": tot_up, "total_wrong": tot_wrong,
                                "total_wrong_rate": round(tot_wrong / tot_up, 4) if tot_up else 0.0}
        print(f"[{cache}] TOTAL upgrades={tot_up} wrong={tot_wrong} rate={out['caches'][cache]['total_wrong_rate']}", flush=True)
    (HERE / "pending_upgrade_replay_1500.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved pending_upgrade_replay_1500.json", flush=True)


if __name__ == "__main__":
    main()
