# -*- coding: utf-8 -*-
"""死牌方案对比：基线确定性回放（复刻 live_server 生产链，不改仓库代码）。

口径与 live_server.py 1042–1143 + view_assemble.py（owner_enabled=False）一致：
  memory.update -> history_rows -> _drop_stale_occluded_history
  -> filter_dead_history_rows -> _filter_hand_band_history
  -> apply_fp_filter -> _exclude_meldzone_ledger_rows -> DeadSlotLedger.update
输出 UI 未归属列表（= table_history 过滤 meld/predeal/claimed/? 后）计数与快照 P/R。
"""
from __future__ import annotations

import collections
import json
import math
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "outputs" / "pkg_live"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import numpy as np

import eval_dynamic_ab as E
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.dead_slots import DeadSlotLedger
from mahjong.fp_filter_cand import apply_fp_filter
from mahjong.glasses import load_ruleset_config
from mahjong.live_correct import _exclude_meldzone_ledger_rows
from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.rules import get_tile_spec
from mahjong.table_memory import warp_box
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known

DICE_REF = [790.0, 364.0, 972.0, 433.0]  # t=130s 骰子盘实测框
REF_T = 130.0


def load_items(step: float = 0.3) -> list[dict]:
    a = pickle.loads((LIVE / "cache_dyn_40_100_s3.pkl").read_bytes())
    b = pickle.loads((HERE / "cache_dyn_100_145_s03.pkl").read_bytes())
    merged = [it for it in a if 40.0 <= it["t"] <= 100.0]
    last_t = merged[-1]["t"]
    # 拼接 100.3 起：把 b 中第一帧相对 last_t 的运动链补上（b[0] motion=None，b[1] 相对 b[0]）
    tail = [it for it in b if it["t"] > last_t + 1e-6]
    items = merged + tail
    if step > 0.31:
        # 按目标步长抽样，并累乘 motion（矩阵作用：v_new = M @ v_old）
        out = []
        acc = None
        next_t = items[0]["t"]
        for it in items:
            if it["t"] < next_t - 1e-6:
                M = it.get("motion")
                if M is not None:
                    acc = (np.asarray(M, dtype=np.float64) @ acc) if acc is not None else np.asarray(M, dtype=np.float64)
                continue
            M = it.get("motion")
            if acc is not None and M is not None:
                M_use = np.asarray(M, dtype=np.float64) @ acc
            elif M is not None:
                M_use = np.asarray(M, dtype=np.float64)
            else:
                M_use = acc
            it2 = dict(it)
            it2["motion"] = M_use
            out.append(it2)
            acc = None
            next_t = it["t"] + step
        items = out
    return items


def gt_river_snapshots() -> dict[float, list[dict]]:
    p = ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl"
    by_t: dict[int, list[dict]] = collections.defaultdict(list)
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        by_t[int(r["t_ms"])].append(r)
    out = {}
    for t_ms, rs in sorted(by_t.items()):
        riv = [r for r in rs if str(r.get("zone")) == "中间出牌区" and str(r.get("tile") or "") not in ("", "未知")]
        if riv:
            out[t_ms / 1000.0] = riv
    return out


def dice_box_at(t: float, cache_drift: dict[float, list[float]]) -> list[float]:
    # 用预计算的 t -> dice_box 插值/最近邻；没有则回退参考框
    if not cache_drift:
        return DICE_REF
    kt = min(cache_drift.keys(), key=lambda k: abs(k - t))
    return cache_drift[kt]


def run_replay(items: list[dict], use_dsl: bool, ledger_factory=None, copies_override=None):
    rules = load_ruleset_config("hainan_mahjong")
    spec = get_tile_spec(rules)
    copies_map = {str(k): int(v) for k, v in spec.copies.items()}
    if copies_override is not None:
        copies_map.update(copies_override)
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    ledger = (ledger_factory() if ledger_factory is not None else DeadSlotLedger()) if use_dsl else None
    frames_out = []
    snap_records = {}
    max_counts = {}
    over4_frames = 0
    peak_total = 0
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        tracked = mem.rows()
        h = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
        h = filter_dead_history_rows(h, hide_occluded=True)
        hb = [r.get("box") for r in (tracked if not it.get("hand") else []) if r.get("box")]
        h = _filter_hand_band_history(h, [], 1920, 1080)
        h = apply_fp_filter(h, now_t=float(t), tracks=all_tr)
        h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
        own_hand = list(hand) if (hand and len(hand) >= 10) else []
        if ledger is not None:
            h = ledger.update(
                h, float(t), turn=mem.summary(),
                melds=[dict(m) for m in mem.melds[-6:]],
                copies=copies_map, own_hand=own_hand,
            )
        # view_assemble unowned (owner_enabled=False)
        unowned = [
            r for r in h
            if not r.get("meld") and not r.get("predeal") and not r.get("claimed")
            and str(r.get("tile") or "") not in ("", "?")
            and not (r.get("tentative") and not r.get("confirmed"))
        ]
        cnt = collections.Counter(str(r["tile"]) for r in unowned)
        for k, v in cnt.items():
            max_counts[k] = max(max_counts.get(k, 0), v)
        if any(v > 4 for v in cnt.values()):
            over4_frames += 1
        peak_total = max(peak_total, len(unowned))
        frames_out.append((float(t), unowned))
        snap_records[round(float(t), 4)] = {
            "rows": [
                {"tile": str(r.get("tile") or ""), "box": [float(x) for x in r.get("box", [])],
                 "track_id": r.get("track_id"), "seq": r.get("seq"), "dead": bool(r.get("dead")),
                 "first_t": r.get("first_t")}
                for r in unowned
            ],
            "n_raw_history": len(h),
        }
    return {
        "frames": frames_out,
        "max_counts": dict(sorted(max_counts.items(), key=lambda kv: -kv[1])),
        "over4_frames": over4_frames,
        "n_frames": len(items),
        "peak_total": peak_total,
        "snap_records": snap_records,
    }


def eval_gt(frames, seg_lo=64.0, seg_hi=99.0, match_px=45.0):
    gt_map = gt_river_snapshots()
    c = gt_n = pred_n = mp = 0
    nsnap = 0
    for tg, glist in sorted(gt_map.items()):
        if not (seg_lo <= tg <= seg_hi):
            continue
        ft, rr = min(frames, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > 0.25:
            continue
        nsnap += 1
        used = set()
        for p in rr:
            b = p["box"]
            px, py = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            bj, bd = None, match_px
            for j, g in enumerate(glist):
                if j in used:
                    continue
                d = math.hypot(px - float(g["cx"]), py - float(g["cy"]))
                if d <= bd:
                    bj, bd = j, d
            pred_n += 1
            if bj is not None:
                used.add(bj)
                mp += 1
                if str(p["tile"]) == str(glist[bj]["tile"]):
                    c += 1
        gt_n += len(glist)
    return {"snaps": nsnap, "P": round(c / max(1, pred_n), 4), "R": round(c / max(1, gt_n), 4),
            "pos_R": round(mp / max(1, gt_n), 4), "Top1": round(c / max(1, mp), 4)}


def main():
    out = {}
    for step_name, step in (("dense_0.3s", 0.3), ("live_0.9s", 0.9)):
        items = load_items(step)
        for name, use_dsl in (("no_dsl", False), ("cur_dsl", True)):
            r = run_replay(items, use_dsl=use_dsl)
            gt_eval = eval_gt(r["frames"])
            at_130 = min(r["frames"], key=lambda x: abs(x[0] - 130.0))
            c130 = collections.Counter(x["tile"] for x in at_130[1])
            summary = {
                "gt_eval_64_100": gt_eval,
                "over4_frames": r["over4_frames"],
                "n_frames": r["n_frames"],
                "peak_total": r["peak_total"],
                "max_counts_top10": dict(list(r["max_counts"].items())[:10]),
                "max_over_4_tiles": {k: v for k, v in r["max_counts"].items() if v > 4},
                "at_130s_total": len(at_130[1]),
                "at_130s_counts_top10": dict(c130.most_common(10)),
            }
            out[f"{step_name}/{name}"] = summary
            print(f"\n=== {step_name} / {name} ===")
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            # 保存 130s 附近完整快照供诊断与画图
            for tt in (128.0, 130.0, 132.0):
                key_t = min(r["snap_records"].keys(), key=lambda k: abs(k - tt))
                out[f"{step_name}/{name}"][f"snap_{tt}"] = r["snap_records"][key_t]
    (HERE / "baseline_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSaved", HERE / "baseline_summary.json")


if __name__ == "__main__":
    main()
