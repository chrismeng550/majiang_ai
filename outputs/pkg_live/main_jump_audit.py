# -*- coding: utf-8 -*-
"""主线 P1.2 取证：跳位（身份转移 / 换框 / 复活）后改名的身份错误审计。

只读 pkl 缓存回放，不改任何生产文件；跳位与改名事件全部来自 TableMemory 自带的
transfers / revivals 日志 + 一个只读包装的 _handover（只记录，不改行为）。

回答三个问题：
  1) 跳位事件有多少、其中多少在真值上属于"身份错"（落点真值牌名 != 轨迹牌名，或原位真值仍是本牌）；
  2) 改名事件里有多少发生在跳位后 3s 内（跳位后改名 = 身份错的直接证据）；
  3) GT 快照里"位置对但牌名错"的行，有多少能归到这些跳位轨迹上。
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import a_fp_filter_eval as A  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402
from mahjong.table_memory import tile_distance  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402

MATCH_PX = 45.0
GT_TOL_S = 0.6
JUMP_MIN_TILES = 0.9          # 与 _pair_transfers 里 handover 门限同量级
POST_JUMP_WINDOW_S = 3.0
OUT_JSON = LIVE / "main_jump_audit.json"


def _center(b) -> tuple[float, float]:
    return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)


def _gt_near(snaps: dict[float, list[dict]], t: float, cx: float, cy: float):
    """离 t 最近的 GT 快照里 (cx,cy) 45px 内的真值行；无覆盖返回 (None, None)。"""
    if not snaps:
        return None, None
    tg = min(snaps.keys(), key=lambda x: abs(x - t))
    if abs(tg - t) > GT_TOL_S:
        return None, None
    best = None
    for g in snaps[tg]:
        d = math.hypot(cx - float(g["cx"]), cy - float(g["cy"]))
        if d <= MATCH_PX and (best is None or d < best[0]):
            best = (d, g)
    return (best[1] if best else None), tg


def replay(cache_name: str) -> dict[str, Any]:
    items = pickle.loads((LIVE / cache_name).read_bytes())
    snaps = L.gt_snapshots()
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )

    handover_log: list[dict[str, Any]] = []
    orig_handover = mem._handover

    def _handover(tr, t, matched_ids=None):   # 只读包装：记录大幅换框，不改行为
        old_box = list(tr.box)
        orig_handover(tr, t, matched_ids)
        new_box = list(tr.box)
        d = tile_distance(new_box, old_box)
        if d > JUMP_MIN_TILES:
            handover_log.append({
                "t": round(float(t), 3), "kind": "handover", "track_id": tr.track_id,
                "dist": round(float(d), 3), "from": [round(float(v), 1) for v in old_box],
                "to": [round(float(v), 1) for v in new_box], "label": tr.label or "",
            })

    mem._handover = _handover

    seen_transfer: set[tuple] = set()
    seen_revival: set[tuple] = set()
    jumps: list[dict[str, Any]] = []
    label_changes: list[dict[str, Any]] = []
    prev_labels: dict[int, Any] = {}
    frames: list[tuple[float, list[dict]]] = []
    view_by_t: list[tuple[float, list[dict]]] = []

    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)

        for ev in list(mem.transfers):
            key = (ev.get("t"), ev.get("track_id"))
            if key in seen_transfer:
                continue
            seen_transfer.add(key)
            jumps.append({"t": ev["t"], "kind": "transfer", "track_id": ev["track_id"],
                          "dist": ev["dist"], "from": ev["from"], "to": ev["to"],
                          "label": ev.get("tile") or ""})
        for ev in list(mem.revivals):
            key = (ev.get("t"), ev.get("track_id"))
            if key in seen_revival:
                continue
            seen_revival.add(key)
            jumps.append({"t": ev["t"], "kind": "revive", "track_id": ev["track_id"],
                          "dist": ev["dist"], "from": None, "to": ev["box"],
                          "label": ev.get("label") or "", "det_tile": ev.get("det_tile"),
                          "det_conf": ev.get("det_conf"), "same_label": ev.get("same_label")})
        for ev in handover_log:
            jumps.append(dict(ev))
        handover_log.clear()

        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        for tr in all_tr:
            tid = getattr(tr, "track_id", None)
            lab = tr.label
            if tid in prev_labels and prev_labels[tid] != lab:
                label_changes.append({
                    "t": round(float(t), 3), "track_id": tid, "old": prev_labels[tid] or "",
                    "new": lab or "", "source": str(getattr(tr, "label_source", "") or ""),
                    "moved": bool(getattr(tr, "moved", False)),
                    "moved_t": round(float(getattr(tr, "moved_t", 0.0) or 0.0), 3),
                    "box": [round(float(v), 1) for v in (tr.box or [])],
                })
            prev_labels[tid] = lab

        hr = mem.history_rows()
        v = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
        v = filter_dead_history_rows(v, hide_occluded=True)
        v = _filter_hand_band_history(v, [], 1920, 1080)
        v = apply_fp_filter(v, now_t=float(t), tracks=all_tr)
        view = [{"tile": str(r.get("tile") or ""), "box": list(r.get("box") or []),
                 "track_id": r.get("track_id")} for r in v]
        frames.append((float(t), view))
        view_by_t.append((float(t), view))

    # ---- 跳位事件的真值判定 ----
    jump_by_track: dict[int, list[dict]] = {}
    for j in jumps:
        if j["dist"] is None or float(j["dist"]) <= JUMP_MIN_TILES:
            continue
        cx_to, cy_to = _center(j["to"])
        g_new, tg = _gt_near(snaps, j["t"], cx_to, cy_to)
        g_old = None
        if j.get("from"):
            cx_fr, cy_fr = _center(j["from"])
            g_old, _ = _gt_near(snaps, j["t"], cx_fr, cy_fr)
        j["gt_new"] = (str(g_new["tile"]) if g_new else None)
        j["gt_old"] = (str(g_old["tile"]) if g_old else None)
        j["gt_t"] = tg
        if g_new is None and g_old is None:
            j["verdict"] = "no_gt"
        elif g_new is not None and str(g_new["tile"]) == (j["label"] or ""):
            j["verdict"] = "identity_ok"
        elif g_old is not None and str(g_old["tile"]) == (j["label"] or ""):
            j["verdict"] = "old_still_there"
        elif g_new is not None:
            j["verdict"] = "landed_on_other_tile"
        else:
            j["verdict"] = "old_gone_new_empty"
        jump_by_track.setdefault(int(j["track_id"]), []).append(j)

    # ---- 改名事件是否紧跟跳位 ----
    for c in label_changes:
        js = jump_by_track.get(int(c["track_id"]), [])
        recent = [j for j in js if 0.0 <= float(c["t"]) - float(j["t"]) <= POST_JUMP_WINDOW_S]
        c["post_jump"] = bool(recent)
        c["jump_dist"] = (max(float(j["dist"]) for j in recent) if recent else None)
        c["jump_kind"] = (recent[-1]["kind"] if recent else None)
        cx, cy = _center(c["box"])
        g_here, _ = _gt_near(snaps, c["t"], cx, cy)
        c["gt_here"] = (str(g_here["tile"]) if g_here else None)
        c["new_is_gt"] = (bool(g_here) and str(g_here["tile"]) == c["new"])

    # ---- GT 快照里"位置对但牌名错"的行归因 ----
    wrong_name_rows: list[dict[str, Any]] = []
    for tg, glist in sorted(snaps.items()):
        if not view_by_t:
            break
        ft, view = min(view_by_t, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > L.TOL_S:
            continue
        used = set()
        for g in glist:
            best, bd = None, MATCH_PX
            for k, p in enumerate(view):
                if k in used:
                    continue
                px, py = _center(p["box"])
                d = math.hypot(px - float(g["cx"]), py - float(g["cy"]))
                if d <= bd:
                    bd, best = d, k
            if best is None:
                continue
            used.add(best)
            p = view[best]
            if p["tile"] != str(g["tile"]):
                tid = p.get("track_id")
                js = jump_by_track.get(int(tid), []) if tid is not None else []
                wrong_name_rows.append({
                    "t": round(float(tg), 3), "gt": str(g["tile"]), "pred": p["tile"],
                    "track_id": tid,
                    "had_jump": bool(js),
                    "last_jump_t": (js[-1]["t"] if js else None),
                    "last_jump_dist": (js[-1]["dist"] if js else None),
                    "last_jump_kind": (js[-1]["kind"] if js else None),
                    "last_jump_verdict": (js[-1].get("verdict") if js else None),
                })

    return {"frames": frames, "jumps": jumps, "label_changes": label_changes,
            "wrong_name_rows": wrong_name_rows}


def summarize(out: dict[str, Any], seg) -> dict[str, Any]:
    m = A.brief_metrics(L.eval_frames(out["frames"], seg))
    jumps = [j for j in out["jumps"] if j.get("dist") is not None and float(j["dist"]) > JUMP_MIN_TILES]
    verdict = {}
    for j in jumps:
        verdict[j["verdict"]] = verdict.get(j["verdict"], 0) + 1
    kinds = {}
    for j in jumps:
        kinds[j["kind"]] = kinds.get(j["kind"], 0) + 1
    lc = out["label_changes"]
    post = [c for c in lc if c["post_jump"]]
    wn = out["wrong_name_rows"]
    wn_jump = [r for r in wn if r["had_jump"]]
    return {
        "P": m["precision"], "R": m["recall"], "top1": m["top1"],
        "churn": [m["churn"]["removed_events"], m["churn"]["renamed_at_pos_events"],
                  m["churn"]["order_inversions"]],
        "n_jumps_gt_min": len(jumps), "jump_kinds": kinds, "jump_verdicts": verdict,
        "n_label_changes": len(lc), "n_post_jump_renames": len(post),
        "post_jump_new_is_gt": sum(1 for c in post if c["new_is_gt"]),
        "post_jump_by_source": {s: sum(1 for c in post if c["source"] == s)
                                for s in sorted({c["source"] for c in post})},
        "n_wrong_name_rows": len(wn), "n_wrong_name_with_jump": len(wn_jump),
        "wrong_name_jump_verdicts": {v: sum(1 for r in wn_jump if r["last_jump_verdict"] == v)
                                     for v in sorted({str(r["last_jump_verdict"]) for r in wn_jump})},
    }


def main() -> None:
    caches = (A.CACHE_DENSE, A.CACHE_SPARSE)
    if len(sys.argv) > 1 and sys.argv[1] == "final":
        caches = (A.CACHE_DENSE, A.CACHE_SPARSE, A.CACHE_HOLDOUT)
    res: dict[str, Any] = {}
    for cache_name, seg, tag in caches:
        out = replay(cache_name)
        s = summarize(out, seg)
        res[tag] = {"summary": s,
                    "jumps": out["jumps"][:400],
                    "label_changes": out["label_changes"][:400],
                    "wrong_name_rows": out["wrong_name_rows"][:400]}
        print(f"[{tag}] P={s['P']:.4f} R={s['R']:.4f} top1={s['top1']:.4f} churn={s['churn']}")
        print(f"    jumps={s['n_jumps_gt_min']} kinds={s['jump_kinds']} verdicts={s['jump_verdicts']}")
        print(f"    label_changes={s['n_label_changes']} post_jump={s['n_post_jump_renames']} "
              f"(new==GT: {s['post_jump_new_is_gt']}) by_source={s['post_jump_by_source']}")
        print(f"    wrong_name_rows={s['n_wrong_name_rows']} with_jump={s['n_wrong_name_with_jump']} "
              f"verdicts={s['wrong_name_jump_verdicts']}", flush=True)
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
