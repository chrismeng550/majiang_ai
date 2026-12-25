# -*- coding: utf-8 -*-
"""D2 离线验证：死牌「消失迟滞」视图防闪烁器。

流程：
  1) 按生产完整视图链复刻三缓存逐帧输出（history_rows → _drop_stale_occluded_history(8)
     → filter_dead_history_rows(hide_occluded=True) → _filter_hand_band_history → apply_fp_filter），
     先用 L.eval_frames 核对给定基线（误差要求 <0.002）。
  2) 只在稠密+稀疏上做网格调参（exit_grace_s × enter_min_frames），指标：
     P / R / Top1、churn(removed/renamed/order_inv)、以及「闪烁往返次数」
     （条目从快照消失后 ≤2s 又以同身份重现的次数，最贴近用户看到的闪没）。
  3) 参数完全选定后，280-320 留出只跑 1 次最终验证。
不调用 ONNX/不跑实时，只读已有 pickle 缓存，纯 Python，可复现。
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import dead_ledger_eval_lib as L  # noqa: E402
import eval_dynamic_ab as E  # noqa: E402
from mahjong.dead_exit_hysteresis import DeadExitHysteresis  # noqa: E402
from mahjong.dead_ledger import filter_dead_history_rows  # noqa: E402
from mahjong.fp_filter_cand import apply_fp_filter  # noqa: E402
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402

CACHES = {
    "dense": ("cache_dyn_40_100_s3.pkl", (40, 100)),
    "sparse": ("cache_dyn_40_100.pkl", (40, 100)),
    "holdout": ("cache_dyn_280_320.pkl", (280, 320)),
}
EXPECTED = {
    "dense": {"precision": 0.8645, "recall": 0.8196, "top1": 0.9640, "removed": 70, "renamed": 33, "order_inv": 34},
    "sparse": {"precision": 0.7717, "recall": 0.6514, "top1": 0.8950, "removed": 39, "renamed": 22, "order_inv": 12},
    "holdout": {"precision": 0.9231, "recall": 0.8372, "top1": 1.0000, "removed": 33, "renamed": 11, "order_inv": 2},
}
GRACES = (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.2, 1.6, 2.0)
ENTERS = (1, 2)


def capture(cache_name: str, strict_extra_filter: bool = False) -> list[tuple[float, list[dict]]]:
    """复刻 live_server 的 table_history 生产链路（DEAD_LEDGER_VIEW=1 + FP_FILTER_VIEW=1）。"""
    items = pickle.loads((LIVE / cache_name).read_bytes())
    mem = E.make_memory(
        row_box_mode="current", refresh_moved=True, strong_refresh=True,
        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
        meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080),
    )
    frames: list[tuple[float, list[dict]]] = []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        hist = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        hist = _drop_stale_occluded_history(hist, all_tr, max_misses=8)
        hist = filter_dead_history_rows(hist, hide_occluded=True)
        hist = _filter_hand_band_history(hist, [], 1920, 1080)   # 缓存只有手牌牌名，无手牌框
        hist = apply_fp_filter(hist, now_t=t, tracks=all_tr)
        if strict_extra_filter:   # L.baseline_frames 的防御式过滤（可选对照）
            hist = [r for r in hist if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
        frames.append((t, [dict(r) for r in hist]))
    return frames


def key_of(r: dict):
    tid = r.get("track_id")
    if isinstance(tid, (int, float)) and int(tid) > 0:
        return ("tid", int(tid))
    seq = r.get("seq")
    if isinstance(seq, (int, float)) and int(seq) > 0:
        return ("seq", int(seq))
    b = r.get("box") or []
    if len(b) >= 4:
        return ("pos", round(((b[0] + b[2]) / 2.0) / 25.0), round(((b[1] + b[3]) / 2.0) / 25.0))
    return None


def flicker_roundtrips(frames, window: float = 2.0) -> dict:
    """闪烁往返：某身份从输出消失后 <=window 秒又回来，记 1 次；同时统计消失事件与最长空档。"""
    last_seen: dict = {}
    gone: dict = {}
    trips = vanish = 0
    gaps = []
    for t, rows in frames:
        keys = set()
        for r in rows:
            k = key_of(r)
            if k is not None:
                keys.add(k)
        for k in last_seen:
            if k not in keys:
                gone[k] = t
                vanish += 1
        for k, gt in list(gone.items()):
            if k in keys:
                gap = t - gt
                gaps.append(round(gap, 3))
                if gap <= window:
                    trips += 1
                del gone[k]
        last_seen = {k: t for k in keys}
    return {"roundtrips_le_2s": trips, "vanish_events": vanish,
            "roundtrip_gap_median": (sorted(gaps)[len(gaps) // 2] if gaps else None),
            "frames": len(frames)}


def apply_variant(frames, **kw):
    grace = kw.pop("exit_grace_s", 0.45)
    enter = kw.pop("enter_min_frames", 1)
    h = DeadExitHysteresis(exit_grace_s=grace, enter_min_frames=enter, enabled=True, **kw)
    out = []
    held = 0
    for t, rows in frames:
        step_rows = h.step(t, rows)
        held += sum(1 for r in step_rows if r.get("held"))
        out.append((t, step_rows))
    st = h.stats()
    st["held_rows_total"] = held
    return out, st


def held_row_validity(frames_after, window: float = 0.5) -> dict:
    """保活行到底保住了真牌还是留住了错牌：拿最近的全量 GT 快照核对保活行位置上的牌名。"""
    snaps = sorted(L.gt_snapshots().items())
    tot = ok = wrong_tile = no_gt = 0
    if not snaps:
        return {"held_rows": 0}
    for t, rows in frames_after:
        tg = min(snaps, key=lambda x: abs(x[0] - t))[0]
        if abs(tg - t) > window:
            continue
        glist = dict(snaps)[tg]
        for r in rows:
            if not r.get("held"):
                continue
            b = r.get("box") or []
            if len(b) < 4:
                continue
            cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            best, bd = None, 45.0
            for g in glist:
                d = ((cx - float(g["cx"])) ** 2 + (cy - float(g["cy"])) ** 2) ** 0.5
                if d <= bd:
                    bd, best = d, g
            tot += 1
            if best is None:
                no_gt += 1
            elif str(best["tile"]) == r["tile"]:
                ok += 1
            else:
                wrong_tile += 1
    return {"held_rows": tot, "gt_correct": ok, "gt_wrong_tile": wrong_tile, "no_gt_at_pos": no_gt,
            "correct_rate": round(ok / max(1, tot), 4)}


def summarize(res: dict) -> dict:
    ch = res["churn"]
    return {"P": res["precision"], "R": res["recall"], "Top1": res["top1"],
            "removed": ch["removed_events"], "renamed": ch["renamed_at_pos_events"],
            "order_inv": ch["order_inversions"],
            "churn_total": ch["removed_events"] + ch["renamed_at_pos_events"] + ch["order_inversions"]}


def main():
    report: dict = {"params_expected": EXPECTED, "baseline_check": {}, "grid": {}, "chosen": None}

    print("=== 1) 复刻生产链路并核对基线 ===", flush=True)
    captured = {}
    for name, (cache_name, seg) in CACHES.items():
        if name in ("dense", "sparse", "holdout") and not (LIVE / cache_name).exists():
            print(f"  {name}: 缓存缺失 {cache_name}", flush=True)
            continue
        frames = capture(cache_name)
        res = L.eval_frames(frames, seg)
        s = summarize(res)
        exp = EXPECTED[name]
        dP = round(s["P"] - exp["precision"], 4)
        dR = round(s["R"] - exp["recall"], 4)
        fl = flicker_roundtrips(frames)
        report["baseline_check"][name] = {"got": s, "expected": exp, "delta_P": dP, "delta_R": dR,
                                          "flicker": fl, "n_frames": len(frames)}
        ok = abs(dP) < 0.002 and abs(dR) < 0.002
        print(f"  {name:8s} P={s['P']} (Δ{dP:+.4f}) R={s['R']} (Δ{dR:+.4f}) Top1={s['Top1']} "
              f"churn={s['removed']}/{s['renamed']}/{s['order_inv']} 闪烁往返={fl['roundtrips_le_2s']} "
              f"消失事件={fl['vanish_events']} {'OK' if ok else 'MISMATCH'}", flush=True)
        if not ok:
            frames2 = capture(cache_name, strict_extra_filter=True)
            s2 = summarize(L.eval_frames(frames2, seg))
            print(f"    备选口径(额外过滤 meld/claimed/predeal): P={s2['P']} R={s2['R']} churn={s2['removed']}/{s2['renamed']}/{s2['order_inv']}", flush=True)
            report["baseline_check"][name]["alt_strict_filter"] = s2
            if abs(s2["P"] - exp["precision"]) < abs(dP):
                frames = frames2
                print(f"    → 采用备选口径（更接近给定基线）", flush=True)
                s = s2
        captured[name] = (frames, s, fl)

    print("\n=== 2) 网格调参（只用稠密+稀疏） ===", flush=True)
    base = {n: captured[n][1] for n in captured}
    variants = []
    for grace in GRACES:
        for enter in ENTERS:
            variants.append({"name": f"grace={grace},enter={enter}", "exit_grace_s": grace, "enter_min_frames": enter})
    for grace in (0.3, 0.45, 0.6, 0.9, 1.2):
        for mh in (2, 3):
            variants.append({"name": f"grace={grace},enter=1,hits>={mh}",
                             "exit_grace_s": grace, "enter_min_frames": 1, "hold_min_hits": mh})
    for grace in (0.6, 1.2, 2.0):
        variants.append({"name": f"grace={grace},enter=1,states=active",
                         "exit_grace_s": grace, "enter_min_frames": 1, "hold_states": ("active",)})
        variants.append({"name": f"grace={grace},enter=1,states=active,hits>=2",
                         "exit_grace_s": grace, "enter_min_frames": 1, "hold_states": ("active",), "hold_min_hits": 2})
    rows_out = []
    for cfg in variants:
        kw = {k: v for k, v in cfg.items() if k != "name"}
        line = {"variant": cfg["name"], "kw": {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()},
                "caches": {}}
        feasible, gain = True, 0.0
        for name in ("dense", "sparse"):
            if name not in captured:
                continue
            frames = captured[name][0]
            vf, st = apply_variant(frames, **kw)
            res = summarize(L.eval_frames(vf, CACHES[name][1]))
            fl = flicker_roundtrips(vf)
            hv = held_row_validity(vf)
            dP = round(res["P"] - base[name]["P"], 4)
            dR = round(res["R"] - base[name]["R"], 4)
            line["caches"][name] = {"got": res, "delta_P": dP, "delta_R": dR,
                                    "d_churn": res["churn_total"] - base[name]["churn_total"],
                                    "flicker": fl, "flicker_base": captured[name][2]["roundtrips_le_2s"],
                                    "held_validity": hv, "hyst_stats": st}
            if dP < -0.005 or dR < -0.005:
                feasible = False
            gain -= (res["churn_total"] - base[name]["churn_total"])
            gain -= (fl["roundtrips_le_2s"] - captured[name][2]["roundtrips_le_2s"])
        line["feasible"] = feasible
        line["gain_score"] = round(gain, 2)
        rows_out.append(line)
        dc = line["caches"].get("dense", {})
        sc = line["caches"].get("sparse", {})
        print(f"  {cfg['name']:34s} | dense ΔP={dc.get('delta_P')} ΔR={dc.get('delta_R')} 闪烁={dc.get('flicker', {}).get('roundtrips_le_2s')} "
              f"保活命中={dc.get('held_validity', {}).get('correct_rate')} "
              f"| sparse ΔP={sc.get('delta_P')} ΔR={sc.get('delta_R')} 闪烁={sc.get('flicker', {}).get('roundtrips_le_2s')} "
              f"| gain={gain:.1f} {'✓可行' if feasible else '✗掉点'}", flush=True)
    report["grid"] = rows_out

    feas = [r for r in rows_out if r["feasible"]]
    best = max(feas, key=lambda x: (x["gain_score"], -abs(x["kw"].get("exit_grace_s", 0)))) if feas else None
    print("\n=== 3) 选定参数与留出段单次验证 ===", flush=True)
    if best is None:
        print("  没有满足「P/R 不降(容忍0.5pp)」的组合 → 不建议接入", flush=True)
        report["chosen"] = None
    else:
        kw = best["kw"]
        report["chosen"] = {"variant": best["variant"], "kw": kw, "gain_score": best["gain_score"],
                            "tuning_caches": best["caches"]}
        print(f"  选定 {best['variant']} (kw={kw}) gain={best['gain_score']}", flush=True)
        if "holdout" in captured:
            frames = captured["holdout"][0]
            vf, st = apply_variant(frames, **kw)
            res = summarize(L.eval_frames(vf, CACHES["holdout"][1]))
            fl = flicker_roundtrips(vf)
            hv = held_row_validity(vf)
            base_h = base["holdout"]
            h0 = captured["holdout"][2]
            report["holdout_final"] = {"got": res, "baseline": base_h, "flicker": fl, "flicker_baseline": h0,
                                       "held_validity": hv, "hyst_stats": st,
                                       "delta_P": round(res["P"] - base_h["P"], 4),
                                       "delta_R": round(res["R"] - base_h["R"], 4),
                                       "d_churn": res["churn_total"] - base_h["churn_total"],
                                       "d_flicker": fl["roundtrips_le_2s"] - h0["roundtrips_le_2s"]}
            print(f"  留出(仅1次): P={res['P']} (Δ{report['holdout_final']['delta_P']:+.4f}) R={res['R']} "
                  f"(Δ{report['holdout_final']['delta_R']:+.4f}) Top1={res['Top1']} "
                  f"churn {base_h['removed']}/{base_h['renamed']}/{base_h['order_inv']} → {res['removed']}/{res['renamed']}/{res['order_inv']} "
                  f"闪烁往返 {h0['roundtrips_le_2s']} → {fl['roundtrips_le_2s']} 保活命中={hv.get('correct_rate')}", flush=True)

    (LIVE / "e_exit_hyst_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nwrote e_exit_hyst_results.json", flush=True)


if __name__ == "__main__":
    main()
