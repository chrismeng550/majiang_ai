# -*- coding: utf-8 -*-
"""独立 1x 验收汇总：重绑跳位误并清单、第 3 张同名牌延迟、完整口径未归属 precision。

只读 outputs/pkg_live/indep_1x_audit/raw_*.json 与缓存/GT，不改任何生产文件。
输出：
  indep_1x_audit_summary.json
  indep_rebind_jump_mismerge.csv / .json
  indep_full_precision.json
  indep_delay_by_ordinal.json
  report_indep_1x_acceptance.md（部分章节由本脚本生成数据，最终报告另写）
"""
from __future__ import annotations

import csv
import json
import math
import pickle
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
OUT = LIVE / "indep_1x_audit"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))
sys.path.insert(0, str(OUT))

import eval_dynamic_ab as E  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402


def load_gt(seg=(55.0, 95.0), min_rows=1) -> dict[int, list[dict]]:
    by_t = defaultdict(list)
    p = ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl"
    for line in p.open(encoding="utf-8-sig"):
        if not line.strip():
            continue
        r = json.loads(line)
        if str(r.get("zone") or "") in ("我手牌", "区域外"):
            continue
        if str(r.get("tile") or "") in ("", "未知"):
            continue
        t = float(r["t_ms"]) / 1000.0
        if seg[0] <= t <= seg[1]:
            by_t[int(r["t_ms"])].append(r)
    return {k: v for k, v in by_t.items() if len(v) >= min_rows}


def center(box) -> tuple[float, float]:
    if not box or len(box) < 4:
        return (0.0, 0.0)
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


def match_45(pred: list[tuple[str, tuple[float, float] | None]], gt: list[dict]) -> tuple[int, int, int]:
    """45px 一对一贪心匹配（按牌名+位置）；无位置的行退化为牌名多重集匹配。"""
    pred = sorted(pred, key=lambda x: (x[1] is None, x[0]))
    used = set()
    ok = 0
    for pname, ppos in pred:
        best, bd = None, 45.0
        for j, g in enumerate(gt):
            if j in used or str(g["tile"]) != pname:
                continue
            if ppos is None:
                best, bd = j, 0.0
                break
            d = math.hypot(ppos[0] - float(g["cx"]), ppos[1] - float(g["cy"]))
            if d <= bd:
                best, bd = j, d
        if best is not None:
            used.add(best)
            ok += 1
    return ok, len(pred), len(gt)


def hist_pos_index(raw: dict) -> list[tuple[float, dict[int, tuple[float, float]]]]:
    idx = []
    for e in raw["events"]:
        if e["kind"] == "hist_state":
            idx.append((float(e["t"]), {r["tid"]: (r["cx"], r["cy"]) for r in e.get("rows", [])}))
    idx.sort()
    return idx


def nearest_pos(idx, t, tid):
    if not idx or tid is None:
        return None
    best = min(idx, key=lambda x: abs(x[0] - t))
    if abs(best[0] - t) > 0.6:
        return None
    return best[1].get(tid)


def eval_unowned(raw: dict, gt_full: dict, gt_all: dict) -> dict:
    snaps = [s for s in raw["snaps"] if s.get("unowned") is not None]
    pos_idx = hist_pos_index(raw)
    seg = (min(s["t"] for s in snaps), max(s["t"] for s in snaps))
    out = {"tag": raw["tag"], "t_range": [round(seg[0], 2), round(seg[1], 2)],
           "n_snaps": len(snaps), "n_fast": sum(1 for s in snaps if s["fast"])}

    # 主口径：近完整桌面快照（labels_v4 ≥5 行，45px 一对一位置匹配）
    for label, gt, need_pos in (("full_ge5", gt_full, True), ("all_ge1_multiset", gt_all, False)):
        tot_ok = tot_pred = tot_gt = 0
        frames = []
        for k, grows in sorted(gt.items()):
            t_gt = k / 1000.0
            if not (seg[0] + 0.2 <= t_gt <= seg[1] - 0.2):
                continue
            cands = [s for s in snaps if abs(float(s["t"]) - t_gt) <= 1.5]
            if not cands:
                continue
            s = min(cands, key=lambda x: abs(float(x["t"]) - t_gt))
            pred = []
            for d in s.get("unowned_detail") or [{"tile": x} for x in s["unowned"]]:
                pos = nearest_pos(pos_idx, float(s["t"]), d.get("track_id")) if need_pos else None
                pred.append((str(d["tile"]), pos))
            ok, npred, ngt = match_45(pred, grows)
            tot_ok += ok; tot_pred += npred; tot_gt += ngt
            frames.append({"t_gt": t_gt, "t_snap": s["t"], "correct": ok, "pred": npred, "gt": ngt})
        out[label] = {
            "gt_frames": len(frames), "gt_total": tot_gt, "pred_total": tot_pred, "correct": tot_ok,
            "precision": round(tot_ok / max(1, tot_pred), 4),
            "recall": round(tot_ok / max(1, tot_gt), 4),
            "f1": round(2 * tot_ok / max(1, tot_pred + tot_gt), 4),
            "mean_extra_rows": round(sum(f["pred"] - f["correct"] for f in frames) / max(1, len(frames)), 2),
            "frames": frames,
        }

    # 客观物理一致性（不需要人眼 GT）
    dup_pairs = []
    over4 = 0
    for s in snaps:
        c = Counter(s["unowned"])
        over4 += sum(1 for v in c.values() if v > 4)
        pos = []
        for d in s.get("unowned_detail") or [{"tile": x} for x in s["unowned"]]:
            p = nearest_pos(pos_idx, float(s["t"]), d.get("track_id"))
            if p is not None:
                pos.append((str(d["tile"]), p))
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                if pos[i][0] == pos[j][0] and math.hypot(pos[i][1][0] - pos[j][1][0], pos[i][1][1] - pos[j][1][1]) <= 45:
                    dup_pairs.append({"t": s["t"], "tile": pos[i][0], "pos": pos[i][1]})
    out["physical"] = {"over4_snap_count": over4, "dup_same_tile_pos_pairs": len(dup_pairs),
                       "dup_examples": dup_pairs[:10]}
    out["mean_res_lag_s"] = round(statistics.mean(
        [max(0.0, float(s["t"]) - float(s["input_t"])) for s in snaps]), 3)
    return out


def build_physical_gt_events(gt_all: dict, seg=(55.0, 90.0)) -> list[dict]:
    """把稀疏 GT 行按 (牌名, 45px, 3s) 聚成物理出牌事件，取首见时刻为 t_available 代理。"""
    events = []
    for k in sorted(gt_all):
        t = k / 1000.0
        if not (seg[0] <= t <= seg[1]):
            continue
        for r in gt_all[k]:
            name, cx, cy = str(r["tile"]), float(r["cx"]), float(r["cy"])
            best = None
            for e in events:
                if e["tile"] == name and t - e["t_last"] <= 3.0 and math.hypot(cx - e["cx"], cy - e["cy"]) <= 45.0:
                    best = e
                    break
            if best is None:
                e = {"tile": name, "cx": cx, "cy": cy, "t_available": t, "t_last": t, "n_obs": 1}
                events.append(e)
            else:
                best["t_last"] = t
                best["n_obs"] += 1
    events.sort(key=lambda x: x["t_available"])
    cnt = Counter()
    for e in events:
        cnt[e["tile"]] += 1
        e["ordinal"] = cnt[e["tile"]]
    return events


def eval_delay(raw: dict, events: list[dict]) -> dict:
    snaps = sorted([s for s in raw["snaps"] if s.get("unowned") is not None], key=lambda x: float(x["t"]))
    res = []
    for e in events:
        t0 = e["t_available"]
        cand = [s for s in snaps if float(s["t"]) >= t0 - 0.25]
        t_ledger = None
        for i, s in enumerate(cand):
            if e["tile"] not in (s.get("unowned") or []):
                continue
            # 后续 2s 内至少有 1 帧仍含该牌名（避免瞬时假阳性）
            later = [q for q in cand[i + 1:] if float(q["t"]) <= float(s["t"]) + 2.0]
            if any(e["tile"] in (q.get("unowned") or []) for q in later):
                t_ledger = float(s["t"])
                break
        res.append({"tile": e["tile"], "ordinal": e["ordinal"], "t_available": t0,
                    "cx": e["cx"], "cy": e["cy"],
                    "t_ledger": t_ledger,
                    "delay": round(max(0.0, t_ledger - t0), 3) if t_ledger is not None else None,
                    "never_entered": t_ledger is None})
    by_ord = {}
    for o in (1, 2, 3, 4):
        sub = [r for r in res if r["ordinal"] == o]
        ds = [r["delay"] for r in sub if r["delay"] is not None]
        by_ord[str(o) + ("+" if o == 4 else "")] = {
            "n": len(sub), "entered": len(ds), "never_entered": len(sub) - len(ds),
            "never_entered_rate": round((len(sub) - len(ds)) / max(1, len(sub)), 4),
            "delay_p50": round(statistics.median(ds), 3) if ds else None,
            "delay_p90": round(sorted(ds)[int(0.9 * (len(ds) - 1))], 3) if ds else None,
            "delay_max": round(max(ds), 3) if ds else None,
        }
    west = [r for r in res if r["tile"] == "西风"]
    return {"tag": raw["tag"], "by_ordinal": by_ord,
            "west_events": west,
            "all": res}


def replay_cache_jump_events() -> list[dict]:
    """确定性缓存回放（生产同参），用于补 1x 跳帧漏掉的 57–61s 跳位窗口。"""
    import indep_1x_audit as A
    items = pickle.loads((LIVE / "cache_dyn_40_100_s3.pkl").read_bytes())
    events = []
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True, ownership=False)
    A._hook_memory(mem, events, time.perf_counter() if False else 0.0)
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None)
    return [e for e in events if e["kind"] == "label_change"]


def build_jump_checklist(gt_all: dict, variants: dict[str, dict], cache_changes: list[dict]) -> list[dict]:
    rows = []
    for source, changes in [("cache_dense_40_100", cache_changes)] + [
        ("1x_" + tag, [e for e in raw["events"] if e["kind"] == "label_change"])
        for tag, raw in variants.items()
    ]:
        for e in changes:
            t = float(e["t"])
            src = str(e.get("source") or "")
            jump = float(e.get("jump_tiles") or 0.0)
            old_tile, new_tile = str(e.get("old_tile") or ""), str(e.get("new_tile") or "")
            is_jump = jump > 1.0 or (src in ("reid", "transfer", "pair_transfer", "revive") and jump > 0.5)
            is_drift = (not is_jump) and old_tile and src in ("strong_refresh", "refresh", "reid") and jump > 0.3
            is_overwrite = old_tile and src in ("strong_refresh", "refresh", "reid", "transfer", "pair_transfer", "revive")
            if not (is_jump or is_drift or is_overwrite):
                continue
            keys = [k for k in gt_all if abs(k / 1000.0 - t) <= 0.45]
            gt_at = None
            if keys:
                k = min(keys, key=lambda x: abs(x / 1000.0 - t))
                nx, ny = e.get("new_pos") or [0, 0]
                best, bd = None, 45.0
                for g in gt_all[k]:
                    d = math.hypot(float(g["cx"]) - nx, float(g["cy"]) - ny)
                    if d <= bd:
                        best, bd = g, d
                gt_at = {"t_ms": k, "tile": best["tile"], "dist": round(bd, 1)} if best else None
            rows.append({
                "source": source, "t": round(t, 3), "tid": e["tid"],
                "old_tile": old_tile, "new_tile": new_tile, "label_source": src,
                "jump_tiles": round(jump, 3), "old_pos": e.get("old_pos"), "new_pos": e.get("new_pos"),
                "confirmed": e.get("confirmed"), "user_fixed": e.get("user_fixed"),
                "category": "jump_rebind" if is_jump else ("drift_overwrite" if is_drift else "label_overwrite"),
                "gt_tile_at_new_pos": gt_at["tile"] if gt_at else "",
                "gt_dist": gt_at["dist"] if gt_at else "",
                "gt_match": "YES" if (gt_at and gt_at["tile"] == new_tile) else ("NO" if gt_at else "NO_GT"),
            })
    rows.sort(key=lambda r: (r["source"], r["t"]))
    return rows


def creation_validity(raw: dict, gt_all: dict) -> dict:
    """客观误新增率：每个新轨迹创建时刻（first_t + 位置）与 GT 就近核对。

    注意 GT 是稀疏增量标注，NO_GT_AT_POS 不代表假牌，只代表该位置该时刻无标注；
    仅 WRONG_NAME（45px 内有明确不同牌名 GT）才是较硬的误判证据。
    """
    out = {"n_create": 0, "n_named_at_create": 0, "gt_match": 0,
           "gt_other_tile": 0, "no_gt_at_pos": 0, "no_gt_frame": 0, "cases": []}
    for e in raw["events"]:
        if e["kind"] != "create":
            continue
        t = float(e["first_t"])
        name = str(e.get("tile") or "")
        cx, cy = float(e.get("cx") or 0), float(e.get("cy") or 0)
        out["n_create"] += 1
        if name:
            out["n_named_at_create"] += 1
        keys = [k for k in gt_all if abs(k / 1000.0 - t) <= 0.6]
        if not keys:
            out["no_gt_frame"] += 1
            out["cases"].append({"t": round(t, 3), "tid": e["tid"], "tile": name,
                                 "pos": [round(cx), round(cy)], "gt": "", "gt_t": None,
                                 "dist": None, "verdict": "NO_GT_FRAME"})
            continue
        k = min(keys, key=lambda x: abs(x / 1000.0 - t))
        best, bd = None, 45.0
        for g in gt_all[k]:
            d = math.hypot(float(g["cx"]) - cx, float(g["cy"]) - cy)
            if d <= bd:
                best, bd = g, d
        if best is None:
            out["no_gt_at_pos"] += 1
            verdict = "NO_GT_AT_POS"
        elif name and str(best["tile"]) == name:
            out["gt_match"] += 1
            verdict = "MATCH"
        elif name:
            out["gt_other_tile"] += 1
            verdict = "WRONG_NAME"
        else:
            verdict = "UNNAMED_AT_CREATE"
        out["cases"].append({"t": round(t, 3), "tid": e["tid"], "tile": name,
                             "pos": [round(cx), round(cy)], "gt": best["tile"] if best else "",
                             "gt_t": k / 1000.0, "dist": round(bd, 1), "verdict": verdict})
    out["named_validated_rate"] = round(out["gt_match"] / max(1, out["n_named_at_create"]), 4)
    return out


def common_frame_precision(variants: dict, gt_full: dict) -> dict:
    """三组共同 GT 帧（每组均在 ±0.8s 内有快照）的等采样对比。"""
    common = []
    for k, grows in sorted(gt_full.items()):
        t_gt = k / 1000.0
        sel = {}
        for tag, raw in variants.items():
            c = [s for s in raw["snaps"] if abs(float(s["t"]) - t_gt) <= 0.8]
            if c:
                sel[tag] = min(c, key=lambda x: abs(float(x["t"]) - t_gt))
        if len(sel) == len(variants):
            common.append((k, grows, sel))
    out = {"n_common_gt_frames": len(common), "variants": {}}
    for tag in variants:
        tot_ok = tot_pred = tot_gt = 0
        pos_idx = hist_pos_index(variants[tag])
        for k, grows, sel in common:
            s = sel[tag]
            pred = []
            for d in s.get("unowned_detail") or [{"tile": x} for x in s["unowned"]]:
                pred.append((str(d["tile"]), nearest_pos(pos_idx, float(s["t"]), d.get("track_id"))))
            ok, npred, ngt = match_45(pred, grows)
            tot_ok += ok; tot_pred += npred; tot_gt += ngt
        out["variants"][tag] = {"correct": tot_ok, "pred_total": tot_pred, "gt_total": tot_gt,
                                "precision": round(tot_ok / max(1, tot_pred), 4),
                                "recall": round(tot_ok / max(1, tot_gt), 4)}
    return out


def main():
    gt_all = load_gt((55.0, 95.0), min_rows=1)
    gt_full = load_gt((55.0, 95.0), min_rows=5)
    variants = {tag: json.loads((OUT / f"raw_{tag}.json").read_text(encoding="utf-8"))
                for tag in ("pre", "post", "gaptrue")}
    summary = {"variants": {}, "gt_full_frames": len(gt_full), "gt_all_frames": len(gt_all)}
    precision, delays = {}, {}
    for tag, raw in variants.items():
        summary["variants"][tag] = {
            "env": raw["env"], "n_snaps": raw["n_snaps"], "n_events": raw["n_events"],
            "n_fast": sum(1 for s in raw["snaps"] if s["fast"]),
            "t_range": [min(s["t"] for s in raw["snaps"]), max(s["t"] for s in raw["snaps"])],
            "label_changes": sum(1 for e in raw["events"] if e["kind"] == "label_change"),
            "create_tracks": sum(1 for e in raw["events"] if e["kind"] == "create"),
        }
        precision[tag] = eval_unowned(raw, gt_full, gt_all)
        delays[tag] = eval_delay(raw, build_physical_gt_events(gt_all))
    cache_changes = replay_cache_jump_events()
    checklist = build_jump_checklist(gt_all, variants, cache_changes)
    creation = {tag: creation_validity(raw, gt_all) for tag, raw in variants.items()}
    common = common_frame_precision(variants, gt_full)
    summary["creation_validity"] = {k: {kk: vv for kk, vv in v.items() if kk != "cases"}
                                    for k, v in creation.items()}
    summary["common_frame_precision"] = common
    (OUT / "indep_creation_validity.json").write_text(json.dumps(creation, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "indep_1x_audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "indep_full_precision.json").write_text(json.dumps(precision, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "indep_delay_by_ordinal.json").write_text(json.dumps(delays, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "indep_rebind_jump_mismerge.json").write_text(json.dumps(checklist, ensure_ascii=False, indent=1), encoding="utf-8")
    with (OUT / "indep_rebind_jump_mismerge.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(checklist[0].keys()) if checklist else ["source"])
        w.writeheader(); w.writerows(checklist)
    print("SUMMARY")
    for tag in variants:
        p = precision[tag]
        d = delays[tag]["by_ordinal"]
        print(f" {tag:7s} full_ge5 prec={p['full_ge5']['precision']} rec={p['full_ge5']['recall']} "
              f"frames={p['full_ge5']['gt_frames']} | multiset prec={p['all_ge1_multiset']['precision']} "
              f"rec={p['all_ge1_multiset']['recall']} | physical dup={p['physical']['dup_same_tile_pos_pairs']} "
              f"over4={p['physical']['over4_snap_count']} | ord3 never={d['3']['never_entered']}/{d['3']['n']} p50={d['3']['delay_p50']}")
    print("CHECKLIST", len(checklist), Counter(r["category"] for r in checklist), Counter(r["gt_match"] for r in checklist))
    print("COMMON_FRAMES", common["n_common_gt_frames"], common["variants"])
    for tag in variants:
        cv = creation[tag]
        print(f" CREATION {tag}: n={cv['n_create']} named={cv['n_named_at_create']} match={cv['gt_match']} "
              f"wrong={cv['gt_other_tile']} no_gt_pos={cv['no_gt_at_pos']} no_gt_frame={cv['no_gt_frame']} "
              f"rate={cv['named_validated_rate']}")
    for tag in variants:
        west = [r for r in delays[tag]["west_events"] if r["ordinal"] == 3]
        print(" WEST#3", tag, west)


if __name__ == "__main__":
    main()
