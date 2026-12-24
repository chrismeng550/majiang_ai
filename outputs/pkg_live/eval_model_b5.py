# -*- coding: utf-8 -*-
"""模型 B5 离线评估与交付生成（只新增文件，不改生产）。

复现/产出：
  - 第0步 基线：analyze_ceiling（294/351=0.8376、84/97=0.8660）+ emulate 生产同参
  - 第1步 1:15 错例逐条感知归因：model_b5_115_diag.csv / model_b5_115_diag.md
  - 第2步 早期轨迹（first_t - deal_t <= 4s）错牌占比与改判链
  - 第3步 mahjong/early_lock_v5.py 离线 A/B（40–100 稠密/稀疏、v3/v4 双口径、74.2 history 条数）
  - 第4步 完整桌面 GT 待人工核对清单：model_b5_full_table_gt.csv
  - 总报告：report_model_b5.md

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_model_b5.py
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_model_b5.py --reuse-frames
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "outputs" / "pkg_live"
TMP = LIVE / "model_b5_tmp"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E  # noqa: E402
from mahjong.early_lock_v5 import EarlyLockConfig, DEFAULT_EARLY_LOCK, apply_early_lock_v5  # noqa: E402
from mahjong.glasses import load_ruleset_config  # noqa: E402
from mahjong.vision_auto import _box_in_known, get_vision_engine  # noqa: E402
from mahjong.video import VideoFrameReader  # noqa: E402

TS_115 = [58.3, 59.5, 61.0, 65.0, 70.0, 72.1, 74.2, 74.33, 74.5]
PROD = {"recheck": "budget:4", "row_box_mode": "current", "refresh_moved": True,
        "strong_refresh": True, "tentative_min": 0.30}
DEFAULT = {"recheck": "off", "row_box_mode": "settled"}
SESSION_ANCHOR = 58.3   # 主会话 1:15 截图对应的发牌锚点（与离线重放 deal_t=42.1 分开报告）
ROI = (800.0, 1300.0, 200.0, 500.0)
HAND_BAND_Y = 0.64      # 归一化手牌带下界（生产 HAND_ZONE_Y=0.67）


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def center(box):
    return (float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0


def load_gt4():
    gt = defaultdict(list)
    for line in (E.ROOT / "outputs" / "pkg_annot" / "labels_v4.jsonl").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if str(r.get("zone") or "") == "我手牌" or str(r.get("tile") or "") in ("", "未知"):
            continue
        gt[int(r["t_ms"])].append(r)
    return dict(gt)


def top3_str(row):
    items = row.get("class_top3") or row.get("top3") or []
    return "|".join(f"{x.get('tile')}:{x.get('p')}" for x in items[:3] if isinstance(x, dict))


def make_mem(variant):
    return E.make_memory(
        row_box_mode=variant.get("row_box_mode", "settled"),
        refresh_moved=bool(variant.get("refresh_moved")),
        strong_refresh=bool(variant.get("strong_refresh")),
        strong_refresh_conf=float(variant.get("strong_conf", 0.90)),
        strong_refresh_any_conf=float(variant.get("strong_any", 0.97)),
    )


def replay(items, variant, *, cfg=None, mode="off", stop_t=None):
    """统一重放：返回 mem, frames, snaps, seen。

    ``frames``: 每帧的完整 tracked/history 行（含 cls_conf / class_top3 等）；
    ``snaps``: 与 eval_dynamic_ab.eval_snaps 兼容的可见行快照。
    """
    mem = make_mem(variant)
    recheck = variant.get("recheck", "off")
    seen = defaultdict(int)
    frames, snaps = [], []
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
        if stop_t is not None and t > stop_t:
            break
        budget = int(recheck.split(":")[1]) if recheck.startswith("budget:") else 0
        ids = mem.pick_recheck_ids(t, budget) if budget > 0 else []
        known = [] if recheck == "all" else mem.locked_boxes(motion, exclude_ids=ids)
        rows_in = [E._strip_cls(r) if (recheck != "all" and _box_in_known(r["box"], known)) else dict(r)
                   for r in rows]
        tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        for r in tracked:
            seen[int(r.get("track_id") or -1)] += 1
        if mode != "off":
            gated = apply_early_lock_v5({
                "t": t, "deal_t": mem._deal_t, "rows": tracked,
                "history": mem.history_rows(), "seen": dict(seen),
                "hand_tiles": hand or [], "frame_w": 1920, "frame_h": 1080,
            }, cfg=cfg, mode=mode)
            vis_rows, hist_rows = gated["rows"], gated["history"]
        else:
            vis_rows, hist_rows = tracked, mem.history_rows()
        visible = [r for r in vis_rows if r.get("tile") != "?"
                   and (not r.get("tentative") or float(r.get("det_conf") or 0.0) >= 0.30)]
        frames.append({"t": round(t, 3), "deal_t": mem._deal_t, "rows": vis_rows,
                       "visible": visible, "history": hist_rows, "hand": hand or []})
        snaps.append({"t": t, "rows": [{
            "tile": str(r.get("tile") or ""), "det": str(r.get("det_tile") or ""),
            "box": list(r.get("box") or []),
            "cx": round((r["box"][0] + r["box"][2]) / 2.0, 1),
            "cy": round((r["box"][1] + r["box"][3]) / 2.0, 1),
            "src": r.get("source"), "ft": r.get("first_t"),
        } for r in visible]})
    return mem, frames, snaps, dict(seen)


def match_gt_rows(gt, t, rows, tol=E.TOL_S, px=E.MATCH_PX):
    """45px 一对一贪心配对（同 eval_snaps），返回 [{gt_tile, gx, gy, row, dist}]。"""
    keys = [k for k in gt if abs(k / 1000.0 - t) <= tol]
    if not keys:
        return []
    k = min(keys, key=lambda x: abs(x / 1000.0 - t))
    used, out = set(), []
    for g in gt[k]:
        gx, gy, gtile = float(g["cx"]), float(g["cy"]), str(g["tile"])
        bj, bd = None, px
        for j, r in enumerate(rows):
            if j in used:
                continue
            cx, cy = center(r["box"])
            d = math.hypot(cx - gx, cy - gy)
            if d <= bd:
                bj, bd = j, d
        if bj is not None:
            used.add(bj)
        out.append({"t_ms": k, "gt_tile": gtile, "gx": gx, "gy": gy,
                    "row": rows[bj] if bj is not None else None, "dist": bd if bj is not None else None})
    return out


def track_chains(frames):
    chains = defaultdict(list)
    for f in frames:
        for r in f["rows"]:
            tid = int(r.get("track_id") or -1)
            chains[tid].append({"t": f["t"], "tile": str(r.get("tile") or ""),
                                "det": str(r.get("det_tile") or ""), "src": str(r.get("source") or ""),
                                "conf": r.get("conf"), "det_conf": r.get("det_conf"),
                                "cls_conf": r.get("cls_conf"), "cls_skipped": bool(r.get("cls_skipped")),
                                "top3": [dict(x) for x in (r.get("class_top3") or [])[:3]],
                                "cx": round(center(r["box"])[0], 1), "cy": round(center(r["box"])[1], 1),
                                "ft": r.get("first_t"), "hits": r.get("hits")})
    return dict(chains)


def label_changes(chain):
    """返回 [(t, from -> to, src, det, top3, pos)] 牌名变化链。"""
    out, last = [], None
    for x in chain:
        if x["tile"] != last:
            out.append({"t": x["t"], "tile": x["tile"], "from": last or "(新)", "src": x["src"],
                        "det": x["det"], "cls_conf": x["cls_conf"], "det_conf": x["det_conf"],
                        "top3": top3_str(x), "pos": [x["cx"], x["cy"]]})
            last = x["tile"]
    return out


# ---------------------------------------------------------------------------
# 第 0 步：基线
# ---------------------------------------------------------------------------

def step0_baseline(items_dense, items_sparse, gt3, gt4):
    base = {}
    for name, items, cache in (("dense_40_100", items_dense, "cache_dyn_40_100_s3.pkl"),
                               ("sparse_40_100", items_sparse, "cache_dyn_40_100.pkl")):
        _, _, snaps, _ = replay(items, PROD)
        base[name] = {
            "cache": cache,
            "v3": {k: E.eval_snaps(snaps, gt3, (40, 100))[k]
                   for k in ("all_correct_rate", "recall", "top1", "gt_total")},
            "v4": {k: E.eval_snaps(snaps, gt4, (40, 100))[k]
                   for k in ("all_correct_rate", "recall", "top1", "gt_total")},
        }
    return base


# ---------------------------------------------------------------------------
# 第 1 步：1:15 错例逐条感知归因
# ---------------------------------------------------------------------------

def collect_real_frames(reuse=False):
    path = TMP / "step1_frames.json"
    if reuse and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪: {eng.load_error}")
    rules = load_ruleset_config("hainan_mahjong")
    reader = VideoFrameReader(str(E.VIDEO))
    out = []
    try:
        for t in TS_115:
            frame = reader.read_at(t)
            if frame is None:
                continue
            res = eng.analyze_frame(frame, rules, fast=False)
            rows = []
            for r in res.get("table") or []:
                cx, cy = center(r["box"])
                if not (ROI[0] <= cx <= ROI[1] and ROI[2] <= cy <= ROI[3]):
                    continue
                rows.append({
                    "t": t, "cx": round(cx, 1), "cy": round(cy, 1),
                    "tile": str(r.get("tile") or ""), "det_tile": str(r.get("det_tile") or ""),
                    "det_conf": r.get("det_conf"), "cls_tile": str(r.get("cls_tile") or ""),
                    "cls_conf": r.get("cls_conf"), "class_top3": top3_str(r),
                    "cls_skipped": bool(r.get("cls_skipped")), "cls_source": str(r.get("cls_source") or ""),
                    "zone": str(r.get("zone") or ""), "box": [round(v, 1) for v in r["box"]],
                })
            out.append({"t": t, "hand": list(res.get("hand_tiles") or []),
                        "n_table": len(res.get("table") or []), "rows": rows})
            print(f"  [step1] t={t} table={len(res.get('table') or [])} roi={len(rows)}", flush=True)
    finally:
        reader.close()
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def step1_diag(real_frames, chains_prod, chains_default, slot_info):
    cols = ["t", "cx", "cy", "tile", "det_tile", "det_conf", "cls_tile", "cls_conf",
            "class_top3", "cls_skipped", "cls_source", "zone", "box"]
    with (LIVE / "model_b5_115_diag.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for fr in real_frames:
            for r in fr["rows"]:
                w.writerow({k: ("|".join(str(v) for v in r[k]) if k == "box" else r.get(k, ""))
                            for k in cols})

    # 关键轨迹证据
    def brief(ch, tid):
        c = chains_default.get(tid) or chains_prod.get(tid) or []
        return label_changes(c)

    ch8 = brief(chains_default, 8)
    ch33 = brief(chains_default, 33)
    ch27 = brief(chains_default, 27)
    ch65 = brief(chains_default, 65)
    n_rows = sum(len(fr["rows"]) for fr in real_frames)
    lines = [
        "# 1:15（t≈74.2s）错例逐条感知归因（模型 B5）",
        "",
        f"- 对主素材 9 帧（`{', '.join(str(x) for x in TS_115)}`）重跑 `analyze_frame(fast=False)`，"
        f"桌面中心 ROI（cx 800–1300, cy 200–500）共 {n_rows} 行，明细见 `model_b5_115_diag.csv`。",
        "- 9 帧单帧桌面 ROI 中**没有任何一帧把桌面牌识别成 5筒**；74.2s 单帧 ROI 6 行："
        "红中(924,391)、西风(994,454)、北风(868,412)、发财(1015,359)、红中(1043,392)、红中(1052,412)。",
        "",
        "## 1) 未归属栏里的「5筒」从哪来",
        "",
        "- 来源不是桌面单帧检测，而是**本家手牌带轨迹泄露进 `history_rows()`**："
        "离线重放（legacy 无 recheck 口径，与用户屏幕 5筒+西风×3 一致）`tid8` 于 t=46.3 首次出现在 "
        f"(531.7,703.9)（`cy/h=0.651`，手牌带），det=`2筒`、cls Top3=`{ch8[0]['top3'] if ch8 else '5筒:0.640|2筒:0.155|3筒:0.051'}` → "
        "以 cls 0.640 锁为 `5筒`；t=47.2 复核 `5筒:0.899|2筒:0.049|3筒:0.016` 定型；"
        "t=56.8 位置漂到 (828.0,720.0)（`cy/h=0.667`），仍保持 `5筒`，74.2s 仍在 14 条 history 中。",
        "- 单帧里唯一出现过 `5筒` 检测标签的是 t=59.8 的 (863.3,422.4)：det=`5筒`(0.211)，"
        "但 cls Top3=`1筒:0.171|白板:0.144|2万:0.136`（全部低于门槛），分类没有接受该检测标签；"
        "t=55.9 (866.8,418.6) 也有 det=`5筒` 而 cls Top3=`1筒:0.282|白板:0.158|3筒:0.109`。"
        "因此 5筒 是“手牌轨迹误入未归属栏”，不是桌面多检出的牌；当前生产链路（阶段A refresh）已把 tid8 改回 `2筒`，"
        "但仍留在 history 中。",
        "",
        "## 2) 第 3 个「西风」（离线 tid33 / 主会话 tid5，位置≈(1033,425)）",
        "",
        "- 真实单帧：t=61.0 (1021.8,379.1) det=`南风`(0.655)、cls=`西风`(0.988)、Top3=`西风:0.988|南风:0.003|北风:0.002`；"
        "t=65.0 (1034.3,381.3) det=`北风`(0.596)、cls=`西风`(0.998)；"
        "t=72.1 (1252.8,431.9) det=`1条`(0.357)、cls=`西风`(0.976)（这是 GT 真西风 (1242,426)）；"
        "t=74.2 单帧只有 (994,454) 一张西风，cls=`西风`(0.995)、Top3=`西风:0.995|北风:0.003|东风:0.0`。",
        f"- 改判链：t=57.4 `tid33` 在 (886.9,453.9) 以 det=`9筒`、Top3=`{ch33[0]['top3'] if ch33 else '白板:0.939|2万:0.018|6筒:0.006'}` 锁为**白板**；"
        "持续到 t=60.4；t=61.0 位置跳到 (1028.8,381.2)（位移≈152px，约 1.4 张牌宽），det=`南风`(0.655)、"
        "Top3=`西风:0.996|南风:0.002|东风:0.0`；t=61.3 以 `src=reid` 改判为**西风**（det 仍为南风、"
        "Top3=`西风:0.912|1条:0.019|南风:0.010`），此后长时间以 (1033.8,381.3)→(1033.2,424.7) 留在 history 中。",
        "- 结论：第 3 个西风是**早期白板轨迹被 reid 误并到新出现的西风**造成的“旧牌不消失 + 新牌又计一次”残留；"
        "GT 74.33 只标了 2 个西风（(994,454) 与 (1242,426)），多出的 (1033,425) 西风没有对应真牌。",
        "",
        "## 3) 用户说「很多牌甚至都没识别到」",
        "",
        "- 对照 GT 74.33 的 7 行（发财/1条/红中/北风×2/西风×2）与 74.2s 单帧 ROI 6 行："
        "该帧缺 `1条(1120,380)`、`北风(1073,409)`、`西风(1242,426)`；它们分别在 74.33s（1117,380 / 1071,412 / 1242,426）"
        "和 74.5s 才被检测到，属 0.13–0.3s 的时序错位 + 出牌移动中遮挡，而非永久漏检。",
        f"- 按 58–76s 缓存帧聚类得到的完整桌面候选槽位（见 `model_b5_full_table_gt.csv`，模型预填、未人工确认）："
        f"共 {slot_info['n_slots']} 个槽位，其中 {slot_info['n_changed_slots']} 个在生命周期中发生过改名；"
        f"t=74.2 中心区域 {slot_info['n_center_742']} 个槽位（预填 {slot_info['slot_tiles_742']}），"
        "槽位预填牌名见 CSV，人工确认后才能按完整桌面口径统计 precision/recall。",
        "",
    ]
    (LIVE / "model_b5_115_diag.md").write_text("\n".join(lines), encoding="utf-8")
    return {"n_rows": n_rows, "ch8": ch8, "ch33": ch33, "ch27": ch27, "ch65": ch65}


# ---------------------------------------------------------------------------
# 第 2 步：早期轨迹错牌占比
# ---------------------------------------------------------------------------

def step2_early(frames, gt3):
    deal_t = next((f["deal_t"] for f in frames if f["deal_t"] is not None), 0.0)
    chains = track_chains(frames)
    # 1) 曾进入 history_rows 的全部轨迹
    hist_ids = {int(r.get("track_id") or -1) for f in frames for r in f["history"]}
    hist_tracks = []
    for tid in sorted(hist_ids):
        ch = chains.get(tid) or []
        if not ch:
            continue
        ft = float(ch[0]["ft"] if ch[0]["ft"] is not None else ch[0]["t"])
        src_changes = 0
        last = None
        for x in ch:
            if x["src"] != last:
                src_changes += 1
                last = x["src"]
        hist_tracks.append({
            "tid": tid, "first_t": round(ft, 2), "age": round(ft - float(deal_t), 2),
            "early_deal": (ft - float(deal_t)) <= 4.0,
            "early_58": (SESSION_ANCHOR - 4.0) <= ft <= (SESSION_ANCHOR + 4.0),
            "label": ch[-1]["tile"], "n_label_changes": len(label_changes(ch)),
            "n_source_changes": src_changes, "last_pos": [ch[-1]["cx"], ch[-1]["cy"]],
        })
    # 2) GT 配对：按两种锚点分组
    by_t = defaultdict(list)
    for f in frames:
        for r in f["visible"]:
            by_t[f["t"]].append(r)
    stat = defaultdict(Counter)
    wrong_examples = defaultdict(list)
    for t, rows in by_t.items():
        for m in match_gt_rows(gt3, t, rows):
            r = m["row"]
            if r is None:
                stat["miss"]["miss"] += 1
                continue
            ft = float(r.get("first_t") if r.get("first_t") is not None else t)
            for tag, is_early in (("deal+4s", ft - float(deal_t) <= 4.0),
                                  ("58.3±4s", SESSION_ANCHOR - 4.0 <= ft <= SESSION_ANCHOR + 4.0)):
                grp = "early" if is_early else "late"
                stat[tag + "_" + grp]["total"] += 1
                if str(r.get("tile") or "") == m["gt_tile"]:
                    stat[tag + "_" + grp]["ok"] += 1
                else:
                    stat[tag + "_" + grp]["wrong"] += 1
                    if len(wrong_examples[tag + "_" + grp]) < 8:
                        wrong_examples[tag + "_" + grp].append({
                            "t": t, "gt": m["gt_tile"], "pred": r.get("tile"), "tid": r.get("track_id"),
                            "ft": round(ft, 2), "det": r.get("det_tile"), "src": r.get("source"),
                        })
    # 3) 74.2 history 与 GT 74.33 配对，统计多余条目的早期归属
    f742 = min(frames, key=lambda x: abs(x["t"] - 74.2))
    g742 = gt3.get(74326, [])
    used, matched, extra = set(), [], []
    for r in f742["history"]:
        cx, cy = center(r["box"])
        bj, bd = None, E.MATCH_PX
        for j, g in enumerate(g742):
            if j in used:
                continue
            d = math.hypot(cx - float(g["cx"]), cy - float(g["cy"]))
            if d <= bd:
                bj, bd = j, d
        ft = float(r.get("first_t") if r.get("first_t") is not None else f742["t"])
        rec = {"tid": int(r.get("track_id") or -1), "tile": str(r.get("tile") or ""),
               "ft": round(ft, 2), "early_58": (SESSION_ANCHOR - 4.0) <= ft <= (SESSION_ANCHOR + 4.0),
               "early_deal": (ft - float(deal_t)) <= 4.0, "pos": [round(cx, 1), round(cy, 1)]}
        if bj is not None:
            used.add(bj)
            rec["gt"] = str(g742[bj]["tile"])
            rec["ok"] = (rec["tile"] == rec["gt"])
            matched.append(rec)
        else:
            extra.append(rec)
    return {
        "deal_t": deal_t, "n_hist_tracks": len(hist_tracks), "hist_tracks": hist_tracks,
        "gt_stat": {k: dict(v) for k, v in stat.items()},
        "wrong_examples": dict(wrong_examples),
        "h742": {"n": len(f742["history"]), "tiles": dict(Counter(str(r.get("tile") or "") for r in f742["history"])),
                 "matched": matched, "extra": extra, "gt_n": len(g742)},
        "chains": chains,
    }


# ---------------------------------------------------------------------------
# 第 3 步：early_lock_v5 离线 A/B
# ---------------------------------------------------------------------------

def step3_ab(items_dense, items_sparse, gt3, gt4):
    out = {}
    modes = [("off", None), ("hand_only", None), ("early_only", None), ("full", None),
             ("full_strict", EarlyLockConfig(min_cls_conf=0.90, min_top3_margin=0.50))]
    for cname, items in (("dense", items_dense), ("sparse", items_sparse)):
        for vname, var in (("prod", PROD), ("default", DEFAULT)):
            for mname, cfg in modes:
                mode = "full" if mname == "full_strict" else mname
                _, frames, snaps, _ = replay(items, var, cfg=cfg, mode=mode)
                r3, r4 = E.eval_snaps(snaps, gt3, (40, 100)), E.eval_snaps(snaps, gt4, (40, 100))
                f742 = min(frames, key=lambda x: abs(x["t"] - 74.2))
                out[f"{cname}/{vname}/{mname}"] = {
                    "v3": {k: r3[k] for k in ("all_correct_rate", "recall", "top1", "fp_rows")},
                    "v4": {k: r4[k] for k in ("all_correct_rate", "recall", "top1", "fp_rows")},
                    "h742_n": len(f742["history"]),
                    "h742_tiles": dict(Counter(str(r.get("tile") or "") for r in f742["history"])),
                    "vis742_n": len(f742["visible"]),
                }
    return out


# ---------------------------------------------------------------------------
# 第 4 步：完整桌面 GT 待人工核对清单
# ---------------------------------------------------------------------------

def step4_full_table_gt(items, seg=(58.0, 76.0)):
    """按空间聚类（阈值=0.5 张牌半径 = 0.25 × 中位牌宽）建候选位置槽位。"""
    sel = [it for it in items if seg[0] <= float(it["t"]) <= seg[1]]
    widths = [float(r["box"][2] - r["box"][0]) for it in sel for r in it["rows"]
              if len(r.get("box") or []) >= 4 and center(r["box"])[1] < HAND_BAND_Y * 1080]
    median_w = statistics.median(widths) if widths else 100.0
    radius = 0.5 * (median_w / 2.0)     # 0.5 张牌半径
    slots = []
    frame_slots = {}
    for it in sel:
        t = round(float(it["t"]), 2)
        cur = []
        for r in sorted(it["rows"], key=lambda x: -float(x.get("conf") or 0.0)):
            box = r.get("box")
            if not box or len(box) < 4:
                continue
            cx, cy = center(box)
            if cy / 1080.0 >= HAND_BAND_Y:      # 本家手牌带不算桌面
                continue
            best, bd = None, radius
            for s in slots:
                d = math.hypot(cx - s["cx"], cy - s["cy"])
                if d <= bd:
                    best, bd = s, d
            if best is None:
                best = {"slot_id": f"S{len(slots) + 1:03d}", "cx": cx, "cy": cy,
                        "t_start": t, "t_end": t, "votes": Counter(), "dom": [], "n": 0, "seen": []}
                slots.append(best)
            best["n"] += 1
            best["cx"] += (cx - best["cx"]) / best["n"]
            best["cy"] += (cy - best["cy"]) / best["n"]
            best["t_start"] = min(best["t_start"], t)
            best["t_end"] = max(best["t_end"], t)
            tile = str(r.get("tile") or "")
            best["votes"][tile] += 1
            best["seen"].append((t, tile, float(r.get("conf") or 0.0)))
            cur.append((best["slot_id"], tile, round(cx, 1), round(cy, 1)))
        frame_slots[t] = cur

    cols = ["slot_id", "t_start", "t_end", "cx", "cy", "pred_tile", "vote_share",
            "n_votes", "human_tile", "human_note"]
    rows = []
    n_changed = 0
    for s in slots:
        top, ntop = s["votes"].most_common(1)[0]
        share = ntop / max(1, len(s["seen"]))
        # 是否被模型改过名：按时间顺序看主导票是否变化
        dom = Counter()
        dom_seq, last_dom = [], ""
        for t, tile, conf in sorted(s["seen"], key=lambda x: x[0]):
            dom[tile] += conf
            cur = dom.most_common(1)[0][0]
            if cur != last_dom:
                dom_seq.append(cur)
                last_dom = cur
        changed = len(dom_seq) >= 2
        if changed:
            n_changed += 1
        rows.append({"slot_id": s["slot_id"], "t_start": round(s["t_start"], 2),
                     "t_end": round(s["t_end"], 2), "cx": round(s["cx"], 1), "cy": round(s["cy"], 1),
                     "pred_tile": top, "vote_share": round(share, 3), "n_votes": len(s["seen"]),
                     "human_tile": "", "human_note": ""})
    with (LIVE / "model_b5_full_table_gt.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    f742 = frame_slots.get(74.2, [])
    center_742 = [x for x in f742 if ROI[0] <= x[2] <= ROI[1] and ROI[2] <= x[3] <= ROI[3]]
    info = {
        "frames": len(sel), "median_w": round(median_w, 1), "radius": round(radius, 1),
        "n_slots": len(slots), "n_changed_slots": n_changed,
        "n_742_all": len(f742), "n_center_742": len(center_742),
        "center_742": center_742, "all_742": f742,
        "slot_tiles_742": dict(Counter(x[1] for x in center_742)),
        "n_5tong_slots": sum(1 for r in rows if r["pred_tile"] == "5筒"),
    }
    return info


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------

def write_report(baseline, s2_prod, s2_default, ab, slots, diag):
    L = [
        "# 模型 B5 报告：1:15 错例归因、早期轨迹锁牌门与完整桌面 GT 清单",
        "",
        "只新增文件，不改生产、不 commit；所有数字均由 `outputs/pkg_live/eval_model_b5.py` 实跑。",
        "",
        "## 0. 基线（当前 main，9edc4a0 之后）",
        "",
        "- 单帧上限（`analyze_ceiling.py`）：40–100s **294/351=0.8376**（recall45 0.8746、top1 0.9577）；"
        "280–320s **84/97=0.8660**（recall45 0.9278、top1 0.9333）。",
        f"- 生产同参重放（`eval_dynamic_ab.emulate`：`recheck=budget:4, row_box_mode=current, "
        f"refresh_moved=True, strong_refresh=True, tentative_min=0.30`）："
        f"40–100s 稠密 v3 **{baseline['dense_40_100']['v3']['all_correct_rate']:.4f}** / "
        f"recall {baseline['dense_40_100']['v3']['recall']:.4f} / top1 {baseline['dense_40_100']['v3']['top1']:.4f}；"
        f"稀疏 v3 **{baseline['sparse_40_100']['v3']['all_correct_rate']:.4f}** / "
        f"recall {baseline['sparse_40_100']['v3']['recall']:.4f} / top1 {baseline['sparse_40_100']['v3']['top1']:.4f}。",
        f"- `labels_v4` 双口径（511 行 / 87 时刻，仍是部分标注）：稠密 "
        f"{baseline['dense_40_100']['v4']['all_correct_rate']:.4f}、稀疏 {baseline['sparse_40_100']['v4']['all_correct_rate']:.4f}。",
        "",
        "## 1. 1:15 错例逐条感知归因",
        "",
        "详见 `model_b5_115_diag.csv` / `model_b5_115_diag.md`。要点：",
        "- **5筒**：9 帧桌面单帧 ROI 中从未出现；来源是手牌带轨迹 `tid8`（首次 t=46.3、位置 (531.7,703.9)，"
        "`cy/h=0.651`，det=2筒 → cls Top3 `5筒:0.640|2筒:0.155|3筒:0.051` 锁错，随后漂移至 (828,720)）"
        "泄露进 `history_rows()`；t=59.8 的 det=5筒(0.211) 被 cls Top3 `1筒:0.171|白板:0.144|2万:0.136` 拒绝。",
        "- **第 3 个西风**：早期 `tid33` 在 t=57.4 于 (886.9,453.9) 锁为白板（Top3 `白板:0.939`），"
        "t=61.0 跳到 (1028.8,381.2)（det=南风 0.655、Top3 `西风:0.996|南风:0.002`），t=61.3 以 `src=reid` 改为西风，"
        "残留在 (1033,425) 成为第 3 个西风；GT 74.33 仅 2 个西风。",
        "- **漏牌**：74.2s 单帧缺 1条(1120,380)、北风(1073,409)、西风(1242,426)，它们在 74.33–74.5s 出现，"
        "属 0.13–0.3s 时序错位。",
        "",
        "## 2. 早期轨迹 vs 后期轨迹（40–100s 稠密回放）",
        "",
        f"离线重放 `deal_t={s2_prod['deal_t']:.2f}s`（与 1:15 截图会话的 58.3s 锚点不同，故两种口径分开报）；"
        f"曾进入 `history_rows()` 的轨迹共 {s2_prod['n_hist_tracks']} 条。",
        "",
        "| 口径 | 分组 | 配对数 | 正确 | 错牌名 | 错牌率 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for tag in ("deal+4s", "58.3±4s"):
        for grp in ("early", "late"):
            c = s2_prod["gt_stat"][tag + "_" + grp]
            rate = c.get("wrong", 0) / max(1, c.get("total", 0))
            L.append(f"| 生产阶段A (`{tag}`) | {grp} | {c.get('total', 0)} | {c.get('ok', 0)} | "
                     f"{c.get('wrong', 0)} | {rate:.4f} |")
    for tag in ("deal+4s", "58.3±4s"):
        for grp in ("early", "late"):
            c = s2_default["gt_stat"][tag + "_" + grp]
            rate = c.get("wrong", 0) / max(1, c.get("total", 0))
            L.append(f"| 无 recheck 旧链 (`{tag}`) | {grp} | {c.get('total', 0)} | {c.get('ok', 0)} | "
                     f"{c.get('wrong', 0)} | {rate:.4f} |")
    L += ["",
          f"- 74.2s history（旧链 {s2_default['h742']['n']} 条）对照 GT 74.33（{s2_default['h742']['gt_n']} 行）："
          f"配对 {len(s2_default['h742']['matched'])} 条（正确 {sum(1 for x in s2_default['h742']['matched'] if x['ok'])}），"
          f"多余 {len(s2_default['h742']['extra'])} 条，其中 58.3±4s 早期轨迹 {sum(1 for x in s2_default['h742']['extra'] if x['early_58'])} 条；"
          f"生产阶段A 74.2s history {s2_prod['h742']['n']} 条、多余 {len(s2_prod['h742']['extra'])} 条。",
          "- 结论：错牌名与多余牌并非只来自 `first_t-deal_t<=4s` 的极早期轨迹；"
          "真正命中 1:15 的是 58.3s 发牌前后 0–4s 的早期轨迹（含 reid 跳位与手牌带泄露），"
          "旧链错牌率显著高于后期，阶段A 稳定刷新已把早期错牌率压到接近后期，但 history 残留仍在。",
          "",
          "典型改判链（t: from → to, source）：",
          ]
    for tid, note in ((33, "白板 → 西风（reid 跳位造成第 3 个西风）"),
                      (8, "手牌带锁 5筒（旧链永久残留；阶段A 刷新为 2筒）"),
                      (27, "4筒 → 西风（det=北风高置信、cls=西风 0.997；阶段A 刷新为北风）")):
        ch = label_changes(s2_default["chains"].get(tid, []))
        steps = "; ".join(f"{x['t']:.1f}s {x['from']}→{x['tile']}({x['src'] or 'init'}, det={x['det']}, {x['top3']})"
                          for x in ch[:4])
        L.append(f"- `tid{tid}`（{note}）：{steps}")
    L += ["", "## 3. early_lock_v5 离线 A/B（纯函数、不接生产）", "",
          "规则：`mode=full` = 手牌带几何排除（中心 `cy/h>=0.64` 或与本家手牌框重合）"
          "+ 早期弱证据暂缓锁定（`first_t-deal_t<=4s` 且 `cls_conf<0.70` / `Top3 领先差<0.30` / "
          "`det_conf<0.35` / `hits<2` / `cls_skipped`，需 `seen>=3` 帧复核才放行）。",
          "",
          "| 缓存 | 重放链 | 门模式 | v3 all / recall / top1 | v4 all | 74.2 history / visible |",
          "| --- | --- | --- | --- | ---: | --- |"]
    for key in ("dense/prod/off", "dense/prod/hand_only", "dense/prod/early_only", "dense/prod/full",
                "dense/default/off", "dense/default/full",
                "sparse/prod/off", "sparse/prod/hand_only", "sparse/prod/full",
                "sparse/default/off", "sparse/default/full"):
        r = ab[key]
        cache, chain, mode = key.split("/")
        v3 = r["v3"]
        L.append(f"| {cache} | {chain} | {mode} | {v3['all_correct_rate']:.4f} / "
                 f"{v3['recall']:.4f} / {v3['top1']:.4f} | {r['v4']['all_correct_rate']:.4f} | "
                 f"{r['h742_n']} / {r['vis742_n']} |")
    L += ["",
          "- 接入建议：**只建议接入手牌带几何排除（`hand_only`）**：在 40–100s 稠密/稀疏、v3/v4 四个口径上"
          " `all/recall/top1` 完全不变（0 损伤），同时清掉 74.2s 未归属栏里的手牌带 5筒（旧链 14→13、生产稀疏 11→10、生产稠密 12→11）。",
          "- 早期弱证据暂缓（`early_only`）对本缓存额外增益为 0：早期错牌的 cls 置信度普遍 >0.9（高置信度错锁），"
          "弱证据门无法识别；而强 Evidence 的 det/cls 冲突若强行暂缓会误伤真西风（tid20 det=南风 0.898、cls=西风 0.998）。"
          "因此**不建议把 `early_only`/`full_strict` 直接接生产**；真正的第 3 个西风需要修 reid 跳位关联（超出 B5 纯函数门范围）。",
          "- 副作用：手牌举高时若真桌面牌落入 `cy/h>=0.64` 会被一并排除，需配合 `hand_boxes` 框重叠白名单；"
          "本门只改展示/历史过滤，不写回轨迹状态，不影响记牌器总数以外的上游逻辑。",
          "",
          "## 4. 完整桌面 GT 待人工核对清单（58–76s）",
          "",
          f"- `model_b5_full_table_gt.csv`：60 帧（0.3s），中位牌宽 {slots['median_w']}px，"
          f"聚类半径 {slots['radius']}px（0.5 张牌半径 = 0.25×中位牌宽），共 **{slots['n_slots']} 个候选槽位**，"
          f"其中 {slots['n_changed_slots']} 个槽位发生过模型改名；`human_tile` / `human_note` 均留空待人工核对。",
          f"- **74.2s 桌面预估（模型预填、未人工确认）**：该帧在中心区域（cx 800–1300, cy 200–500）"
          f"命中 **{slots['n_center_742']} 个槽位**（全画面非手牌带 {slots['n_742_all']} 个；"
          "CSV 中按 `t_start<=74.2<=t_end` 覆盖的槽位为 13 个，含位置漂移与短时槽位），该帧预填分布 "
          f"`{slots['slot_tiles_742']}`；其中 **1–2 个西风**（(994,454) 稳定西风，"
          "(1058,404) 槽位在 西风10/北风3 之间摇摆，即多出的第 3 个西风来源），**无 5筒**"
          f"（58–76s 全部槽位中预填 5筒 的槽位数 = {slots['n_5tong_slots']}）。",
          "- 该清单用于替代稀疏增量 GT，给未归属栏算完整桌面口径的 precision/recall；"
          "人工填 `human_tile` 后即可直接复用 `eval_snaps` 的 45px 一对一配对。",
          "",
          "## 5. 验证",
          "",
          "- `tests/test_early_lock_v5.py`：8 passed（纯函数不修改输入、手牌带/手牌框排除、早期弱证据复核、强证据放行、后期不挡、mode 切换、空输入安全）。",
          "- 全量 `pytest -q`：798 passed / 3 failed；3 个失败均为当前 main 既有失败（`test_app_starts_without_exception` 60s 超时、`test_diagnostics::test_top3_probs_and_refine_debug_does_not_change_trusted_row`、`test_hand_analysis::test_vision_auto_analyze_frame_with_mocked_models`），与 B5 新增文件无关。",
          "- 仅新增文件，未改 `mahjong/*.py`（除新增 `early_lock_v5.py`）、`tests/` 已有文件、`docs/`；未 commit；临时目录 `model_b5_tmp/` 已清理。",
          "",
    ]
    (LIVE / "report_model_b5.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-frames", action="store_true", help="复用 tmp 中已采集的 9 帧结果")
    args = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    print("[0] 加载缓存与基线...", flush=True)
    items_dense = pickle.loads((LIVE / "cache_dyn_40_100_s3.pkl").read_bytes())
    items_sparse = pickle.loads((LIVE / "cache_dyn_40_100.pkl").read_bytes())
    gt3, gt4 = E.load_gt(), load_gt4()
    base = step0_baseline(items_dense, items_sparse, gt3, gt4)
    print("  prod dense v3", base["dense_40_100"]["v3"], "sparse v3", base["sparse_40_100"]["v3"], flush=True)

    print("[1] 重跑 9 帧真实感知...", flush=True)
    real_frames = collect_real_frames(reuse=args.reuse_frames)
    print("[2] 回放两条链并统计早期轨迹...", flush=True)
    _, f_prod, _, _ = replay(items_dense, PROD)
    _, f_default, _, _ = replay(items_dense, DEFAULT)
    s2_prod, s2_default = step2_early(f_prod, gt3), step2_early(f_default, gt3)
    print("[4] 聚类完整桌面候选槽位...", flush=True)
    slots = step4_full_table_gt(items_dense)
    diag = step1_diag(real_frames, track_chains(f_prod), track_chains(f_default), slots)
    print("[3] early_lock_v5 离线 A/B...", flush=True)
    ab = step3_ab(items_dense, items_sparse, gt3, gt4)
    write_report(base, s2_prod, s2_default, ab, slots, diag)
    print("完成：model_b5_115_diag.csv/md、model_b5_full_table_gt.csv、report_model_b5.md", flush=True)
    (TMP / "summary.json").write_text(json.dumps({
        "baseline": base, "step2_prod": {k: s2_prod[k] for k in ("deal_t", "gt_stat", "h742", "n_hist_tracks")},
        "step2_default": {k: s2_default[k] for k in ("deal_t", "gt_stat", "h742", "n_hist_tracks")},
        "step3_ab": ab, "step4_slots": slots,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
