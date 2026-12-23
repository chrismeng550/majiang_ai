# -*- coding: utf-8 -*-
"""动态牌名识别 95% 改造：确定性离线 A/B 评测（缓存帧 + 生产同款 TableMemory）。

流程：
  1) 一次性缓存：每 step 秒取一帧，跑生产 ``analyze_frame(fast=False)``（不做 known_boxes 跳过，
     拿到完整分类复核结果），并算相邻缓存帧的全局运动矩阵（仿实时链路 motion）。
  2) 对每个变体重放：按变体规则构造“本帧已知框” known_boxes，把落在已知框里的行还原成
     ``cls_skipped``（牌名=检测标签、去掉分类字段），其余行保留分类复核结果；喂给与
     ``_ensure_table_memory`` 同参的 TableMemory，输出可见行快照。
  3) 评测口径同 analyze_tile95：每个 GT 标注帧取时间最近的快照（|dt|<=0.45s），45px 一对一配对，
     输出 matched / correct / missed / all_correct_rate / recall / top1。

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_dynamic_ab.py --build
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_dynamic_ab.py
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
LIVE = ROOT / "outputs" / "pkg_live"
VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
if not VIDEO.exists():
    # 素材重命名后兼容：优先原文件名，不存在则用当前上传名
    for _cand in (ROOT / "data" / "uploads" / "麻将素材1.mp4",):
        if _cand.exists():
            VIDEO = _cand
            break
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
MATCH_PX = 45.0
TOL_S = 0.45


def load_gt():
    by_t: dict[int, list[dict]] = defaultdict(list)
    for line in LABELS.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if str(r.get("zone") or "") == "我手牌" or str(r.get("tile") or "") in ("", "未知"):
            continue
        by_t[int(r["t_ms"])].append(r)
    return dict(by_t)


def build_cache(seg: tuple[float, float], step: float, path: Path) -> None:
    import cv2
    from mahjong.glasses import load_ruleset_config
    from mahjong.table_memory import estimate_motion
    from mahjong.vision_auto import get_vision_engine
    from mahjong.video import VideoFrameReader

    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    rules = load_ruleset_config("hainan_mahjong")
    reader = VideoFrameReader(str(VIDEO))
    items = []
    prev_gray = None
    t = float(seg[0])
    t0 = time.time()
    while t <= float(seg[1]) + 1e-6:
        frame = reader.read_at(t)
        if frame is None:
            break
        res = eng.analyze_frame(frame, rules, fast=False)
        gray = cv2.cvtColor(cv2.resize(frame, (640, max(1, int(round(frame.shape[0] * 640.0 / frame.shape[1]))))), cv2.COLOR_BGR2GRAY)
        motion = None
        if prev_gray is not None:
            try:
                motion = estimate_motion(prev_gray, gray, orig_size=(frame.shape[1], frame.shape[0]))
            except Exception:
                motion = None
        prev_gray = gray
        items.append({
            "t": float(t), "rows": copy.deepcopy(res.get("table") or []),
            "hand": list(res.get("hand_tiles") or []), "motion": motion,
        })
        print(f"cache t={t:.1f} rows={len(items[-1]['rows'])} ({time.time() - t0:.0f}s)", flush=True)
        t += step
    reader.close()
    path.write_bytes(pickle.dumps(items))
    print("wrote", path, len(items), "frames")


def make_memory(row_box_mode="settled", refresh_moved=False, strong_refresh=False, **kw):
    from mahjong.table_memory import TableMemory
    from mahjong.table_regions import meld_zone_of_box
    from mahjong.tiles import BASIC_TILE_NAMES

    copies = {str(t): 4 for t in BASIC_TILE_NAMES}
    # R8-P6：生产链路（live_server._ensure_table_memory）传了 meld_zone_lookup=_meld_zone，
    # 离线 A/B 之前没传 → 桌面中央 3 张同牌会被误判成“碰”（meld_visual）并把轨迹冻住（meld_id 后
    # 不再复核/刷新牌名）：离线 40–100s 0.7379，补上后 0.7721（同缓存同参）。
    kw.setdefault("meld_zone_lookup", lambda box: meld_zone_of_box(box, 1920, 1080))
    # R8-P8：生产默认 close 归属模块（record.owner_enabled=False → TableMemory(ownership=False)，只做
    # 动态识别+记牌）；离线 A/B 同参。40–100s 稠密 0.7749 → 0.7835（275/351，recall 0.8746=单帧上限）。
    kw.setdefault("ownership", False)
    return TableMemory(
        copies, turn_order=("我", "下家", "对家", "上家"), start_player="我",
        lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
        quality_weighting=True, live_turn_recovery=True, turn_recover_streak=2,
        occlude_after=4, live_meld_turn=True, live_ambiguity_pass=True,
        live_flag_release_hits=3, origin_strong_conf=0.80, origin_weak_mode=True,
        live_recovery_require_anchor=True, live_rotation_counting=True,
        live_tracking=True, assoc_margin=0.20, row_box_mode=row_box_mode,
        refresh_moved=refresh_moved, strong_refresh=strong_refresh, **kw,
    )


def _strip_cls(row: dict) -> dict:
    """还原引擎对“已知框跳过分类”的行：牌名/置信度回到检测模型原始值，去掉分类复核字段。"""
    r = dict(row)
    r["tile"] = str(r.get("det_tile") or r.get("tile") or "")
    r["conf"] = float(r.get("det_conf") if r.get("det_conf") is not None else (r.get("conf") or 0.0))
    for k in ("class_top3", "cls_conf", "cls_tile", "cls_source"):
        r.pop(k, None)
    r["cls_skipped"] = True
    return r


def emulate(items, variant: dict) -> list[dict]:
    from mahjong.vision_auto import _box_in_known

    mem = make_memory(row_box_mode=variant.get("row_box_mode", "settled"),
                      refresh_moved=bool(variant.get("refresh_moved")),
                      strong_refresh=bool(variant.get("strong_refresh")),
                      strong_refresh_conf=float(variant.get("strong_conf", 0.90)),
                      strong_refresh_any_conf=float(variant.get("strong_any", 0.97)))
    recheck = variant.get("recheck", "off")
    tent_min = float(variant.get("tentative_min", 999.0))
    snaps = []
    n_recheck = 0
    for it in items:
        t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
        rows_in = []
        if recheck == "all":
            known = []
            n_recheck += len(mem.pick_recheck_ids(t, 999))
        else:
            budget = int(recheck.split(":")[1]) if recheck.startswith("budget:") else 0
            ids = mem.pick_recheck_ids(t, budget) if budget > 0 else []
            n_recheck += len(ids)
            known = mem.locked_boxes(motion, exclude_ids=ids)
        for r in rows:
            if _box_in_known(r["box"], known):
                rows_in.append(_strip_cls(r))
            else:
                rows_in.append(dict(r))
        tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        visible = [r for r in tracked if r.get("tile") != "?"
                   and (not r.get("tentative") or float(r.get("det_conf") or 0.0) >= tent_min)]
        snaps.append({
            "t": t,
            "rows": [{
                "tile": str(r.get("tile") or ""), "det": str(r.get("det_tile") or ""),
                "box": list(r.get("box") or []),
                "cx": round((r["box"][0] + r["box"][2]) / 2.0, 1) if len(r.get("box") or []) >= 4 else None,
                "cy": round((r["box"][1] + r["box"][3]) / 2.0, 1) if len(r.get("box") or []) >= 4 else None,
                "src": r.get("source"), "zone": r.get("zone"), "unc": r.get("zone_uncertain"),
                "hits": r.get("hits"), "ft": r.get("first_t"),
                "top3": [str(x.get("tile") or "") + ":" + str(x.get("share") or x.get("p") or "")
                         for x in (r.get("class_top3") or [])[:3]],
            } for r in visible],
        })
    return snaps, mem, n_recheck


def eval_snaps(snaps, gt, seg):
    total = matched = correct = 0
    frames = 0
    wrong_attr = Counter()
    wrong_pairs = Counter()
    miss_by_tile = Counter()
    fp_total = 0
    for gt_t, grows in sorted(gt.items()):
        gt_s = gt_t / 1000.0
        if not (seg[0] <= gt_s <= seg[1]):
            continue
        best = min(snaps, key=lambda s: abs(s["t"] - gt_s))
        if abs(best["t"] - gt_s) > TOL_S:
            continue
        frames += 1
        rows = best["rows"]
        used = set()
        total += len(grows)
        for r in rows:
            if r["cx"] is None:
                continue
            bj, bd = None, MATCH_PX
            for j, g in enumerate(grows):
                if j in used:
                    continue
                d = math.hypot(r["cx"] - float(g["cx"]), r["cy"] - float(g["cy"]))
                if d <= bd:
                    bj, bd = j, d
            if bj is None:
                fp_total += 1
                continue
            used.add(bj)
            matched += 1
            gt_tile = str(grows[bj]["tile"])
            if r["tile"] == gt_tile:
                correct += 1
            else:
                wrong_pairs[(gt_tile, r["tile"])] += 1
                if r["det"] == gt_tile:
                    wrong_attr["det_right_final_wrong"] += 1
                elif r["det"] == r["tile"]:
                    wrong_attr["det_wrong_same"] += 1
                else:
                    wrong_attr["det_wrong_other"] += 1
        for j, g in enumerate(grows):
            if j not in used:
                miss_by_tile[str(g["tile"])] += 1
    return {
        "gt_frames": frames, "gt_total": total, "matched": matched, "correct": correct,
        "wrong": matched - correct, "missed": total - matched,
        "all_correct_rate": round(correct / max(total, 1), 4),
        "recall": round(matched / max(total, 1), 4),
        "top1": round(correct / max(matched, 1), 4),
        "fp_rows": fp_total,
        "wrong_attr": dict(wrong_attr),
        "wrong_top": [[f"{a}->{b}", n] for (a, b), n in wrong_pairs.most_common(8)],
        "miss_top": miss_by_tile.most_common(8),
    }


VARIANTS = [
    ("M10_b6_detonly_t0", {"recheck": "budget:6", "row_box_mode": "current", "refresh_moved": True, "strong_refresh": True, "strong_any": 1.01, "tentative_min": 0.0}),
    ("M11_b6_detonly_t15", {"recheck": "budget:6", "row_box_mode": "current", "refresh_moved": True, "strong_refresh": True, "strong_any": 1.01, "tentative_min": 0.15}),
    ("M12_all_detonly_t0", {"recheck": "all", "row_box_mode": "current", "refresh_moved": True, "strong_refresh": True, "strong_any": 1.01, "tentative_min": 0.0}),
    ("M7_strong_detonly_t30", {"recheck": "budget:4", "row_box_mode": "current", "refresh_moved": True, "strong_refresh": True, "strong_any": 1.01, "tentative_min": 0.30}),
    ("M8_strong95_t30", {"recheck": "budget:4", "row_box_mode": "current", "refresh_moved": True, "strong_refresh": True, "strong_conf": 0.95, "tentative_min": 0.30}),
    ("M9_strong_detonly_b6_t30", {"recheck": "budget:6", "row_box_mode": "current", "refresh_moved": True, "strong_refresh": True, "strong_any": 1.01, "tentative_min": 0.30}),
    ("M1_strong", {"recheck": "budget:4", "row_box_mode": "current", "refresh_moved": True, "strong_refresh": True}),
    ("M2_tent30", {"recheck": "budget:4", "row_box_mode": "current", "refresh_moved": True, "tentative_min": 0.30}),
    ("M3_tent50", {"recheck": "budget:4", "row_box_mode": "current", "refresh_moved": True, "tentative_min": 0.50}),
    ("M4_strong_tent30", {"recheck": "budget:4", "row_box_mode": "current", "refresh_moved": True, "strong_refresh": True, "tentative_min": 0.30}),
    ("M5_strong_tent50", {"recheck": "budget:4", "row_box_mode": "current", "refresh_moved": True, "strong_refresh": True, "tentative_min": 0.50}),
    ("M6_strong_all_tent30", {"recheck": "all", "row_box_mode": "current", "refresh_moved": True, "strong_refresh": True, "tentative_min": 0.30}),
    ("A_baseline", {"recheck": "off", "row_box_mode": "settled"}),
    ("B_box_current", {"recheck": "off", "row_box_mode": "current"}),
    ("C_recheck_all", {"recheck": "all", "row_box_mode": "settled"}),
    ("D_recheck_b6", {"recheck": "budget:6", "row_box_mode": "settled"}),
    ("E_recheck_b4", {"recheck": "budget:4", "row_box_mode": "settled"}),
    ("F_recheck_b4_boxcur", {"recheck": "budget:4", "row_box_mode": "current"}),
    ("G_b4_boxcur_rmoved", {"recheck": "budget:4", "row_box_mode": "current", "refresh_moved": True}),
    ("J_b3_boxcur_rmoved", {"recheck": "budget:3", "row_box_mode": "current", "refresh_moved": True}),
    ("K_b2_boxcur_rmoved", {"recheck": "budget:2", "row_box_mode": "current", "refresh_moved": True}),
    ("L_b0_boxcur_rmoved", {"recheck": "off", "row_box_mode": "current", "refresh_moved": True}),
    ("H_all_boxcur_rmoved", {"recheck": "all", "row_box_mode": "current", "refresh_moved": True}),
    ("I_b6_boxcur_rmoved", {"recheck": "budget:6", "row_box_mode": "current", "refresh_moved": True}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--seg", default="40:100")
    ap.add_argument("--step", type=float, default=0.9)
    ap.add_argument("--cache", default="")
    ap.add_argument("--out", default=str(LIVE / "eval_dynamic_ab.json"))
    args = ap.parse_args()
    seg = tuple(float(x) for x in args.seg.split(":"))
    cache_path = Path(args.cache) if args.cache else (LIVE / f"cache_dyn_{int(seg[0])}_{int(seg[1])}.pkl")
    if args.build:
        build_cache(seg, args.step, cache_path)
        return
    items = pickle.loads(cache_path.read_bytes())
    gt = load_gt()
    out = {"seg": list(seg), "n_frames": len(items), "variants": {}}
    for name, variant in VARIANTS:
        snaps, mem, n_recheck = emulate(items, variant)
        r = eval_snaps(snaps, gt, seg)
        r["recheck_picked"] = n_recheck
        r["refresh_fixes"] = sum(1 for f in mem.fixes if "刷新锁错牌名" in f["reason"])
        out["variants"][name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k not in ("wrong_top", "miss_top")}, ensure_ascii=False), flush=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
