# -*- coding: utf-8 -*-
"""模型 C 第三轮：泛化验收 harness + 采样率曲线（只新增文件，不改生产/评测脚本）。

红线：不写死任何「时间戳/帧号/固定坐标 → 牌名」；规则只基于几何/概率/时间一致性。
生产同参变体 M4_strong_tent30（recheck=budget:4 / row_box_mode=current / refresh_moved /
strong_refresh / tentative_min=0.30），与 eval_dynamic_ab.make_memory 同参。

用法示例：
  # 泛化验收（有缓存）
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_generalization.py \
      --seg 280:320 --labels outputs/pkg_annot/labels_v3.jsonl \
      --cache outputs/pkg_live/model_c3_tmp/cache_280_320_s9.pkl \
      --json outputs/pkg_live/model_c3_tmp/gen_280_320.json
  # 无缓存时按 0.3s 建缓存并评测
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_generalization.py \
      --video <video.mp4> --seg 280:320 --step 0.3
  # 采样步长曲线
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_generalization.py \
      --sampling-curve --dense-cache outputs/pkg_live/model_c3_tmp/cache_40_100_s3.pkl \
      --seg 40:100 --out outputs/pkg_live/model_c3_sampling_curve.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(LIVE))
import eval_dynamic_ab as _ab  # noqa: E402
from eval_dynamic_ab import (  # noqa: E402
    MATCH_PX, TOL_S, VARIANTS, build_cache, emulate, eval_snaps, load_gt,
)
from mahjong.history_sync import pool_balance  # noqa: E402

PROD_VARIANT = dict(VARIANTS)["M4_strong_tent30"]
CURVE_STEPS = (0.3, 0.5, 0.6, 0.9)


def _gt_rows(gt: dict, seg: tuple[float, float]) -> list[dict]:
    out = []
    for t_ms, rows in sorted(gt.items()):
        if seg[0] <= t_ms / 1000.0 <= seg[1]:
            out.extend(rows)
    return out


def align_check(items: list[dict], gt: dict, seg: tuple[float, float]) -> dict:
    """统计 GT 在缓存帧 |dt|<=0.45s 内的对齐命中数。"""
    total = hit = 0
    miss_examples = []
    for t_ms, grows in sorted(gt.items()):
        gt_s = t_ms / 1000.0
        if not (seg[0] <= gt_s <= seg[1]):
            continue
        total += len(grows)
        if not items:
            continue
        best = min(items, key=lambda s: abs(s["t"] - gt_s))
        if abs(best["t"] - gt_s) <= TOL_S:
            hit += len(grows)
        elif len(miss_examples) < 10:
            miss_examples.append({"t": round(gt_s, 3), "dt": round(abs(best["t"] - gt_s), 3),
                                  "n_gt": len(grows)})
    return {"gt_total": total, "aligned": hit, "align_missed": total - hit,
            "align_rate": round(hit / max(total, 1), 4), "miss_examples": miss_examples}


def decompose_errors(snaps: list[dict], gt: dict, seg: tuple[float, float]) -> dict:
    """按 对齐 / 无框 / det错 / 记忆错 分解错误（互斥，分母为段内 GT 行数）。"""
    r = eval_snaps(snaps, gt, seg)
    wa = r.get("wrong_attr") or {}
    total = r["gt_total"]
    align = align_check(snaps, gt, seg)
    items = [{"t": s["t"]} for s in snaps]
    ga = align_check(items, gt, seg)
    return {
        "all_correct_rate": r["all_correct_rate"], "recall": r["recall"], "top1": r["top1"],
        "gt_total": total, "matched": r["matched"], "correct": r["correct"],
        "missed": r["missed"], "wrong": r["wrong"], "fp_rows": r["fp_rows"],
        "error_decomposition": {
            "align_missed": ga["align_missed"],
            "no_box_missed": r["missed"] - ga["align_missed"],
            "det_wrong": int(wa.get("det_wrong_same", 0)) + int(wa.get("det_wrong_other", 0)),
            "memory_wrong": int(wa.get("det_right_final_wrong", 0)),
        },
        "wrong_attr": wa, "wrong_top": r.get("wrong_top", []), "miss_top": r.get("miss_top", []),
        "gt_frames": r["gt_frames"], "aligned_gt": ga["aligned"],
    }


def check_hard_constraints(history_rows: list[dict], hand: list[str] | None = None,
                           melds: list[dict] | None = None) -> dict:
    """硬约束：同牌 >4 张条数、未归属与手牌/牌池守恒、排序违规数。"""
    hist = list(history_rows or [])
    cnt = Counter(str(r.get("tile") or "") for r in hist if str(r.get("tile") or ""))
    over4_tiles = {t: n for t, n in cnt.items() if n > 4}
    over4_rows = sum(n - 4 for n in over4_tiles.values())
    bal = pool_balance(hist, hand or [], melds or [])
    # 排序违规：按 seq 排序时 first_t 相邻下降次数（相对 first_t 排序的 HUD 口径）
    by_seq = sorted(hist, key=lambda r: int(r.get("seq") or 0))
    order_violations = sum(
        1 for a, b in zip(by_seq, by_seq[1:])
        if float(a.get("first_t") or 0.0) > float(b.get("first_t") or 0.0) + 1e-6
    )
    ok = (over4_rows == 0 and bal["over_total"] == 0 and order_violations == 0)
    return {
        "status": "PASS" if ok else "FAIL",
        "history_rows": len(hist),
        "over4_tiles": over4_tiles, "over4_rows": over4_rows,
        "pool_over": bal["over"], "pool_over_total": bal["over_total"],
        "order_violations": order_violations,
    }


def subset_cache(items: list[dict], step: float, start: float = 0.0) -> list[dict]:
    """从稠密缓存按目标步长抽子集（取最接近目标时刻的帧，不重复）。"""
    if not items:
        return []
    t0 = start or float(items[0]["t"])
    targets = []
    t = t0
    while t <= float(items[-1]["t"]) + 1e-6:
        targets.append(t)
        t += step
    used, out = set(), []
    for tgt in targets:
        idx = min(range(len(items)), key=lambda i: abs(float(items[i]["t"]) - tgt))
        if idx not in used:
            used.add(idx)
            out.append(items[idx])
    return sorted(out, key=lambda x: float(x["t"]))


def run_eval(items: list[dict], gt: dict, seg: tuple[float, float], variant: dict | None = None) -> dict:
    snaps, mem, n_recheck = emulate(items, variant or PROD_VARIANT)
    res = decompose_errors(snaps, gt, seg)
    hist = mem.history_rows()
    hand = (items[-1].get("hand") if items else None) or []
    melds = getattr(mem, "melds", []) or []
    res["hard_constraints"] = check_hard_constraints(hist, hand, melds)
    res["cache_frames"] = len(items)
    res["segment"] = list(seg)
    res["variant"] = "M4_strong_tent30"
    return res


def sampling_curve(dense: list[dict], gt: dict, seg: tuple[float, float], out_csv: Path) -> list[dict]:
    rows = []
    align = align_check(dense, gt, seg)
    for step in CURVE_STEPS:
        sub = subset_cache(dense, step)
        r = run_eval(sub, gt, seg)
        a = align_check(sub, gt, seg)
        rows.append({"step_s": step, "frames": len(sub), "gt_total": r["gt_total"],
                     "aligned_gt": a["aligned"], "align_missed": a["align_missed"],
                     "correct": r["correct"], "matched": r["matched"], "wrong": r["wrong"],
                     "missed": r["missed"], "all_correct_rate": r["all_correct_rate"],
                     "recall": r["recall"], "top1": r["top1"],
                     "hard_status": r["hard_constraints"]["status"]})
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="280:320")
    ap.add_argument("--labels", default=str(ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"))
    ap.add_argument("--video", default="")
    ap.add_argument("--cache", default="")
    ap.add_argument("--step", type=float, default=0.3)
    ap.add_argument("--json", default="")
    ap.add_argument("--sampling-curve", action="store_true")
    ap.add_argument("--dense-cache", default="")
    ap.add_argument("--out", default=str(LIVE / "model_c3_sampling_curve.csv"))
    args = ap.parse_args()
    seg = tuple(float(x) for x in args.seg.split(":"))
    gt = load_gt() if args.labels and Path(args.labels).exists() else {}

    if args.sampling_curve:
        dense_path = Path(args.dense_cache) if args.dense_cache else (LIVE / "cache_dyn_40_100_s3.pkl")
        dense = pickle.loads(dense_path.read_bytes())
        rows = sampling_curve(dense, gt, seg, Path(args.out))
        print(json.dumps({"dense_cache": str(dense_path), "aligned_gt": align_check(dense, gt, seg),
                          "curve": rows}, ensure_ascii=False, indent=2))
        return

    if args.cache:
        items = pickle.loads(Path(args.cache).read_bytes())
    elif args.video:
        cp = LIVE / "model_c3_tmp" / f"gen_{int(seg[0])}_{int(seg[1])}_{args.step}.pkl"
        cp.parent.mkdir(parents=True, exist_ok=True)
        old_video = _ab.VIDEO
        try:
            _ab.VIDEO = Path(args.video)
            build_cache(seg, args.step, cp)
        finally:
            _ab.VIDEO = old_video
        items = pickle.loads(cp.read_bytes())
    else:
        raise SystemExit("需要 --cache 或 --video")
    res = run_eval(items, gt, seg)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
