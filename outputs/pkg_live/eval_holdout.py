# -*- coding: utf-8 -*-
"""模型 C 第 3 步：留出段 280:320 / 300:312 一键复验（bench_dynamic.py 同口径）。

用法: .venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_holdout.py
结果: outputs/pkg_live/holdout_model_c.json（并打印摘要）
临时 bench 文件放 outputs/pkg_live/model_c_tmp/，运行结束自动清理。
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
LIVE = Path(__file__).resolve().parent
TMP = LIVE / "model_c_tmp"
OUT = LIVE / "holdout_model_c.json"
BENCH = LIVE / "bench_dynamic.py"
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
SEGS = ["280:320", "300:312"]
TOL_S = 0.45


def _near_pairs(hist: list[dict], thr: float = 0.9) -> tuple[int, list[dict]]:
    from mahjong.history_dedupe import tile_center_dist
    pairs = []
    for i in range(len(hist)):
        for j in range(i + 1, len(hist)):
            a, b = hist[i], hist[j]
            if a.get("tile") == b.get("tile") and a.get("box") and b.get("box"):
                d = tile_center_dist(a["box"], b["box"])
                if d < thr:
                    pairs.append({"tile": a["tile"], "dist": round(d, 3),
                                  "seq": [a.get("seq"), b.get("seq")]})
    return len(pairs), pairs


def _hand_alignment(dump: list[dict], lo: float = 300.0, hi: float = 311.9) -> dict:
    gt = [json.loads(l) for l in LABELS.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    by_t: dict[int, list[str]] = {}
    for r in gt:
        if str(r.get("zone") or "") != "我手牌":
            continue
        t = float(r["t_ms"]) / 1000.0
        if lo <= t <= hi and str(r.get("tile") or "") not in ("", "未知"):
            by_t.setdefault(int(r["t_ms"]), []).append(str(r["tile"]))
    if not by_t:
        return {"gt_frames": 0}
    frames = [f for f in dump if f.get("hand") is not None]
    details = []
    for t_ms, tiles in sorted(by_t.items()):
        t_s = t_ms / 1000.0
        if not frames:
            continue
        best = min(frames, key=lambda f: abs(float(f.get("input_t", f["t"])) - t_s))
        if abs(float(best.get("input_t", best["t"])) - t_s) > TOL_S:
            continue
        pred = [str(x) for x in (best.get("hand") or [])]
        common = sum((Counter(tiles) & Counter(pred)).values())
        details.append({"t_ms": t_ms, "gt_n": len(tiles), "pred_n": len(pred),
                        "matched": common, "gt_tiles": tiles, "pred_tiles": pred})
    gt_n = sum(x["gt_n"] for x in details)
    pred_n = sum(x["pred_n"] for x in details)
    hit = sum(x["matched"] for x in details)
    return {"gt_frames": len(details), "gt_tiles": gt_n, "pred_tiles": pred_n,
            "multiset_hit": hit, "tile_accuracy": round(hit / max(gt_n, 1), 4),
            "count_mae": round(sum(abs(x["pred_n"] - x["gt_n"]) for x in details) / max(len(details), 1), 3),
            "details": details}


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    results = {}
    for seg in SEGS:
        tag = f"mc_holdout_{seg.replace(':', '_')}"
        cmd = [sys.executable, "-X", "utf8", str(BENCH), "--tag", tag,
               "--segments", seg, "--speed", "1.0", "--out-dir", str(TMP)]
        print("RUN", " ".join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            print("BENCH FAILED", seg, r.stderr[-1000:], flush=True)
            results[seg] = {"error": "未跑成功", "stderr": r.stderr[-1000:]}
            continue
        p = TMP / f"bench_{tag}.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        s = d["segments"][0]
        dump = s.get("results_dump") or []
        tm = s.get("track_metrics") or {}
        last_hist = (dump[-1].get("history") or []) if dump else []
        n_near, near_list = _near_pairs(last_hist)
        results[seg] = {
            "gt_total": s.get("gt_total"), "gt_matched": s.get("gt_matched"),
            "gt_correct": s.get("gt_correct"), "gt_recall": s.get("gt_recall"),
            "gt_top1": s.get("gt_top1"), "result_fps": s.get("result_fps"),
            "track_switches": tm.get("track_switches"),
            "wrong_merges": tm.get("wrong_merges"),
            "duplicate_events": tm.get("duplicate_events"),
            "dump_frames": len(dump), "history_last_n": len(last_hist),
            "near_pairs_last_n": n_near, "near_pairs_last": near_list,
        }
        if seg == "300:312":
            results[seg]["hand_alignment_300_311.9"] = _hand_alignment(dump)
        p.unlink(missing_ok=True)
    try:
        TMP.rmdir()
    except OSError:
        pass
    OUT.write_text(json.dumps({"segments": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"segments": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
