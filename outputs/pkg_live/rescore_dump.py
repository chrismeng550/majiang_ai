# -*- coding: utf-8 -*-
"""对 bench_*.json 的 results_dump 做统一口径复评（同一套 GT 对齐规则，便于跨轮次比较）。

口径：
  - 只取非 fast 结果帧（fast 帧牌名未复核，基准原口径也计入；这里两种都算并打印）；
  - 每个结果帧按 input_t 找最近的 GT 时间键（|dt|<=0.45s），一对 45px 最近邻配对；
  - 输出 gt_total / matched / correct / top1 / recall / rate（=correct/gt_total）。
用法：python rescore_dump.py bench_r8c_off bench_r8c_on [--fast]
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_dynamic_ab import load_gt, MATCH_PX, TOL_S


def rescore(path: Path, gt: dict, include_fast: bool = False):
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for seg in data.get("segments", []):
        a, b = seg["segment"]
        keys = sorted(k for k in gt if a <= k / 1000.0 <= b)
        total = matched = correct = frames = 0
        for r in seg.get("results_dump", []):
            if r.get("fast") and not include_fast:
                continue
            it = float(r.get("input_t", r.get("t", 0.0)))
            if not keys:
                continue
            k = min(keys, key=lambda x: abs(x / 1000.0 - it))
            if abs(k / 1000.0 - it) > TOL_S:
                continue
            frames += 1
            grows = gt[k]
            total += len(grows)
            rows = [x for x in (r.get("rows") or []) if x.get("cx") is not None]
            used = set()
            for x in rows:
                best, bd = None, MATCH_PX
                for j, g in enumerate(grows):
                    if j in used:
                        continue
                    d = math.hypot(float(x["cx"]) - float(g["cx"]), float(x["cy"]) - float(g["cy"]))
                    if d <= bd:
                        best, bd = j, d
                if best is None:
                    continue
                used.add(best)
                matched += 1
                if str(x.get("tile") or "") == str(grows[best]["tile"]):
                    correct += 1
        out[f"{int(a)}-{int(b)}"] = {
            "frames": frames, "gt_total": total, "matched": matched, "correct": correct,
            "rate": round(correct / max(total, 1), 4),
            "recall": round(matched / max(total, 1), 4),
            "top1": round(correct / max(matched, 1), 4),
        }
    return out


def main():
    include_fast = "--fast" in sys.argv
    names = [x for x in sys.argv[1:] if not x.startswith("--")]
    gt = load_gt()
    for n in names:
        p = Path(n) if n.endswith(".json") else (ROOT / "outputs" / "pkg_live" / f"{n}.json")
        print(n, json.dumps(rescore(p, gt, include_fast), ensure_ascii=False))


if __name__ == "__main__":
    main()
