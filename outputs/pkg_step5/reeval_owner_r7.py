# -*- coding: utf-8 -*-
"""R7：用扩充后的 owner_events_gt 离线重评既有 dump 的归属指标（零推理）。
用法：python reeval_owner_r7.py [dump.json ...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"D:\ai\majiang_ai\outputs\pkg_live_audit")
from track_metrics_lib import compute_owner_metrics, load_owner_gt  # noqa: E402

GT = Path(r"D:\ai\majiang_ai\outputs\pkg_step5\owner_events_gt.jsonl")
KEYS = ("owner_top1", "wrong_owner_rate", "owner_unknown_rate", "owner_empty_rate",
        "owner_evaluated", "owner_known_evaluated", "chain_break_count")


def main():
    gt = load_owner_gt(str(GT))
    dumps = [Path(a) for a in sys.argv[1:]] or [Path(r"D:\ai\majiang_ai\outputs\pkg_live\bench_p6_r5.json")]
    out = {"gt_total": len(gt), "runs": {}}
    for dp in dumps:
        d = json.loads(dp.read_text(encoding="utf-8"))
        agg = {}
        per = []
        for seg in d.get("segments", []):
            m = compute_owner_metrics(gt, seg.get("results_dump") or [], tuple(seg.get("segment") or (0, 1e9)))
            per.append(m)
            for k in KEYS:
                v = m.get(k)
                if isinstance(v, (int, float)):
                    agg[k] = agg.get(k, 0) + v
        out["runs"][dp.name] = {"per_segment": per, "agg": agg}
        # 汇总口径：known 样本上的 top1 = sum(correct)/sum(known_evaluated)
        tot_known = sum(len([x for x in gt if x.get("action") == "discard" and str(x.get("player")) in ("我", "下家", "对家", "上家")]) for _ in [0])
    (Path(r"D:\ai\majiang_ai\outputs\pkg_step5\owner_metrics_r7.json")).write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, r in out["runs"].items():
        print(name, "gt=", out["gt_total"])
        for i, m in enumerate(r["per_segment"]):
            print("  seg", i, {k: m.get(k) for k in KEYS if m.get(k) is not None})


if __name__ == "__main__":
    main()
