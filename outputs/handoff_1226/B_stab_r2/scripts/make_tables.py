# -*- coding: utf-8 -*-
import json
from pathlib import Path

d = json.loads(Path(__file__).resolve().parents[1].joinpath("out/e2e_grid_ab_summary.json").read_text(encoding="utf-8"))
lines = []
for r in d:
    t78 = r["t78"]
    t81 = r["t81_7"]
    dt = "/".join(str(x) for x in r["input_t_interval_min_p50_max"])
    lines.append(
        f"| {r['tag']} | {r['n_updates']} | {r['update_rate_per_s']:.3f} | {dt} | {r['dt_grid_multiple_ratio']} "
        f"| {r['P']:.4f} | {r['R']:.4f} | {r['Top1']:.4f} | {r['correct']}/{r['gt_rows']} | {r['pred_rows']} "
        f"| {r['flicker_removed']} | {r['renamed']} | {r['order_inversions']} | {r['reentry']} | {r['lag_p50']} "
        f"| {t78['n_all_rows']} 条：{' '.join(t78['tiles_all'])} | {t81['n_all_rows']} 条：{' '.join(t81['tiles_all'])} |"
    )
out = Path(__file__).resolve().parents[1] / "tables.md"
out.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
