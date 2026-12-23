# -*- coding: utf-8 -*-
"""Step 5A-R3 诊断：手牌观测质量 + GT 簇“可观测性”上限分析。

输出（供 report_step5a_r3.md 第 1 节引用）：
  1) 各时段手牌帧统计：空帧 / 遮挡帧（0<n<静息张数）/ 完整帧（n>=静息张数，含摸牌 14 张）
  2) dense 运行下 HandEvidenceTracker 的逐帧 reason 分布
  3) 每个 GT 簇在 ±2s 窗口内：完整帧数、该牌在窗口内是否出现在手牌里、是否可见“消失”变化
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "pkg_step5"


def main() -> None:
    from mahjong import live_server as LS
    from hand_discard_eval import load_frames, load_gt, gt_clusters, sim_v2

    by_seg = load_frames()
    gt_rows = load_gt()
    clusters = gt_clusters(gt_rows, include_ambiguous=True)
    print("== 1) 手牌帧统计（0.3s 采样）==")
    for seg, frames in by_seg.items():
        n = len(frames)
        empty = sum(1 for f in frames if not (f.get("hand") or []))
        full = 0
        occl = 0
        counts = Counter()
        for f in frames:
            rows = LS._filter_hand_rows(f.get("hand") or [], None)[0]
            k = len(rows)
            counts[k] += 1
            if k <= 0:
                continue
            rest = LS._hand_rest_count(k)
            if k >= rest:
                full += 1
            else:
                occl += 1
        print(f"[{seg}] frames={n} empty={empty} ({empty/n:.1%}) "
              f"full={full} ({full/n:.1%}) occl={occl} ({occl/n:.1%})")
        print("   张数分布:", dict(sorted(counts.items())))

    print("\n== 2) v2 dense 逐帧 reason 分布 ==")
    all_reasons = Counter()
    for seg, frames in by_seg.items():
        r = sim_v2(frames, cadence="dense", collect_states=True)
        reasons = Counter(s.get("reason") for s in r["states"])
        all_reasons.update(reasons)
        print(f"[{seg}] {dict(reasons)}")
    tot = sum(all_reasons.values()) or 1
    print("   合计占比:", {k: round(v / tot, 3) for k, v in all_reasons.most_common()})

    print("\n== 3) GT 簇可观测性（±2s 窗口）==")
    det = 0
    vis = 0
    for c in clusters:
        seg = c["seg"]
        frames = by_seg[seg]
        win = [f for f in frames if abs(float(f["t"]) - c["t"]) <= 2.0]
        full_win = 0
        tile_before = 0
        tile_after = 0
        for f in win:
            rows = LS._filter_hand_rows(f.get("hand") or [], None)[0]
            tiles = [str(x.get("tile")) for x in rows]
            k = len(tiles)
            rest = LS._hand_rest_count(k) if k else 0
            if k and k >= rest:
                full_win += 1
            if c["tiles"] & set(tiles):
                if float(f["t"]) <= c["t"]:
                    tile_before += 1
                else:
                    tile_after += 1
        visible = tile_before > 0 and tile_after == 0
        vis += 1 if (tile_before > 0) else 0
        det += 1 if visible else 0
        print(f" gid{c['gid']:>2} t={c['t']:.2f} seg={seg} tile={c['primary']} "
              f"win_frames={len(win)} full={full_win} "
              f"tile_in_hand_before={tile_before} after={tile_after} "
              f"disappear_visible={visible}")
    print(f" 合计 {len(clusters)} 簇：窗口内手牌出现过该牌 {vis} 簇；出现且随后消失（差分可见）{det} 簇")
    # 放宽到 ±3.5s（覆盖 live 3.5s 复核间隔 + 确认耗时）
    for win_s in (3.5,):
        vis_n = 0
        det_n = 0
        for c in clusters:
            frames = by_seg[c["seg"]]
            win = [f for f in frames if abs(float(f["t"]) - c["t"]) <= win_s]
            tb = ta = 0
            for f in win:
                rows = LS._filter_hand_rows(f.get("hand") or [], None)[0]
                tiles = {str(x.get("tile")) for x in rows}
                if c["tiles"] & tiles:
                    if float(f["t"]) <= c["t"]:
                        tb += 1
                    else:
                        ta += 1
            if tb:
                vis_n += 1
            if tb and ta == 0:
                det_n += 1
        print(f" [±{win_s}s] 窗口内出现过该牌 {vis_n}/{len(clusters)} 簇；出现且随后消失 {det_n}/{len(clusters)} 簇")


if __name__ == "__main__":
    main()
