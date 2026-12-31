# -*- coding: utf-8 -*-
"""DD R21（1400）任务②：HandStabilizer 锚召回解剖 —— 漏检 discard 形态统计（只读缓存，不改生产）。

判定链（tm_hand_lock.py，stable_min=2 / min_hand=10 生产参数）：
  update(): 变长立即 accept（遮挡解除）；变短/换牌先挂 _pending，需再帧一致(_pending==tiles) 才 accept；
            手牌变少的中间态（pending=13 张 → 下一帧又 14 张）由 len(tiles)==len(pending)+1 且
            pending 是 tiles 子集 → accept（链式恢复：打出+摸进夹一帧）。
  _accept(): one_swap(net=0,去1加1) / one_less(net=-1,去1不加) 且 stable_before>=stable_min
             且 size_before>=min_hand 才报 discard。
漏检形态分类（对每帧手牌观测 vs 当前稳定手牌）：
  jitter_undo   : 报了 pending（held=True）但下一帧又回到原手牌 → 抖动撤销（不消耗）
  below_min_hand: 净少 1 张但 size_before < min_hand（副露后期手牌少）→ 阈值挡
  not_stable    : one_less/one_swap 满足但 stable_before < stable_min（手牌一直不稳）→ 阈值挡
  multi_change  : 变化 ≥2 张（遮挡重识别/整手重排）→ 链路设计外
  one_less_pending_never_confirmed: 挂了 pending 后续帧从未确认（下一帧直接变长/跳走）
误锚风险：放宽 stable_min/min_hand 会把理牌/遮挡抖动当出牌 → 错 discard → 错锚（低密度锚净负，
r22 已证）。候选必须带防错锚设计。
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(ROOT), str(ROOT / "outputs" / "pkg_live"), str(ROOT / "outputs" / "handoff_1350" / "DD")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import owner_chain_eval as OCE
from mahjong.tm_hand_lock import HandStabilizer

PKG = ROOT / "outputs" / "pkg_live"


def anatomy_cache(cache_name: str) -> dict:
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    items = pickle.loads((PKG / cache_name).read_bytes())
    reasons = Counter()
    n_frames = 0
    detected = []
    detail = []
    for ph in OCE.PHASES:
        sub = [it for it in items if float(it["t"]) >= ph - 1e-9]
        hs = HandStabilizer()
        pending_since = None      # (t, tiles) 挂 pending 的时刻
        prev_tiles = None
        for it in sub:
            t = float(it["t"])
            tiles = [str(x) for x in (it.get("hand") or [])]
            n_frames += 1
            old = hs.current
            res = hs.update(t, tiles, observe=True)
            # 判定漏检形态：手牌观测变短/换牌但没报 discard
            if tiles and old:
                from collections import Counter as _C
                removed = sorted((_C(old) - _C(tiles)).elements())
                added = sorted((_C(tiles) - _C(old)).elements())
                net = len(tiles) - len(old)
                if res.get("discard"):
                    detected.append((t, res["discard"]))
                    pending_since = None
                elif net == -1 and len(removed) == 1 and not added:
                    if len(old) < hs.min_hand:
                        reasons["below_min_hand"] += 1
                        detail.append({"t": t, "reason": "below_min_hand", "n_old": len(old),
                                       "removed": removed[0], "phase_start": ph})
                    elif res.get("held"):        # 挂 pending 未确认
                        reasons["pending_not_confirmed"] += 1
                        detail.append({"t": t, "reason": "pending_not_confirmed",
                                       "removed": removed[0], "phase_start": ph})
                    else:
                        reasons["not_stable_or_other"] += 1
                        detail.append({"t": t, "reason": "not_stable_or_other",
                                       "removed": removed[0], "stable": hs._stable, "phase_start": ph})
                elif net == 0 and len(removed) == 1 and len(added) == 1 and not res.get("discard"):
                    if len(old) >= hs.min_hand and not res.get("held"):
                        reasons["swap_not_stable"] += 1
                        detail.append({"t": t, "reason": "swap_not_stable", "removed": removed[0],
                                       "added": added[0], "stable": hs._stable, "phase_start": ph})
                    elif res.get("held"):
                        reasons["swap_pending_not_confirmed"] += 1
                        detail.append({"t": t, "reason": "swap_pending_not_confirmed",
                                       "removed": removed[0], "added": added[0], "phase_start": ph})
                    else:
                        reasons["swap_below_min_hand"] += 1
                        detail.append({"t": t, "reason": "swap_below_min_hand", "n_old": len(old),
                                       "removed": removed[0], "added": added[0], "phase_start": ph})
                elif net <= -2 or (len(removed) >= 2 and len(added) >= 2):
                    reasons["multi_change"] += 1
                elif res.get("held"):
                    reasons["jitter_pending_held"] += 1
    return {"cache": cache_name, "n_frames_scanned": n_frames, "n_discard_detected": len(detected),
            "detected_tiles": [d[1] for d in detected],
            "miss_reasons": dict(reasons), "miss_detail": detail}


def main():
    out = {"stable_min": 2, "min_hand": 10, "caches": {}}
    for cache in (OCE.DENSE, OCE.SPARSE):
        r = anatomy_cache(cache)
        out["caches"][cache] = r
        print(f"[{cache}] detected={r['n_discard_detected']} miss_reasons={r['miss_reasons']}", flush=True)
        for d in r["miss_detail"][:20]:
            print("   ", d, flush=True)
    (HERE / "hand_recall_anatomy_1400.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved hand_recall_anatomy_1400.json", flush=True)


if __name__ == "__main__":
    main()
