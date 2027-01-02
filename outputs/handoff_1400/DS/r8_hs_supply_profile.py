# -*- coding: utf-8 -*-
"""R8#2：HS hint 供给瓶颈画像（dense_100_145）。

背景：真机 HS 供给 <6 条/百秒（60-100 段 5 条，100-160 两段 0 条），Qwen 1810 判据
C1 外源锚率 3.48%（4/115）FAIL——外源锚是影子 owner 求解的硬约束来源，供给不足
直接压 owner 覆盖。

HS 出牌判定三门槛（tm_hand_lock._accept，:65）：
    (one_swap or one_less) and stable_before >= stable_min(2) and size_before >= min_hand(10)
画像口径：重放缓存逐帧喂 HandStabilizer（同 build_obs 喂法），在每次 _accept 形态
出现时分类：PASS（出 hint）/ BLOCK_STABLE（stable_before<2）/ BLOCK_MIN_HAND
（size_before<10）/ BLOCK_SHAPE（非 1换1 非净减1）/ NO_CURRENT（无既有手牌）。
另记：手牌观测帧率、稳定段长度分布、min_hand 命中分布。
不改生产，纯离线画像。留出段 assert 封存。
运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r8_hs_supply_profile.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "handoff_1610" / "DD"))
sys.path.insert(0, str(HERE))

import reconcile_1720 as R  # noqa: E402

SEG = "dense_100_145"
OUT = HERE / "r8_hs_supply_profile.json"


def main() -> None:
    path = R.CACHES[SEG]
    assert "280_320" not in path.name, "留出段 280-320 封存"
    import pickle

    import eval_dynamic_ab as E
    import replay_official as R2
    from mahjong.tm_hand_lock import HandStabilizer
    from mahjong.vision_auto import _box_in_known
    from mahjong.river_ledger import apply_strict_lock_policy

    items = pickle.loads(path.read_bytes())
    mem = R2.prod_table_memory()
    apply_strict_lock_policy(mem)
    hs = HandStabilizer()

    # 画像计数
    n_frames = len(items)
    n_hand_obs = 0            # 手牌非空观测帧
    accept_shape = Counter()  # 形态分类
    blocks = Counter()        # 门槛拦截分类
    hints = []                # 实际出的 hint
    stable_at_accept = []     # accept 时 stable_before 分布
    size_at_accept = []       # accept 时 size_before 分布
    swap_ok_block_stable = [] # 形态 OK 但被 stable 拦的样本
    swap_ok_block_minhand = []# 形态 OK 但被 min_hand 拦的样本

    prev_state = {"current_len": 0, "stable": 0}
    # 猴补 _accept 做门槛画像（只在本进程内，不动生产）
    orig_accept = HandStabilizer._accept

    def profile_accept(self, tiles, stable_before):
        old = Counter(self.current)
        new = Counter(tiles)
        removed = sorted((old - new).elements())
        added = sorted((new - old).elements())
        size_before = len(self.current)
        net = len(tiles) - size_before
        one_swap = net == 0 and len(removed) == 1 and len(added) == 1
        one_less = net == -1 and len(removed) == 1 and not added
        stable_at_accept.append(stable_before)
        size_at_accept.append(size_before)
        if one_swap or one_less:
            if stable_before < self.stable_min:
                blocks["BLOCK_STABLE"] += 1
                swap_ok_block_stable.append({"t": profile_accept_t[0], "size": size_before,
                                             "stable": stable_before, "removed": removed})
            elif size_before < self.min_hand:
                blocks["BLOCK_MIN_HAND"] += 1
                swap_ok_block_minhand.append({"t": profile_accept_t[0], "size": size_before,
                                              "stable": stable_before, "removed": removed})
            else:
                blocks["PASS"] += 1
                hints.append({"t": profile_accept_t[0], "tile": removed[0],
                              "size": size_before, "stable": stable_before})
        else:
            blocks["BLOCK_SHAPE"] += 1
        accept_shape["swap" if one_swap else ("less" if one_less else "other")] += 1
        return orig_accept(self, tiles, stable_before)

    profile_accept_t = [0.0]
    HandStabilizer._accept = profile_accept
    try:
        for it in items:
            t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
            profile_accept_t[0] = t
            if hand:
                n_hand_obs += 1
            known = mem.locked_boxes(motion)
            rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
            hs_res = hs.update(t, hand or [], observe=True)
            mem.update(t, rows_in, motion=motion, fast=False,
                       hand_tiles=hand or None, hand_discard=hs_res.get("discard"))
    finally:
        HandStabilizer._accept = orig_accept

    dur = float(items[-1]["t"]) - float(items[0]["t"]) if items else 0.0
    stable_hist = Counter(stable_at_accept)
    size_hist = Counter(s for s in size_at_accept if s > 0)
    out = {
        "seg": SEG,
        "duration_s": round(dur, 1),
        "n_frames": n_frames,
        "n_hand_obs_frames": n_hand_obs,
        "hand_obs_rate": round(n_hand_obs / max(1, n_frames), 4),
        "n_accept_calls": sum(accept_shape.values()),
        "accept_shape": dict(accept_shape),
        "gate_blocks": dict(blocks),
        "hints_emitted": len(hints),
        "hints_per_100s": round(len(hints) / max(0.001, dur) * 100, 2),
        "hints_detail": hints,
        "block_stable_sample": swap_ok_block_stable[:10],
        "block_minhand_sample": swap_ok_block_minhand[:10],
        "stable_at_accept_hist": {str(k): v for k, v in sorted(stable_hist.items())},
        "size_at_accept_top": {str(k): v for k, v in sorted(size_hist.items(), key=lambda x: -x[1])[:8]},
        "三门槛注记": "PASS 需同时过 stable_min=2 与 min_hand=10；BLOCK_STABLE/BLOCK_MIN_HAND "
                    "为形态 OK（1换1/净减1）但被对应门槛拦下的次数——供给提升空间即在这两栏",
        "风险": "画像为 HS 单因素（不影响 mem.update 的 hand_discard 语义，喂的就是 hs 实际返回）；"
              "counters 在 _accept 内计数与 hints 有 1 帧粒度误差属可接受",
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("落盘:", OUT)


if __name__ == "__main__":
    main()
