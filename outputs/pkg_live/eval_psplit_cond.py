# -*- coding: utf-8 -*-
"""类(b) 条件化规则搜索：用物理判据（落点占用 / 消失前速度 / 遮挡连续性）替代一刀切。

bitmask(psplit_mode):
  1 = 落点已被别的活轨迹占据 → 不把该检测配给旧轨迹，也不标 pending（正常建新轨迹）
  2 = 旧轨迹消失前没有运动证据（speed < assoc_min_vel）→ 同上（静止牌旁的异名新框 = 新出牌）
  4 = 旧轨迹消失间隔 > max_gap 秒（不是连续遮挡）→ 同上
"""
from __future__ import annotations

import inspect
import json
import math
import pickle
import sys
import textwrap
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E  # noqa: E402
import eval_accuracy_0_90 as ACC  # noqa: E402
from mahjong import table_memory as TM  # noqa: E402
from mahjong.table_memory import TableMemory  # noqa: E402

src = inspect.getsource(TableMemory._pair_transfers)
s = src.replace("        cand: list[tuple[float, int, int]] = []",
                "        cand: list[tuple[float, int, int]] = []\n        split_free: set[int] = set()", 1)
assert s != src
inject = (
    "                        mode = int(getattr(self, 'psplit_mode', 0) or 0)\n"
    "                        _gap = max(0.0, float(t) - float(tr.last_t or t))\n"
    "                        _spd = math.hypot(*(getattr(tr, 'vel', (0.0, 0.0)) or (0.0, 0.0)))\n"
    "                        if mode and ((mode & 1 and self._landing_occupied(box, tr.track_id))\n"
    "                                    or (mode & 2 and _spd < self.assoc_min_vel)\n"
    "                                    or (mode & 4 and _gap > float(getattr(self, 'psplit_max_gap', 0.6)))):\n"
    "                            split_free.add(i)\n"
    "                            continue\n"
    "                        release_map[(i, tr.track_id)] = d_tile"
)
s2 = s.replace("                        release_map[(i, tr.track_id)] = d_tile", inject, 1)
assert s2 != s
s3 = s2.replace("            if any(c[1] == i for c in cand):\n                continue",
                "            if any(c[1] == i for c in cand):\n                continue\n"
                "            if i in split_free:\n                continue", 1)
assert s3 != s2

ns = dict(vars(TM))
ns.setdefault("math", math)
exec(compile(textwrap.dedent(s3), "<psplit2>", "exec"), ns)


class PS2Memory(TableMemory):
    psplit_mode: int = 0
    psplit_max_gap: float = 0.6


PS2Memory._pair_transfers = ns["_pair_transfers"]
_orig_make = E.make_memory


def make_psplit(mode, max_gap=0.6):
    def factory(**kw):
        mem = _orig_make(**kw)
        mem.__class__ = PS2Memory
        mem.psplit_mode = int(mode)
        mem.psplit_max_gap = float(max_gap)
        return mem
    return factory


def evaluate(items, seg, mode, max_gap=0.6):
    ACC.E.make_memory = make_psplit(mode, max_gap)
    try:
        rows_snaps, ledger_snaps, obj = ACC.replay(items)
    finally:
        ACC.E.make_memory = _orig_make
    gt3, gt4 = E.load_gt(), ACC.load_gt_v4()
    r3 = {k: E.eval_snaps(rows_snaps, gt3, seg)[k] for k in ("all_correct_rate", "recall", "top1")}
    lg4 = ACC.score_ledger(ledger_snaps, gt4, seg)
    return {"calA_v3": r3, "ledgP": lg4["precision_pos"], "ledgR": lg4["recall_pos"],
            "jumps": len(obj["jump_relabels"]), "pred": lg4["pred_total"], "gt": lg4["gt_total"]}


def main():
    caches = [("0-90new", "cache_dyn_0_90_s3_20261224.pkl", (0, 90)),
              ("dense", "cache_dyn_40_100_s3.pkl", (40, 100)),
              ("sparse", "cache_dyn_40_100.pkl", (40, 100)),
              ("HOLDOUT", "cache_dyn_280_320.pkl", (280, 320))]
    data = {}
    for tag, f, seg in caches:
        p = LIVE / f
        if p.exists():
            data[tag] = (pickle.loads(p.read_bytes()), seg)
    variants = [("P0 base", 0, 0.6), ("B1 land", 1, 0.6), ("B2 nospeed", 2, 0.6),
                ("B12", 3, 0.6), ("B4 gap>0.6", 4, 0.6), ("B14", 5, 0.6),
                ("B24 gap0.9", 6, 0.9), ("B124 gap0.9", 7, 0.9), ("B12 gap1.2", 3, 1.2)]
    out = {}
    for name, mode, gap in variants:
        row = [f"{name:14s}"]
        for tag, (items, seg) in data.items():
            r = evaluate(items, seg, mode, gap)
            out.setdefault(name, {})[tag] = r
            row.append(f"{tag}: A={r['calA_v3']['all_correct_rate']} R={r['calA_v3']['recall']} "
                       f"T={r['calA_v3']['top1']} lP={r['ledgP']} lR={r['ledgR']} j={r['jumps']}")
        print(" | ".join(row), flush=True)
    (LIVE / "psplit_cond_ab.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote psplit_cond_ab.json")


if __name__ == "__main__":
    main()
