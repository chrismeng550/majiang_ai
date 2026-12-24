# -*- coding: utf-8 -*-
"""P_split（类(b) 异名跳位不搬移旧轨迹身份）离线验证：纯 pickle 回放，不吃推理资源。

实现方式：运行期把 TableMemory._pair_transfers 换成源码微调版（只在脚本内，不改生产文件）：
  P1: 类(b) 异名高置信命中时，不把该检测配给旧轨迹（跳过 cand），但保留后面 near_old 的 pending 标记
  P2: 在 P1 基础上，也不把这些检测标 pending_association（让它们正常建新轨迹）
评测：0-90 新缓存 / 40-100 稠密 / 40-100 稀疏 / 280-320 留出，输出口径A + 账本 precision/recall + 跳位改名次数。
"""
from __future__ import annotations

import inspect
import json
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
s2 = src.replace(
    "        cand: list[tuple[float, int, int]] = []",
    "        cand: list[tuple[float, int, int]] = []\n        split_free: set[int] = set()", 1)
assert s2 != src, "cand anchor not found"
s3 = s2.replace(
    "                        release_map[(i, tr.track_id)] = d_tile",
    "                        if getattr(self, 'psplit_classb', 0):\n"
    "                            split_free.add(i)\n"
    "                            continue\n"
    "                        release_map[(i, tr.track_id)] = d_tile", 1)
assert s3 != s2, "release_map anchor not found"
s4 = s3.replace(
    "            if any(c[1] == i for c in cand):\n                continue",
    "            if any(c[1] == i for c in cand):\n                continue\n"
    "            if getattr(self, 'psplit_classb', 0) >= 2 and i in split_free:\n                continue", 1)
assert s4 != s3, "near_old anchor not found"

ns = dict(vars(TM))
exec(compile(textwrap.dedent(s4), "<psplit_pair_transfers>", "exec"), ns)


class PSplitMemory(TableMemory):
    psplit_classb: int = 0


PSplitMemory._pair_transfers = ns["_pair_transfers"]

_orig_make = E.make_memory


def make_psplit(level: int):
    def factory(**kw):
        mem = _orig_make(**kw)
        mem.__class__ = PSplitMemory
        mem.psplit_classb = int(level)
        return mem
    return factory


def evaluate(items, seg, level):
    ACC.E.make_memory = make_psplit(level)
    try:
        rows_snaps, ledger_snaps, obj = ACC.replay(items)
    finally:
        ACC.E.make_memory = _orig_make
    gt3 = E.load_gt()
    gt4 = ACC.load_gt_v4()
    r3 = {k: E.eval_snaps(rows_snaps, gt3, seg)[k] for k in ("all_correct_rate", "recall", "top1", "correct", "gt_total")}
    r4 = {k: E.eval_snaps(rows_snaps, gt4, seg)[k] for k in ("all_correct_rate", "recall", "top1", "correct", "gt_total")}
    lg4 = ACC.score_ledger(ledger_snaps, gt4, seg)
    lg3 = ACC.score_ledger(ledger_snaps, gt3, seg)
    return {
        "calA_v3": r3, "calA_v4": r4,
        "ledger_v4": {k: lg4[k] for k in ("precision_pos", "recall_pos", "top1_pos", "precision_name_only", "recall_name_only", "pred_total", "gt_total", "dup_same_tile_pos_pairs")},
        "ledger_v3": {k: lg3[k] for k in ("precision_pos", "recall_pos", "top1_pos", "pred_total", "gt_total")},
        "jump_relabels": len(obj["jump_relabels"]),
        "pending": obj["pending_stuck"],
    }


def main():
    segs = [
        ("0-90(new)", "cache_dyn_0_90_s3_20261224.pkl", (0, 90)),
        ("40-100 dense", "cache_dyn_40_100_s3.pkl", (40, 100)),
        ("40-100 sparse", "cache_dyn_40_100.pkl", (40, 100)),
        ("280-320 holdout", "cache_dyn_280_320.pkl", (280, 320)),
    ]
    out = {}
    for tag, fname, seg in segs:
        p = LIVE / fname
        if not p.exists():
            print("skip", tag, flush=True)
            continue
        items = pickle.loads(p.read_bytes())
        out[tag] = {}
        for level in (0, 1, 2):
            r = evaluate(items, seg, level)
            out[tag][f"P{level}"] = r
            print(f"[{tag}] P{level}: calA_v3 all={r['calA_v3']['all_correct_rate']} rec={r['calA_v3']['recall']} top1={r['calA_v3']['top1']}"
                  f" | calA_v4 all={r['calA_v4']['all_correct_rate']} rec={r['calA_v4']['recall']} top1={r['calA_v4']['top1']}"
                  f" | ledgP={r['ledger_v4']['precision_pos']} ledgR={r['ledger_v4']['recall_pos']} nameP={r['ledger_v4']['precision_name_only']}"
                  f" | jumps={r['jump_relabels']} pred={r['ledger_v4']['pred_total']}/{r['ledger_v4']['gt_total']} pend={r['pending']}", flush=True)
    (LIVE / "psplit_offline_ab.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote psplit_offline_ab.json")


if __name__ == "__main__":
    main()
