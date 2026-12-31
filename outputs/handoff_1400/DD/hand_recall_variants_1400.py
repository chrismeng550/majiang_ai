# -*- coding: utf-8 -*-
"""DD R21（1400）任务②补充：HandStabilizer 参数变体离线小实验（不改生产文件）。

生产参数 stable_min=2 / min_hand=10。候选变体（仅实例参数，不动代码）：
  V1  stable_min=1  ：pending 挂一帧即确认（门槛降低 → 抖动更易误报）
  V2  min_hand=8    ：副露后期少手牌也信（低于 10 张的净少 1 也算出牌）
  V3  stable_min=1 + min_hand=8（组合）
统计各变体在两缓存三相位上的 discard 检出数（vs 生产基线 15/6），并输出逐个新增
discard 的 (t, tile, 旧stable_before, 旧n_hand) 供误锚风险评估。
误锚风险定性：stable_min=1 → 单帧遮挡误检直接变锚（错牌名进归属+回填）；min_hand=8 →
副露后期（手牌 8-9 张）理牌抖动误报。
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(ROOT), str(ROOT / "outputs" / "pkg_live"), str(ROOT / "outputs" / "handoff_1350" / "DD")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import owner_chain_eval as OCE
from mahjong.tm_hand_lock import HandStabilizer

PKG = ROOT / "outputs" / "pkg_live"
VARIANTS = {
    "prod(stable2/hand10)": dict(stable_min=2, min_hand=10),
    "V1_stable1": dict(stable_min=1, min_hand=10),
    "V2_hand8": dict(stable_min=2, min_hand=8),
    "V3_stable1_hand8": dict(stable_min=1, min_hand=8),
}


def run_variant(cache_name: str, *, stable_min: int, min_hand: int) -> dict:
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    items = pickle.loads((PKG / cache_name).read_bytes())
    per_phase = {}
    for ph in OCE.PHASES:
        sub = [it for it in items if float(it["t"]) >= ph - 1e-9]
        hs = HandStabilizer(stable_min=stable_min, min_hand=min_hand)
        discards = []
        for it in sub:
            t = float(it["t"])
            res = hs.update(t, [str(x) for x in (it.get("hand") or [])], observe=True)
            if res.get("discard"):
                discards.append({"t": round(t, 3), "tile": res["discard"]})
        per_phase[str(ph)] = discards
    # 去重跨相位（同局重叠）：以首相位为基准统计"新增"
    return per_phase


def main():
    out = {"variants": {}, "note": "仅实例参数模拟，未改生产文件；discards 按相位列出（同局重叠，跨相位重复同牌为预期）"}
    for cache in (OCE.DENSE, OCE.SPARSE):
        out["variants"][cache] = {}
        for name, kw in VARIANTS.items():
            pp = run_variant(cache, **kw)
            n_total = sum(len(v) for v in pp.values())
            out["variants"][cache][name] = {"n_total": n_total, "per_phase": pp}
            print(f"[{cache}] {name}: {n_total} discards "
                  f"(phase40={len(pp['40.0'])} phase50={len(pp['50.0'])} phase60={len(pp['60.0'])})", flush=True)
            # 与生产对比新增了什么
            if name != "prod(stable2/hand10)":
                prod = out["variants"][cache]["prod(stable2/hand10)"]["per_phase"]
                for phk, lst in pp.items():
                    prod_keys = {(d["t"], d["tile"]) for d in prod.get(phk, [])}
                    new = [d for d in lst if (d["t"], d["tile"]) not in prod_keys]
                    for d in new:
                        print(f"    + new@{phk}: {d}", flush=True)
    (HERE / "hand_recall_variants_1400.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved hand_recall_variants_1400.json", flush=True)


if __name__ == "__main__":
    main()
