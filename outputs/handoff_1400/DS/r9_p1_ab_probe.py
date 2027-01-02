# -*- coding: utf-8 -*-
"""R9#1：P1 stable_min 豁免 A/B 假阳性率实测（dense_100_145 真机段 + dense_40_100 好段）。

口径（派工单判据）：
- 供给 = HS discard hint 条数/百秒；C1a 目标 ≥6 条/百秒（真机 HS<6/百秒 → OPEN 后 C1a）。
- 假阳性判据（对账侧，判据先行）：出的 hint 牌名在出牌时刻 ±1.2s 窗内 DD obs_river 行
  （生产链确认入河行，同 build_obs 重放）能 (tile, |Δt|≤1.2s) 命中 → 真；否则假。
  记 1 帧粒度误差窗口说明（±1.2s 覆盖 first_t 落定滞后）。
- A/B：关（stable_min=2）vs 开（stable_min=0，P1 满豁免；另测 1 档）。同重放序列，
  HS 实例隔离（每次重放新建 mem/hs，与 r8_hs_supply_profile 同喂法）。
- 生产开关语义自检（MAHJONG_HS_STABLE_MIN 四态）另在 tests 守卫（r9 用例）。
- 留出段 280-320 assert 封存。
运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r9_p1_ab_probe.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "handoff_1610" / "DD"))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))
sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))
sys.path.insert(0, str(HERE))

import reconcile_1720 as R  # noqa: E402

OUT = HERE / "r9_p1_ab_probe.json"
SEGS = ["dense_100_145", "dense_40_100"]


def replay_hs(cache_path: Path, stable_min: int | None) -> dict:
    """同 build_obs 喂法重放，只画像 HS（不喂 mem hand_discard 之外的影子），
    返回 hints 与 DD obs_river 行。stable_min=None → 构造默认（2）。"""
    import pickle

    import eval_dynamic_ab as E
    import replay_official as R2
    from mahjong.fp_filter_cand import apply_fp_filter
    from mahjong.live_correct import _exclude_meldzone_ledger_rows
    from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
    from mahjong.river_ledger import BowlViewGate, RiverHistoryStabilizer, apply_strict_lock_policy
    from mahjong.tm_hand_lock import HandStabilizer
    from mahjong.vision_auto import _box_in_known

    assert "280_320" not in cache_path.name, "留出段 280-320 封存"
    os_env_backup = {}
    import os
    for k in ("MAHJONG_MELD_LEDGER", "MAHJONG_GANG_SOURCE_LEDGER", "MAHJONG_MELD_LEDGER_OBS"):
        os_env_backup[k] = os.environ.get(k)
        os.environ[k] = "1"
    try:
        items = pickle.loads(cache_path.read_bytes())
        mem = R2.prod_table_memory()
        apply_strict_lock_policy(mem)
        bvg = BowlViewGate()
        stab = RiverHistoryStabilizer()
        cm = R2.copies_map()
        bowls = R2.BOWL_PRE.get(cache_path.name, {})
        hs = HandStabilizer() if stable_min is None else HandStabilizer(stable_min=stable_min)
        hints: list[dict] = []
        obs_river: list[dict] = []
        for it in items:
            t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
            known = mem.locked_boxes(motion)
            rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
            hs_res = hs.update(t, hand or [], observe=True)
            hint = hs_res.get("discard") if isinstance(hs_res, dict) else None
            mem.update(t, rows_in, motion=motion, fast=False,
                       hand_tiles=hand or None, hand_discard=hint)
            if hint:
                hints.append({"t": round(t, 3), "tile": str(hint)})
            hr = mem.history_rows()
            all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
            h = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
            from mahjong.dead_ledger import filter_dead_history_rows
            h = filter_dead_history_rows(h, hide_occluded=True)
            h = _filter_hand_band_history(h, [], 1920, 1080)
            h = apply_fp_filter(h, now_t=t, tracks=all_tr)
            h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
            bowl_box = bowls.get(str(round(t, 4)))
            excl = bvg.exclude_circle(bowl_box)
            stab.update(h, t, motion=motion, copies=cm, tracks=all_tr, exclude_circle=excl)
            # obs_river 只在本帧累计（ever_seen 口径，同方案 C——段中退役行也算真值锚）
            for r in mem.meld_ledger_rows_observational():
                if r.get("kind") == "obs_river":
                    obs_river.append({"t": float(r["t"]), "tile": str(r["tile"])})
        return {"hints": hints, "obs_river": obs_river,
                "t0": float(items[0]["t"]), "t1": float(items[-1]["t"])}
    finally:
        for k, v in os_env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def judge(hints: list[dict], obs_river: list[dict], win: float = 1.2) -> dict:
    """hint 假阳性判据：±win 秒窗内 obs_river (tile) 命中 → 真。"""
    true_hits, false_hits = [], []
    for h in hints:
        ok = any(h["tile"] == o["tile"] and abs(h["t"] - o["t"]) <= win for o in obs_river)
        (true_hits if ok else false_hits).append(h)
    n = len(hints)
    return {"n_hints": n, "true": len(true_hits), "false": len(false_hits),
            "false_positive_rate": round(len(false_hits) / n, 4) if n else None,
            "false_detail": false_hits[:12]}


def main() -> None:
    out: dict = {"segs": {}, "判据": {
        "供给目标": "C1a ≥6 条/百秒（派工单：真机 HS<6/百秒 → OPEN 后 C1a）",
        "假阳性": "hint 牌名 ±1.2s 内无 DD obs_river (tile) 命中记假（obs_river=生产链确认入河行，ever_seen 累计口径）",
        "A/B": "off=stable_min 2（默认）/ on=stable_min 0（P1 满豁免）/ mid=stable_min 1",
    }}
    for seg in SEGS:
        path = R.CACHES[seg]
        base = replay_hs(path, None)          # 关（默认 2）
        on0 = replay_hs(path, 0)              # 开（满豁免）
        on1 = replay_hs(path, 1)              # 中间档
        dur = base["t1"] - base["t0"]
        seg_out = {"duration_s": round(dur, 1), "n_obs_river_everseen": len(base["obs_river"])}
        for label, d in (("off", base), ("on_0", on0), ("on_1", on1)):
            j = judge(d["hints"], base["obs_river"])
            seg_out[label] = {
                **j,
                "hints_per_100s": round(len(d["hints"]) / max(0.001, dur) * 100, 2),
                "c1a_ge6": bool(len(d["hints"]) / max(0.001, dur) * 100 >= 6),
                "hints_detail": d["hints"],
            }
        out["segs"][seg] = seg_out
    # 汇总结论
    concl = {}
    for seg, s in out["segs"].items():
        concl[seg] = {
            "off_supply": s["off"]["hints_per_100s"], "on_supply": s["on_0"]["hints_per_100s"],
            "on_false_rate": s["on_0"]["false_positive_rate"],
            "on1_supply": s["on_1"]["hints_per_100s"], "on1_false_rate": s["on_1"]["false_positive_rate"],
        }
    out["conclusion"] = concl
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("落盘:", OUT)


if __name__ == "__main__":
    main()
