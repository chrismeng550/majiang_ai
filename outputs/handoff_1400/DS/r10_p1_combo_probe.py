# -*- coding: utf-8 -*-
"""DS R10#1：P1 组合离线预演（MAHJONG_HS_STABLE_MIN=0 + MAHJONG_HAND_HINT_TILE_CHECK=1）。

判据预声明（派工单：判据先行，先落本文档后实跑）：
- 组合语义（生产等价）：HS_STABLE_MIN=0 → HandStabilizer(stable_min=0) 满豁免（R9 P1）；
  TILE_CHECK=1 → hint 牌名校验 V6（live_server.py:1092-1120 生产语义离线复刻）：
    a) discard 非空且 added 非空（1换1 形态）→ 判假 form_1v1（HandStabilizer 返回无 reason，
       以 discard&added 等价 v2 的 reason=discard&added）；
    b) 产出前 2.0s 手牌观测出现率 < 0.5 → 判假 obs_rate_low；观测窗空 fail-open 保留；
  判假 hint **不喂锚**：hand_discard=None 喂 TableMemory（生产同款），记 rejected 列表。
- 对照档：off_ctrl = stable_min 默认 2 + 无 TILE_CHECK（=R9 off）；on0 = stable_min 0 +
  无 TILE_CHECK（=R9 on_0，假阳性 0.7143/15.56 条每百秒，本脚本重跑自证可复现）。
- **有效供给** = 筛后 hint 中 ±1.2s 内 DD obs_river (tile) 命中（真）条数/百秒；
  假阳性率 = 筛后假 / 筛后总数；**C1a≥6 按有效供给判**（派工单语义）。
- obs_river = 生产链确认入河行（ever_seen 累计口径，同 R9/R8）。
- 留出段 280-320 assert 封存；argparse 防呆：默认只打印判据声明，--run 才实跑
  （Qwen R9 先例：--help 冒烟触发实跑）。
运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r10_p1_combo_probe.py --run
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "handoff_1610" / "DD"))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))
sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))
sys.path.insert(0, str(HERE))

OUT = HERE / "r10_p1_combo_probe.json"
SEGS = ["dense_100_145", "dense_40_100"]
CRITERIA = {
    "combo": "MAHJONG_HS_STABLE_MIN=0 + MAHJONG_HAND_HINT_TILE_CHECK=1（生产等价离线复刻）",
    "tile_check_v6": "a) discard 非空且 added 非空→form_1v1 假；b) 前2.0s观测出现率<0.5→obs_rate_low 假；窗空 fail-open",
    "有效供给": "筛后 hint 中 ±1.2s 内 obs_river (tile) 命中（真）条数/百秒；C1a≥6 按有效供给判",
    "假阳性率": "筛后假 / 筛后总数",
    "判假喂锚语义": "判假 hint hand_discard=None 喂 TableMemory（生产同款），记 rejected",
    "对照档": "off_ctrl=默认2无校验（=R9 off）；on0=0 无校验（=R9 on_0，自证可复现）",
}


def replay_hs(cache_path: Path, stable_min: int | None, tile_check: bool) -> dict:
    """R9 r9_p1_ab_probe.replay_hs 同喂法 + TILE_CHECK V6 离线复刻。"""
    import os
    import pickle

    import eval_dynamic_ab as E
    import reconcile_1720 as R
    import replay_official as R2
    from mahjong.fp_filter_cand import apply_fp_filter
    from mahjong.live_correct import _exclude_meldzone_ledger_rows
    from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
    from mahjong.river_ledger import BowlViewGate, RiverHistoryStabilizer, apply_strict_lock_policy
    from mahjong.tm_hand_lock import HandStabilizer
    from mahjong.vision_auto import _box_in_known

    assert "280_320" not in cache_path.name, "留出段 280-320 封存"
    os_env_backup = {}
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
        hints: list[dict] = []          # 筛后 hint（喂锚的）
        rejected: list[dict] = []       # TILE_CHECK 判假（不喂锚）
        obs_river: list[dict] = []
        obs_hist: deque = deque()       # 生产 4.6 块同款：3s 手牌观测窗
        for it in items:
            t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
            known = mem.locked_boxes(motion)
            rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
            hs_res = hs.update(t, hand or [], observe=True)
            hint = hs_res.get("discard") if isinstance(hs_res, dict) else None
            added = list(hs_res.get("added") or []) if isinstance(hs_res, dict) else []
            # ---- TILE_CHECK V6（生产 live_server.py:1092-1120 离线复刻）----
            check = None
            if tile_check and hint:
                if added:                      # discard 非空且 added 非空 = 1换1
                    check = {"verdict": "rejected", "reason": "form_1v1"}
                else:
                    obs_hist.append((t, {str(x) for x in (hand or []) if str(x).strip()}))
                    while obs_hist and t - obs_hist[0][0] > 3.0:
                        obs_hist.popleft()
                    seen = sum(1 for ot, nm in obs_hist if t - ot <= 2.0 and hint in nm)
                    total = sum(1 for ot, _ in obs_hist if 0.0 <= t - ot <= 2.0)
                    rate = (seen / total) if total else 1.0
                    if total and rate < 0.5:
                        check = {"verdict": "rejected", "reason": "obs_rate_low",
                                 "rate": round(rate, 3)}
                    else:
                        check = {"verdict": "pass", "rate": round(rate, 3) if total else "fail-open"}
            elif tile_check:
                obs_hist.append((t, {str(x) for x in (hand or []) if str(x).strip()}))
                while obs_hist and t - obs_hist[0][0] > 3.0:
                    obs_hist.popleft()
            if hint and check and check["verdict"] == "rejected":
                rejected.append({"t": round(t, 3), "tile": str(hint),
                                 "reason": check["reason"], "rate": check.get("rate")})
                hint = None                    # 判假不喂锚（生产同款）
            # --------------------------------------------------------------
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
            for r in mem.meld_ledger_rows_observational():
                if r.get("kind") == "obs_river":
                    obs_river.append({"t": float(r["t"]), "tile": str(r["tile"])})
        return {"hints": hints, "rejected": rejected, "obs_river": obs_river,
                "t0": float(items[0]["t"]), "t1": float(items[-1]["t"])}
    finally:
        for k, v in os_env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def judge(hints: list[dict], obs_river: list[dict], win: float = 1.2) -> dict:
    true_hits, false_hits = [], []
    for h in hints:
        ok = any(h["tile"] == o["tile"] and abs(h["t"] - o["t"]) <= win for o in obs_river)
        (true_hits if ok else false_hits).append(h)
    n = len(hints)
    return {"n_after_check": n, "true": len(true_hits), "false": len(false_hits),
            "false_positive_rate": round(len(false_hits) / n, 4) if n else None,
            "false_detail": false_hits[:12]}


def main() -> None:
    ap = argparse.ArgumentParser(add_help=True, description="R10#1 P1 组合离线预演（默认只打印判据，--run 实跑）")
    ap.add_argument("--run", action="store_true", help="实际执行重放（防 --help/冒烟误实跑）")
    args = ap.parse_args()
    print("判据预声明：")
    print(json.dumps(CRITERIA, ensure_ascii=False, indent=1))
    if not args.run:
        print("\n[防呆] 未加 --run，不实跑。实跑命令：")
        print("  .venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r10_p1_combo_probe.py --run")
        return

    import reconcile_1720 as R
    out: dict = {"criteria": CRITERIA, "segs": {}}
    for seg in SEGS:
        path = R.CACHES[seg]
        off = replay_hs(path, None, False)      # 对照 =R9 off
        on0 = replay_hs(path, 0, False)         # 对照 =R9 on_0
        combo = replay_hs(path, 0, True)        # 组合（本轮主判据档）
        dur = off["t1"] - off["t0"]
        seg_out = {"duration_s": round(dur, 1), "n_obs_river_everseen": len(off["obs_river"])}
        for label, d in (("off_ctrl", off), ("on0", on0), ("combo", combo)):
            j = judge(d["hints"], off["obs_river"])
            seg_out[label] = {
                **j,
                "n_rejected_by_check": len(d["rejected"]),
                "rejected_detail": d["rejected"][:12],
                "supply_per_100s": round(len(d["hints"]) / max(0.001, dur) * 100, 2),
                "effective_supply_per_100s": round(j["true"] / max(0.001, dur) * 100, 2),
                "c1a_ge6_effective": bool(j["true"] / max(0.001, dur) * 100 >= 6),
                "hints_detail": d["hints"],
            }
        out["segs"][seg] = seg_out
    concl = {}
    for seg, s in out["segs"].items():
        concl[seg] = {
            "off_supply": s["off_ctrl"]["supply_per_100s"],
            "on0_supply": s["on0"]["supply_per_100s"], "on0_fp": s["on0"]["false_positive_rate"],
            "combo_supply": s["combo"]["supply_per_100s"], "combo_fp": s["combo"]["false_positive_rate"],
            "combo_effective": s["combo"]["effective_supply_per_100s"],
            "combo_c1a_ge6": s["combo"]["c1a_ge6_effective"],
            "combo_rejected": s["combo"]["n_rejected_by_check"],
        }
    out["conclusion"] = concl
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("落盘:", OUT)


if __name__ == "__main__":
    main()
