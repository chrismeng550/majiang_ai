# -*- coding: utf-8 -*-
"""P3 任务 C/D：严格同链配对评测网格（纯 pkl，零模型/零视频/零 1x，绝不读留出缓存）。

- 复制 P1_replay_lib.run_p1_replay 的循环逻辑到本文件，在 apply_strict_lock_policy 之后
  显式调用 apply_p3_lock_anchor_policy(mem, enabled=..., config=...)；绝不 monkeypatch P1_replay_lib。
- 主判读统一用 COORD_paired_eval.compare_arms（共同 GT 快照），同时给出官方 L.eval_frames 全量参考。
- 覆盖 dense 0.3 / step 0.9(3相位) / 1.2(4相位) / 1.8(3相位) / 原生稀疏 / simulate_worker_trace(≥5种子)。
"""
from __future__ import annotations

import collections
import json
import math
import pickle
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "outputs" / "pkg_live"
HERE1227 = ROOT / "outputs" / "proposal_eval_1227"
HERE = Path(__file__).resolve().parent
for _p in (str(ROOT), str(LIVE), str(HERE1227), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import P1_replay_lib as P1  # noqa: E402
import COORD_paired_eval as CP  # noqa: E402
import replay_official as R  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402
from mahjong.river_ledger import BowlViewGate, RiverHistoryStabilizer, apply_strict_lock_policy  # noqa: E402
from mahjong.tm_geometry import warp_box  # noqa: E402
from mahjong.vision_gates import withhold_ghost_white_rows  # noqa: E402
from P3_lock_anchor_policy import apply_p3_lock_anchor_policy  # noqa: E402

DENSE_NAME = "cache_dyn_40_100_s3.pkl"
SPARSE_NAME = "cache_dyn_40_100.pkl"


def _assert_no_holdout(name: str) -> None:
    if "280_320" in str(name):
        raise RuntimeError("HOLDOUT_FORBIDDEN")


def load_allowed_cache(name: str) -> list[dict]:
    _assert_no_holdout(name)
    if name not in (DENSE_NAME, SPARSE_NAME):
        raise ValueError(f"P3 forbidden cache name: {name!r}")
    return pickle.loads((LIVE / name).read_bytes())


def replay_p3(
    items: Sequence[dict],
    *,
    p3_config: Optional[Mapping[str, Any]] = None,
    use_stab: bool = True,
    use_bowl: bool = True,
    white_guard: bool = True,
    policy: str = "prod_fast_exact",
    fast1_proxy: str = "cls",
    dt_fast: float = 1.2,
    use_item_fast_flag: bool = False,
    item_fast_by_run_t: Optional[dict] = None,
    collect_drift: bool = False,
) -> dict:
    """与 P1_replay_lib.run_p1_replay 同款输入/过滤链；P3 候选只在实例安装，默认不安装。"""
    mem = P1.make_table_memory("prod")
    apply_strict_lock_policy(mem)
    p3_eff = apply_p3_lock_anchor_policy(mem, enabled=(p3_config is not None), config=p3_config)

    bvg = BowlViewGate() if use_bowl else None
    stab = RiverHistoryStabilizer() if use_stab else None
    bowls = P1.bowl_map_from_dense(items) if use_bowl else {}
    cm = R.copies_map()

    u_frames, all_frames, seq = [], [], []
    over4, max_c, ord_viol = 0, 0, 0
    prev_t: Optional[float] = None
    n_fast = 0
    fixes_after = 0
    drift: dict[int, dict] = {}
    cum_motion: Optional[np.ndarray] = None
    lock_cum_motion: dict[int, Optional[np.ndarray]] = {}

    for it in items:
        t = float(it["t"])
        motion = it.get("motion")
        hand = it.get("hand")
        dt = None if prev_t is None else (t - prev_t)
        if use_item_fast_flag:
            is_fast = bool(it.get("_fast_flag", False)) or bool(
                item_fast_by_run_t.get(round(float(it.get("_run_t", t)), 3), False)
                if item_fast_by_run_t else False
            )
        elif policy in ("fast_mix", "prod_fast_exact") and dt_fast is not None:
            is_fast = bool(dt is not None and dt > dt_fast)
        else:
            is_fast = False
        if is_fast:
            n_fast += 1

        # 驱动捕获：P1 的 fast 判定统一用 dt > dt_fast（本函数内自算），item_fast_by_run_t 仅辅助
        known = mem.locked_boxes(motion) if is_fast else mem.locked_boxes(motion, exclude_ids=[])
        det_rows = P1.filter_det_rows(it.get("rows") or [], "all", is_fast=is_fast)
        rows_in, _ = P1.apply_cls_policy(
            det_rows, known, policy, is_fast=is_fast, fast1_proxy=fast1_proxy, dt_fast=dt_fast, dt=dt,
        )
        if white_guard:
            rows_in = [dict(r) for r in rows_in]
            withhold_ghost_white_rows(rows_in)

        mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
        hr = mem.history_rows()
        all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
        h = P1._drop_stale_occluded_history(hr, all_tr, max_misses=8)
        h = P1.filter_dead_history_rows(h, hide_occluded=True)
        h = P1._filter_hand_band_history(h, [], 1920, 1080)
        h = P1.apply_fp_filter(h, now_t=t, tracks=all_tr)
        h = P1._exclude_meldzone_ledger_rows(h, 1920, 1080)
        bowl_box = bowls.get(str(round(t, 4))) if use_bowl else None
        excl = None
        if bvg is not None:
            h = bvg.filter_rows(h, bowl_box)
            excl = bvg.exclude_circle(bowl_box)
        if stab is not None:
            h = stab.update(h, t, motion=motion, copies=cm, tracks=all_tr, exclude_circle=excl)
        u = R.unowned_of(h)
        cnt = collections.Counter(str(r["tile"]) for r in u)
        mc = max(cnt.values()) if cnt else 0
        max_c = max(max_c, mc)
        if mc > 4:
            over4 += 1
        if len(u) > 1:
            ss = [int(r.get("slot_id", r.get("seq", 0))) for r in u]
            if ss != sorted(ss):
                ord_viol += 1
        u_frames.append((t, u))
        all_frames.append((t, h))
        seq.append((t, [(r.get("track_id"), str(r.get("tile"))) for r in u], u))
        prev_t = t

        if collect_drift:
            cum_motion = P1.compose_motion(motion, cum_motion)
            for tr in getattr(mem, "_tracks", {}).values():
                tid = int(tr.track_id)
                lbl = getattr(tr, "label", None)
                if lbl is None or not tr.box or len(tr.box) < 4:
                    continue
                if tid not in drift:
                    drift[tid] = {"lock_t": t, "lock_label": str(lbl), "lock_box": list(tr.box),
                                  "n_frames": 0, "n_shift_gt35": 0, "shifts": [], "label_changed": False}
                    lock_cum_motion[tid] = cum_motion
                rec = drift[tid]
                rec["n_frames"] += 1
                if rec["lock_label"] != str(lbl):
                    rec["label_changed"] = True
                # 从锁定帧到当前帧的累计 motion 补偿：p_t = M_t @ ... @ M_{lock+1} @ p_lock
                # cum_motion(t) = M_t @ ... @ M_1, cum_motion(lock) = M_lock @ ... @ M_1
                # 故 rel = cum_motion(t) @ inv(cum_motion(lock))
                cm_lock = lock_cum_motion.get(tid)
                if cm_lock is not None and cum_motion is not None:
                    try:
                        cur = np.asarray(cum_motion, dtype=np.float64)
                        lk = np.asarray(cm_lock, dtype=np.float64)
                        if cur.shape == (2, 3) and lk.shape == (2, 3):
                            cur = np.vstack([cur, [0, 0, 1]])
                            lk = np.vstack([lk, [0, 0, 1]])
                        rel = cur @ np.linalg.inv(lk)
                        pred = warp_box(rec["lock_box"], rel[:2])
                    except Exception:
                        pred = rec["lock_box"]
                else:
                    pred = rec["lock_box"]
                if pred:
                    d = math.hypot((tr.box[0] + tr.box[2] - pred[0] - pred[2]) / 2.0,
                                   (tr.box[1] + tr.box[3] - pred[1] - pred[3]) / 2.0)
                    rec["shifts"].append(round(d, 1))
                    if d > 35.0:
                        rec["n_shift_gt35"] += 1

    fixes_after = len(getattr(mem, "fixes", ()) or ())
    out = {
        "u_frames": u_frames, "all_frames": all_frames, "seq": seq,
        "over4": over4, "max_tile": max_c, "ord_viol": ord_viol,
        "n_frames": len(items), "n_fast": n_fast, "p3_eff": p3_eff, "fixes_after": fixes_after,
    }
    if collect_drift:
        for tid, rec in drift.items():
            sh = rec.pop("shifts")
            rec["max_shift_px"] = round(max(sh), 1) if sh else 0.0
            rec["mean_shift_px"] = round(sum(sh) / len(sh), 1) if sh else 0.0
            rec["frac_gt35"] = round(rec["n_shift_gt35"] / max(1, rec["n_frames"]), 3)
        out["drift"] = drift
    return out


def official_metrics(u_frames: Sequence[tuple[float, Sequence[dict]]], seg=(40, 100)) -> dict:
    r = L.eval_frames(u_frames, seg)
    ch = r["churn"]
    return {"P": r["precision"], "R": r["recall"], "Top1": r["top1"], "pos_R": r["pos_recall"],
            "correct": r["correct"], "pred_rows": r["pred_rows"], "gt_rows": r["gt_rows"],
            "snaps": r["snap_times"], "churn": [ch["removed_events"], ch["renamed_at_pos_events"], ch["order_inversions"]]}


def paired_brief(cmp: dict) -> dict:
    """抽取主判读口径与参考口径的精简 delta。"""
    out: dict[str, Any] = {"n_common_snaps": cmp["n_common_snaps"]}
    for gt_mode in ("raw_gt", "dedup_gt"):
        for mk in ("m45", "m30"):
            blk = cmp["paired"][gt_mode][mk]
            out[f"{gt_mode}.{mk}"] = {
                "baseline": blk["baseline"], "candidate": blk["candidate"], "delta": blk["delta"],
            }
    return out


def run_pair(
    items: Sequence[dict],
    p3_config: Optional[Mapping[str, Any]],
    *,
    use_stab: bool,
    seg: tuple[float, float] = (40, 100),
    use_item_fast_flag: bool = False,
    item_fast_by_run_t: Optional[dict] = None,
    collect_drift: bool = False,
) -> dict:
    base = replay_p3(items, p3_config=None, use_stab=use_stab,
                     use_item_fast_flag=use_item_fast_flag, item_fast_by_run_t=item_fast_by_run_t,
                     collect_drift=collect_drift)
    cand = replay_p3(items, p3_config=p3_config, use_stab=use_stab,
                     use_item_fast_flag=use_item_fast_flag, item_fast_by_run_t=item_fast_by_run_t,
                     collect_drift=collect_drift)
    cmp = CP.compare_arms(base["u_frames"], cand["u_frames"], seg=seg)
    return {
        "seg": list(seg), "use_stab": use_stab,
        "official_baseline": official_metrics(base["u_frames"], seg),
        "official_candidate": official_metrics(cand["u_frames"], seg),
        "paired": paired_brief(cmp),
        "base_meta": {k: base[k] for k in ("over4", "max_tile", "ord_viol", "n_fast", "fixes_after")},
        "cand_meta": {k: cand[k] for k in ("over4", "max_tile", "ord_viol", "n_fast", "fixes_after")},
        "base_drift": base.get("drift"), "cand_drift": cand.get("drift"),
    }


def _d_str(p: dict, mode: str = "dedup_gt.m45") -> str:
    d = p["paired"][mode]["delta"]
    return f"dP={d['dP_pp']:+.2f} dR={d['dR_pp']:+.2f} dTop1={d['dTop1_pp']:+.2f} dPosR={d['dPosR_pp']:+.2f}"


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "sanity"
    dense = load_allowed_cache(DENSE_NAME)
    sparse = load_allowed_cache(SPARSE_NAME)
    from P3_lock_anchor_policy import RECOMMENDED_CONFIG

    if mode == "sanity":
        for stab in (True, False):
            r = run_pair(dense, RECOMMENDED_CONFIG, use_stab=stab)
            pb = r["paired"]["dedup_gt.m45"]["baseline"]
            pc = r["paired"]["dedup_gt.m45"]["candidate"]
            print(f"sanity stab={stab} P3_OFF P={pb['P']} R={pb['R']} Top1={pb['Top1']} | "
                  f"P3_ON P={pc['P']} R={pc['R']} Top1={pc['Top1']} | {_d_str(r)} "
                  f"| off4={r['base_meta']['over4']}/{r['cand_meta']['over4']} "
                  f"fixes={r['base_meta']['fixes_after']}/{r['cand_meta']['fixes_after']}", flush=True)
        return

    if mode == "ablate":
        # 单变量消融：apply_p3_lock_anchor_policy 以 RECOMMENDED_CONFIG 为底再覆盖，
        # 因此每个配置必须显式给出全部键（其余回到生产默认/关闭），才能真正单变量。
        prod_defaults = {"locked_gate": 0.45, "orig_fallback_gate": 0.45,
                         "reject_diff_det_conf": 0.0, "reject_diff_det_gate": 0.45,
                         "guard_transfer_diff_det_conf": 0.0,
                         "transfer_dist": 4.0, "jump_guard_dist": 1.6,
                         "rebind_dist": 1.0, "revive_gone_move_dist": 1.8, "clean_copies_fixes": False,
                         "block_conflict_observe": False,
                         "observe_conflict_min_cls_conf": 0.80, "observe_conflict_max_shift_tile": 0.60}
        def _cfg(**kw):
            c = dict(prod_defaults)
            c.update(kw)
            return c
        variants = [("baseline_off", None)]
        for gc in (0.55, 0.60, 0.62, 0.65, 0.68, 0.70, 0.72, 0.75, 0.80, 0.85):
            variants.append((f"guard_transfer_c{gc}", _cfg(guard_transfer_diff_det_conf=gc, clean_copies_fixes=True)))
        variants.append(("clean_fixes_only", _cfg(clean_copies_fixes=True)))
        out = {}
        for name, cfg in variants:
            r = run_pair(dense, cfg, use_stab=False)
            d = r["paired"]["dedup_gt.m45"]["delta"]
            o = r["official_baseline"]
            oc = r["official_candidate"]
            out[name] = {"delta": d, "official_baseline": o, "official_candidate": oc,
                         "base_meta": r["base_meta"], "cand_meta": r["cand_meta"]}
            print(f"AB {name:32s} {_d_str(r)} | offP={o['P']:.4f}->{oc['P']:.4f} offR={o['R']:.4f}->{oc['R']:.4f} "
                  f"fixes={r['base_meta']['fixes_after']}->{r['cand_meta']['fixes_after']}", flush=True)
        (HERE / "P3_ablation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    print("unknown mode", mode)


if __name__ == "__main__":
    main()
