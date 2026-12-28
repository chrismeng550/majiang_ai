# -*- coding: utf-8 -*-
"""修正阶段 A 报告：统一开关矩阵（明确标出 bowl/stab 开关），消除上一轮不同开关混表问题。
同时统计 P2 任务 A 的分类复核覆盖率与改对/改错数。纯 pkl，不解码视频、不跑 ONNX。
"""
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "outputs" / "pkg_live"))
import replay_official as R  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402


def main():
    d = R.dense_items()
    out = {"uniform_dense_stab_off": {}, "uniform_dense_stab_on": {}}
    for stab in (False, True):
        key = f"uniform_dense_stab_{'on' if stab else 'off'}"
        for sl in (False, True):
            for rn in (4, 0):
                tag = f"strict={int(sl)},recheck={rn},bowl=False,stab={int(stab)}"
                res = R.run_replay(d, "cache_dyn_40_100_s3.pkl", strict_lock=sl, recheck_n=rn,
                                   use_bowl=False, use_stab=stab)
                m = R.summarize(res, (40, 100))
                out[key][tag] = m
                print(f"{tag:42s} P={m['P']} R={m['R']} Top1={m['Top1']} pos_R={m['pos_R']} churn={m['churn']}", flush=True)

    # 分类复核改对/改错/覆盖率（与 P2 stage A 同口径）
    a = json.loads((HERE / "P2_taskA_confusion.json").read_text(encoding="utf-8"))
    cls_fix_stats = {}
    from mahjong.table_regions import meld_zone_of_box
    gt_snaps = {t: g for t, g in L.gt_snapshots().items() if 40 - L.TOL_S <= t <= 100 + L.TOL_S}
    for cn, fname in (("dense", "cache_dyn_40_100_s3.pkl"), ("sparse", "cache_dyn_40_100.pkl")):
        items = pickle.loads((R.LIVE / fname).read_bytes())
        ts = [float(it["t"]) for it in items]
        det_ok = cls_ok = both_bad_diff = 0
        n_cls_present = 0
        src_dist = {}
        for tg, glist in sorted(gt_snaps.items()):
            i = min(range(len(ts)), key=lambda k: abs(ts[k] - tg))
            if abs(ts[i] - tg) > L.TOL_S:
                continue
            rows = [r for r in items[i]["rows"]
                    if str(r.get("tile") or "") not in ("", "?") and len(r.get("box") or []) >= 4
                    and not meld_zone_of_box(r["box"], 1920, 1080)]
            import P2_gate_analysis as P2A
            matched, _ = P2A.match_greedy_45(rows, glist, 45.0)
            for ri, gi, _d in matched:
                p = rows[ri]
                gt = str(glist[gi]["tile"])
                det_t = str(p.get("det_tile") or p.get("tile") or "")
                cls_t = str(p.get("cls_tile") or p.get("tile") or "")
                if det_t == gt:
                    det_ok += 1
                if cls_t == gt:
                    cls_ok += 1
                if det_t != gt and cls_t == gt:
                    both_bad_diff += 1
                if p.get("cls_tile"):
                    n_cls_present += 1
                s = str(p.get("cls_source") or ("none" if not p.get("cls_tile") else "other"))
                src_dist[s] = src_dist.get(s, 0) + 1
        cls_fix_stats[cn] = {"n_pairs": a[cn]["det_confusion"]["n_matched"], "det_ok": det_ok, "cls_ok": cls_ok,
                             "det_wrong_to_cls_right": both_bad_diff, "n_cls_present": n_cls_present,
                             "cls_source_dist": src_dist}
        print("cls fix stats", cn, json.dumps(cls_fix_stats[cn], ensure_ascii=False), flush=True)

    (HERE / "stage_a_uniform_ablation.json").write_text(
        json.dumps({"ablation": out, "cls_fix_stats": cls_fix_stats}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
