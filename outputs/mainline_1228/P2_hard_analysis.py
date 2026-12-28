# -*- coding: utf-8 -*-
"""P2 补充深挖：专门评估「难负样本」（高 face_score 误检 / 门失效期内碗误检）的 tile_gate 可分性。
纯读 P2_all_rows_face.json 与 P2_crop_features.json（零视频解码、零 ONNX）。
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE))
import P2_gate_analysis as P2  # noqa: E402
import dead_ledger_eval_lib as L  # noqa: E402
from mahjong.table_regions import meld_zone_of_box  # noqa: E402
import pickle  # noqa: E402


def main():
    allr = json.loads(P2.OUT_ALL_ROWS.read_text(encoding="utf-8"))["rows"]
    crops = json.loads(P2.OUT_CROP.read_text(encoding="utf-8"))

    # 只保留 GT 快照帧上的行，并标出是否一对一贪心匹配到 GT（非快照帧不作标签判断，除内碗非 GT 区域外也不用）
    gt_snaps = {t: g for t, g in L.gt_snapshots().items() if 40 - L.TOL_S <= t <= 100 + L.TOL_S}
    pos, n2_all, n2_high, bowl_nonbare, bowl_nonbare_hi, bowl_bare = [], [], [], [], [], []

    # 按 (cache,t) 建索引方便找原帧行（用于 matched 判定）
    row_map = {(r["cache"], round(r["t"], 4), tuple(round(x, 1) for x in r["box"])): r for r in allr}

    for cn, fname in (("dense", "cache_dyn_40_100_s3.pkl"), ("sparse", "cache_dyn_40_100.pkl")):
        items = pickle.loads((P2.LIVE / fname).read_bytes())
        ts = [float(it["t"]) for it in items]
        for tg, glist in sorted(gt_snaps.items()):
            i = min(range(len(ts)), key=lambda k: abs(ts[k] - tg))
            if abs(ts[i] - tg) > L.TOL_S:
                continue
            t = ts[i]
            raw_rows = [r for r in items[i]["rows"]
                        if str(r.get("tile") or "") not in ("", "?") and len(r.get("box") or []) >= 4
                        and not meld_zone_of_box(r["box"], 1920, 1080)]
            matched, _ = P2.match_greedy_45(raw_rows, glist, L.MATCH_PX)
            m_idx = {ri for ri, _g, _d in matched}
            for ri, r in enumerate(raw_rows):
                full = row_map.get((cn, round(t, 4), tuple(round(x, 1) for x in r["box"])))
                if full is None:
                    continue
                if ri in matched_idx(m_idx) and False:
                    pass
                if ri in m_idx:
                    # 判断是不是正样本（牌名与最近匹配 GT 相同）
                    # 从 matched 里找 gi
                    gi = next(gj for rj, gj, _d in matched if rj == ri)
                    if str(r.get("tile")) == str(glist[gi]["tile"]):
                        pos.append(full)
                    continue
                # 未匹配到 GT 的行
                gd = P2.nearest_gt_dist(r["box"], glist)
                fs = float(full["face_score"])
                bd = full.get("bowl_dist_px")
                is_bare_on = bool(full.get("bare_gate_on"))
                if gd > 60.0:
                    n2_all.append(full)
                    if fs >= 0.6:
                        n2_high.append(full)
                if bd is not None and bd <= 52.0 and gd > 60.0:
                    if is_bare_on:
                        bowl_bare.append(full)
                    else:
                        bowl_nonbare.append(full)
                        if fs >= 0.6:
                            bowl_nonbare_hi.append(full)

    # 去重（同一行只来自一个快照，若相邻快照帧重复用 (cache,t,box) 去重）
    def dedup(lst):
        seen, out = set(), []
        for r in lst:
            k = (r["cache"], round(r["t"], 4), tuple(round(x, 1) for x in r["box"]))
            if k not in seen:
                seen.add(k)
                out.append(r)
        return out

    sets = {
        "pos": dedup(pos),
        "N2_出牌区未匹配(>60px)_全部": dedup(n2_all),
        "N2_高牌面分(face>=0.6)子集": dedup(n2_high),
        "内碗非裸碗门失效期(门失效盲区的内碗误检)": dedup(bowl_nonbare),
        "内碗非裸碗期_且高face(>=0.6)": dedup(bowl_nonbare_hi),
        "内碗裸碗门有效期(对照:BowlViewGate已能拦)": dedup(bowl_bare),
    }
    pos = sets["pos"]

    summary_sets = {}
    results = {}
    for name, neg in sets.items():
        if name == "pos" or not neg:
            summary_sets[name] = {"n": len(neg), "skipped": "空或 pos"}
            continue
        summary_sets[name] = {
            "n": neg["n"] if "n" in neg else len(neg),
            "face_mean": round(float(np.mean([r["face_score"] for r in neg])), 3),
            "face_q50_q90": [round(float(x), 3) for x in np.quantile([r["face_score"] for r in neg], [0.5, 0.9])],
            "conf_mean": round(float(np.mean([float(r.get("conf") or 0) for r in neg])), 3),
            "t_range": [round(min(r["t"] for r in neg), 1), round(max(r["t"] for r in neg), 1)],
            "pos_face_mean_ref": round(float(np.mean([r["face_score"] for r in pos])), 3),
        }
        # 时间块 CV（负样本少时用 3 折并标注）
        nf = 3 if len(neg) < 35 else 5
        f1_no = P2.group_kfold_eval(pos, neg, P2.crop_vector_f1, n_folds=nf)
        f1_crop = P2.group_kfold_eval(pos, neg, P2.crop_vector_f1, n_folds=nf, extra_train_neg=crops)
        f2_no = P2.group_kfold_eval(pos, neg, P2.crop_vector_f2, n_folds=nf)
        # 同帧成组 CV（若时间块折因时间偏态失败则作补充）
        fframe = P2.make_frame_stratified_folds(pos, neg, 5)
        f1_frame = P2.group_kfold_eval(pos, neg, P2.crop_vector_f1, folds=fframe)
        # 单特征 face_fraction 单独 AUC
        s_p = [r["face_score"] for r in pos]
        s_n = [r["face_score"] for r in neg]
        auc_face = P2.auc_score([1] * len(s_p) + [0] * len(s_n), s_p + s_n)
        results[name] = {
            "n_pos": len(pos), "n_neg": len(neg), "n_folds": nf,
            "face_score_单特征AUC": round(max(auc_face, 1 - auc_face), 4),
            "F1_不加15裁片_时间块CV": f1_no,
            "F1_加15裁片_时间块CV": f1_crop,
            "F2_不加15裁片_时间块CV": f2_no,
            "F1_同帧成组CV_上限参考": f1_frame,
        }

    out = {"set_summary": summary_sets, "eval": results}
    (HERE / "P2_hard_neg_separability.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("=== 各负样本集特征摘要 ===")
    print(json.dumps(summary_sets, ensure_ascii=False, indent=1))
    print("=== 可分性结果（核心指标） ===")
    for name, r in results.items():
        print(f"\n[{name}] pos={r['n_pos']} neg={r['n_neg']} folds={r['n_folds']} face单特征AUC={r['face_score_单特征AUC']}")
        for k in ("F1_不加15裁片_时间块CV", "F1_加15裁片_时间块CV", "F2_不加15裁片_时间块CV", "F1_同帧成组CV_上限参考"):
            v = r[k]
            print(f"  {k:24s}: AUC={v.get('auc_oof')} 95%保正拒负={v.get('neg_reject_at_pos95')} 跳过折={v.get('skipped_folds')} (n={v.get('n_pos_scored')}/{v.get('n_neg_scored')})")


def matched_idx(s):
    return s


if __name__ == "__main__":
    main()
