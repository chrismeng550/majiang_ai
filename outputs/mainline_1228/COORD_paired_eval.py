# -*- coding: utf-8 -*-
"""协调者统一离线 A/B 配对评测尺（纯函数，零模型/零视频/零 pkl I/O）。

解决本轮 P1/阶段 A 暴露的三个评测陷阱：
1. 快照分母不可比：不同帧率/不同调度下两臂命中 GT 快照数不同（例如 20 vs 39 个），
   直接比各自 `L.eval_frames` 的 P/R 会把「只在容易快照上出结果」误判成准确率提升。
   → `compare_arms` 只在两臂都各有帧落在 `|t - tg| <= tol_s` 内的 **共同 GT 快照集合** 上评分。
2. `L.filter_output_rows` 会剥光 `cls_tile`/`det_tile`/`table_track_id` 等字段（P2 踩过）：
   → `filter_rows_preserve_fields` 用完全相同的过滤谓词，但返回 `dict(r)` 保留全部字段。
3. `labels_v4` 存在同牌近重复标注（实测 ≤25px 内 16 对全部同牌、0 对不同牌；≤30px 内 17 对也全同牌）：
   → 主口径仍为原始 GT（与历史 `L.eval_frames` 完全可比），同时给出 `dedup_gt`（25px 连通簇合并）
     辅助口径，并给出 30px 紧匹配半径对照（暴露「邻位漂移框 45px 内撞对位置推高 pos_R」）。

注意：本模块不读取任何 pkl（更不会读取留出 cache_dyn_280_320.pkl）；GT 默认懒加载
`dead_ledger_eval_lib.gt_snapshots()`（labels_v4，40–100s 标注），单元测试通过 `gt_map` 显式注入合成 GT。
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Optional, Sequence

MATCH_PX_DEFAULT = 45.0
TOL_S_DEFAULT = 0.45
GT_DEDUP_CLUSTER_PX = 25.0

_GT_CACHE: Optional[dict[float, list[dict]]] = None


def load_gt_snapshots() -> dict[float, list[dict]]:
    """只读加载 labels_v4 的 GT 快照（进程内缓存）。不读取任何缓存 pkl。"""
    global _GT_CACHE
    if _GT_CACHE is None:
        import sys
        from pathlib import Path
        live = str(Path(__file__).resolve().parents[1] / "pkg_live")
        if live not in sys.path:
            sys.path.insert(0, live)
        import dead_ledger_eval_lib as L
        _GT_CACHE = L.gt_snapshots()
    return _GT_CACHE


def filter_rows_preserve_fields(
    rows: Sequence[Mapping[str, Any]],
    *,
    w: int = 1920,
    h: int = 1080,
) -> list[dict]:
    """与 `L.filter_output_rows` 逐行等价的过滤谓词，但保留原始行全部字段。"""
    from mahjong.table_regions import meld_zone_of_box

    out: list[dict] = []
    for r in rows or ():
        if not isinstance(r, Mapping):
            continue
        tname = str(r.get("tile") or "")
        b = r.get("box") or []
        if tname in ("", "?") or len(b) < 4:
            continue
        if meld_zone_of_box(b, w, h):
            continue
        d = dict(r)
        d["tile"] = tname
        d["box"] = [float(b[0]), float(b[1]), float(b[2]), float(b[3])]
        out.append(d)
    return out


def match_gt_one_to_one(
    clean_pred_rows: Sequence[Mapping[str, Any]],
    gt_list: Sequence[Mapping[str, Any]],
    match_px: float = MATCH_PX_DEFAULT,
) -> dict[str, Any]:
    """与 `L.eval_frames` 完全同顺序的贪心 1对1 匹配（按预测行顺序，各自取最近未用 GT，`d <= bd`）。

    返回计数及三类错误明细（用于统一错误案例抽取，保证 `sum` 与官方计数严格一致）。
    """
    used: set[int] = set()
    per_pred: list[dict] = []
    wrong_pairs: list[dict] = []
    unmatched_pred: list[dict] = []
    mp = 0
    correct = 0
    for idx, p in enumerate(clean_pred_rows):
        b = p["box"]
        px = (b[0] + b[2]) / 2.0
        py = (b[1] + b[3]) / 2.0
        bj, bd = None, float(match_px)
        for j, g in enumerate(gt_list):
            if j in used:
                continue
            d = math.hypot(px - float(g["cx"]), py - float(g["cy"]))
            if d <= bd:
                bj, bd = j, d
        if bj is None:
            unmatched_pred.append({"pred_index": idx, "row": dict(p), "center": (px, py)})
            continue
        used.add(bj)
        mp += 1
        gt_tile = str(gt_list[bj]["tile"])
        ok = (str(p["tile"]) == gt_tile)
        info = {
            "pred_index": idx,
            "gt_index": bj,
            "pred_tile": str(p["tile"]),
            "gt_tile": gt_tile,
            "dist_px": round(bd, 2),
            "center": (round(px, 1), round(py, 1)),
            "gt_center": (round(float(gt_list[bj]["cx"]), 1), round(float(gt_list[bj]["cy"]), 1)),
            "correct": ok,
            "row": dict(p),
        }
        per_pred.append(info)
        if ok:
            correct += 1
        else:
            wrong_pairs.append(info)
    unmatched_gt = [
        {"gt_index": j, "tile": str(g["tile"]), "center": (float(g["cx"]), float(g["cy"]))}
        for j, g in enumerate(gt_list) if j not in used
    ]
    return {
        "n_gt": len(gt_list),
        "n_pred": len(clean_pred_rows),
        "pos_matched": mp,
        "correct": correct,
        "wrong_pairs": wrong_pairs,
        "unmatched_pred": unmatched_pred,
        "unmatched_gt": unmatched_gt,
        "per_pred": per_pred,
    }


def _churn(cleaned: list[tuple[float, list[dict]]], match_px: float) -> dict:
    """与 `L.eval_frames` 第 2 段相邻帧闪烁计算逐行一致。"""
    prev = None
    trans = rem = ren = inv_tot = inv_tr = 0
    for _, rows in cleaned:
        cur = [((r["box"][0] + r["box"][2]) / 2.0, (r["box"][1] + r["box"][3]) / 2.0, r["tile"]) for r in rows]
        if prev is not None:
            trans += 1
            used: set[int] = set()
            pairs = []
            for i, (px, py, _pt) in enumerate(prev):
                best, bd = None, match_px
                for j, (cx, cy, _ct) in enumerate(cur):
                    if j in used:
                        continue
                    d = math.hypot(px - cx, py - cy)
                    if d <= bd:
                        bd, best = d, j
                if best is None:
                    rem += 1
                else:
                    used.add(best)
                    pairs.append((i, best))
                    if prev[i][2] != cur[best][2]:
                        ren += 1
            now_seq = [b for _, b in sorted(pairs)]
            iv = sum(1 for a in range(len(now_seq)) for b in range(a + 1, len(now_seq)) if now_seq[a] > now_seq[b])
            inv_tot += iv
            if iv > 0:
                inv_tr += 1
        prev = cur
    return {
        "transitions": trans,
        "removed_events": rem,
        "renamed_at_pos_events": ren,
        "order_inversions": inv_tot,
        "order_inv_transitions": inv_tr,
        "removed_per_100_transitions": round(rem * 100.0 / max(1, trans), 1),
    }


def eval_on_gt_subset(
    frames: Sequence[tuple[float, Sequence[Mapping[str, Any]]]],
    gt_map: Mapping[float, Sequence[Mapping[str, Any]]],
    selected_tg: Optional[Iterable[float]] = None,
    *,
    seg: tuple[float, float] = (40.0, 100.0),
    tol_s: float = TOL_S_DEFAULT,
    match_px: float = MATCH_PX_DEFAULT,
    w: int = 1920,
    h: int = 1080,
) -> dict:
    """在给定 GT 快照集合（None=seg±tol_s 全部）上按官方公式评分。

    若 `selected_tg` 非 None，则只评这些 tg（用 frames 中距 tg 最近的帧，且仍需 |ft-tg|<=tol_s），
    保证不同分母的子集口径也能严格配对。
    """
    cleaned = [(float(t), filter_rows_preserve_fields(rows, w=w, h=h)) for t, rows in frames]
    cleaned.sort(key=lambda x: x[0])
    if selected_tg is None:
        tgs = sorted(tg for tg in gt_map if seg[0] - tol_s <= tg <= seg[1] + tol_s)
    else:
        tgs = sorted(float(x) for x in selected_tg)

    gt_n = pred_n = mp = correct = matched_times = 0
    per_snapshot = []
    all_wrong: list[dict] = []
    all_fn: list[dict] = []
    all_fp: list[dict] = []
    for tg in tgs:
        if tg not in gt_map or not cleaned:
            continue
        ft, rr = min(cleaned, key=lambda x: abs(x[0] - tg))
        if abs(ft - tg) > tol_s:
            continue
        res = match_gt_one_to_one(rr, gt_map[tg], match_px)
        matched_times += 1
        gt_n += res["n_gt"]
        pred_n += res["n_pred"]
        mp += res["pos_matched"]
        correct += res["correct"]
        per_snapshot.append({
            "tg": round(tg, 3), "ft": round(ft, 3), "gt": res["n_gt"], "pred": res["n_pred"],
            "pos_matched": res["pos_matched"], "correct": res["correct"],
        })
        for wp in res["wrong_pairs"]:
            all_wrong.append({"tg": float(tg), "ft": float(ft), **wp})
        for fg in res["unmatched_gt"]:
            all_fn.append({"tg": float(tg), "ft": float(ft), **fg})
        for fp in res["unmatched_pred"]:
            all_fp.append({"tg": float(tg), "ft": float(ft), **fp})

    return {
        "snap_times": matched_times,
        "gt_rows": gt_n,
        "pred_rows": pred_n,
        "pos_matched": mp,
        "correct": correct,
        "precision": round(correct / max(1, pred_n), 4),
        "recall": round(correct / max(1, gt_n), 4),
        "pos_recall": round(mp / max(1, gt_n), 4),
        "top1": round(correct / max(1, mp), 4),
        "churn": _churn(cleaned, MATCH_PX_DEFAULT),
        "per_snapshot": per_snapshot,
        "errors": {"wrong": all_wrong, "fn": all_fn, "fp": all_fp},
    }


def dedup_gt_map(
    gt_map: Mapping[float, Sequence[Mapping[str, Any]]],
    *,
    cluster_px: float = GT_DEDUP_CLUSTER_PX,
) -> tuple[dict[float, list[dict]], dict]:
    """将每个 GT 快照内中心距 <= cluster_px 的点并成连通簇（同牌近重复标注去重）。

    合并后代表点取簇内 cx/cy 均值，牌名取簇内众数；同时统计混牌簇（若存在混牌簇原样保留不合并，防误伤相邻牌）。
    """
    out: dict[float, list[dict]] = {}
    n_clusters_merged = 0
    n_points_before = 0
    n_points_after = 0
    mixed_clusters_kept = 0
    for tg, gl in gt_map.items():
        n = len(gl)
        n_points_before += n
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(n):
            for j in range(i + 1, n):
                if math.hypot(float(gl[i]["cx"]) - float(gl[j]["cx"]), float(gl[i]["cy"]) - float(gl[j]["cy"])) <= cluster_px:
                    pi, pj = find(i), find(j)
                    if pi != pj:
                        parent[pi] = pj
        groups: dict[int, list[int]] = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(i)
        row_out: list[dict] = []
        for members in groups.values():
            tiles = {str(gl[m]["tile"]) for m in members}
            if len(tiles) > 1:
                # 保险：跨牌名簇绝不合并，逐点保留
                mixed_clusters_kept += 1
                for m in members:
                    row_out.append(dict(gl[m]))
                continue
            if len(members) > 1:
                n_clusters_merged += 1
            cx = sum(float(gl[m]["cx"]) for m in members) / len(members)
            cy = sum(float(gl[m]["cy"]) for m in members) / len(members)
            item = dict(gl[members[0]])
            item["cx"] = cx
            item["cy"] = cy
            item["tile"] = str(gl[members[0]]["tile"])
            item["cluster_size"] = len(members)
            row_out.append(item)
        out[float(tg)] = row_out
        n_points_after += len(row_out)
    return out, {
        "cluster_px": cluster_px,
        "gt_points_before": n_points_before,
        "gt_points_after": n_points_after,
        "merged_multi_point_clusters": n_clusters_merged,
        "mixed_tile_clusters_kept_separate": mixed_clusters_kept,
    }


def common_gt_times(
    frames_a: Sequence[tuple[float, Any]],
    frames_b: Sequence[tuple[float, Any]],
    gt_map: Mapping[float, Sequence[Mapping[str, Any]]],
    *,
    seg: tuple[float, float] = (40.0, 100.0),
    tol_s: float = TOL_S_DEFAULT,
) -> list[float]:
    """返回两臂都各自存在 |ft - tg| <= tol_s 帧的 GT 快照时刻（保证 A/B 分母严格一致）。"""
    ta = sorted(float(x[0]) for x in frames_a)
    tb = sorted(float(x[0]) for x in frames_b)
    out: list[float] = []
    for tg in sorted(gt_map):
        if not (seg[0] - tol_s <= tg <= seg[1] + tol_s):
            continue
        ok_a = bool(ta) and min(abs(x - tg) for x in ta) <= tol_s
        ok_b = bool(tb) and min(abs(x - tg) for x in tb) <= tol_s
        if ok_a and ok_b:
            out.append(float(tg))
    return out


def _pack_metrics(m: Mapping[str, Any]) -> dict:
    return {k: m[k] for k in ("P", "R", "Top1", "pos_R", "correct", "pos_matched", "pred_rows", "gt_rows", "snaps")}


def _to_named(m: Mapping[str, Any]) -> dict:
    return {
        "P": m["precision"], "R": m["recall"], "Top1": m["top1"], "pos_R": m["pos_recall"],
        "correct": m["correct"], "pos_matched": m["pos_matched"], "pred_rows": m["pred_rows"],
        "gt_rows": m["gt_rows"], "snaps": m["snap_times"],
    }


def _diff_rows(cand: Mapping[str, Any], base: Mapping[str, Any]) -> dict:
    return {
        "dP_pp": round((cand["P"] - base["P"]) * 100.0, 2),
        "dR_pp": round((cand["R"] - base["R"]) * 100.0, 2),
        "dTop1_pp": round((cand["Top1"] - base["Top1"]) * 100.0, 2),
        "dPosR_pp": round((cand["pos_R"] - base["pos_R"]) * 100.0, 2),
        "dcorrect": cand["correct"] - base["correct"],
        "dpred": cand["pred_rows"] - base["pred_rows"],
        "dgt": cand["gt_rows"] - base["gt_rows"],
    }


def compare_arms(
    base_frames: Sequence[tuple[float, Sequence[Mapping[str, Any]]]],
    cand_frames: Sequence[tuple[float, Sequence[Mapping[str, Any]]]],
    *,
    gt_map: Optional[Mapping[float, Sequence[Mapping[str, Any]]]] = None,
    seg: tuple[float, float] = (40.0, 100.0),
    tol_s: float = TOL_S_DEFAULT,
    cluster_px: float = GT_DEDUP_CLUSTER_PX,
    match_pxs: Sequence[float] = (45.0, 30.0),
) -> dict:
    """同一输入序列下基线臂 vs 候选臂的严格配对对比（主判读口径）。

    主判读推荐看：`paired.dedup_gt.m45`（共同快照 + 25px 同牌重标去重 + 45px 官方半径），
    同时必须确认 `paired.raw_gt.m45`（原始 GT）不退、并用 `m30` 检查是否靠邻位漂移虚增位置。
    """
    gm = dict(gt_map) if gt_map is not None else load_gt_snapshots()
    gm_dedup, dedup_info = dedup_gt_map(gm, cluster_px=cluster_px)
    ctg = common_gt_times(base_frames, cand_frames, gm, seg=seg, tol_s=tol_s)

    out: dict[str, Any] = {
        "seg": list(seg), "tol_s": tol_s, "n_common_snaps": len(ctg), "common_tg": ctg,
        "gt_dedup_audit": dedup_info,
        "paired": {},
        "unpaired_reference_only": {},
    }
    for gt_mode, gmap in (("raw_gt", gm), ("dedup_gt", gm_dedup)):
        out["paired"][gt_mode] = {}
        for mpx in match_pxs:
            mk = f"m{int(mpx)}" if float(mpx).is_integer() else f"m{mpx}"
            b = _to_named(eval_on_gt_subset(base_frames, gmap, ctg, seg=seg, tol_s=tol_s, match_px=mpx))
            c = _to_named(eval_on_gt_subset(cand_frames, gmap, ctg, seg=seg, tol_s=tol_s, match_px=mpx))
            out["paired"][gt_mode][mk] = {"baseline": b, "candidate": c, "delta": _diff_rows(c, b)}

    # 官方全量快照参考（不参与判决，仅便于和历史报告数字对照）
    for label, frames in (("baseline", base_frames), ("candidate", cand_frames)):
        row = {}
        for mpx in match_pxs:
            mk = f"m{int(mpx)}" if float(mpx).is_integer() else f"m{mpx}"
            row[mk] = _to_named(eval_on_gt_subset(frames, gm, None, seg=seg, tol_s=tol_s, match_px=mpx))
        out["unpaired_reference_only"][label] = row
    return out
