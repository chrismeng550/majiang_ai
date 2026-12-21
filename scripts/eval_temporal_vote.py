#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨帧牌名投票的评测：用已有的 5 帧偏移 dump 复算「单帧生产口径」与「跨帧投票口径」的 Top1。

数据（只读）：
  outputs/eval_bench/labels.jsonl                               294 条标注 / 59 帧
  outputs/eval_bench/dump/labeled_off-500_-250_0_250_500.jsonl 59 帧 × 5 偏移（-500/-250/0/250/500 ms）
  outputs/eval_bench/dump/labeled_off-500_-250_0_250_500.meta.json  cls_tiles 34 类顺序
  outputs/eval_bench/score.py                                   配对/评分口径（仅内存 import）

口径说明：
  * 每帧桌面牌牌名按生产判定（debug=False）重演 `vision_auto._refine_table_rows`：
    trusted(det_conf>=0.65) 只在四方向一致且 conf>=0.80 时改判；否则 3 方向一致>=0.30 或 2 方向一致>=0.55 采纳分类票。
    （dump 是 debug=True 口径，trusted 行保留检测标签；生产是 debug=False，两者差 2 条左右，故这里重演生产口径。）
  * 手牌行直接用 dump 的 hand tile（手牌流程 debug 不改变结果）。
  * V0 单帧 = offset=0 的生产口径预测（与昨天 167/294=56.8% 的 preds_baseline 同口径，行集来自当前 dump）。
  * 接入后（生产模拟）：
      - 桌面牌：TableMemory 票数规则（原始单帧票，conf 加权）在 5 个偏移上累计；
        锁定条件与在线一致：hits >= lock_min_hits(3)、total >= lock_votes(1.5)、
        (share >= lock_share(0.70) 或 hits >= lock_fallback_hits(4))；未锁定时显示最高票。
      - 手牌：TileVoter（window_s=1.1、match_px=45）在 5 帧上累计多数票，取结算票数（slot majority）。
  * 另给出 TileVoter 全量（桌面+手牌）5 帧 / 3 帧 {0,+250,+500} 的对照，以及 lock_min_hits=2 的对照。

输出（只写 outputs/temporal_vote/）：
  report.md / summary.csv / preds_v0.jsonl / preds_final.jsonl / changes.csv
  （脚本自身在 scripts/ 下；sys.dont_write_bytecode=True 避免在 outputs/eval_bench 留 __pycache__）

运行：
  .venv/Scripts/python.exe -X utf8 scripts/eval_temporal_vote.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "outputs" / "eval_bench"
DUMP_DIR = EVAL_DIR / "dump"
OUT_DIR = ROOT / "outputs" / "temporal_vote"
OFFSETS = [-500, -250, 0, 250, 500]
LABEL_FIELDS = ["frame", "t_ms", "tile", "cx", "cy", "pts", "zone", "occluded", "orient"]

sys.dont_write_bytecode = True
sys.path.insert(0, str(EVAL_DIR))
import score as score_mod  # noqa: E402
sys.path.insert(0, str(ROOT))
from mahjong.tile_vote import TileVoter  # noqa: E402
from mahjong.label_calibration import remap_trusted_det as _remap_trusted_det  # noqa: E402


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prod_table_tile(row: Dict[str, Any], tiles: Sequence[str]) -> tuple[str, float]:
    """复现生产 debug=False 的桌面牌牌名判定（vision_auto._refine_table_rows）。"""
    rp = np.asarray(row.get("rot_probs") or [], dtype=np.float64)
    if rp.shape != (4, 34):
        return str(row.get("tile") or row.get("det_tile") or ""), 0.0
    preds = [(tiles[int(np.argmax(p))], float(np.max(p))) for p in rp]
    counts = Counter(t for t, _ in preds)
    top_tile, votes = counts.most_common(1)[0]
    best_conf = max(c for t, c in preds if t == top_tile)
    det_tile = str(row.get("det_tile") or "")
    det_conf = float(row.get("det_conf") if row.get("det_conf") is not None else (row.get("conf") or 0.0))
    trusted = det_conf >= 0.65
    if trusted:
        accept = votes >= 4 and best_conf >= 0.80
        if accept:
            return top_tile, best_conf
        # 可信检测标签保留时的定向混淆校正（与生产 _refine_table_rows 一致）
        return _remap_trusted_det(det_tile, det_conf, top_tile, votes, best_conf)
    accept = (votes >= 3 and best_conf >= 0.30) or (votes >= 2 and best_conf >= 0.55)
    return (top_tile, best_conf) if accept else (det_tile, det_conf)


def build_offset_preds(lines: Sequence[Dict[str, Any]], tiles: Sequence[str]) -> List[Dict[str, Any]]:
    """把一帧 dump 行转成 score.py 口径的 preds（桌面=生产口径，手牌=hand tile）。"""
    out: List[Dict[str, Any]] = []
    for fr in lines:
        frame = fr["frame"]
        t_ms = fr.get("t_ms")
        for r in fr.get("table") or []:
            b = r["box"]
            tile, conf = prod_table_tile(r, tiles)
            out.append({
                "frame": frame, "t_ms": t_ms, "method": "table", "tile_pred": tile,
                "score": round(float(conf), 4),
                "cx": (b[0] + b[2]) / 2.0, "cy": (b[1] + b[3]) / 2.0, "box": list(b),
            })
        for r in fr.get("hand") or []:
            b = r["box"]
            out.append({
                "frame": frame, "t_ms": t_ms, "method": "hand", "tile_pred": str(r.get("tile") or ""),
                "score": round(float(r.get("conf") or 0.0), 4),
                "cx": (b[0] + b[2]) / 2.0, "cy": (b[1] + b[3]) / 2.0, "box": list(b),
            })
    return out


def make_label_pred(label: Dict[str, Any], tile: str, method: str) -> Dict[str, Any]:
    row = {k: label.get(k) for k in LABEL_FIELDS}
    row.update({"tile_pred": tile, "score": 0.0, "method": method})
    return row


def md_table(headers: Sequence[Any], rows: Sequence[Sequence[Any]]) -> List[str]:
    out = ["| " + " | ".join(str(h) for h in headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return out


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="跨帧牌名投票 Top1 评测（只读 dump，写 out-dir）")
    ap.add_argument("--dump", type=Path, default=DUMP_DIR / "labeled_off-500_-250_0_250_500.jsonl",
                    help="5 偏移 dump jsonl；meta 为同名 .meta.json")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="输出目录（默认 outputs/temporal_vote）")
    args = ap.parse_args(argv)
    dump_path: Path = args.dump
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = read_jsonl(EVAL_DIR / "labels.jsonl")
    meta = json.loads(dump_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    tiles: List[str] = list(meta["cls_tiles"])
    lines = read_jsonl(dump_path)

    by_frame: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for ln in lines:
        by_frame.setdefault(ln["frame"], {})[int(ln["offset_ms"])] = ln

    preds_by_off = {
        off: build_offset_preds([fr[off] for fr in by_frame.values() if off in fr], tiles)
        for off in OFFSETS
    }
    match = {
        off: {i: (j, d) for i, j, d in score_mod.match_labels_preds(labels, preds_by_off[off])[0]}
        for off in OFFSETS
    }
    anchors = sorted(match[0].keys())   # 与 V0 相同的 245 条配对位置

    def v0_pred(i: int) -> str:
        return str(preds_by_off[0][match[0][i][0]]["tile_pred"])

    # ---- 1) V0 单帧（生产口径）----
    preds_v0 = [make_label_pred(labels[i], v0_pred(i), "V0_single_frame") for i in anchors]
    res_v0 = score_mod.score(labels, preds_v0)

    # ---- 2) 接入后（生产模拟）：桌面 TableMemory 票数规则 + 手牌 TileVoter ----
    def table_vote_sim(i: int, lock_min_hits: int = 3, lock_share: float = 0.70,
                       lock_votes: float = 1.5, fallback: int = 4) -> str:
        votes: Counter[str] = Counter()
        total = 0.0
        hits = 0
        label: str | None = None
        for off in OFFSETS:
            if i not in match[off]:
                continue
            p = preds_by_off[off][match[off][i][0]]
            tile = str(p["tile_pred"])
            w = max(float(p.get("score") or 0.0), 0.05)
            hits += 1
            if label is None:
                votes[tile] += w
                total += w
                if hits >= lock_min_hits and total >= lock_votes and votes:
                    top, cnt = votes.most_common(1)[0]
                    if cnt / total >= lock_share or hits >= fallback:
                        label = top
        if label is not None:
            return label
        return votes.most_common(1)[0][0] if votes else v0_pred(i)

    # 手牌：TileVoter 在 5 帧上结算多数票（按标注中心匹配 slot）
    hand_voted: Dict[int, str] = {}
    for frame, offs in by_frame.items():
        voter = TileVoter(window_s=1.1, match_px=45.0, min_obs=2)
        anchor_rows: List[tuple[Dict[str, Any], int | None]] = []
        for off in OFFSETS:
            if off not in offs:
                continue
            ln = offs[off]
            t = ln["t_ms"] / 1000.0
            hr = [{"box": list(r["box"]), "tile": str(r.get("tile") or ""), "conf": float(r.get("conf") or 0.0)}
                  for r in ln.get("hand") or []]
            ids = voter.vote(t, hr)
            if off == 0:
                anchor_rows = list(zip(hr, ids))
        # 该帧的手牌标注 → 最近的 anchor 行 slot
        for i, L in enumerate(labels):
            if L["frame"] != frame or L.get("zone") != "我手牌":
                continue
            cx, cy = float(L["cx"]), float(L["cy"])
            best = None
            best_d = 45.0
            for row, sid in anchor_rows:
                b = row["box"]
                d = ((b[0] + b[2]) / 2.0 - cx) ** 2 + ((b[1] + b[3]) / 2.0 - cy) ** 2
                if d <= best_d * best_d:
                    best = (row, sid)
                    best_d = d ** 0.5
            if best is not None:
                row, sid = best
                hand_voted[i] = voter.slot_tile(sid, row["tile"])

    def final_pred(i: int, lock_min_hits: int = 3) -> str:
        if preds_by_off[0][match[0][i][0]]["method"] == "hand":
            return hand_voted.get(i, v0_pred(i))
        return table_vote_sim(i, lock_min_hits=lock_min_hits)

    preds_final = [make_label_pred(labels[i], final_pred(i), "V3b_prod_sim") for i in anchors]
    res_final = score_mod.score(labels, preds_final)
    preds_final_l2 = [make_label_pred(labels[i], final_pred(i, lock_min_hits=2), "V3b_prod_sim_l2") for i in anchors]
    res_final_l2 = score_mod.score(labels, preds_final_l2)

    # ---- 3) 对照：TileVoter 全量（桌面+手牌）----
    def voter_all(offsets: Sequence[int]) -> List[Dict[str, Any]]:
        preds: List[Dict[str, Any]] = []
        for frame, offs in by_frame.items():
            tv = TileVoter(window_s=1.1, match_px=45.0, min_obs=2)
            hv = TileVoter(window_s=1.1, match_px=45.0, min_obs=2)
            anchor_rows: List[tuple[str, Dict[str, Any], int | None]] = []
            for off in offsets:
                if off not in offs:
                    continue
                ln = offs[off]
                t = ln["t_ms"] / 1000.0
                tr = [{"box": list(r["box"]), "tile": prod_table_tile(r, tiles)[0],
                       "conf": float(prod_table_tile(r, tiles)[1])} for r in ln.get("table") or []]
                hr = [{"box": list(r["box"]), "tile": str(r.get("tile") or ""),
                       "conf": float(r.get("conf") or 0.0)} for r in ln.get("hand") or []]
                it = tv.vote(t, tr)
                ih = hv.vote(t, hr)
                if off == 0:
                    anchor_rows = [("table", r, sid) for r, sid in zip(tr, it)] + \
                                  [("hand", r, sid) for r, sid in zip(hr, ih)]
            for kind, row, sid in anchor_rows:
                b = row["box"]
                voter = tv if kind == "table" else hv
                tile = voter.slot_tile(sid, row["tile"])
                preds.append({"frame": frame, "tile_pred": tile, "score": 0.0,
                              "cx": (b[0] + b[2]) / 2.0, "cy": (b[1] + b[3]) / 2.0, "method": "tile_voter"})
        return preds

    res_voter5 = score_mod.score(labels, voter_all(OFFSETS))
    res_voter3 = score_mod.score(labels, voter_all([0, 250, 500]))

    # ---- 4) 输出 ----
    def srow(name: str, res: Dict[str, Any], note: str) -> Dict[str, Any]:
        s = res["summary"]
        return {
            "strategy": name, "correct": s["correct"], "known": s["known_labels"],
            "top1_pct": round(s["top1"] * 100, 1),
            "delta_vs_v0_pp": round((s["top1"] - res_v0["summary"]["top1"]) * 100, 1),
            "delta_vs_baseline_56.8_pp": round(s["top1"] * 100 - 56.8, 1),
            "matched": s["matched"], "missed": s["missed"], "note": note,
        }

    summary = [
        srow("V0 单帧(生产口径,offset=0)", res_v0, "当前生产单帧输出（等价 preds_baseline 口径）"),
        srow("接入后：桌面记忆票数(lock_min_hits=3)+手牌TileVoter", res_final, "生产模拟（在线设置）"),
        srow("对照：同上但 lock_min_hits=2", res_final_l2, "旧锁定门槛（2 帧锁定）"),
        srow("对照：TileVoter 全量 5 帧 ±0.5s", res_voter5, "桌面+手牌都用 TileVoter 结算多数票"),
        srow("对照：TileVoter 全量 3 帧 {0,+250,+500}", res_voter3, "在线密集采样窗口（新牌出现后 +0.3/+0.6s）"),
    ]
    write_csv(out_dir / "summary.csv", summary, [
        "strategy", "correct", "known", "top1_pct", "delta_vs_v0_pp", "delta_vs_baseline_56.8_pp",
        "matched", "missed", "note",
    ])
    with (out_dir / "preds_v0.jsonl").open("w", encoding="utf-8") as fh:
        for r in preds_v0:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "preds_final.jsonl").open("w", encoding="utf-8") as fh:
        for r in preds_final:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 变对/变错明细
    changes: List[Dict[str, Any]] = []
    gain = loss = 0
    for i in anchors:
        L = labels[i]
        a, b = v0_pred(i), final_pred(i)
        if a == b:
            continue
        t = str(L.get("tile") or "")
        kind = "gain" if (a != t and b == t) else ("loss" if (a == t and b != t) else "change_wrong")
        gain += kind == "gain"
        loss += kind == "loss"
        changes.append({
            "frame": L["frame"], "t_ms": L.get("t_ms"), "tile": t, "orient": L.get("orient"),
            "occluded": L.get("occluded"), "zone": L.get("zone"),
            "source": preds_by_off[0][match[0][i][0]]["method"], "V0": a, "final": b, "kind": kind,
        })
    write_csv(out_dir / "changes.csv", changes, [
        "frame", "t_ms", "tile", "orient", "occluded", "zone", "source", "V0", "final", "kind",
    ])

    # ---- 5) report.md ----
    lines_out: List[str] = []
    lines_out.append("# 跨帧牌名投票评测（Top1）")
    lines_out.append("")
    try:
        dump_disp = str(dump_path.resolve().relative_to(ROOT))
    except Exception:
        dump_disp = str(dump_path)
    try:
        out_disp = str(out_dir.resolve().relative_to(ROOT))
    except Exception:
        out_disp = str(out_dir)
    v0_s = res_v0["summary"]
    v0_pct = v0_s["top1"] * 100
    lines_out.append(f"- 数据：`outputs/eval_bench/labels.jsonl`（294 条 / 59 帧）+ `{dump_disp}`（{len(by_frame)} 帧 × 5 偏移）")
    lines_out.append(f"- 评分：`outputs/eval_bench/score.py` 口径（同帧 45px 最近邻；分母 294 条已知真值；锚点=offset 0 能配对的 {len(anchors)} 条，matched={v0_s['matched']} / missed={v0_s['missed']}）")
    lines_out.append(f"- 复算：`.venv/Scripts/python.exe -X utf8 scripts/eval_temporal_vote.py --dump {dump_disp} --out-dir {out_disp}`（只读 dump，只写 out-dir）")
    lines_out.append("- 昨天基线：`preds_baseline_labeled.jsonl` 167/294 = **56.8%**")
    lines_out.append("")
    lines_out.append("## 各口径 Top1")
    lines_out.append("")
    lines_out.append(f"| 口径 | 正确/294 | Top1 | 相对 V0({v0_pct:.1f}%) | 相对昨天 56.8% | 说明 |")
    lines_out.append("|---|---:|---:|---:|---:|---|")
    for r in summary:
        lines_out.append(f"| {r['strategy']} | {r['correct']}/294 | {r['top1_pct']:.1f}% | {r['delta_vs_v0_pp']:+.1f} pp | "
                         f"{r['delta_vs_baseline_56.8_pp']:+.1f} pp | {r['note']} |")
    lines_out.append("")
    lines_out.append("来源：`summary.csv`、`preds_v0.jsonl`、`preds_final.jsonl`、`changes.csv`。")
    lines_out.append("")
    s_final = res_final["summary"]
    lines_out.append(f"**结论**：接入跨帧牌名投票后，生产口径 Top1 = **{s_final['correct']}/294 = {s_final['top1'] * 100:.1f}%**，"
                     f"相对当前单帧（{v0_s['correct']}/294={v0_pct:.1f}%）**+{s_final['correct'] - v0_s['correct']} 条**，"
                     f"相对昨天 56.8% 基线 **+{s_final['correct'] - 167} 条 / +{s_final['top1'] * 100 - 56.8:.1f} pp**；"
                     f"变对 {gain} 条、变错 {loss} 条（明细 `changes.csv`）。")
    lines_out.append("")
    lines_out.append("## 分层（接入后 vs 单帧）")
    lines_out.append("")
    lines_out.append("| 分层 | V0 单帧 | 接入后 | 变化 |")
    lines_out.append("|---|---:|---:|---:|")
    for kind in ("orient", "occluded"):
        keys = sorted(set(res_v0["strata"][kind]) | set(res_final["strata"][kind]))
        for k in keys:
            a = res_v0["strata"][kind].get(k, {"labels": 0, "correct": 0})
            b = res_final["strata"][kind].get(k, {"labels": 0, "correct": 0})
            if not a["labels"] and not b["labels"]:
                continue
            ra = a["correct"] / a["labels"] * 100 if a["labels"] else 0.0
            rb = b["correct"] / b["labels"] * 100 if b["labels"] else 0.0
            lines_out.append(f"| {kind}={k} | {a['correct']}/{a['labels']} ({ra:.1f}%) | "
                             f"{b['correct']}/{b['labels']} ({rb:.1f}%) | {rb - ra:+.1f} pp |")
    lines_out.append("")
    lines_out.append("## 混淆对 Top5（接入后）")
    lines_out.append("")
    for (a, b), n in res_final["confusion"].most_common(5):
        lines_out.append(f"- {a} → {b}: {n}")
    lines_out.append("")
    lines_out.append("## 实现说明（生产接入点）")
    lines_out.append("")
    lines_out.append("- `mahjong/tile_vote.py::TileVoter`：跨帧牌名多数投票器（按位置 slot 累计，窗口 `window_s=1.1` 秒、`match_px=45px`、"
                     "平票取 conf 总和更高者、票数不足 2 票直通；同帧相邻两行不合并 slot）。")
    lines_out.append("- `mahjong/live_server.py::_run`：每帧在 `hand_stab` / `hand_lock` 之前对 `res[\"hand\"]` 调 `TileVoter.vote(t, rows)`，"
                     "并同步 `res[\"hand_tiles\"]`；跳转/回放切回实时（`jumped` / `resume_reset`）时 `tile_voter.reset()`。")
    lines_out.append("- `mahjong/table_memory.py`：新增 `lock_min_hits` 参数（默认 2 保持旧行为；`live_server._ensure_table_memory` 传 3）——"
                     "桌面牌牌名锁定至少看 3 帧的跨帧票数，不再被最早两帧的误判定死；未锁定时显示最高票。")
    lines_out.append("- 为什么桌面牌不用 TileVoter：桌面牌本来就有牌桌记忆的 `votes`（conf 加权跨帧票数），只要把锁定门槛从 2 帧提到 3 帧，"
                     "锁定结果就是跨帧多数票；TileVoter 用在手牌（手牌逐帧独立识别、没有票数累计）。")
    lines_out.append("")
    lines_out.append("## 局限")
    lines_out.append("")
    v3s = res_voter3["summary"]
    lines_out.append("- 5 个偏移（±0.5s，间隔 0.25s）是离线评测窗口，在线实际帧间隔取决于播放速度（约 1 帧/秒 + 新牌出现后 +0.3/+0.6s 密集补帧）；"
                     f"3 帧窗口 {{0,+250,+500}} 的 TileVoter 对照为 {v3s['correct']}/294={v3s['top1'] * 100:.1f}%，说明密集补帧下同样有效。")
    lines_out.append("- 桌面牌票数模拟按标注的 45px 配对取各偏移观测；生产里牌桌记忆按轨迹匹配（位置漂移 ≤ gate 0.45 张牌），两者可能有少量差异。")
    lines_out.append("- 未改变识别模型本身；西风→南风 等类偏置仍在（见 `outputs/pkg_orient_occ/report.md`）。")
    lines_out.append("")
    (out_dir / "report.md").write_text("\n".join(lines_out), encoding="utf-8")

    for r in summary:
        print(f"{r['strategy']:52s} {r['correct']}/294 = {r['top1_pct']:.1f}%  (ΔV0 {r['delta_vs_v0_pp']:+.1f}pp, Δ56.8 {r['delta_vs_baseline_56.8_pp']:+.1f}pp)")
    print(f"changes: gain {gain}, loss {loss}")
    print("report:", out_dir / "report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
