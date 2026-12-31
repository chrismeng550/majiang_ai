# -*- coding: utf-8 -*-
"""origin 真机新数据分析骨架（GEMMA 1500 轮设计轮产物，禁接线）。

用途：真机轮采到带 origin_side/origin_ambiguous/origin_samples/origin_votes 的 diagnostics 后，
对本目录/指定目录下最新 diag_*.jsonl 直接跑，产出四张表：
  1) right 分布：side × player 交叉表（right 恒 0 修复的验收表）
  2) ambiguous 通道健康：origin_ambiguous=True 行的 zone/side 覆盖（H3 裁决依据）
  3) votes 分布：second/total、熵（真歧义定义 V1/V2/V3 选型依据）
  4) 先验票占比：bottom 大臂票 vs right 票（R-A 方案 nx=0.62 阈值回归依据）

容错纪律：对未知字段 .get() 链 + 类型守卫；旧格式会话（无 origin_* 字段）自动跳过并计数；
字段缺失计 missing_* 不报错。只读，不写任何数据文件；不碰 corrections.db。

用法：
  python origin_new_data_analyze.py [diag_dir_or_glob ...]
  缺省扫描 data/diagnostics/diag_*.jsonl（按修改时间取最新 10 个）。
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Iterable

DEFAULT_GLOB = os.path.join("data", "diagnostics", "diag_*.jsonl")
MAX_FILES = 10

PLAYERS = ("我", "下家", "对家", "上家")
SIDES = ("bottom", "right", "top", "left")


def _as_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _as_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes")
    return bool(v)


def _row_has_new_origin_fields(row: dict) -> bool:
    """旧格式（无 origin_side 等补采字段）判定：四字段全缺 = 旧会话，跳过。"""
    return any(k in row for k in ("origin_side", "origin_ambiguous", "origin_samples", "origin_votes"))


def iter_target_rows(path: str) -> Iterable[dict]:
    """逐行产出 diag target 行；解析失败的行计入 stats['bad_lines'] 后跳过。"""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                yield {"__bad__": True}
                continue
            # 兼容三种落盘形态：裸行 / {"targets": [...]} / {"rows": [...]}
            if isinstance(obj, dict) and isinstance(obj.get("targets"), list):
                for r in obj["targets"]:
                    if isinstance(r, dict):
                        yield r
            elif isinstance(obj, dict) and isinstance(obj.get("rows"), list):
                for r in obj["rows"]:
                    if isinstance(r, dict):
                        yield r
            elif isinstance(obj, dict):
                yield obj


def collect(files: list[str]) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "files": len(files),
        "bad_lines": 0,
        "rows_total": 0,
        "rows_old_format": 0,          # 无 origin_* 补采字段的行（旧会话）
        "rows_with_origin": 0,         # origin_zone 非空
        "missing_side": 0,             # origin_zone 有但 side 字段缺/空
        "missing_votes": 0,
    }
    side_player: Counter = Counter()                    # (side, player) -> n
    amb = {"n_true": 0, "n_true_with_zone": 0, "n_true_with_side": 0,
           "n_false": 0, "n_zone_empty_no_amb": 0}      # H3 裁决核心计数
    sec_ratio: list[float] = []
    entropies: list[float] = []
    prior_shape: Counter = Counter()                    # votes 顶层键形态（bottom 强票/right 有票/…）
    per_file: dict[str, dict[str, int]] = {}

    for path in files:
        fname = os.path.basename(path)
        pf = per_file.setdefault(fname, {"rows": 0, "old": 0, "with_origin": 0, "amb_true": 0})
        for row in iter_target_rows(path):
            if row.get("__bad__"):
                stats["bad_lines"] += 1
                continue
            stats["rows_total"] += 1
            pf["rows"] += 1
            if not _row_has_new_origin_fields(row):
                stats["rows_old_format"] += 1
                pf["old"] += 1
                continue
            zone = str(row.get("origin_zone") or "")
            side = str(row.get("origin_side") or "")
            ambiguous = _as_bool(row.get("origin_ambiguous"))
            votes_raw = row.get("origin_votes")
            samples = row.get("origin_samples")
            has_votes = isinstance(votes_raw, (list, dict)) and len(votes_raw or []) > 0

            if zone:
                stats["rows_with_origin"] += 1
                pf["with_origin"] += 1
                if not side:
                    stats["missing_side"] += 1
                else:
                    side_player[(side, zone)] += 1
                if not has_votes:
                    stats["missing_votes"] += 1
                # 先验票形态：votes 为 dict{player: w} 时记顶层键
                if isinstance(votes_raw, dict):
                    keys = tuple(sorted(str(k) for k in votes_raw.keys()))
                    prior_shape[keys] += 1
                elif isinstance(votes_raw, list):
                    keys = tuple(sorted(str(x.get("player") or x.get("zone") or "?")
                                        for x in votes_raw if isinstance(x, dict)))
                    prior_shape[keys] += 1
            else:
                if not ambiguous:
                    amb["n_zone_empty_no_amb"] += 1

            if ambiguous:
                amb["n_true"] += 1
                pf["amb_true"] += 1
                if zone:
                    amb["n_true_with_zone"] += 1
                if side:
                    amb["n_true_with_side"] += 1
            else:
                amb["n_false"] += 1

            # votes 熵与 second/total（dict 形态）
            vmap: dict[str, float] = {}
            if isinstance(votes_raw, dict):
                vmap = {str(k): _as_float(v) for k, v in votes_raw.items() if _as_float(v) > 0}
            elif isinstance(votes_raw, list):
                for x in votes_raw:
                    if isinstance(x, dict):
                        p = str(x.get("player") or x.get("zone") or "")
                        w = _as_float(x.get("weight") or x.get("votes") or x.get("w") or 0.0)
                        if p and w > 0:
                            vmap[p] = vmap.get(p, 0.0) + w
            if len(vmap) >= 2:
                total = sum(vmap.values())
                if total > 0:
                    ranked = sorted(vmap.values(), reverse=True)
                    sec_ratio.append(ranked[1] / total)
                    entropies.append(-sum((v / total) * math.log(v / total) for v in ranked))

    return {
        "stats": stats,
        "side_player_cross": {f"{s}|{p}": n for (s, p), n in sorted(side_player.items())},
        "ambiguous_health": amb,
        "second_over_total": {
            "n": len(sec_ratio),
            "p50": sorted(sec_ratio)[len(sec_ratio) // 2] if sec_ratio else None,
            "max": max(sec_ratio) if sec_ratio else None,
        },
        "votes_entropy": {
            "n": len(entropies),
            "p50": sorted(entropies)[len(entropies) // 2] if entropies else None,
            "max": max(entropies) if entropies else None,
            "uniform_ln4": round(math.log(4), 3),
        },
        "prior_vote_shapes_top": prior_shape.most_common(8),
        "per_file": per_file,
    }


def print_report(res: dict[str, Any]) -> None:
    st = res["stats"]
    print("=" * 72)
    print(f"files={st['files']} rows={st['rows_total']} old_format={st['rows_old_format']} "
          f"bad_lines={st['bad_lines']}")
    if st["rows_total"] == st["rows_old_format"] and st["rows_total"] > 0:
        print("!! 全部为旧格式行（无 origin_* 补采字段）——真机新数据尚未落盘，本报告无验收意义")
    print(f"with_origin={st['rows_with_origin']}  missing_side={st['missing_side']}  "
          f"missing_votes={st['missing_votes']}")

    print("\n[表1] side × player 交叉（right 修复验收：right|下家 应 >0）")
    for s in SIDES:
        row = [res["side_player_cross"].get(f"{s}|{p}", 0) for p in PLAYERS]
        print(f"  {s:7s} " + " ".join(f"{p}:{n:<5d}" for p, n in zip(PLAYERS, row)))

    amb = res["ambiguous_health"]
    print("\n[表2] ambiguous 通道健康（H3 裁决）")
    print(f"  ambiguous=True={amb['n_true']}  其中带zone={amb['n_true_with_zone']}  "
          f"带side={amb['n_true_with_side']}")
    print(f"  ambiguous=False={amb['n_false']}  zone空且非amb={amb['n_zone_empty_no_amb']}")
    if amb["n_true"] == 0 and amb["n_zone_empty_no_amb"] > 0:
        print("  => 判读：ambiguous 恒 0 且大量 zone 空行——采集段可能根本未触发/被 suppress，另案排查")
    elif amb["n_true"] > 0 and amb["n_true_with_zone"] == 0:
        print("  => 判读：ambiguous 通道通（写入不对称符合设计），0.35 歧义线/8 折 conf 需按表3选型")

    s2, s3 = res["second_over_total"], res["votes_entropy"]
    print("\n[表3] votes 分布（真歧义定义选型）")
    print(f"  second/total: n={s2['n']} p50={s2['p50']} max={s2['max']}  "
          f"(V1 线 0.35 / V2 线 0.40)")
    print(f"  熵:          n={s3['n']} p50={s3['p50']} max={s3['max']}  (V3 线 1.10, 均匀上限 {s3['uniform_ln4']})")

    print("\n[表4] votes 顶层键形态 top8（R-A 先验细分回归依据）")
    for keys, n in res["prior_vote_shapes_top"]:
        print(f"  {n:>6d}  {'+'.join(keys) if keys else '(空)'}")

    print("\n[per-file]")
    for fname, pf in res["per_file"].items():
        print(f"  {fname}: rows={pf['rows']} old={pf['old']} with_origin={pf['with_origin']} amb_true={pf['amb_true']}")


def main(argv: list[str]) -> int:
    patterns = argv[1:] or [DEFAULT_GLOB]
    files: list[str] = []
    for pat in patterns:
        if os.path.isdir(pat):
            pat = os.path.join(pat, "diag_*.jsonl")
        files.extend(glob.glob(pat))
    files = sorted(set(files), key=os.path.getmtime, reverse=True)[:MAX_FILES]
    if not files:
        print("未找到 diagnostics 文件；缺省路径 data/diagnostics/diag_*.jsonl", file=sys.stderr)
        return 1
    res = collect(files)
    print_report(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
