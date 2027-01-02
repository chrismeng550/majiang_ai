#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""apply_verdicts.py —— GT 校对判定批量落库工具（argparse 防呆版）

第十一轮新增（返工⑥：落库脚本防呆）。输入 CSV 列：
    条号,idx,t_s,预标牌名,预标owner,判定,改后牌名,改后owner,note
判定 ∈ keep/delete/edit/不确定删（不确定删=delete，note 前缀"不确定删:"）。
每行落库前四元断言（条号=idx+1、t_s±0.02、预标牌名、预标owner 全匹配），
不匹配即拒写并报告行号——杜绝第十轮 idx 错位类事故。

用法：
    .venv/Scripts/python.exe -X utf8 tools/gt_review/apply_verdicts.py \
        --work tools/gt_review/user_first_run_work --file 判定表.csv [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gt_review import ReviewSession  # noqa: E402

VALID = {"keep", "delete", "edit", "不确定删"}


def main() -> int:
    ap = argparse.ArgumentParser(description="GT 判定批量落库（四元断言防呆）")
    ap.add_argument("--work", required=True, help="校对工作目录")
    ap.add_argument("--file", required=True, help="判定表 CSV（utf-8-sig）")
    ap.add_argument("--dry-run", action="store_true", help="只校验不落库")
    args = ap.parse_args()

    sess = ReviewSession(args.work)
    rows = list(csv.DictReader(open(args.file, encoding="utf-8-sig")))
    ok = fail = skip = 0
    for n, r in enumerate(rows, 2):
        try:
            no = int(r["条号"]); idx = int(r["idx"]); t = float(r["t_s"])
            tile = r["预标牌名"].strip(); owner = r["预标owner"].strip()
            verdict = r["判定"].strip()
            note = r.get("note", "").strip()
        except (KeyError, ValueError) as e:
            print(f"[拒] 行{n}: 列缺失/格式错 {e}"); fail += 1; continue
        if idx >= len(sess.items):
            print(f"[拒] 行{n}: idx={idx} 越界"); fail += 1; continue
        it = sess.items[idx]
        cur_t = it["t_s"]; cur_tile = it["tile"]; cur_owner = it["owner"]
        # —— 四元断言 ——
        bad = []
        if no != idx + 1: bad.append(f"条号{no}!=idx+1")
        if abs(cur_t - t) > 0.02: bad.append(f"t_s {t}!={cur_t}")
        if tile and tile != cur_tile: bad.append(f"牌名 {tile}!={cur_tile}")
        if owner and owner.rstrip("?") and owner != cur_owner: bad.append(f"owner {owner}!={cur_owner}")
        if bad:
            print(f"[拒] 行{n} 第{no}条: " + "; ".join(bad)); fail += 1; continue
        if verdict not in VALID:
            print(f"[拒] 行{n}: 判定 {verdict!r} 非法"); fail += 1; continue
        if it["verdict"] not in (None, ""):
            skip += 1
            print(f"[跳] 行{n} 第{no}条: 已有判定 {it['verdict']}（如需覆盖请人工确认）")
            continue
        note = "不确定删: " + note if verdict == "不确定删" else note
        if args.dry_run:
            print(f"[dry] 行{n} 第{no}条 t={t} {tile}/{owner} -> {verdict}"); ok += 1; continue
        if verdict == "不确定删":
            sess.set_verdict(idx, "delete", note=note)
        elif verdict == "edit":
            e_tile = r.get("改后牌名", "").strip(); e_owner = r.get("改后owner", "").strip()
            edited = {}
            if e_tile: edited["tile"] = e_tile
            if e_owner: edited["owner"] = e_owner
            if not edited:
                print(f"[拒] 行{n}: edit 无改后值"); fail += 1; continue
            sess.set_verdict(idx, "edit", edited=edited, note=note)
            it2 = sess.items[idx]
            it2["needs_tile"] = it2.get("edited", {}).get("tile", "?") in ("", "?", "看不清") and it2.get("needs_tile", False) is not False and it2["tile"] in ("", "?", "看不清")
            it2["needs_owner_check"] = False
            sess.save()
        else:
            sess.set_verdict(idx, verdict, note=note)
        print(f"[落] 行{n} 第{no}条 t={t} {tile}/{owner} -> {verdict}")
        ok += 1
    print(f"\n汇总: 落{ok} 拒{fail} 跳{skip} / 共{len(rows)} 行"
          + ("（dry-run 未实际落库）" if args.dry_run else ""))
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
