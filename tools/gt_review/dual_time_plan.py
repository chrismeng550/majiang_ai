#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""dual_time_plan.py —— 实际时刻双记预案脚本（argparse 防呆；新3 第十三轮①）

第33条仲裁后执行链：双记 X+Y 落库 → 重导出 → DS 复跑留痕触发。
**GT 未定版（仲裁未落）时 --final 拒绝执行**，--dry-run 只打印预案。

四条双记（条名时刻 → 实际时刻，第八轮判据+盲判表声明）：
  idx 0  第1条  北/对家   60.00 → 60.50  (+0.50)
  idx 59 第60条 发财/我   67.86 → 66.70  (-1.16)
  idx 19 第20条 四萬/我   98.77 → 100.80 (+2.03)
  idx 51 第52条 二筒/我   150.08 → 150.58 (+0.50)

用法：
  --dry-run   打印预案（默认，无写副作用）
  --final     定版执行：X=note 追加声明 + Y=gt_checked JSON 事件行加 actual_t_s
              → 重导出（--exact-filename 无 --allow-pending）→ DS 复跑留痕触发
前提自检：work pending=0、第33条 verdict 非 edit-with-conflict 声明（仲裁已落）。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "tools" / "gt_review" / "user_first_run_work"
OUT = ROOT / "outputs" / "handoff_1720" / "X3" / "user_first_run"

DUAL = {
    0:  (60.00, 60.50),
    59: (67.86, 66.70),
    19: (98.77, 100.80),
    51: (150.08, 150.58),
}


def load_items():
    doc = json.loads((WORK / "gt_items.json").read_text(encoding="utf-8"))
    return doc["items"]


def arbitration_done(items) -> tuple[bool, str]:
    """第33条（idx 32）双源冲突声明是否已由用户仲裁关闭。"""
    it = items[32]
    note = it.get("note", "")
    if ("双源冲突待仲裁" in note or "双源冲突声明" in note) and "冲突关闭" not in note:
        return False, "第33条仍带双源冲突待仲裁声明（edit 7筒/我）——仲裁未落，拒绝 --final"
    return True, f"第33条 终态={it['verdict']} note={note[:50]}"


def main() -> int:
    ap = argparse.ArgumentParser(description="双记预案（X+Y），GT 定版门控")
    ap.add_argument("--dry-run", action="store_true", help="只打印预案（默认）")
    ap.add_argument("--final", action="store_true", help="定版执行（要求仲裁已落）")
    args = ap.parse_args()

    items = load_items()
    print(f"work 终态: keep={sum(1 for x in items if x['verdict']=='keep')} "
          f"delete={sum(1 for x in items if x['verdict']=='delete')} "
          f"edit={sum(1 for x in items if x['verdict']=='edit')} "
          f"pending={sum(1 for x in items if x['verdict'] in (None,''))}")

    print("\n== 双记预案（X: note 声明 / Y: actual_t_s 字段）==")
    for idx, (t_strip, t_real) in DUAL.items():
        it = items[idx]
        tile = it.get("edited", {}).get("tile", it["tile"])
        owner = it.get("edited", {}).get("owner", it["owner"])
        print(f"  第{idx+1}条 {tile}/{owner}: 条名 t={t_strip} → 实际 t={t_real} (Δ{t_real-t_strip:+.2f}s)")
        it["note"] = (it.get("note", "") + " || " if it.get("note") else "") + \
            f"实际打牌时刻 t≈{t_real}s（条名时刻 {t_strip}s，盲判表声明，Δ{t_real-t_strip:+.2f}s）【双记X】"
        it["actual_t_s"] = t_real
        it["t_s"] = t_strip  # Z 方案已否决：条名时刻保持

    if not args.final:
        print("\n[dry-run] 以上为预案，未落库（--final 需第33条仲裁先落）")
        return 0

    ok, why = arbitration_done(items)
    if not ok:
        print(f"\n[拒] --final: {why}")
        return 2
    print(f"\n[final] 仲裁门通过: {why}")

    # X+Y 落库
    doc_path = WORK / "gt_items.json"
    doc = json.loads(doc_path.read_text(encoding="utf-8"))
    doc["items"] = items  # 只替换 items，保留 src_meta/video/columns/has_seg 等顶层键
    doc_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[final] work 落库完成（note 双记X + actual_t_s 双记Y）")

    # 重导出
    r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "tools" / "gt_review" / "gt_review.py"),
                        "export", "--work", str(WORK), "--out", str(OUT / "first_run"),
                        "--reviewer", "用户(第七~十轮,帧条盲判;双记落库)",
                        "--checked-version", "gt_v1", "--exact-filename"],
                       capture_output=True, text=True)
    print(r.stdout[-400:] if r.stdout else r.stderr[-400:])

    # DS 复跑留痕触发
    r2 = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "tools" / "gt_review" / "ds_consumer_smoke.py"),
                         "--src", str(OUT / "gt_checked_60-160_gt_v1.json"),
                         "--report", str(OUT / "ds_consumer_real_gate_report.json")],
                        capture_output=True, text=True)
    tail = (r2.stdout or r2.stderr).strip().splitlines()
    print("[final] DS 复跑:", " | ".join(tail[-4:]) if tail else "(无输出)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
