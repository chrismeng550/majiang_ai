# -*- coding: utf-8 -*-
"""主线大脑 r30：LABEL_HINT ABBA 加长段（60–360s × 6 趟，base/hint 各 3）。

为什么：r27 裁决（LABEL_HINT 默认维持 0）的复裁条件写死——"≥300s 段、≥6 趟、可对齐槽 ≥80"。
本脚本复用 r27 的 label_hint_1x_abba.py 全部口径与纪律，只把 SEQ 扩到 ABBA×3（6 趟）、
段扩到 60–360s。目的：把手势归属同臂一致率的同臂噪声压小，给 hint vs base 一个可定论的
跨臂 delta；同时再测 hand 锚槽率（第一瓶颈，现 2.2%，验收线 15%）与剧露计数。

纪律（继承 r27）：独占 outputs/pkg_live/_cpu_slot/MAIN.lock；每趟独立子进程 + tempfile
学习库；禁写 corrections.db；禁读 cache_dyn_280_320.pkl；跨趟对齐只用（牌名, 首次出现时刻±2s）；
零生产代码改动；不 git 写（产物由主线后续提交）。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "outputs" / "handoff" / "1500" / "MAIN") if (ROOT / "outputs" / "handoff" / "1500" / "MAIN").exists() else str(ROOT / "outputs" / "handoff_1500" / "MAIN"))

import label_hint_1x_abba as A  # noqa: E402

# monkey-patch：6 趟 ABBA×3 + pass 文件落本轮 MAIN 目录
A.SEQ = ["base", "hint", "base", "hint", "base", "hint"]
A.HERE = HERE

if __name__ == "__main__":
    argv = [sys.argv[0], "--start", "60", "--end", "360", "--poll-gap", "0.30",
            "--timeout", "900"]
    out_path = HERE / "label_hint_abba_result_seg60_360.json"
    argv += ["--out", str(out_path)]
    sys.argv = argv
    A.main()
