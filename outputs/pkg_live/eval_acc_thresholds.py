# -*- coding: utf-8 -*-
"""精度阈值 A/B：单帧精确 GT 时刻，测试 vision_auto 分类投票阈值对 Top1/全量正确率的影响。

只 monkeypatch 模块常量，不改文件；验证若某组阈值在 40–100 与 280–320 同向更优，再考虑改默认。
输出 outputs/pkg_live/main_acc_threshold_ab.json。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E
import mahjong.vision_auto as va
from eval_main_speed_ab import _match_stats
from mahjong.glasses import load_ruleset_config
from mahjong.video import VideoFrameReader

OUT = LIVE / "main_acc_threshold_ab.json"


def main():
    eng = va.get_vision_engine()
    assert eng.warmup()
    rules = load_ruleset_config("hainan_mahjong")
    gt = E.load_gt()
    keys = sorted(k for k in gt if 40 <= k / 1000.0 <= 100) + sorted(k for k in gt if 280 <= k / 1000.0 <= 320)
    reader = VideoFrameReader(str(E.VIDEO))
    frames = {k: reader.read_at(k / 1000.0) for k in keys}
    reader.close()

    defaults = {n: getattr(va, n) for n in ("TABLE_TRUST_CONF", "TABLE_CLS_STRONG", "TABLE_CLS_ACCEPT", "TABLE_CLS_MIN")}
    variants = [
        ("base", {}),
        ("trust_0.80", {"TABLE_TRUST_CONF": 0.80}),
        ("trust_0.90", {"TABLE_TRUST_CONF": 0.90}),
        ("strong_0.75", {"TABLE_CLS_STRONG": 0.75}),
        ("trust_0.80_strong_0.75", {"TABLE_TRUST_CONF": 0.80, "TABLE_CLS_STRONG": 0.75}),
    ]
    out = {"defaults": defaults, "variants": {}}
    try:
        for name, overrides in variants:
            for n, v in defaults.items():
                setattr(va, n, v)
            for n, v in overrides.items():
                setattr(va, n, v)
            rows_by_k = {}
            ms = []
            for k in keys:
                t0 = time.perf_counter()
                r = eng.analyze_frame(frames[k], rules, fast=False)
                ms.append((time.perf_counter() - t0) * 1000)
                rows_by_k[k] = r.get("table") or []
            m40 = _match_stats(rows_by_k, gt, (40, 100))
            m280 = _match_stats(rows_by_k, gt, (280, 320))
            out["variants"][name] = {
                "overrides": overrides,
                "40": m40, "280": m280,
                "ms_mean": round(sum(ms) / len(ms), 1),
            }
            print(f"{name:24s} 40raw={m40['raw']['all_rate']} 40den={m40['denoised']['all_rate']} "
                  f"40top1={m40['raw']['pair_top1']} 280raw={m280['raw']['all_rate']} 280top1={m280['raw']['pair_top1']} "
                  f"ms={out['variants'][name]['ms_mean']}", flush=True)
            OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        for n, v in defaults.items():
            setattr(va, n, v)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
