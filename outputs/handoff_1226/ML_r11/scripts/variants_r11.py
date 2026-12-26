# -*- coding: utf-8 -*-
"""变体探索：rebind + 更保守阈值（DIST=0.7，可叠加 MISSES=4），仅 dense/sparse RAW+PROD 汇总。"""
import json
import os
import sys
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
for p in (str(ROOT), str(ROOT / "outputs/pkg_live"), str(ROOT / "outputs/handoff_1226"),
          str(ROOT / "outputs/handoff_1226/ML_r11/scripts"), str(ROOT / "outputs/handoff_1226/ML_r8")):
    sys.path.insert(0, p)
from safe_lock import safe_lock  # noqa: E402
import eval_offline_r11 as R  # noqa: E402

VARIANTS = [
    ("rebind_d0.7", {"MAHJONG_STALE_ROW_DIST": "0.7"}),
    ("rebind_d0.7_m4", {"MAHJONG_STALE_ROW_DIST": "0.7", "MAHJONG_STALE_ROW_MISSES": "4"}),
]


def main():
    os.environ.pop("MAHJONG_WHITE_FIX", None)
    os.environ["MAHJONG_ML_R8_STALE_REPLACE"] = "0"
    os.environ["MAHJONG_RECHECK_CONFLICT"] = "0"
    os.environ["MAHJONG_STALE_ROW_RELEASE"] = "rebind"
    out = {}
    with safe_lock("ML_r11_variant", 1800):
        print("[safe_lock] acquired", flush=True)
        for vname, extra in VARIANTS:
            for k in ("MAHJONG_STALE_ROW_DIST", "MAHJONG_STALE_ROW_MISSES"):
                os.environ.pop(k, None)
            os.environ.update(extra)
            rows = {}
            for name, cache in R.CACHES.items():
                r = R.replay(cache)
                mr = R.mets(r["raw"], (40, 100))
                mp = R.mets(r["prod"], (64, 83))
                rows[name] = {"raw": mr, "prod": mp, "ev": len(r["events"])}
                print(f"[{vname}/{name}] RAW P={mr['P']} R={mr['R']} Top1={mr['Top1']} c={mr['correct']} "
                      f"churn={mr['churn']} ev={len(r['events'])} | PROD P={mp['P']} R={mp['R']} "
                      f"Top1={mp['Top1']} c={mp['correct']} churn={mp['churn']}", flush=True)
            out[vname] = rows
    (ROOT / "outputs/handoff_1226/ML_r11/ml_r11_variants.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", flush=True)


if __name__ == "__main__":
    main()
