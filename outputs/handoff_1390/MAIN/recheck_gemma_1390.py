# -*- coding: utf-8 -*-
"""主线 r23 独立复算（GEMMA R23 只读考古，交接 1390）。

不誊写 report.md，也不运行模型自己的 origin_right_quant.py——独立实现同一量化：
  1. data/diagnostics/*.jsonl：targets 总数、with_origin、origin_zone 分布、conf 直方图、
     画面右 1/3（cx >= 2/3·frame_w）行的 origin 判定与错位率、origin_side 字段存在性。
  2. outputs/handoff_1370/RT/telemetry.jsonl：mem_update 行数、occluded_mig 非零数、shift_px 非零数。
  3. outputs/pkg_live/*.pkl：rows 键集合中 origin* 键（预期为空）。
  4. GEMMA 红线核验：git status 中 GEMMA 声称"零生产改动"是否成立（GEMMA 不得改 mahjong/tests/config/data）；
     引用常量口径（_ORIGIN_SIDE_TO_PLAYER）与关键 file:line 断言抽查。
产物：MAIN/recheck_gemma_1390_result.json。只读一切既有落盘。
"""
from __future__ import annotations

import json
import pickle
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MAIN = ROOT / "outputs" / "handoff_1390" / "MAIN"
DIAG = ROOT / "data" / "diagnostics"
TELEM = ROOT / "outputs" / "handoff_1370" / "RT" / "telemetry.jsonl"
RIGHT_PLAYER = "下家"
out: dict = {}


def diag_scan() -> dict:
    files = sorted(DIAG.glob("diag_*.jsonl"))
    agg = Counter(); conf = Counter()
    n_t = n_org = 0
    has_side = has_amb = has_samples = False
    right_rows = Counter(); right_total = right_mismatch = 0
    for p in files:
        with p.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                fw = float(d.get("frame_w") or 1920) or 1920.0
                for tg in d.get("targets") or []:
                    if not isinstance(tg, dict):
                        continue
                    n_t += 1
                    if "origin_side" in tg: has_side = True
                    if "origin_ambiguous" in tg: has_amb = True
                    if "origin_samples" in tg: has_samples = True
                    oz = str(tg.get("origin_zone") or "")
                    if not oz:
                        continue
                    n_org += 1
                    agg[oz] += 1
                    oc = float(tg.get("origin_conf") or 0.0)
                    if oc > 0:
                        conf[round(min(oc, 1.0), 1)] += 1
                    b = tg.get("bbox") or []
                    if len(b) >= 4:
                        cx = (float(b[0]) + float(b[2])) / 2.0
                        if cx >= fw * 2.0 / 3.0:
                            right_total += 1
                            right_rows[oz] += 1
                            if oz != RIGHT_PLAYER:
                                right_mismatch += 1
    return {"n_files": len(files), "targets": n_t, "with_origin": n_org,
            "origin_rate": round(n_org / n_t, 4) if n_t else None,
            "has_origin_side_field": has_side, "has_origin_ambiguous_field": has_amb,
            "has_origin_samples_field": has_samples,
            "zone_dist": dict(agg),
            "zone_share": {k: round(v / n_org, 3) for k, v in agg.items()} if n_org else {},
            "conf_hist": {str(k): v for k, v in sorted(conf.items())},
            "conf_1p0_share": round(conf.get(1.0, 0) / n_org, 4) if n_org else None,
            "right_third_total": right_total, "right_third_dist": dict(right_rows),
            "right_third_mismatch": right_mismatch}


def telemetry_scan() -> dict:
    kinds = Counter()
    n_mem = mig = shift = 0
    with TELEM.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            kinds[str(d.get("kind"))] += 1
            if d.get("kind") != "mem_update":
                continue
            n_mem += 1
            if int(d.get("occluded_mig") or 0) > 0:
                mig += 1
            sp = d.get("shift_px")
            if sp is not None and abs(float(sp)) > 0:
                shift += 1
    return {"kinds": dict(kinds), "n_mem_update": n_mem,
            "occluded_mig_nonzero": mig, "occluded_mig_rate": round(mig / n_mem, 3) if n_mem else None,
            "shift_px_nonzero": shift}


def cache_scan() -> dict:
    res = {}
    for name in ("cache_dyn_40_100_s3.pkl", "cache_dyn_40_100.pkl"):
        p = ROOT / "outputs" / "pkg_live" / name
        items = pickle.loads(p.read_bytes())
        keys = set()
        for it in items:
            for r in it.get("rows") or []:
                if isinstance(r, dict):
                    keys.update(r.keys())
        res[name] = {"n_items": len(items), "origin_keys": sorted(k for k in keys if "origin" in k)}
    return res


def redline_check() -> dict:
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout
    st = [l for l in git("status", "--porcelain").splitlines() if l.strip()]
    # GEMMA 只允许新增 outputs/handoff_1390/GEMMA/*；tracked 改动若存在必须能归属 DD/RT 任务书
    tracked = [l for l in st if not l.startswith("??")]
    gemma_files = [l for l in st if "handoff_1390/GEMMA" in l]
    # 抽查关键 file:line 断言（与当前源码比对）
    src = lambda p: (ROOT / p).read_text(encoding="utf-8")
    lo = src("mahjong/live_origin.py")
    diag = src("mahjong/diagnostics.py")
    checks = {
        # GEMMA A1 表：diagnostics 只导出 origin_zone/origin_conf（不导出 origin_side/ambiguous/samples）
        "diag_exports_origin_fields": ("origin_zone" in diag and "origin_conf" in diag
                                       and "origin_side" not in diag),
        # _side_from_origin_vector 中心返空语义存在（缺陷③）
        "side_return_empty_logic": "_side_from_origin_vector" in lo,
        # 先验表存在贴底大臂→我 与 只贴右→right（缺陷②结构嫌疑基础）
        "prior_blob_bottom_big_me": "_origin_blob_side_prior" in lo,
    }
    ls = src("mahjong/templates/glasses_js.py")
    checks["poll_380_present"] = "380" in ls
    checks["poll_900_present"] = "900" in ls
    checks["pollBusy_present"] = "pollBusy" in ls
    # 前端轮询无测试覆盖（GEMMA 声称）：tests 全量 grep setInterval/380
    hits = subprocess.run(["grep", "-rl", "setInterval", "tests"], capture_output=True, text=True,
                          cwd=str(ROOT)).stdout.split()
    checks["no_poll_tests"] = len(hits) == 0
    return {"git_status_tracked": tracked, "gemma_untracked": gemma_files, "spot_checks": checks}


def main() -> None:
    out["diag"] = diag_scan()
    out["telemetry"] = telemetry_scan()
    out["cache"] = cache_scan()
    out["redline"] = redline_check()
    (MAIN / "recheck_gemma_1390_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
