# -*- coding: utf-8 -*-
"""GEMMA R23（第十六轮）：origin `right` 采集 bug 只读量化。

红线：零写入生产/测试；只读既有落盘（data/diagnostics/*.jsonl、outputs/handoff_1370/RT/telemetry.jsonl、
outputs/pkg_live/*.pkl）；不跑生产、不跑真机、不碰 git。
背景（DD owner_shadow_design.md v5 §3 + R17 真机影子）：origin_side 采集 `right` 侧完全缺席，
嫌疑三类缺陷：① 遮挡不对称（本家手臂挡住下家出手）；② 质心取点偏（blob 质心锁到左侧）；
③ 中心附近返空（_side_from_origin_vector 位移不足返 ""）。
本脚本能量化的边界（先结论）：
- 任何落盘都没有 origin_side/blob 级证据 → 三类缺陷**无法逐次归因**，只能做分布代理验证；
- 能验证：origin_zone 玩家分布（right→下家是否缺席）、conf 分布、bbox 位置与 origin 判定的
  交叉错位（位置在下家区却判非下家 → 支持质心/遮挡偏置）、遮挡迁移频率（telemetry occluded_mig）。
"""
from __future__ import annotations

import json
import pickle
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DIAG = ROOT / "data" / "diagnostics"
TELEM = ROOT / "outputs" / "handoff_1370" / "RT" / "telemetry.jsonl"
PKG = ROOT / "outputs" / "pkg_live"

PLAYERS = ("我", "下家", "对家", "上家")
# right 侧 → 下家；left → 上家；top → 对家；bottom → 我（live_server.py:356 _ORIGIN_SIDE_TO_PLAYER）
RIGHT_PLAYER = "下家"


def scan_diag_jsonl() -> dict:
    """扫 data/diagnostics/*.jsonl 的 targets：origin 分布 + 位置交叉错位。"""
    files = sorted(DIAG.glob("*.jsonl"))
    per_file = []
    agg = Counter()
    conf_hist = Counter()
    # 位置交叉：bbox 中心 x 落在画面右侧 1/3 的行，origin_zone 分布
    # （第一视角 1920 宽：下家在画面右侧，见 working memory 区域划分约定）
    right_zone_rows = Counter()   # 画面右 1/3 行的 origin_zone 分布
    right_mismatch = 0            # 右 1/3 行中 origin_zone 判成非下家（错位代理）
    right_total = 0
    n_rows_with_origin = 0
    n_rows_owner_unknown_with_origin = 0
    has_side_field = False
    has_ambiguous_field = False
    for p in files:
        n_t = n_org = 0
        with p.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                tgs = d.get("targets") or []
                fw = float(d.get("frame_w") or 1920) or 1920.0
                for tg in tgs:
                    if not isinstance(tg, dict):
                        continue
                    n_t += 1
                    oz = str(tg.get("origin_zone") or "")
                    oc = float(tg.get("origin_conf") or 0.0)
                    if "origin_side" in tg:
                        has_side_field = True
                    if "origin_ambiguous" in tg:
                        has_ambiguous_field = True
                    if oz:
                        n_org += 1
                        agg[oz] += 1
                        b = tg.get("bbox") or []
                        if len(b) >= 4:
                            cx = (float(b[0]) + float(b[2])) / 2.0
                            if cx >= fw * 2.0 / 3.0:
                                right_total += 1
                                right_zone_rows[oz] += 1
                                if oz != RIGHT_PLAYER:
                                    right_mismatch += 1
                        if oc > 0:
                            conf_hist[round(min(oc, 1.0), 1)] += 1
                        owner = str(tg.get("owner") or "")
                        if owner in ("", "unknown", "未知"):
                            n_rows_owner_unknown_with_origin += 1
        if n_t:
            per_file.append({"file": p.name, "targets": n_t, "with_origin": n_org,
                             "origin_rate": round(n_org / n_t, 3) if n_t else None})
    n_org_total = sum(agg.values())
    out = {
        "n_files": len(per_file),
        "has_origin_side_field": has_side_field,      # 预期 False：diagnostics.target_from_row 不导出 origin_side
        "has_origin_ambiguous_field": has_ambiguous_field,
        "per_file": per_file,
        "origin_zone_dist": dict(agg),
        "origin_zone_share": {k: round(v / n_org_total, 3) for k, v in agg.items()} if n_org_total else {},
        "right_player_share": round(agg.get(RIGHT_PLAYER, 0) / n_org_total, 4) if n_org_total else None,
        "conf_hist_0p1": {str(k): v for k, v in sorted(conf_hist.items())},
        "right_third_zone_dist": dict(right_zone_rows),      # 画面右 1/3 行的 origin 判定分布
        "right_third_total": right_total,
        "right_third_mismatch": right_mismatch,              # 右 1/3 却判非下家 → 质心/遮挡偏置代理
        "right_third_mismatch_rate": round(right_mismatch / right_total, 3) if right_total else None,
        "rows_owner_unknown_despite_origin": n_rows_owner_unknown_with_origin,
        "note_version": "diag 日志为 2026-12-19/20 会话（旧版本代码），分布仅供代理验证；"
                        "与 DD R17（12-29）真机影子版本不同，right 缺席结论以 R17 为准",
    }
    return out


def scan_telemetry() -> dict:
    """复现 DD 引用的遮挡迁移频率：occluded_mig 非零行占比（缺陷① 遮挡不对称的遥测支持）。"""
    if not TELEM.exists():
        return {"error": f"missing {TELEM}"}
    n_mem = n_mig_nonzero = n_shift_nonzero = 0
    kinds = Counter()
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
                n_mig_nonzero += 1
            if d.get("shift_px") is not None and abs(float(d["shift_px"])) > 0:
                n_shift_nonzero += 1
    return {
        "kinds": dict(kinds),
        "n_mem_update": n_mem,
        "occluded_mig_nonzero": n_mig_nonzero,
        "occluded_mig_rate": round(n_mig_nonzero / n_mem, 3) if n_mem else None,
        "shift_px_nonzero": n_shift_nonzero,
        "note": "occluded_mig 46%（65/141）即 DD v5 §3 缺陷①的遥测证据：约半数分析帧发生遮挡迁移",
    }


def scan_cache_no_origin() -> dict:
    """确认 pkg_live 缓存无 origin 字段 → 离线复现缺陷频率不可行（必须真机/诊断层补采）。"""
    out = {}
    for name in ("cache_dyn_40_100_s3.pkl", "cache_dyn_40_100.pkl"):
        p = PKG / name
        if not p.exists():
            continue
        items = pickle.loads(p.read_bytes())
        keys = set()
        for it in items:
            for r in (it.get("rows") or []):
                if isinstance(r, dict):
                    keys.update(r.keys())
        out[name] = {
            "n_items": len(items),
            "origin_keys": sorted(k for k in keys if "origin" in k),  # 预期空
        }
    return out


def main():
    result = {
        "task": "GEMMA R23 origin right 只读量化",
        "diag": scan_diag_jsonl(),
        "telemetry": scan_telemetry(),
        "cache": scan_cache_no_origin(),
        "conclusion": "见同目录 report.md 任务A：数据只能做分布代理，三类缺陷逐次归因需补 origin_side/blob 落盘",
    }
    (HERE / "origin_right_quant.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved origin_right_quant.json")
    d = result["diag"]
    print("origin_zone_dist:", d["origin_zone_dist"])
    print("right_player_share:", d["right_player_share"])
    print("right_third_zone_dist:", d["right_third_zone_dist"],
          "mismatch_rate:", d["right_third_mismatch_rate"])
    print("telemetry occluded_mig_rate:", result["telemetry"].get("occluded_mig_rate"))
    print("cache origin keys:", {k: v["origin_keys"] for k, v in result["cache"].items()})


if __name__ == "__main__":
    main()
