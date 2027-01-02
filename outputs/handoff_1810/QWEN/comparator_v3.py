# -*- coding: utf-8 -*-
"""影子对比器 v3（Qwen 1810 第十轮）：C4 空间口径为主判据，旧口径保留对照。

口径升级（大脑派工 R10 ①）：
  C4 主判据（v3）= 跨事件族 ∧ 同名 ∧ 首刻窗 <1.0s ∧ 首见 box IoU ≥ ALIAS_IOU_MIN(0.55)；
  IoU 不可验证（任一侧 box 缺失）单列 unverifiable——不计重复、不静默；
  C4 旧口径（v2）= 跨事件族 ∧ 同名 ∧ 首刻窗（c4_dup_event_family_pairs）与
  牌名口径（c4_dup_legacy_tile_pairs）原样保留作对照行。

其余判据（C1/C2/C3/C5/owner/hook_overhead/缓存回归/unknown门槛）全部复用
comparator_v2.judge 同一函数——v3 不复制判定逻辑，只 import 后追加空间 C4 层，
保证与第七/八轮报告数字可直接对照。

判据段：真机 60–160 离线权威表（trace1x_on/shadow_tables_offline.json）vs gt_checked_v1；
缓存段只作回归。holdout 280–320 禁入（assert）。

用法: .venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/comparator_v3.py
产物: outputs/handoff_1810/QWEN/comparator_v3_report.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

# 复用 v2 判定（同一 judge/gt_events——升级只在 C4 层做加法）
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("comparator_v2", HERE / "comparator_v2.py")
_v2 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_v2)

from mahjong.event_shadow import ALIAS_IOU_MIN, boxes_iou  # noqa: E402

OUT = HERE / "comparator_v3_report.json"
DUP_DT_S = 1.0


def c4_spatial_layer(tables: dict) -> dict:
    """C4 v3 主口径：跨族同名重复对的空间分层（spatial / unverifiable / out-of-space）。"""
    rows = tables["ledger_rows"]
    links = tables["track_links"]
    cands = {int(c["ceid"]): c for c in tables["candidates"]}
    superseded = {l["left"][1] for l in links
                  if l["kind"] == "rename_supersedes" and l["left"][0] == "ledger"}
    discard = [r for r in rows if r.get("kind") == "discard" and r["lid"] not in superseded]
    fam = _v2._fam_map(rows, links)

    def box_of(row: dict):
        for ceid in row.get("evidence") or []:
            c = cands.get(int(ceid))
            if c and c.get("box"):
                return c["box"]
        return None

    flat = sorted(discard, key=lambda r: (str(r["tile"]), float(r["first_t"])))
    spatial, unver, out_of_space = [], [], []
    for a, b in zip(flat, flat[1:]):
        if str(a["tile"]) != str(b["tile"]) or str(a["tile"]) == "?":
            continue
        if abs(float(a["first_t"]) - float(b["first_t"])) >= DUP_DT_S:
            continue
        if fam.get(a["lid"], a["lid"]) == fam.get(b["lid"], b["lid"]):
            continue  # 同族已归一，不算内部重复（v2 族口径一致）
        iou = boxes_iou(box_of(a), box_of(b))
        rec = {"lid_a": a["lid"], "lid_b": b["lid"], "tile": a["tile"],
               "t_a": a["first_t"], "t_b": b["first_t"],
               "iou": None if iou is None else round(iou, 4)}
        if iou is None:
            unver.append(rec)
        elif iou >= ALIAS_IOU_MIN:
            spatial.append(rec)
        else:
            out_of_space.append(rec)
    return {
        "iou_min": ALIAS_IOU_MIN,
        "c4_spatial_pairs": len(spatial),           # v3 主判据数字
        "c4_target_eq_0": len(spatial) == 0,
        "c4_unverifiable_pairs": len(unver),
        "c4_out_of_space_pairs": len(out_of_space), # 空间不一致=感知错牌名嫌疑，转诊断不计重复
        "spatial_detail": spatial[:20],
        "unverifiable_detail": unver[:20],
        "out_of_space_detail": out_of_space[:20],
    }


def main() -> int:
    gt = _v2.gt_events()
    out: dict = {
        "version": "v3",
        "c4_caliber": ("主判据=跨族同名首刻窗<1s且首见box IoU>=%.2f；不可验证单列；"
                       "旧口径(v2 族/牌名)保留对照" % ALIAS_IOU_MIN),
        "gt_file": str(_v2.GT_CHECKED.relative_to(_v2.ROOT)),
        "reuse": "judge/gt_events/_fam_map 全部 import 自 comparator_v2（判据零漂移）",
        "sections": {},
    }

    # 1) 判据段（真机 60–160 权威表）
    on_tables_p = HERE / "trace1x_on" / "shadow_tables_offline.json"
    on_meta_p = HERE / "trace1x_on" / "trace_meta_on.json"
    assert on_tables_p.exists() and on_meta_p.exists(), "先有判据段权威表（第七轮产物）"
    tables = _v2._load(on_tables_p)
    meta = _v2._load(on_meta_p)
    greedy = [[g[0], g[1], g[3]] for g in (meta.get("greedy_final") or []) if g[1] is not None]
    greedy = [g for g in greedy if 60.0 <= float(g[2]) <= 160.0]
    res = _v2.judge(tables, greedy, [e for e in gt if 60.0 <= float(e["t"]) <= 160.0],
                    label="live_60_160_vs_gt_checked_v1")
    res["c4_v3"] = c4_spatial_layer(tables)
    # 对照锚：v2 口径数字必须与第七轮报告一致（防升级漂移）
    res["c4_v2_carryover"] = {"dup_event_family": res["c4_dup_event_family_pairs"],
                              "dup_legacy_tile": res["c4_dup_legacy_tile_pairs"]}
    res["wall_total_s"] = meta.get("wall_total_s")
    res["n_worker_frames"] = meta.get("n_worker_frames")
    res["worker_fps"] = meta.get("worker_fps")
    res["hook_timing_ms"] = meta.get("hook_timing_ms")
    out["sections"]["live_60_160"] = res

    # 2) 钩子耗时（沿用 v2 两趟对比段）
    off_meta_p = HERE / "trace1x_off" / "trace_meta_off.json"
    if off_meta_p.exists():
        m_on, m_off = meta, _v2._load(off_meta_p)
        f_on, f_off = m_on.get("n_worker_frames") or 0, m_off.get("n_worker_frames") or 0
        w_on, w_off = m_on.get("wall_total_s") or 0, m_off.get("wall_total_s") or 0
        fps_on = f_on / w_on if w_on else 0.0
        fps_off = f_off / w_off if w_off else 0.0
        out["sections"]["hook_overhead"] = {
            "on_fps": round(fps_on, 4), "off_fps": round(fps_off, 4),
            "fps_delta_pct": round((fps_on - fps_off) / fps_off * 100, 2) if fps_off else None,
            "hook_self_ms": m_on.get("hook_timing_ms") or {},
            "note": "stride=1 口径（第七轮趟）；stride=2 数字见 trace1x_ab 与 ABBA 轮",
        }

    # 3) 缓存回归段也做空间分层（对照数字，不配 GT）
    for name in ("dense_40_100", "sparse_40_100", "dense_100_145"):
        tp = HERE / f"shadow_tables_v2_{name}.json"
        gp = HERE / f"greedy_rows_v2_{name}.json"
        if not tp.exists() or not gp.exists():
            out["sections"][f"cache_{name}"] = {"status": "MISSING — 先跑 replay_shadow_v2.py"}
            continue
        t = _v2._load(tp)
        g = _v2._load(gp)
        if len(g) == 2 and not isinstance(g[0], list):
            g = g[1]
        r = _v2.judge(t, g, [], label=f"cache_{name}(回归口径,非验收)")
        r["c4_v3"] = c4_spatial_layer(t)
        out["sections"][f"cache_{name}"] = r

    live = out["sections"]["live_60_160"]
    out["verdict_line"] = (
        "判据段 C4：v3 空间主口径 {sp} 对（target 0：{ok}）；"
        "v2 旧口径对照 {oldfam}/{oldtile}；不可验证 {unv}；空间不一致转诊断 {oos}。"
        ).format(sp=live["c4_v3"]["c4_spatial_pairs"],
                 ok="PASS" if live["c4_v3"]["c4_target_eq_0"] else "FAIL",
                 oldfam=live["c4_dup_event_family_pairs"],
                 oldtile=live["c4_dup_legacy_tile_pairs"],
                 unv=live["c4_v3"]["c4_unverifiable_pairs"],
                 oos=live["c4_v3"]["c4_out_of_space_pairs"])

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out["verdict_line"])
    print("sections:", list(out["sections"].keys()))
    print("written:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
