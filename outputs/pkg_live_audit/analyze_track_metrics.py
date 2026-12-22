# -*- coding: utf-8 -*-
"""只读 track 级离线分析（零 ONNX 推理、不改 mahjong/ 与任何既有基准文件）。

用法：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live_audit/analyze_track_metrics.py

输入：bench_baseline/p0b/p1_turn/p2_live.json、labels_v3.jsonl、（可选）bench_track_smoke.json
输出：track_metrics.csv / per_class_accuracy.csv / error_stage_breakdown.csv / report_track_metrics.md
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from track_metrics_lib import compute_track_metrics  # noqa: E402

BENCH = ROOT / "outputs" / "pkg_live"
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
TAGS = ("baseline", "p0b", "p1_turn", "p2_live")
STAGES = ("detection_miss", "crop_or_cls", "stale_lock_or_track",
          "dt_or_alignment", "owner_or_state")


def seg_name(seg) -> str:
    return f"{seg[0]:g}-{seg[1]:g}s"


def load_gt() -> dict:
    """与 bench_dynamic.py::_load_gt 完全同口径。"""
    by_t: dict[int, list[dict]] = {}
    for line in LABELS.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if str(r.get("zone") or "") == "我手牌" or str(r.get("tile") or "") in ("", "未知"):
            continue
        by_t.setdefault(int(r["t_ms"]), []).append(r)
    return by_t


def main() -> None:
    gt = load_gt()
    rows_track, rows_class, rows_stage = [], [], []
    detail: dict[tuple[str, str], dict] = {}
    skipped = []

    for tag in TAGS:
        path = BENCH / f"bench_{tag}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        for seg in data["segments"]:
            name = seg_name(seg["segment"])
            dump = seg.get("results_dump")
            if not dump:
                skipped.append(f"`bench_{tag}.json` 的 {name} 段无 `results_dump`（baseline 为早期基准，未产出逐帧快照）→ 跳过全部 track 指标")
                continue
            m = compute_track_metrics(gt, dump, seg["segment"])
            detail[(tag, name)] = {"m": m, "seg": seg}
            oc = m["occlusion_recovery"]
            rows_track.append({
                "tag": tag, "segment": name,
                "track_switches": m["track_switches"],
                "wrong_merges": m["wrong_merges"],
                "duplicate_events": m["duplicate_events"],
                "occlusion_recovery_num": oc["num"],
                "occlusion_recovery_den": oc["den"],
                "occlusion_recovery_rate": "" if oc["rate"] is None else oc["rate"],
                "confirm_latency_p50": "" if m["confirm_latency_p50"] is None else m["confirm_latency_p50"],
                "confirm_latency_p90": "" if m["confirm_latency_p90"] is None else m["confirm_latency_p90"],
            })
            for p in m["per_class"]:
                rows_class.append({
                    "tag": tag, "segment": name, "gt_tile": p["gt_tile"],
                    "correct": p["correct"], "total": p["total"],
                    "top1": "" if p["top1"] is None else p["top1"],
                })
            for st in STAGES:
                v = m["error_stages"].get(st, {"count": 0, "ratio": None})
                rows_stage.append({
                    "tag": tag, "segment": name, "stage": st, "count": v["count"],
                    "ratio": "" if v["ratio"] is None else v["ratio"],
                })

    def write_csv(path: Path, cols: list[str], rows: list[dict]) -> None:
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    write_csv(HERE / "track_metrics.csv", [
        "tag", "segment", "track_switches", "wrong_merges", "duplicate_events",
        "occlusion_recovery_num", "occlusion_recovery_den", "occlusion_recovery_rate",
        "confirm_latency_p50", "confirm_latency_p90"], rows_track)
    write_csv(HERE / "per_class_accuracy.csv", [
        "tag", "segment", "gt_tile", "correct", "total", "top1"], rows_class)
    write_csv(HERE / "error_stage_breakdown.csv", [
        "tag", "segment", "stage", "count", "ratio"], rows_stage)

    L: list[str] = []
    A = L.append
    A("# 动态视频 track 级指标与错误环节分解（离线只读分析）\n")
    A("> 零 ONNX 推理、零核心代码改动。输入仅为既有 `bench_*.json` 的 `results_dump` 与 `labels_v3.jsonl`。\n")
    A("> 生成脚本：`outputs/pkg_live_audit/analyze_track_metrics.py`（纯函数库 `track_metrics_lib.py`）。\n")

    A("\n## 1. 口径说明\n")
    A("- **GT**：与 `bench_dynamic.py::_load_gt` 一致——排除 `zone==\"我手牌\"`、`tile in (\"\",\"未知\")`；45px 最近邻、一对一。")
    A("- **去重快照**：每个 `gt_t_ms` 只取时间最近的 1 个 `results_dump` 帧，`|dt|<=0.45s`（与 A1 `analyze_dynamic_errors.py` 同口径）。")
    A("- **track_switches**：相邻结果帧（间隔≤1.8s）用 `(cx,cy)` 45px 一对一最近邻追踪同一实体，`first_t(ft)` 变化 >0.05s 记 1 次。")
    A("- **wrong_merges**：轨迹身份 `(ft, tile)` 在同一帧解释两个相距 >45px 或牌名不同的 GT；或相邻帧同一 `(ft,tile)` 中心位移≤45px（非移动）却换成另一相距 >45px 的 GT。冷启动多牌共享 `ft`，故用 `(ft,tile)` 而非单 `ft` 作身份。")
    A("- **duplicate_events**：相邻帧同一位置（≤45px）同牌名以更新的 `ft` 再次出现且 `ft` 增量≤1.5s（同一物理牌被重复计为新牌）。")
    A("- **occlusion_recovery**：GT 实体（按 45px 位置追踪）在标注帧消失后重现，是否恢复到原 `ft` 与原牌名；分子/分母。")
    A("- **confirm_latency**：GT 首次出现 → 该位置行稳定（`hits>=2 且 src 非空`）的墙钟差；仅统计 8s 内稳定者。备用口径 `unc==False` 见脚本输出，不在 CSV 列内。")
    A("- **error_stage 互斥优先级**：`detection_miss`（未配对到任何预测框）> `dt_or_alignment`（`dt>0.2s`）> `stale_lock_or_track`（`det==GT` 但牌名错，或 `ft` 年龄≥4s 且沿用检测标签）> `crop_or_cls`（位置配对成功但 `tile!=GT` 且 `det!=GT`）> `owner_or_state`（牌名对但归属待确认/状态异常）。`ratio` 分母为该段**错例总数**，不含正确行。")
    A("- 说明：动态回放帧间隔约 0.4–1.5s，GT 取最近帧常带来 `dt>0.2s`，故 `dt_or_alignment` 含“采样对齐”成分，不等同于模型错误。\n")

    A("## 2. 跳过项\n")
    for s in skipped:
        A(f"- {s}")
    A("")

    A("## 3. 四份基准 track 指标对比\n")
    A("| tag | 段 | track_switches | wrong_merges | duplicate_events | occlusion 恢复 | 确认延迟 p50/p90 (s) | GT Top1 / 召回 |")
    A("|---|---|---:|---:|---:|---:|---:|---:|")
    for (tag, name), d in detail.items():
        r = next(x for x in rows_track if x["tag"] == tag and x["segment"] == name)
        seg = d["seg"]
        oc = f"{r['occlusion_recovery_num']}/{r['occlusion_recovery_den']} ({r['occlusion_recovery_rate']})" if r["occlusion_recovery_den"] else "-"
        lat = f"{r['confirm_latency_p50']} / {r['confirm_latency_p90']}" if r["confirm_latency_p50"] != "" else "-"
        A(f"| {tag} | {name} | {r['track_switches']} | {r['wrong_merges']} | {r['duplicate_events']} | {oc} | {lat} | {seg.get('gt_top1')} / {seg.get('gt_recall')} |")
    A("")

    A("## 4. 错误环节分解（占错例比例）\n")
    A("| tag | 段 | 错例数 | detection_miss | crop_or_cls | stale_lock_or_track | dt_or_alignment | owner_or_state |")
    A("|---|---|---:|---:|---:|---:|---:|---:|")
    for (tag, name), d in detail.items():
        es = d["m"]["error_stages"]
        n = d["m"]["totals"]["errors"]
        cells = [f"{es.get(s,{}).get('count',0)} ({es.get(s,{}).get('ratio')})" for s in STAGES]
        A(f"| {tag} | {name} | {n} | " + " | ".join(cells) + " |")
    A("")

    A("## 5. Top 错例（按互斥环节归因，含牌名对但状态/对齐错）\n")
    for (tag, name), d in detail.items():
        m = d["m"]
        tops = [x for x in m["top_wrong_pairs"] if x["stage"] != "detection_miss"][:6]
        if not tops:
            continue
        A(f"### {tag} · {name}\n")
        A("| GT | 输出 tile | 当前 det | 环节 | 次数 |")
        A("|---|---|---|---|---:|")
        for x in tops:
            A(f"| {x['gt']} | {x['pred']} | {x['det']} | {x['stage']} | {x['count']} |")
        A("")
    A("### 代表性 track 事件案例（p2_live）\n")
    for (tag, name), d in detail.items():
        if tag != "p2_live":
            continue
        cases = d["m"]["cases"]
        A(f"- **{name}** ft 切换：" + "; ".join(
            f"t={c['t']} {c['tile']} ft {c['ft_from']}→{c['ft_to']}" for c in cases["track_switches"][:4]))
        A(f"- **{name}** 错误合并：" + "; ".join(
            json.dumps(c, ensure_ascii=False) for c in cases["wrong_merges"][:3]))
        A(f"- **{name}** 遮挡恢复：" + "; ".join(
            f"t={c['t']} {c['gt_tile']} ok={c['ok']} ft {c['ft_before']}→{c['ft_after']}" for c in cases["occlusion_recovery"][:3]))
    A("")

    A("## 6. 结论：动态瓶颈分布与 P0→P2 变化\n")
    def share(tag: str, name: str, stage: str) -> float:
        d = detail[(tag, name)]["m"]["error_stages"].get(stage)
        return (d or {}).get("ratio") or 0.0
    for name in ("40-100s", "280-320s"):
        if ("p0b", name) not in detail or ("p2_live", name) not in detail:
            continue
        a = detail[("p0b", name)]["m"]
        b = detail[("p2_live", name)]["m"]
        A(f"### {name}\n")
        A(f"- **检测瓶颈** `detection_miss`：{share('p0b', name, 'detection_miss'):.1%} → {share('p2_live', name, 'detection_miss'):.1%}；")
        A(f"  **分类/裁剪** `crop_or_cls`：{share('p0b', name, 'crop_or_cls'):.1%} → {share('p2_live', name, 'crop_or_cls'):.1%}；")
        A(f"  **跟踪/锁死** `stale_lock_or_track`：{share('p0b', name, 'stale_lock_or_track'):.1%} → {share('p2_live', name, 'stale_lock_or_track'):.1%}；")
        A(f"  **状态机** `owner_or_state`：{share('p0b', name, 'owner_or_state'):.1%} → {share('p2_live', name, 'owner_or_state'):.1%}；")
        A(f"  **采样对齐** `dt_or_alignment`：{share('p0b', name, 'dt_or_alignment'):.1%} → {share('p2_live', name, 'dt_or_alignment'):.1%}。")
        A(f"- 确认延迟 p50：{a['confirm_latency_p50']}s → {b['confirm_latency_p50']}s；p90：{a['confirm_latency_p90']}s → {b['confirm_latency_p90']}s。")
        A(f"- `track_switches` {a['track_switches']}→{b['track_switches']}、`wrong_merges` {a['wrong_merges']}→{b['wrong_merges']}；")
        A(f"  遮挡恢复 {a['occlusion_recovery']['num']}/{a['occlusion_recovery']['den']} → {b['occlusion_recovery']['num']}/{b['occlusion_recovery']['den']}。")
        A(f"- GT 行数 {a['totals']['gt_rows']}→{b['totals']['gt_rows']}、正确 {a['totals']['correct']}→{b['totals']['correct']}（P2 快照帧更密，绝对数不可直接当准确率比；比例见第 3 节）。")
        A("")
    A("- 判定：P2 的主要收益在**状态机/归属确定率**与**帧率滞后**；检测漏检仍是最大单一错误来源，")
    A("  密集牌堆的身份交换（`track_switches`）与重叠牌的裁剪/分类错误仍是跟踪与分类层的残余瓶颈。")
    A("- 口径限制：280–320s 仅 7 个标注帧，Top1 与环节占比单次波动较大；`wrong_merges` 同帧白板副露簇会计入多条身份碰撞，需结合案例解读。\n")

    smoke = BENCH / "bench_track_smoke.json"
    if smoke.exists():
        d = json.loads(smoke.read_text(encoding="utf-8"))
        A("## 7. bench_dynamic.py 改动冒烟（只读核对）\n")
        A(f"- 文件：`{smoke.name}`，tag=`{d.get('tag')}`，段数={len(d.get('segments', []))}。")
        A("- 注意：该 10s 段冷启动滞后较大，`gt_frames_hit=0`（未命中任何标注帧），因此 track 指标全为 0/null；")
        A("  冒烟只用于验证**新字段存在、旧字段语义与集合不变**，不用于评价指标有效性。")
        for s in d.get("segments", []):
            tm = s.get("track_metrics") or {}
            A(f"- `{s['segment']}`：含 `track_metrics` = " + json.dumps({
                k: tm.get(k) for k in ("track_switches", "wrong_merges", "duplicate_events",
                                       "confirm_latency_p50", "confirm_latency_p90")}, ensure_ascii=False) +
              f"；per_class 类数={len(tm.get('per_class') or [])}。")
            A(f"  旧字段仍在：{all(k in s for k in ('result_fps','lag_p50','gt_top1','frame_ms_mean','results_dump'))}；")
            A(f"  顶层段键数={len(s)}（相对旧基准仅多 1 个 `track_metrics`）。")
        A("")

    out = HERE / "report_track_metrics.md"
    out.write_text("\n".join(L), encoding="utf-8")

    # ---- 自检：CSV 行数与报告表格、GT 合计一致 ----
    assert len(rows_track) == len(detail), "track_metrics.csv 行数与有效段数不符"
    assert len(rows_stage) == len(detail) * len(STAGES), "error_stage_breakdown.csv 行数不符"
    assert len(rows_class) == sum(len(d["m"]["per_class"]) for d in detail.values()), "per_class 行数不符"
    for (tag, name), d in detail.items():
        key = next(x for x in rows_track if x["tag"] == tag and x["segment"] == name)
        assert f"| {tag} | {name} |" in out.read_text(encoding="utf-8"), "报告缺该段对比行"
        cls_total = sum(x["total"] for x in rows_class if x["tag"] == tag and x["segment"] == name)
        assert cls_total == d["m"]["totals"]["gt_rows"], "per_class 合计与 GT 行数不符"
        st_total = sum(x["count"] for x in rows_stage if x["tag"] == tag and x["segment"] == name)
        assert st_total == d["m"]["totals"]["errors"], "stage 合计与错例数不符"
    print("wrote", out)
    print("rows:", len(rows_track), len(rows_class), len(rows_stage))
    print("skipped:", len(skipped))
    print("self-check: OK")


if __name__ == "__main__":
    main()
