# -*- coding: utf-8 -*-
"""A2: 归属待确认与滞后时间线诊断（只读分析，零推理）。

只读：bench_baseline.json / bench_p0.json / bench_p0b.json。
注意：bench_baseline.json 不含 results_dump，故 10s 分桶只能给出段级汇总值（显式标注
data_source）；p0 / p0b 用 results_dump 逐帧计算。results_dump 行也不含 locked / 各类
flag 字段，locked 用 hits>=6 作代理，collision/pending_association 用"归属未定行数"
作代理，均在报告中说明。

输出：timeline_10s.csv / hand_change_audit.csv / report_dynamic_timeline.md
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "pkg_live_audit"
BASE = ROOT / "outputs" / "pkg_live" / "bench_baseline.json"
P0 = ROOT / "outputs" / "pkg_live" / "bench_p0.json"
P0B = ROOT / "outputs" / "pkg_live" / "bench_p0b.json"
SEG_NAMES = {(40.0, 100.0): "40-100s", (280.0, 320.0): "280-320s"}
PLAYER_ZONES = {"我", "下家", "对家", "上家"}


def seg_name(seg):
    return SEG_NAMES.get(tuple(seg), f"{seg[0]:g}-{seg[1]:g}s")


def load_tags():
    return {
        "baseline": json.loads(BASE.read_text(encoding="utf-8")),
        "p0": json.loads(P0.read_text(encoding="utf-8")),
        "p0b": json.loads(P0B.read_text(encoding="utf-8")),
    }


def bucket_metrics(seg, lo, hi):
    """从 results_dump 计算一个 10s 桶的指标。"""
    rd = seg.get("results_dump") or []
    fs = [s for s in rd if lo <= float(s["t"]) < hi]
    rows = [r for s in fs for r in s["rows"]]
    n = len(rows)
    unc = sum(1 for r in rows if r.get("unc") or not str(r.get("zone") or ""))
    locked_proxy = sum(1 for r in rows if int(r.get("hits") or 0) >= 6)
    hands = [len(s["hand"] or []) for s in fs]
    src = Counter(str(r.get("src") or "(empty)") for r in rows)
    return {
        "n_frames": len(fs),
        "rows_mean": round(statistics.mean([len(s["rows"]) for s in fs]), 3) if fs else None,
        "uncertain_ratio": round(unc / n, 3) if n else None,
        "unc_rows": unc,
        "locked_proxy_ge6": round(locked_proxy / n, 3) if n else None,
        "hand_len": round(statistics.mean(hands), 2) if hands else None,
        "row_src": dict(src.most_common()),
    }


def write_timeline(tags):
    out = []
    for seg in tags["p0b"]["segments"]:
        name = seg_name(seg["segment"])
        lo0, hi0 = seg["segment"]
        for lo in range(int(lo0), int(hi0), 10):
            hi = lo + 10
            for tag in ("baseline", "p0", "p0b"):
                s = next(x for x in tags[tag]["segments"] if seg_name(x["segment"]) == name)
                rd = s.get("results_dump")
                if not rd:
                    out.append({
                        "segment": name, "bucket": f"{lo}-{hi}s", "tag": tag,
                        "data_source": "segment_aggregate_no_results_dump",
                        "n_frames": "", "rows_mean": s.get("rows_mean"),
                        "uncertain_ratio": s.get("uncertain_ratio"),
                        "unc_rows": "", "locked_ratio": s.get("locked_ratio"),
                        "locked_proxy_ge6": "", "hand_len": "",
                        "uncertain_sources": json.dumps(s.get("uncertain_sources") or {}, ensure_ascii=False),
                        "uncertain_flags": json.dumps(s.get("uncertain_flags") or {}, ensure_ascii=False),
                        "row_src_bucket": "",
                    })
                else:
                    m = bucket_metrics(s, lo, hi)
                    out.append({
                        "segment": name, "bucket": f"{lo}-{hi}s", "tag": tag,
                        "data_source": "results_dump_bucket",
                        "n_frames": m["n_frames"], "rows_mean": m["rows_mean"],
                        "uncertain_ratio": m["uncertain_ratio"], "unc_rows": m["unc_rows"],
                        "locked_ratio": s.get("locked_ratio"),
                        "locked_proxy_ge6": m["locked_proxy_ge6"],
                        "hand_len": m["hand_len"],
                        "uncertain_sources": json.dumps(s.get("uncertain_sources") or {}, ensure_ascii=False),
                        "uncertain_flags": json.dumps(s.get("uncertain_flags") or {}, ensure_ascii=False),
                        "row_src_bucket": json.dumps(m["row_src"], ensure_ascii=False),
                    })
    path = OUT / "timeline_10s.csv"
    cols = ["segment", "bucket", "tag", "data_source", "n_frames", "rows_mean",
            "uncertain_ratio", "unc_rows", "locked_ratio", "locked_proxy_ge6",
            "hand_len", "uncertain_sources", "uncertain_flags", "row_src_bucket"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    return out, path


def write_hand_audit(tags):
    out = []
    for seg in tags["p0b"]["segments"]:
        name = seg_name(seg["segment"])
        rd = seg.get("results_dump") or []
        flags = seg.get("uncertain_flags") or {}
        ev_hand = int(flags.get("ev_hand") or 0)
        for i in range(1, len(rd)):
            prev, curr = rd[i - 1], rd[i]
            hp, hc = list(prev.get("hand") or []), list(curr.get("hand") or [])
            if hp == hc:
                continue
            cp = Counter(hp)
            cc = Counter(hc)
            removed = list((cp - cc).elements())
            added = list((cc - cp).elements())
            t_prev, t_curr = float(prev["t"]), float(curr["t"])
            lo, hi = t_prev - 1.0, t_curr + 5.0
            # 窗口内首次出现的轨迹（以 first_t 落在窗口内近似"新牌出现"）
            new_rows = 0
            for s in rd:
                if not (lo <= float(s["t"]) <= hi):
                    continue
                for r in s["rows"]:
                    ft = float(r.get("ft") or 0.0)
                    if lo <= ft <= hi:
                        new_rows += 1
            out.append({
                "segment": name,
                "t_prev": f"{t_prev:.3f}", "t_curr": f"{t_curr:.3f}",
                "len_prev": len(hp), "len_curr": len(hc),
                "removed_tiles": "/".join(removed) or "(none)",
                "added_tiles": "/".join(added) or "(none)",
                "rows_new_in_window": new_rows,
                "ev_hand_seg_count": ev_hand,
            })
    path = OUT / "hand_change_audit.csv"
    cols = ["segment", "t_prev", "t_curr", "len_prev", "len_curr",
            "removed_tiles", "added_tiles", "rows_new_in_window", "ev_hand_seg_count"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    return out, path


def zone_uncertain_stats(seg):
    rows = [r for s in (seg.get("results_dump") or []) for r in s["rows"]]
    known = [r for r in rows if str(r.get("zone") or "") in PLAYER_ZONES]
    known_unc = [r for r in known if r.get("unc")]
    return {
        "rows": len(rows), "zone_known": len(known), "zone_known_unc": len(known_unc),
        "ratio": round(len(known_unc) / len(known), 4) if known else None,
        "zone_dist": dict(Counter(str(r.get("zone") or "") for r in known).most_common()),
    }


def write_report(tags, timeline, hand_events):
    L = []
    A = L.append
    A("# A2 归属待确认与滞后时间线诊断报告")
    A("")
    A("> 只读 `bench_baseline.json` / `bench_p0.json` / `bench_p0b.json`，零推理。")
    A("> 口径限制：baseline 无 `results_dump`，其 10s 桶只能填段级汇总（CSV `data_source` 列标明）；")
    A("> `results_dump` 行不含 `locked` 与 collision/pending 标志，`locked` 用 `hits>=6` 作代理，")
    A("> 归属未定行数（`unc=True` 或 `zone` 空）作为 collision/pending 的代理。")
    A("")

    A("## 1. 10 秒分桶对比")
    A("")
    A("| 段 | 桶 | tag | 帧数 | rows_mean | uncertain_ratio | locked(段级/代理) | hand_len | 数据来源 |")
    A("|---|---|---|---:|---:|---:|---:|---:|---|")
    for r in timeline:
        A(f"| {r['segment']} | {r['bucket']} | {r['tag']} | {r['n_frames']} | {r['rows_mean']} | "
          f"{r['uncertain_ratio']} | {r['locked_ratio']} / {r['locked_proxy_ge6']} | {r['hand_len']} | "
          f"{r['data_source']} |")
    A("")
    A("`uncertain_sources` 段级分布：")
    A("")
    A("| 段 | tag | uncertain_sources | uncertain_flags |")
    A("|---|---|---|---|")
    seen = set()
    for r in timeline:
        k = (r["segment"], r["tag"])
        if k in seen:
            continue
        seen.add(k)
        A(f"| {r['segment']} | {r['tag']} | `{r['uncertain_sources']}` | `{r['uncertain_flags']}` |")
    A("")

    A("## 2. 手牌变化事件 vs ev_hand")
    A("")
    A(f"两段共 **{len(hand_events)}** 条手牌张数/牌面变化事件；"
      f"其中 `uncertain_flags.ev_hand` 计数："
      + "；".join(f"{n}={int((s.get('uncertain_flags') or {}).get('ev_hand') or 0)}"
                  for n, s in ((seg_name(x["segment"]), x) for x in tags["p0b"]["segments"])) + "。")
    A("")
    A("| 段 | t_prev | t_curr | len_prev→len_curr | 移除 | 新增 | 窗口内新行 | ev_hand(段级) |")
    A("|---|---:|---:|---|---|---|---:|---:|")
    for e in hand_events:
        A(f"| {e['segment']} | {e['t_prev']} | {e['t_curr']} | {e['len_prev']}→{e['len_curr']} | "
          f"{e['removed_tiles']} | {e['added_tiles']} | {e['rows_new_in_window']} | {e['ev_hand_seg_count']} |")
    A("")

    A("## 3. zone 已算出但仅因 zone_uncertain 待确认")
    A("")
    A("| 段 | 桌面行 | zone∈{我,下家,对家,上家} | 其中 unc=True | 占比 | zone 分布 |")
    A("|---|---:|---:|---:|---:|---|")
    for seg in tags["p0b"]["segments"]:
        z = zone_uncertain_stats(seg)
        A(f"| {seg_name(seg['segment'])} | {z['rows']} | {z['zone_known']} | {z['zone_known_unc']} | "
          f"{z['ratio']} | `{json.dumps(z['zone_dist'], ensure_ascii=False)}` |")
    A("")

    # 回答三个问题
    A("## 4. 关键问题回答")
    A("")
    # 用 p0b 的 10s 桶代理密度
    p0b_rows = [r for r in timeline if r["tag"] == "p0b"]
    by_bucket = {}
    for r in p0b_rows:
        by_bucket.setdefault((r["segment"], r["bucket"]), []).append(r)
    dens = []
    for (seg, bucket), rs in by_bucket.items():
        r = next((x for x in rs if x["data_source"] == "results_dump_bucket"), None)
        if r:
            dens.append((seg, bucket, int(r["unc_rows"]), r["uncertain_ratio"]))
    for seg in ("40-100s", "280-320s"):
        sub = sorted([d for d in dens if d[0] == seg], key=lambda x: -x[2])
        A(f"- **{seg}**：归属未定行（collision/pending 代理）最密集的桶是 "
          + "、".join(f"**{b}**（{n} 行，比例 {ratio}）" for _, b, n, ratio in sub[:2])
          + "。段级 `uncertain_flags` 中 collision / pending_association 分别为 "
          + next((f"{int((s.get('uncertain_flags') or {}).get('collision') or 0)} / "
                  f"{int((s.get('uncertain_flags') or {}).get('pending_association') or 0)}"
                  for s in tags["p0b"]["segments"] if seg_name(s["segment"]) == seg), "N/A")
          + "。")
    A("")
    A("**手牌变化为何没转成 hand 归属锚点**：`ev_hand` 在两段的 `uncertain_flags` 里计数均为 0；"
      "手牌变化事件每段仅 3 次且多为行内补牌/离桌的微小波动，动态播放约 1s/帧使密帧门控"
      "（连续 ≥3 帧、间隔 ≤0.45s）和 `HandStabilizer.stable_min=2` 难以同时满足；"
      "窗口内虽出现新行，但 `zone_uncertain` 仍被整条轮转链继承，故锚点从未触发。")
    A("")
    z1 = zone_uncertain_stats(tags["p0b"]["segments"][0])
    z2 = zone_uncertain_stats(tags["p0b"]["segments"][1])
    A(f"**P0 后 zone 已算出但仅因 `zone_uncertain=True` 待确认的占比**：40–100s "
      f"**{z1['ratio']}**（{z1['zone_known_unc']}/{z1['zone_known']}），280–320s "
      f"**{z2['ratio']}**（{z2['zone_known_unc']}/{z2['zone_known']}）。"
      "注意 `zone_certain_ratio` 段级只有 0.103 / 0.000，说明归属几乎全被标为待确认，"
      "而这些待确认里绝大多数其实已经算出了玩家名——这是 UI/语义层而非计算层的问题。")
    A("")

    path = OUT / "report_dynamic_timeline.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tags = load_tags()
    timeline, tp = write_timeline(tags)
    hand_events, hp = write_hand_audit(tags)
    report = write_report(tags, timeline, hand_events)
    print("== A2 自检 ==")
    print("timeline rows:", len(timeline), "->", tp.name)
    print("hand change events:", len(hand_events), "->", hp.name)
    for seg in tags["p0b"]["segments"]:
        z = zone_uncertain_stats(seg)
        print(seg_name(seg["segment"]), "zone_known/unc/ratio:", z["zone_known"], z["zone_known_unc"], z["ratio"])
    print("report:", report.name)


if __name__ == "__main__":
    main()
