# -*- coding: utf-8 -*-
"""owner 相位偏移一格特征分析（1810 第八轮，纯分析不调参）。

问题：影子 owner 落定与 GT 标注的矛盾是否呈"相位偏移一格"特征——
即 offset = (shadow_idx - gt_idx) mod 4 集中在 ±1（轮转种子/方向约定差一席），
还是随机散布（感知/轮转链噪声）。

口径（与 comparator_v2 完全一致，不改代码只读产物）：
- 判据段表 = trace1x_on/shadow_tables_offline.json（离线权威表）
- GT = gt_checked_v1（pass_00+pass_01 并表，同名 ±2.0s 贪心最近匹配）
- 消费视图 = 每 lid 最后一条 OwnerResolution（append-only）
- superseded 行从活跃分母排除（与 comparator 对齐）
- GT owner_unverified 层单独统计（未核条数动态读取 gt 文件 declaration——结论标注"待 GT 校对后复判"）

座位序：我=0 下家=1 对家=2 上家=3（生产 ZONES 同序）。
输出：offset 分布（全量/已校/未校/按 source 分层）、时序相位链、contradiction 行 offset、
      seed 约定对照（GT owner_source=turn 事件 vs 影子 seed=_next_of(last_player)）。
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2].parents[0]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HERE = Path(__file__).resolve().parent
SHADOW = HERE / "trace1x_on" / "shadow_tables_offline.json"
GT_CHECKED = ROOT / "outputs/handoff_1720/X3/user_first_run/gt_checked_60-160_gt_v1.json"
OUT = HERE / "owner_phase_offset_report.json"

ZONES = ["我", "下家", "对家", "上家"]
ZIDX = {z: i for i, z in enumerate(ZONES)}
GT_DT_S = 2.0


def gt_events() -> list[dict]:
    d = json.loads(GT_CHECKED.read_text(encoding="utf-8"))
    evs = []
    for pid in ("pass_00", "pass_01"):
        for e in d["passes"][pid]["events"]:
            e2 = dict(e)
            e2["_pass"] = pid
            evs.append(e2)
    evs.sort(key=lambda e: (float(e["t"]), str(e["tile"])))
    return evs


def main() -> None:
    tables = json.loads(SHADOW.read_text(encoding="utf-8"))
    rows = tables["ledger_rows"]
    links = tables["track_links"]
    owners = tables["owner_resolutions"]
    gt = gt_events()

    # superseded 行排除——与 comparator_v2 逐点同口径：rename_supersedes link 的 left ledger lid
    superseded = {l["left"][1] for l in links
                  if l["kind"] == "rename_supersedes" and l["left"][0] == "ledger"}
    discard = [r for r in rows
               if r.get("kind") == "discard" and r["lid"] not in superseded]

    latest: dict[int, dict] = {}
    for o in owners:
        latest[o["lid"]] = o

    pairs = []          # 每对匹配（影子行↔GT 事件）
    unmatched_rows = 0
    for r in discard:
        res = latest.get(r["lid"])
        owner = str(res["owner"]) if res else ""
        best = None
        for e in gt:
            if str(e["tile"]) != str(r["tile"]) or str(e["tile"]) == "?":
                continue
            dt = abs(float(e["t"]) - float(r["first_t"]))
            if dt <= GT_DT_S and (best is None or dt < best[0]):
                best = (dt, e)
        if best is None:
            unmatched_rows += 1
            continue
        e = best[1]
        gt_owner = str(e["owner"])
        sh_idx = ZIDX.get(owner, -1)
        gt_idx = ZIDX.get(gt_owner, -1)
        off = (sh_idx - gt_idx) % 4 if sh_idx >= 0 and gt_idx >= 0 else None
        pairs.append({
            "lid": r["lid"], "tile": r["tile"], "first_t": round(float(r["first_t"]), 2),
            "shadow_owner": owner, "shadow_source": (res or {}).get("source", ""),
            "shadow_conf": (res or {}).get("confidence", 0.0),
            "contradiction": bool((res or {}).get("contradiction")),
            "gt_t": e["t"], "gt_owner": gt_owner,
            "gt_owner_source": e.get("owner_source", ""),
            "gt_owner_unverified": bool(e.get("owner_unverified")),
            "gt_conf": e.get("conf", ""),
            "agree": owner == gt_owner, "offset": off,
        })

    def dist(sub: list[dict]) -> dict:
        c = Counter(p["offset"] for p in sub)
        n = sum(1 for p in sub if p["offset"] is not None)
        d = {str(k): c.get(k, 0) for k in (0, 1, 2, 3)}
        d["off_+1(逆下家)"] = c.get(1, 0)
        d["off_-1(逆上家)=+3"] = c.get(3, 0)
        d["n"] = n
        if n:
            d["agree(0)"] = round(c.get(0, 0) / n, 4)
            d["pm1(±1格)"] = round((c.get(1, 0) + c.get(3, 0)) / n, 4)
            d["opposite(+2)"] = round(c.get(2, 0) / n, 4)
        return d

    verified = [p for p in pairs if not p["gt_owner_unverified"]]
    unver = [p for p in pairs if p["gt_owner_unverified"]]
    resolved = [p for p in pairs if p["shadow_owner"] in ZIDX]
    contrad = [p for p in pairs if p["contradiction"]]

    by_source: dict[str, dict] = {}
    for src in sorted({p["shadow_source"] for p in resolved}):
        by_source[src] = dist([p for p in resolved if p["shadow_source"] == src])

    # GT 侧 source 分层（turn 推定 vs 观测）
    by_gt_source: dict[str, dict] = {}
    for src in sorted({p["gt_owner_source"] for p in pairs}):
        by_gt_source[src] = dist([p for p in pairs if p["gt_owner_source"] == src])

    # 时序相位链：连续匹配对的 offset 是否稳定（同段恒定偏移 vs 逐行翻转）
    pairs_sorted = sorted(pairs, key=lambda p: p["first_t"])
    seq = [p["offset"] for p in pairs_sorted if p["offset"] is not None]
    runs = []
    for off in seq:
        if runs and runs[-1][0] == off:
            runs[-1][1] += 1
        else:
            runs.append([off, 1])
    runs = [(o, n) for o, n in runs if o is not None]

    # 轮转链诊断：两侧各自相邻步进（正常轮转=+1 mod 4）+ offset 变化点归因。
    # 若两侧均轮转一致但 offset 不恒定 → 轮转链在个别点错格（漏行/漏 GT 事件/undo），
    # 而非全局 seed 相位差一席。
    rs = [p for p in pairs_sorted if p["shadow_owner"] in ZIDX]
    gs = [p for p in pairs_sorted if p["gt_owner"] in ZIDX]
    sh_steps: Counter = Counter()
    gt_steps: Counter = Counter()
    for a, b in zip(rs, rs[1:]):
        sh_steps[(ZIDX[b["shadow_owner"]] - ZIDX[a["shadow_owner"]]) % 4] += 1
    for a, b in zip(gs, gs[1:]):
        gt_steps[(ZIDX[b["gt_owner"]] - ZIDX[a["gt_owner"]]) % 4] += 1

    offset_changes = []
    for a, b in zip(pairs_sorted, pairs_sorted[1:]):
        if a["offset"] is None or b["offset"] is None or a["offset"] == b["offset"]:
            continue
        dt = b["first_t"] - a["first_t"]
        dsh = ((ZIDX.get(b["shadow_owner"], -1) - ZIDX.get(a["shadow_owner"], -1)) % 4
               if a["shadow_owner"] in ZIDX and b["shadow_owner"] in ZIDX else None)
        dgt = ((ZIDX[b["gt_owner"]] - ZIDX[a["gt_owner"]]) % 4)
        # 归因分类：影子侧步进异常（dsh!=1）而 GT 侧步进正常 → 影子错格；反之 GT 侧
        if dsh is not None and dsh != 1 and dgt == 1:
            cause = "shadow_step_anomaly"
        elif dsh == 1 and dgt != 1:
            cause = "gt_step_anomaly(漏采/标注)"
        elif dsh is not None and dsh != 1 and dgt != 1:
            cause = "both_anomaly"
        else:
            cause = "same_step_diff_tilechain"  # 两侧都正常 +1 步进但 offset 变了=跨不同牌名链/时间跳
        offset_changes.append({
            "from_lid": a["lid"], "to_lid": b["lid"], "dt_s": round(dt, 2),
            "from_offset": a["offset"], "to_offset": b["offset"],
            "shadow_step": dsh, "gt_step": dgt, "cause": cause,
        })
    cause_dist = Counter(c["cause"] for c in offset_changes)

    # GT 未核计数动态读取（校对会话滚动中，不硬编码）
    try:
        gt_raw = json.loads(GT_CHECKED.read_text(encoding="utf-8"))
        unver_cnt = (gt_raw.get("owner_unverified_declaration") or {}).get("owner_unverified_count", "?")
    except Exception:
        unver_cnt = "?"

    report = {
        "purpose": "相位偏移一格特征分析（纯分析，不调参，结论待 GT owner 校对后复判）",
        "caliber": "判据段=真机60-160离线权威表 vs gt_checked_v1；同名±2.0s贪心；每lid最后一条resolution；superseded排除",
        "n_discard_active": len(discard),
        "n_matched_gt": len(pairs),
        "n_unmatched_rows": unmatched_rows,
        "offset_dist_all": dist(pairs),
        "offset_dist_gt_verified": dist(verified),
        "offset_dist_gt_unverified": dist(unver),
        "offset_dist_shadow_resolved": dist(resolved),
        "offset_dist_by_shadow_source": by_source,
        "offset_dist_by_gt_owner_source": by_gt_source,
        "offset_dist_contradiction_rows": dist(contrad),
        "phase_runs": [{"offset": o, "len": n} for o, n in runs],
        "rotation_step_dist_shadow": {str(k): v for k, v in sorted(sh_steps.items())},
        "rotation_step_dist_gt": {str(k): v for k, v in sorted(gt_steps.items())},
        "offset_change_points": offset_changes,
        "offset_change_cause_dist": dict(cause_dist),
        "contradiction_rows": [
            {"lid": p["lid"], "tile": p["tile"], "first_t": p["first_t"],
             "shadow_owner": p["shadow_owner"], "source": p["shadow_source"],
             "gt_owner": p["gt_owner"], "offset": p["offset"],
             "gt_unverified": p["gt_owner_unverified"]}
            for p in contrad],
        "detail": pairs,
        "caveat": ("GT owner 绝大多数 owner_source=turn 且 owner_unverified=true（当前未核 %s 条，"
                   "校对会话滚动中）——本表所有一致率/偏移分布均为『影子 vs 未校对GT』口径，"
                   "不构成 owner 求解质量的最终判读；待 GT owner 校对完成后以同脚本复判。") % unver_cnt,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"matched {len(pairs)}/{len(discard)} active discard rows; unmatched={unmatched_rows}")
    for k in ("offset_dist_all", "offset_dist_gt_verified", "offset_dist_gt_unverified",
              "offset_dist_shadow_resolved", "offset_dist_contradiction_rows"):
        print(k, json.dumps(report[k], ensure_ascii=False))
    print("by_shadow_source:")
    for s, d in report["offset_dist_by_shadow_source"].items():
        print(" ", s, json.dumps(d, ensure_ascii=False))
    print("by_gt_owner_source:")
    for s, d in report["offset_dist_by_gt_owner_source"].items():
        print(" ", s, json.dumps(d, ensure_ascii=False))
    print("phase_runs:", json.dumps(report["phase_runs"], ensure_ascii=False))
    print("written:", OUT)


if __name__ == "__main__":
    main()
