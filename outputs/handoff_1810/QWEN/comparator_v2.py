# -*- coding: utf-8 -*-
"""影子 v2 对比器（1810 轮第三版）：判据段 = 真机 60–160s 影子段 vs gt_checked_v1。

口径（派工单逐项）：
- 判据段：真机 1x 影子趟（trace1x_on/shadow_tables_on.json）vs gt_checked_v1（60–160，
  用户校对首跑产物；owner 未校对条目逐条带 owner_unverified=true，一致率分标注）。
- 40–100 / 100–145 缓存（shadow_tables_v2_*）只作回归口径，数字单列、不参与验收。
- C1 锚覆盖双口径：外源（anchor_source=external）/ 含内源（anchor_oid 非空），分源计数。
- C2 错锚率：锚牌名≠行牌名；必须报锚样本量，锚数 <60 标注"无统计意义"。
- C3 双口径并报：行级字面（贪心终态行 ↔ 影子行 同名+首刻±3s）+ track 级覆盖（track_id 存在）。
  影子显式 dropped（门槛拒绝）对应行不算静默丢失——静默丢失 = 行无且 dropped 也无。
- C4 事件/alias 族口径：union-find（supersedes/rename_supersedes/alias_of/claim）归事件族，
  跨族同名+首刻<1s 才计重复；旧牌名口径（不并族）数字保留对照。
- C5：unknown 行 reason_code 覆盖（目标 100%）。
- owner：覆盖率（discard 行有 latest resolution 且 owner∈ZONES）/ 一致率（对 GT 事件
  牌名+时间 ±2s 匹配后 owner 相同；GT owner_unverified 条目另列）。
- 重放确定性：真机证据日志离线两遍哈希相等 + 缓存两遍哈希相等。
- unknown 准入门槛前后：v1（1710 comparator_report.json）vs v2 缓存回归 unknown:discard 行量比。
红线：holdout 280–320 禁入 assert。
用法: .venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/comparator_v2.py
前置: run_1x_pair.py（真机两趟）+ replay_shadow_v2.py（缓存回归）先跑完。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent

GT_CHECKED = ROOT / "outputs/handoff_1720/X3/user_first_run/gt_checked_60-160_gt_v1.json"
GT_V1_PRE = ROOT / "outputs/handoff_1610/GEMMA/gt_prelabel_60_160_gt_v1.json"
MATCH_DT_S = 3.0      # 贪心行 ↔ 影子行 首刻匹配窗口（行级字面）
DUP_DT_S = 1.0        # 影子内部重复判定窗口（事件族/旧口径共用）
GT_DT_S = 2.0         # 影子行 ↔ GT 事件 匹配窗口（GT dedup ±2s 同规则）

ZONES = ("我", "下家", "对家", "上家")


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def gt_events() -> list[dict]:
    d = _load(GT_CHECKED)
    evs = []
    for pid in ("pass_00", "pass_01"):
        for e in d["passes"][pid]["events"]:
            e2 = dict(e)
            e2["_pass"] = pid
            evs.append(e2)
    evs.sort(key=lambda e: (float(e["t"]), str(e["tile"])))
    return evs


def _fam_map(rows: list[dict], links: list[dict]) -> dict[int, int]:
    """union-find 事件族：supersedes / rename_supersedes / alias_of / claim 把 lid 归族。"""
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for r in rows:
        find(r["lid"])
    lid_by_track: dict[int, int] = {}
    for r in rows:
        if r.get("track_id") is not None:
            lid_by_track.setdefault(int(r["track_id"]), r["lid"])
    for l in links:
        k = l["kind"]
        if k not in ("supersedes", "rename_supersedes", "alias_of", "claim"):
            continue
        lids = []
        for side in ("left", "right"):
            ref = l[side]
            tag, val = ref[0], ref[1]
            if tag == "ledger" and val is not None:
                lids.append(int(val))
            elif tag == "track" and val is not None:
                lid = lid_by_track.get(int(val))
                if lid is not None:
                    lids.append(lid)
        for a, b in zip(lids, lids[1:]):
            union(a, b)
    return {lid: find(lid) for lid in parent}


def judge(shadow_tables: dict, greedy_rows: list, gt: list[dict], *, label: str) -> dict:
    assert label != "holdout_280_320", "holdout 禁入"
    rows = shadow_tables["ledger_rows"]
    links = shadow_tables["track_links"]
    dropped = shadow_tables.get("dropped_candidates", [])
    owners = shadow_tables.get("owner_resolutions", [])
    hints = shadow_tables.get("hints", [])
    candidates = shadow_tables.get("candidates", [])

    # 判据口径与 shadow.summary 对齐：被 rename supersede 的旧行不参与行量/覆盖分母
    superseded = {l["left"][1] for l in links
                  if l["kind"] == "rename_supersedes" and l["left"][0] == "ledger"}
    active_rows = [r for r in rows if r["lid"] not in superseded]

    discard = [r for r in active_rows if r["kind"] == "discard"]
    unknown = [r for r in active_rows if r["kind"] == "unknown"]
    meld = [r for r in active_rows if r["kind"] == "meld"]

    # ---- C1 双口径（外源 / 含内源） ----
    ext_anch = [r for r in discard if r.get("anchor_source") == "external"]
    any_anch = [r for r in discard if r.get("anchor_oid")]
    c1_ext = (len(ext_anch) / len(discard)) if discard else 0.0
    c1_any = (len(any_anch) / len(discard)) if discard else 0.0
    hints_ext = [h for h in hints if h.get("src") != "internal"]
    hints_int = [h for h in hints if h.get("src") == "internal"]

    # ---- C2 错锚率 + 样本量 ----
    wrong = [r for r in any_anch if r.get("anchor_tile") and str(r["tile"]) != str(r["anchor_tile"])]
    c2_rate = (len(wrong) / len(any_anch)) if any_anch else 0.0
    n_anchor_samples = len(any_anch)

    # ---- C3 双口径 ----
    def shadow_match_literal(tile: str, first_t: float) -> bool:
        for r in rows:
            if str(r["tile"]) == str(tile) and abs(float(r["first_t"]) - float(first_t)) <= MATCH_DT_S:
                return True
        return False

    def shadow_match_track(track_id) -> bool:
        if track_id is None:
            return True  # 贪心行无 track（占位行）不作 track 级判
        for r in rows:
            if r.get("track_id") == track_id:
                return True
        for c in candidates:
            if c.get("track_id") == track_id:
                return True
        for l in links:
            if (l["left"][0] == "track" and l["left"][1] == track_id) or \
               (l["right"][0] == "track" and l["right"][1] == track_id):
                return True
        return False

    def dropped_match(tile: str, first_t: float) -> bool:
        for d in dropped:
            if str(d.get("tile")) == str(tile) and abs(float(d.get("t_first") or 0) - float(first_t)) <= MATCH_DT_S:
                return True
        return False

    lost_rows = []          # 行级：字面不中 且 dropped 也无 → 真静默丢失
    explicit_drop_hits = 0  # 字面不中但 dropped 显式审计命中
    track_covered = 0
    track_total = 0
    for g in greedy_rows:
        tile, tid, ft = str(g[0]), g[1], float(g[2])
        if tid is not None:
            track_total += 1
            if shadow_match_track(tid):
                track_covered += 1
        if not shadow_match_literal(tile, ft):
            if dropped_match(tile, ft):
                explicit_drop_hits += 1
            elif tile:  # 空牌名占位行（"?"）不构成牌事件
                lost_rows.append([tile, tid, ft])
    c3_row_silent_lost = len(lost_rows)
    c3_track_cov = (track_covered / track_total) if track_total else 1.0

    # ---- C4 事件/族口径 + 旧口径对照 ----
    fam = _fam_map(rows, links)
    flat = sorted(discard + unknown, key=lambda r: (str(r["tile"]), float(r["first_t"])))
    dup_old, dup_fam = [], []
    for a, b in zip(flat, flat[1:]):
        if str(a["tile"]) == str(b["tile"]) and abs(float(a["first_t"]) - float(b["first_t"])) < DUP_DT_S:
            dup_old.append((a["lid"], b["lid"], a["tile"], a["first_t"], b["first_t"]))
            if fam.get(a["lid"], a["lid"]) != fam.get(b["lid"], b["lid"]):
                dup_fam.append((a["lid"], b["lid"], a["tile"], a["first_t"], b["first_t"]))

    # ---- C5 ----
    coded = [r for r in unknown if r.get("reason_code")]
    c5 = (len(coded) / len(unknown)) if unknown else 1.0

    # ---- owner 覆盖率 / 一致率（vs GT，owner_unverified 标注） ----
    latest: dict[int, dict] = {}
    for o in owners:
        latest[o["lid"]] = o          # append-only 消费视图：每 lid 最后一条
    covered, contradict = 0, 0
    agree_n = agree_d = 0
    agree_unver_n = agree_unver_d = 0
    agree_res_n = agree_res_d = 0      # 一致率（只算影子已落定 owner 的行）
    owner_detail = []
    for r in discard:
        res = latest.get(r["lid"])
        owner = str(res["owner"]) if res else ""
        resolved = owner in ZONES
        if resolved:
            covered += 1
        if res and res.get("contradiction"):
            contradict += 1
        # GT 匹配：同名 ±GT_DT_S（贪心最近）
        best = None
        for e in gt:
            if str(e["tile"]) != str(r["tile"]) or str(e["tile"]) == "?":
                continue
            dt = abs(float(e["t"]) - float(r["first_t"]))
            if dt <= GT_DT_S and (best is None or dt < best[0]):
                best = (dt, e)
        if best is not None:
            e = best[1]
            gt_owner = str(e["owner"])
            ok = (owner == gt_owner)
            if e.get("owner_unverified"):
                agree_unver_d += 1
                agree_unver_n += 1 if ok else 0
            else:
                agree_d += 1
                agree_n += 1 if ok else 0
            if resolved:
                agree_res_d += 1
                agree_res_n += 1 if ok else 0
            owner_detail.append({"lid": r["lid"], "tile": r["tile"], "first_t": r["first_t"],
                                 "owner": owner, "source": res.get("source") if res else "",
                                 "conf": res.get("confidence") if res else 0.0,
                                 "gt_t": e["t"], "gt_owner": gt_owner,
                                 "gt_owner_unverified": bool(e.get("owner_unverified")),
                                 "agree": ok})
    c_owner_cov = (covered / len(discard)) if discard else 0.0

    reason_breakdown: dict[str, int] = {}
    for r in unknown:
        reason_breakdown[r["reason_code"] or "<无>"] = reason_breakdown.get(r["reason_code"] or "<无>", 0) + 1
    drop_breakdown: dict[str, int] = {}
    for d in dropped:
        drop_breakdown[d.get("reason") or "<无>"] = drop_breakdown.get(d.get("reason") or "<无>", 0) + 1

    return {
        "label": label,
        "rows_discard": len(discard), "rows_unknown": len(unknown), "rows_meld": len(meld),
        "rows_dropped": len(dropped),
        "hints_external": len(hints_ext), "hints_internal": len(hints_int),
        "hints_consumed": sum(1 for h in hints if h.get("consumed_by")),
        "hints_expired": sum(1 for h in hints if h.get("expired")),
        "hints_f8_expired": sum(1 for h in hints if h.get("f8_expired")),
        "c1_ext_anchor_rows": len(ext_anch), "c1_ext_coverage": round(c1_ext, 4),
        "c1_any_anchor_rows": len(any_anch), "c1_any_coverage": round(c1_any, 4),
        "c1_target_ge_0.15_ext": c1_ext >= 0.15, "c1_target_ge_0.15_any": c1_any >= 0.15,
        "c2_wrong_anchor_rows": len(wrong), "c2_wrong_anchor_rate": round(c2_rate, 4),
        "c2_anchor_sample_n": n_anchor_samples,
        "c2_statistically_meaningful": n_anchor_samples >= 60,
        "c2_target_le_0.05": c2_rate <= 0.05,
        "c3_greedy_terminal_rows": len(greedy_rows),
        "c3_row_silent_lost": c3_row_silent_lost,
        "c3_row_lost_detail": lost_rows[:20],
        "c3_explicit_drop_hits": explicit_drop_hits,
        "c3_row_target_eq_0": c3_row_silent_lost == 0,
        "c3_track_total": track_total, "c3_track_covered": track_covered,
        "c3_track_coverage": round(c3_track_cov, 4),
        "c4_dup_event_family_pairs": len(dup_fam),
        "c4_event_detail": dup_fam[:20],
        "c4_event_target_eq_0": len(dup_fam) == 0,
        "c4_dup_legacy_tile_pairs": len(dup_old),
        "c4_legacy_detail": dup_old[:20],
        "c5_unknown_coded": len(coded), "c5_reason_coverage": round(c5, 4),
        "c5_target_eq_1": c5 == 1.0,
        "owner_covered_discards": covered, "owner_coverage": round(c_owner_cov, 4),
        "owner_contradictions": contradict,
        "owner_agree_vs_gt_checked": agree_n, "owner_agree_denom": agree_d,
        "owner_agree_rate": round(agree_n / agree_d, 4) if agree_d else None,
        "owner_agree_vs_gt_unverified": agree_unver_n, "owner_agree_unver_denom": agree_unver_d,
        "owner_agree_unverified_rate": round(agree_unver_n / agree_unver_d, 4) if agree_unver_d else None,
        "owner_agree_resolved": agree_res_n, "owner_agree_resolved_denom": agree_res_d,
        "owner_agree_resolved_rate": round(agree_res_n / agree_res_d, 4) if agree_res_d else None,
        "owner_detail": owner_detail[:40],
        "reason_breakdown": reason_breakdown, "drop_breakdown": drop_breakdown,
    }


def main() -> int:
    gt = gt_events()
    # gt_note 动态读 declaration（R14 修正：原硬编码"102 条 owner 未校对"系 GT 滚动期陈旧文案，
    # 定版后实际计数=0，随校对会话动态变化不得写死）。判据逻辑零改动。
    _decl = _load(GT_CHECKED).get("owner_unverified_declaration") or {}
    _unver = _decl.get("owner_unverified_count", "?")
    _sha16 = __import__("hashlib").sha256(GT_CHECKED.read_bytes()).hexdigest()[:16]
    out: dict = {"gt_file": str(GT_CHECKED.relative_to(ROOT)), "gt_events_total": len(gt),
                 "gt_sha256_16": _sha16,
                 "gt_note": (f"gt_checked_v1（GT 定版，sha16 {_sha16}）；owner_unverified_count={_unver}"
                             f"（动态读 declaration）；派工单口径 gt 命名合规：判据只用 gt_checked_v1，"
                             f"未混 gt_v1/gt_v2 预标"),
                 "sections": {}}

    # 1) 判据段：真机影子（60–160）。权威表=离线重放（带 flush，两遍哈希相等）；
    #    在线 dump（旧 finalize 无 flush + worker 尾帧竞态）保留作对照，不参与判据。
    on_tables_p = HERE / "trace1x_on" / "shadow_tables_offline.json"
    on_tables_legacy = HERE / "trace1x_on" / "shadow_tables_on.json"
    on_meta_p = HERE / "trace1x_on" / "trace_meta_on.json"
    if on_tables_p.exists() and on_meta_p.exists():
        tables = _load(on_tables_p)
        meta = _load(on_meta_p)
        greedy = [[g[0], g[1], g[3]] for g in (meta.get("greedy_final") or [])
                  if g[1] is not None]  # 真机贪心终态 [tile, track_id, seq, first_t, claimed, owner, owner_source]
        # 判据段裁到 60–160（真机段本就在此窗内，防御性过滤）
        greedy = [g for g in greedy if 60.0 <= float(g[2]) <= 160.0]
        res = judge(tables, greedy, [e for e in gt if 60.0 <= float(e["t"]) <= 160.0],
                    label="live_60_160_vs_gt_checked_v1")
        res["wall_total_s"] = meta.get("wall_total_s")
        res["n_worker_frames"] = meta.get("n_worker_frames")
        res["worker_fps"] = meta.get("worker_fps")
        res["hook_timing_ms"] = meta.get("hook_timing_ms")
        out["sections"]["live_60_160"] = res
    else:
        out["sections"]["live_60_160"] = {"status": "MISSING — 先跑 run_1x_pair.py"}

    # 2) 钩子耗时增量（on/off 两趟吞吐对比）
    off_meta_p = HERE / "trace1x_off" / "trace_meta_off.json"
    if on_meta_p.exists() and off_meta_p.exists():
        m_on, m_off = _load(on_meta_p), _load(off_meta_p)
        f_on, f_off = m_on.get("n_worker_frames") or 0, m_off.get("n_worker_frames") or 0
        w_on, w_off = m_on.get("wall_total_s") or 0, m_off.get("wall_total_s") or 0
        fps_on = f_on / w_on if w_on else 0.0
        fps_off = f_off / w_off if w_off else 0.0
        out["sections"]["hook_overhead"] = {
            "on_frames": f_on, "on_wall_s": w_on, "on_fps": round(fps_on, 4),
            "off_frames": f_off, "off_wall_s": w_off, "off_fps": round(fps_off, 4),
            "fps_delta_pct": round((fps_on - fps_off) / fps_off * 100, 2) if fps_off else None,
            "hook_self_ms": (m_on.get("hook_timing_ms") or {}),
            "note": "on 趟 hook 自计每帧耗时 + 两趟 worker 吞吐对比（同段同 preset）；单帧增量=自计值，系统增量=吞吐差",
        }
    else:
        out["sections"]["hook_overhead"] = {"status": "MISSING — 先跑 run_1x_pair.py（on/off 两趟）"}

    # 3) 缓存回归（只作回归口径，不参与验收）
    for name in ("dense_40_100", "sparse_40_100", "dense_100_145"):
        tp = HERE / f"shadow_tables_v2_{name}.json"
        gp = HERE / f"greedy_rows_v2_{name}.json"
        if not tp.exists():
            out["sections"][f"cache_{name}"] = {"status": "MISSING — 先跑 replay_shadow_v2.py"}
            continue
        tables = _load(tp)
        greedy = _load(gp)
        if len(greedy) == 2 and not isinstance(greedy[0], list):
            greedy = greedy[1]
        # 缓存段不配 GT 判据（40–100 属离线好段），GT 传空仅出影子内部判据
        res = judge(tables, greedy, [], label=f"cache_{name}(回归口径,非验收)")
        out["sections"][f"cache_{name}"] = res

    # 4) unknown 门槛前后对比（v1 1710 vs v2 缓存回归）
    v1p = ROOT / "outputs/handoff_1710/QWEN/comparator_report.json"
    if v1p.exists():
        v1 = _load(v1p)
        cmp_table = {}
        for name in ("dense_40_100", "sparse_40_100", "dense_100_145"):
            v1r = v1.get(name) or {}
            v2r = out["sections"].get(f"cache_{name}") or {}
            if "rows_unknown" not in v1r or "rows_unknown" not in v2r:
                continue
            cmp_table[name] = {
                "v1_unknown": v1r["rows_unknown"], "v1_discard": v1r["rows_discard"],
                "v1_ratio_unknown_discard": round(v1r["rows_unknown"] / max(1, v1r["rows_discard"]), 3),
                "v2_unknown": v2r["rows_unknown"], "v2_discard": v2r["rows_discard"],
                "v2_dropped": v2r.get("rows_dropped"),
                "v2_ratio_unknown_discard": round(v2r["rows_unknown"] / max(1, v2r["rows_discard"]), 3),
                "v2_silent_lost": v2r.get("c3_row_silent_lost"),
            }
        out["sections"]["unknown_gate_before_after"] = cmp_table

    (HERE / "comparator_v2_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
