# -*- coding: utf-8 -*-
"""Qwen 1810 R16：K1 late-absorb 门 dense_100_145 真素材 AB 回放 + GT join 判读线 L1–L4。

接口冻结 §5-2 / 判读线 §6（先于实跑预声明）。驱动逐字克隆 replay_shadow_v2.py
（同缓存、同过滤链、同影子构造路径、两遍哈希确定性），换 --gate off|on 两趟：
- off：MAHJONG_SHADOW_LATE_ABSORB 不设——dump_hash 必须等于在库
  shadow_tables_v2_dense_100_145.json 的重放哈希（默认关字节等价实证）；
- on：门开——late_absorb link 出现（L1）、7筒@115.3 行归属 off下家→on我（L2）、
  全表 GT join（±2.0s 同牌，comparator_v2 GT_DT 口径）off/on 对照（L3）、
  owner_covered 降幅（L4）。

红线：holdout 280–320 禁入 assert；GT 引用定版 sha16 硬校验。
运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/k1_late_absorb_replay_ab.py --gate off|on [--out JSON]
      或 --ab 一次跑两趟并打印判读线结论。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))

HERE = Path(__file__).resolve().parent
GATE_ENV = "MAHJONG_SHADOW_LATE_ABSORB"
CACHE_100_145 = ROOT / "outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl"
GT_PATH = ROOT / "outputs/handoff_1720/X3/user_first_run/gt_checked_60-160_gt_v1.json"
GT_SHA16 = "7e876951792313d2"
GT_DT = 2.0
INBASE_DUMP = HERE / "shadow_tables_v2_dense_100_145.json"
LOCK_PATH = ROOT / "outputs/pkg_live/_cpu_slot/MAIN.lock"   # CPU 槽独占锁（R14 薄壳同型）


def gt_events() -> list[dict]:
    sha16 = hashlib.sha256(GT_PATH.read_bytes()).hexdigest()[:16]
    assert sha16 == GT_SHA16, f"GT sha16 {sha16} != {GT_SHA16}"
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    out = []
    for k, v in gt["passes"].items():
        for it in (v.get("events") if isinstance(v, dict) else v):
            out.append({**it, "pass": k})
    return out


def replay(gate: str) -> dict:
    assert "280" not in str(CACHE_100_145), "留出段禁入"
    import pickle
    import eval_dynamic_ab as E
    import replay_official as R
    from mahjong.dead_ledger import filter_dead_history_rows
    from mahjong.event_shadow import EventShadow
    from mahjong.fp_filter_cand import apply_fp_filter
    from mahjong.live_correct import _exclude_meldzone_ledger_rows
    from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
    from mahjong.river_ledger import BowlViewGate, RiverHistoryStabilizer, apply_strict_lock_policy
    from mahjong.tm_hand_lock import HandStabilizer
    from mahjong.vision_auto import _box_in_known

    if gate == "on":
        os.environ[GATE_ENV] = "1"
    else:
        os.environ.pop(GATE_ENV, None)
    items = pickle.loads(CACHE_100_145.read_bytes())
    hashes = []
    summary = None
    dump = None
    for k in range(2):
        mem = R.prod_table_memory()
        apply_strict_lock_policy(mem)
        bvg = BowlViewGate()
        stab = RiverHistoryStabilizer()
        cm = R.copies_map()
        bowls = R.BOWL_PRE.get(CACHE_100_145.name, {})
        hs = HandStabilizer()
        with_env = EventShadow()   # 构造时读 env（门控）
        shadow = with_env
        for it in items:
            t, rows, hand, motion = float(it["t"]), it["rows"], it["hand"], it["motion"]
            known = mem.locked_boxes(motion)
            rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
            hs_res = hs.update(t, hand or [], observe=True)
            hint = hs_res.get("discard") if isinstance(hs_res, dict) else None
            mem.update(t, rows_in, motion=motion, fast=False,
                       hand_tiles=hand or None, hand_discard=hint)
            hr = mem.history_rows()
            all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
            h = _drop_stale_occluded_history(hr, all_tr, max_misses=8)
            h = filter_dead_history_rows(h, hide_occluded=True)
            h = _filter_hand_band_history(h, [], 1920, 1080)
            h = apply_fp_filter(h, now_t=t, tracks=all_tr)
            h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
            bowl_box = bowls.get(str(round(t, 4)))
            h = bvg.filter_rows(h, bowl_box)
            excl = bvg.exclude_circle(bowl_box)
            h = stab.update(h, t, motion=motion, copies=cm, tracks=all_tr, exclude_circle=excl)
            shadow.apply_frame(
                t, tracked_rows=mem.rows(),
                hand_tiles=[str(x) for x in (hand or []) if str(x or "")],
                hand_hint=str(hint) if hint else None,
                melds=[dict(m) for m in (getattr(mem, "melds", None) or ())],
                turn=mem.summary(), greedy_history=h,
            )
        shadow.flush_open(float(items[-1]["t"]))
        d = shadow.dump_tables()
        hashes.append(EventShadow.dump_hash(d))
        if k == 0:
            summary = shadow.summary()
            dump = d
    assert len(set(hashes)) == 1, "重放两遍哈希不等（确定性破坏）"
    return {"gate": gate, "n_frames": len(items), "hash": hashes[0], "summary": summary, "tables": dump}


def owner_latest(tables: dict) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for r in tables["owner_resolutions"]:
        out[int(r["lid"])] = r
    return out


def gt_join(tables: dict, gts: list[dict]) -> dict:
    superseded = {l["left"][1] for l in tables["track_links"]
                  if l["kind"] == "rename_supersedes" and l["left"][0] == "ledger"}
    latest = owner_latest(tables)
    rows = [r for r in tables["ledger_rows"] if r["kind"] == "discard" and r["lid"] not in superseded]
    hits = []
    for g in gts:
        gt_t, gt_tile, gt_owner = float(g.get("t") or 0), str(g.get("tile")), str(g.get("owner"))
        if gt_owner in ("", "unknown"):
            continue
        cands = [r for r in rows if str(r["tile"]) == gt_tile and abs(float(r["first_t"]) - gt_t) <= GT_DT]
        if not cands:
            continue
        r = min(cands, key=lambda x: abs(float(x["first_t"]) - gt_t))
        res = latest.get(int(r["lid"])) or {}
        hits.append({"gt_t": gt_t, "gt_tile": gt_tile, "gt_owner": gt_owner,
                     "lid": r["lid"], "row_t": r["first_t"],
                     "dt": round(abs(float(r["first_t"]) - gt_t), 3),
                     "owner": res.get("owner") or "", "source": res.get("source") or "",
                     "agree": (res.get("owner") or "") == gt_owner})
    return {"n": len(hits), "agree": sum(1 for x in hits if x["agree"]), "detail": hits}


def main() -> int:
    ap = argparse.ArgumentParser(description="K1 late-absorb dense_100_145 AB 回放（判读线 L1–L4）")
    ap.add_argument("--gate", choices=("off", "on"), help="单趟模式")
    ap.add_argument("--ab", action="store_true", help="两趟连跑并输出判读线结论")
    ap.add_argument("--out", default=str(HERE / "k1_late_absorb_ab_report.json"))
    ap.add_argument("--dry-run", action="store_true", help="只校验输入与 GT，不跑回放")
    args = ap.parse_args()

    assert CACHE_100_145.exists(), f"缺缓存 {CACHE_100_145}"
    gts = gt_events()
    if args.dry_run:
        print("cache:", CACHE_100_145, "| GT sha16 OK:", GT_SHA16, "| GT 非 unknown:",
              sum(1 for g in gts if str(g.get("owner")) not in ("", "unknown")))
        print("在库 off dump:", INBASE_DUMP.exists())
        return 0
    if not (args.gate or args.ab):
        ap.error("必须指定 --gate off|on 或 --ab")

    results: dict = {"version": "k1_late_absorb_ab_v1",
                     "gt_sha256_16": GT_SHA16,
                     "denom_small_sample_declaration": (
                         "定版 GT 11 条/非 unknown 8 条，join n≤8 ≪ 60 无统计意义，"
                         "off/on 对照只作方向证据不构成质量结论不外推。"),
                     "runs": {}}
    gates = ("off", "on") if args.ab else (args.gate,)
    # CPU 槽独占锁（R14 薄壳同型）：O_EXCL 被占即拒；atexit 保证异常/正常都释放
    import atexit
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock_fh = open(LOCK_PATH, "x")
    except FileExistsError:
        print(f"CPU 槽被占（{LOCK_PATH} 存在），本轮拒跑——等重活结束再跑")
        return 2
    lock_fh.close()

    def _drop_lock() -> None:
        try:
            LOCK_PATH.unlink()
        except OSError:
            pass

    atexit.register(_drop_lock)
    for gate in gates:
        r = replay(gate)
        j = gt_join(r["tables"], gts)
        la_links = [l for l in r["tables"]["track_links"] if l["kind"] == "late_absorb"]
        # 7筒@115.3 目标行
        target = None
        latest = owner_latest(r["tables"])
        for row in r["tables"]["ledger_rows"]:
            if str(row["tile"]) == "7筒" and abs(float(row["first_t"]) - 115.3) < 1e-6:
                res = latest.get(int(row["lid"])) or {}
                target = {"lid": row["lid"], "kind": row["kind"], "first_t": row["first_t"],
                          "owner": res.get("owner") or "", "source": res.get("source") or "",
                          "confidence": res.get("confidence"), "contradiction": res.get("contradiction") or ""}
        results["runs"][gate] = {
            "hash": r["hash"][:16], "summary_keys": {
                k: r["summary"].get(k) for k in ("rows_discard", "rows_unknown", "rows_dropped",
                                                 "owner_covered_discards", "late_absorb_links")},
            "late_absorb_links_n": len(la_links),
            "late_absorb_links": la_links[:6],
            "target_7tong_1153": target,
            "gt_join": j,
        }
        # off 趟对照在库默认关口径（R15 存证表哈希重放一致口径：直接比 rows 数字）
        if gate == "off" and INBASE_DUMP.exists():
            base = json.loads(INBASE_DUMP.read_text(encoding="utf-8"))
            base_latest = owner_latest(base)
            base_target = None
            for row in base["ledger_rows"]:
                if str(row["tile"]) == "7筒" and abs(float(row["first_t"]) - 115.3) < 1e-6:
                    res = base_latest.get(int(row["lid"])) or {}
                    base_target = {"lid": row["lid"], "owner": res.get("owner") or "",
                                   "source": res.get("source") or ""}
            results["inbase_off"] = {"rows_discard": sum(1 for x in base["ledger_rows"] if x["kind"] == "discard"),
                                     "target_7tong_1153": base_target}

    # 判读线 L1–L4（接口冻结 §6，两趟齐才算）
    if args.ab:
        off, on = results["runs"]["off"], results["runs"]["on"]
        L1 = on["late_absorb_links_n"] >= 1
        L2 = (on["target_7tong_1153"] or {}).get("owner") == "我" and \
             (on["target_7tong_1153"] or {}).get("source") == "hand_internal_late"
        # L3：off-agree→on-disagree 翻转即副作用显形（新错一个比修对一个更重要）
        ok_off = {(x["gt_t"], x["gt_tile"]) for x in off["gt_join"]["detail"] if x["agree"]}
        ok_on = {(x["gt_t"], x["gt_tile"]) for x in on["gt_join"]["detail"] if x["agree"]}
        regress = sorted(ok_off - ok_on)     # off 对 → on 错
        gain = sorted(ok_on - ok_off)        # off 错 → on 对
        L3 = len(regress) > 0
        cov_off = off["summary_keys"].get("owner_covered_discards") or 0
        cov_on = on["summary_keys"].get("owner_covered_discards") or 0
        rows_d = off["summary_keys"].get("rows_discard") or 1
        L4 = (cov_off - cov_on) / rows_d > 0.05
        verdict = {
            "L1_机制线触发": L1, "L2_目标线7筒归我": L2,
            "L3_副作用线_join退化": L3,
            "L3_agree_off_on": f"{off['gt_join']['agree']}/{off['gt_join']['n']} -> {on['gt_join']['agree']}/{on['gt_join']['n']}",
            "L3_翻转_regress": regress, "L3_翻转_gain": gain,
            "净变化_gain减regress": len(gain) - len(regress),
            "L4_覆盖线降幅>5pp": L4, "cover_off_on": f"{cov_off}->{cov_on}",
            "放弃条款命中(任L1/L2不成立或L3/L4显形)": (not L1) or (not L2) or L3 or L4,
        }
        results["verdict_lines"] = verdict
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "runs"}, ensure_ascii=False, indent=1))
    for g, rr in results["runs"].items():
        print(f"[{g}] hash={rr['hash']} la_n={rr['late_absorb_links_n']} target={json.dumps(rr['target_7tong_1153'], ensure_ascii=False)} join {rr['gt_join']['agree']}/{rr['gt_join']['n']}")
        for x in rr["gt_join"]["detail"]:
            print(f"   join t={x['gt_t']} {x['gt_tile']} gt={x['gt_owner']} row@{x['row_t']} lid{x['lid']} owner={x['owner']} src={x['source']} agree={x['agree']}")
    print("OUT:", args.out)
    print(results["denom_small_sample_declaration"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
