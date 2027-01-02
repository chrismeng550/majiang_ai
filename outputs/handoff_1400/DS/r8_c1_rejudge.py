# -*- coding: utf-8 -*-
"""R8#3：C1 复判一键脚本（gate OPEN 后跑影子 confirmed discard × gt_checked owner 一致率）。

判读口径（DS R5-R7 三轮对账链延续，对账标准态=MAHJONG_SHADOW_CONFIRM_GATE=1）：
- 影子侧：dense_100_145 生产链重放（build_obs 双态），取 confirmed_rows() 门开态
  discard 行 + owner_resolutions 最新归属（按 lid 取最后一条）；
- GT 侧：gt_checked_60-160_gt_v1.json（gate OPEN 后由用户重导出覆盖同路径），
  逐条 (t, tile, owner)，owner_unverified 全核完才放行（gate 严格语义复用）；
- join：(tile, |Δt|≤1.0s)（owner 对账接口同款口径，reconcile_1740 §owner join），
  每 GT 条目取最近一条影子行；
- C1 判据：owner 一致率 = agree / (agree+disagree)，分母不含 unknown/未 join 行
  （分母口径如实并列出 agree/disagree/unjoined/unknown 计数，不静默）。
- gate BLOCKED 时如实退出（exit 2），不出一致率数字（判读前置门纪律）。

本脚本 gate BLOCKED 自测：用当前 BLOCKED 产物验证退出路径；OPEN 路径用合成
gt_checked（临时目录，不碰真实产物）自测 join 与判据计算。
运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r8_c1_rejudge.py
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "handoff_1610" / "DD"))
sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))       # eval_dynamic_ab
sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))  # replay_official
sys.path.insert(0, str(HERE))

GT_PATH = ROOT / "outputs" / "handoff_1720" / "X3" / "user_first_run" / "gt_checked_60-160_gt_v1.json"
SMOKE = ROOT / "tools" / "gt_review" / "ds_consumer_smoke.py"
SEG = "dense_100_145"
OUT = HERE / "r8_c1_rejudge.json"


def run_gate_check(report: Path) -> dict:
    """X3 三行约定：subprocess 跑 ds_consumer_smoke 留 DS 侧日志，读 gate。"""
    r = subprocess.run(
        [sys.executable, "-X", "utf8", str(SMOKE), "--src", str(GT_PATH),
         "--report", str(report)],
        capture_output=True, text=True, encoding="utf-8")
    rep = json.loads(report.read_text(encoding="utf-8"))
    return {"rc": r.returncode, "gate": rep["counts"]["gate"], "checks": rep["checks"],
            "counts": rep["counts"]}


def shadow_rows_seg() -> tuple[list[dict], dict]:
    """生产链重放（build_obs 双态）取门开态 confirmed discard 行；owner 从
    owner_resolutions 最新条按 lid 回填（v2 link-only：行本体 owner 恒空）。

    build_obs 不返回 resolutions（DD 脚本面不越面改）——本脚本在 build_obs 返回后
    用其"已消费的重放"不可行，改为：对账侧只读重算——直接调 EventShadow 私有面
    不合规；改用 dump_tables 口径不可行（build_obs 不返回影子表）。
    最终口径：本脚本自建轻量重放（同 build_obs 序列），直接持 EventShadow 实例，
    confirmed_rows()（门开）+ _latest_resolution 等价视图（owner_resolutions 表），
    纯读回填 owner。返回 (rows_with_owner, meta)。"""
    import pickle

    import eval_dynamic_ab as E
    import replay_official as R2
    import reconcile_1720 as R
    from mahjong.event_shadow import EventShadow
    from mahjong.fp_filter_cand import apply_fp_filter
    from mahjong.live_correct import _exclude_meldzone_ledger_rows
    from mahjong.live_helpers import _drop_stale_occluded_history, _filter_hand_band_history
    from mahjong.river_ledger import BowlViewGate, RiverHistoryStabilizer, apply_strict_lock_policy
    from mahjong.tm_hand_lock import HandStabilizer
    from mahjong.vision_auto import _box_in_known

    path = R.CACHES[SEG]
    assert "280_320" not in path.name, "留出段 280-320 封存"
    items = pickle.loads(path.read_bytes())
    mem = R2.prod_table_memory()
    apply_strict_lock_policy(mem)
    bvg = BowlViewGate()
    stab = RiverHistoryStabilizer()
    cm = R2.copies_map()
    bowls = R2.BOWL_PRE.get(path.name, {})
    hs = HandStabilizer()
    shadow = EventShadow()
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
        from mahjong.dead_ledger import filter_dead_history_rows
        h = filter_dead_history_rows(h, hide_occluded=True)
        h = _filter_hand_band_history(h, [], 1920, 1080)
        h = apply_fp_filter(h, now_t=t, tracks=all_tr)
        h = _exclude_meldzone_ledger_rows(h, 1920, 1080)
        bowl_box = bowls.get(str(round(t, 4)))
        excl = bvg.exclude_circle(bowl_box)
        stab.update(h, t, motion=motion, copies=cm, tracks=all_tr, exclude_circle=excl)
        tracked = mem.rows()
        tracked_rows = [
            {k: r.get(k) for k in
             ("track_id", "tile", "confirmed", "tentative", "predeal", "claimed",
              "claimed_by", "meld", "meld_id", "seq", "first_t", "box")}
            for r in tracked]
        turn = mem.summary()
        melds_ev = [
            {k: m.get(k) for k in ("id", "action", "tile", "tiles", "player",
                                   "from_player", "t", "source", "track_ids", "uncertain")}
            for m in mem.melds]
        shadow.apply_frame(
            round(t, 3),
            tracked_rows=tracked_rows,
            hand_tiles=[str(x) for x in (hand or []) if str(x or "")],
            hand_hint=str(hint) if hint else None,
            melds=melds_ev,
            turn={"last_player": turn.get("last_player"),
                  "turn_certain": turn.get("turn_certain")},
            greedy_history=[{"track_id": r.get("track_id"), "tile": r.get("tile"),
                             "seq": r.get("seq"), "first_t": r.get("first_t")} for r in h],
        )
    shadow.flush_open(float(items[-1]["t"]) if items else 0.0)
    os.environ["MAHJONG_SHADOW_CONFIRM_GATE"] = "1"
    try:
        confirmed = shadow.confirmed_rows()
    finally:
        os.environ.pop("MAHJONG_SHADOW_CONFIRM_GATE", None)
    rows = [r for r in confirmed if r.get("kind") == "discard"]
    # owner 回填：owner_resolutions 表按 lid 取最新条（OwnerResolution append-only，
    # 后条覆盖前条=最新视图，与 _latest_resolution 同口径；纯读影子公开表）。
    res_latest: dict[int, dict] = {}
    for res in shadow.owner_resolutions:
        res_latest[int(res.lid)] = res.__dict__
    n_owner_filled = 0
    for r in rows:
        res = res_latest.get(int(r.get("lid", 0)))
        if res and str(res.get("owner") or ""):
            r["owner"] = res["owner"]
            n_owner_filled += 1
    meta = {"n_rows": len(rows), "n_owner_filled": n_owner_filled,
            "n_resolutions": len(shadow.owner_resolutions)}
    return rows, meta


def c1_rejudge(shadow_rows: list[dict], gt_items: list[dict]) -> dict:
    """(tile, |Δt|≤1.0s) join：GT 条目 → 最近影子行 owner。影子 owner 从 rows 自带
    owner 字段读（dump 时 __dict__ 含 owner_resolutions 之前落定的 owner；本段
    discard 行 owner 由消费方按 resolutions join——这里直接读行字段，空=未决）。"""
    agree = disagree = unjoined = gt_unknown = 0
    details = []
    for it in gt_items:
        tile = str(it.get("tile") or "")
        # R13 修：items_flat 字段为 't_s'（ds_consumer_smoke.consume 输出），
        # 原读 't' 恒 0.0 致全 no_shadow_row——OPEN 态首跑暴露，字段名修复不判据变更
        t = float(it.get("t_s") or it.get("t") or 0.0)
        owner = it.get("owner")
        if owner == "unknown":
            gt_unknown += 1
            continue
        cands = [r for r in shadow_rows
                 if str(r.get("tile") or "") == tile
                 and abs(float(r.get("first_t") or 0) - t) <= 1.0]
        if not cands:
            unjoined += 1
            details.append({"t": t, "tile": tile, "gt_owner": owner, "join": "no_shadow_row"})
            continue
        best = min(cands, key=lambda r: abs(float(r.get("first_t") or 0) - t))
        sh_owner = str(best.get("owner") or "")
        if not sh_owner:
            unjoined += 1
            details.append({"t": t, "tile": tile, "gt_owner": owner, "join": "shadow_owner_empty"})
        elif sh_owner == owner:
            agree += 1
        else:
            disagree += 1
            details.append({"t": t, "tile": tile, "gt_owner": owner, "sh_owner": sh_owner,
                            "join": "disagree"})
    denom = agree + disagree
    return {"agree": agree, "disagree": disagree, "unjoined": unjoined,
            "gt_unknown": gt_unknown, "denominator": denom,
            "owner_agree_rate": round(agree / denom, 4) if denom else None,
            "detail_sample": details[:20],
            "口径": "join=(tile,|Δt|≤1.0s)；分母=agree+disagree（unknown/未 join 不进分母，"
                  "计数并列如实报）；影子 owner 空行=owner_resolutions 未决归 unjoined"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="合成 OPEN 产物自测 join 路径")
    args = ap.parse_args()

    report = HERE / "r8_c1_gate_check.json"
    gate_info = run_gate_check(report)
    status = gate_info["gate"]["status"]

    if args.selftest:
        # 合成 OPEN 态 gt_checked（临时目录，不碰真实产物）：2 agree + 1 disagree + 1 unknown
        synth = {"gt_version": "gt_checked_v1", "seg": "60-160",
                 "checked_version": "gt_v1",
                 "owner_unverified_declaration": {"owner_unverified_count": 0},
                 "derived_from": {"gt_version": "gt_v1", "src_sha256": "0" * 64},
                 "passes": {"pass_00": {"events": [
                     {"t": 103.0, "tile": "2条", "owner": "下家", "owner_source": "gt",
                      "conf": 1.0, "needs_tile": False, "needs_owner_check": False,
                      "arb": "", "owner_unverified": False},
                     {"t": 110.8, "tile": "2条", "owner": "下家", "owner_source": "gt",
                      "conf": 1.0, "needs_tile": False, "needs_owner_check": False,
                      "arb": "", "owner_unverified": False},
                     {"t": 115.0, "tile": "北风", "owner": "对家", "owner_source": "gt",
                      "conf": 1.0, "needs_tile": False, "needs_owner_check": False,
                      "arb": "", "owner_unverified": False},
                     {"t": 120.0, "tile": "9万", "owner": "unknown", "owner_source": "gt",
                      "conf": 1.0, "needs_tile": False, "needs_owner_check": False,
                      "arb": "", "owner_unverified": False},
                 ]}}}
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "gt_checked_60-160_gt_v1.json"
            sp.write_text(json.dumps(synth, ensure_ascii=False), encoding="utf-8")
            sys.path.insert(0, str(ROOT / "tools" / "gt_review"))
            from ds_consumer_smoke import consume
            _checks, counts, items_flat = consume(str(sp))
            g = counts["gate"]
            assert g["status"] == "OPEN", f"合成产物 gate 应 OPEN，实得 {g}"
            # 影子侧重放一次（真实数字）
            rows, meta = shadow_rows_seg()
            # 自测期望：2条@103/110.8 与影子行 tile+Δt 命中与否取决于重放真值——
            # 只断言判据机制闭合（agree+disagree+unjoined == 非unknown GT 条数）
            res = c1_rejudge(rows, items_flat)
            assert res["agree"] + res["disagree"] + res["unjoined"] == 3, res
            print(f"[SELFTEST] gate OPEN 路径闭合：agree+disagree+unjoined=3（unknown 1 不进分母）；"
                  f"影子行 {meta['n_rows']} owner 回填 {meta['n_owner_filled']}")
            print(json.dumps(res, ensure_ascii=False, indent=1))
        return

    out = {"seg": SEG, "gate_status": status,
           "gate": gate_info["gate"],
           "gt_src": str(GT_PATH),
           "gt_sha16": None,
           "c1": None,
           "纪律": "gate BLOCKED 时不出一致率数字（判读前置门）；OPEN 后本脚本直接复跑即出数"}
    import hashlib
    if GT_PATH.exists():
        out["gt_sha16"] = hashlib.sha256(GT_PATH.read_bytes()).hexdigest()[:16]

    if status != "OPEN":
        out["结论"] = f"BLOCKED（已核 {gate_info['gate']['owner_verified_count']}/未核 {gate_info['gate']['owner_unverified_count']}）——C1 复判继续挂起，脚本就绪待 OPEN"
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(out, ensure_ascii=False, indent=1))
        print("落盘:", OUT)
        sys.exit(2)

    # OPEN：跑 C1
    sys.path.insert(0, str(ROOT / "tools" / "gt_review"))
    from ds_consumer_smoke import consume
    _checks, counts, items_flat = consume(str(GT_PATH))
    rows, meta = shadow_rows_seg()
    res = c1_rejudge(rows, items_flat)
    out["c1"] = res
    out["shadow"] = meta
    out["shadow_confirmed_discard_on"] = len(rows)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("落盘:", OUT)


if __name__ == "__main__":
    main()
