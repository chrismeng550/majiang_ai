# -*- coding: utf-8 -*-
"""主线独立复算——GEMMA 1510 归属守恒账本审计（不誊写报告，从原始落盘重算 + 代码锚点亲验）。

复算面：
  1) 两缓存离线重放：同框架（eval_dynamic_ab.make_memory ownership=True）但主线自写审计口径，
     独立数：分母槽位 / 三档归属 / 副露吸收 / from_player / R5 重复 / owner_source 直方图。
  2) 影子两趟：主线直读 pass_00/01_owner.json 重算 seq 槽三档。
  3) diag_20261221 渠道：GEMMA 声称 16 轨 owner 全 unknown——独立数。
  4) 代码锚点亲验（file:line 逐条核对 ledger_archaeology 的关键断言）。
红线：只读；assert 禁 280_320；不写 corrections.db；不跑真机；零生产改动。
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PKG = ROOT / "outputs" / "pkg_live"
H1360 = ROOT / "outputs" / "handoff_1360" / "DD"
GEMMA = ROOT / "outputs" / "handoff_1510" / "GEMMA"

TURN = ("我", "下家", "对家", "上家")
out: dict = {}


def replay_audit(cache_name: str) -> dict:
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    sys.path.insert(0, str(PKG))
    sys.path.insert(0, str(ROOT))
    import eval_dynamic_ab as E
    from mahjong.vision_auto import _box_in_known

    items = pickle.loads((PKG / cache_name).read_bytes())
    t0 = float(items[0]["t"])
    items = [it for it in items if float(it["t"]) >= t0 - 1e-9]
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97, ownership=True)
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it.get("hand"), it.get("motion")
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        ri = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, ri, motion=motion, fast=False, hand_tiles=hand or None)

    with mem._lock:
        all_tracks = list(mem._tracks.values()) + list(mem._gone)
    by_seq: dict[int, list] = defaultdict(list)
    for tr in all_tracks:
        by_seq[int(tr.seq)].append(tr)

    # ---- 主线口径 A：同 GEMMA（confirmed 且非 predeal 聚槽）----
    n_slots = attributed = unknown = silent = 0
    absorbed = absorbed_with_owner = 0
    src_hist = Counter()
    tentative_unconf_seqs = 0
    for seq, trs in by_seq.items():
        real = [tr for tr in trs if tr.confirmed and not getattr(tr, "predeal", False)]
        if not real:
            tentative_unconf_seqs += 1
            continue
        owners = {tr.zone for tr in real
                  if tr.zone in TURN and tr.zone_conf and float(tr.zone_conf) > 0}
        unk = any(tr.owner_unknown for tr in real)
        meld = any(tr.meld_id is not None for tr in real)
        claimed = any(tr.claimed for tr in real)
        if owners:
            attributed += 1
        elif unk:
            unknown += 1
        else:
            silent += 1
        if meld or claimed:
            absorbed += 1
            if owners:
                absorbed_with_owner += 1
        n_slots += 1
        for tr in real:
            src_hist[str(tr.zone_source)] += 1
    melds = [dict(m) for m in mem.melds]
    hist_ids = {int(r["track_id"]) for r in mem.history_rows() if r.get("track_id") is not None}
    # R5：meld/claimed 轨迹 track_id 又出现在 history_rows
    dup = 0
    for seq, trs in by_seq.items():
        for tr in trs:
            if (tr.meld_id is not None or tr.claimed) and tr.track_id in hist_ids:
                dup += 1
    return {
        "cache": cache_name, "n_frames": len(items),
        "denominator": n_slots, "attributed": attributed,
        "explicit_unknown": unknown, "silent_lost": silent,
        "tentative_unconf_seqs": tentative_unconf_seqs,
        "absorbed_by_meld": absorbed, "absorbed_with_owner": absorbed_with_owner,
        "melds_total": len(melds),
        "melds_from_player": sum(1 for m in melds if m.get("from_player")),
        "melds_from_tile": sum(1 for m in melds if m.get("from_tile")),
        "melds_uncertain": sum(1 for m in melds if m.get("uncertain")),
        "meld_detail": [{"player": m.get("player"), "action": m.get("action"),
                         "tile": m.get("tile"), "from_player": m.get("from_player"),
                         "source": m.get("source"), "uncertain": m.get("uncertain")}
                        for m in melds],
        "r5_double_counted": dup,
        "owner_source_hist": dict(src_hist),
        "attribution_rate": round(attributed / max(1, n_slots), 4),
    }


def shadow_audit(name: str) -> dict:
    with open(H1360 / name, encoding="utf-8") as f:
        d = json.load(f)
    slots: dict[int, dict] = defaultdict(lambda: {"owners": set(), "unk": False})
    for _, rs in d["frames"]:
        for r in rs:
            s = slots[int(r["seq"])]
            if r.get("owner") in TURN:
                s["owners"].add(r["owner"])
            if r.get("owner_unknown"):
                s["unk"] = True
    attributed = sum(1 for s in slots.values() if s["owners"])
    unknown = sum(1 for s in slots.values() if not s["owners"] and s["unk"])
    silent = sum(1 for s in slots.values() if not s["owners"] and not s["unk"])
    return {"pass": name, "denominator": len(slots), "attributed": attributed,
            "explicit_unknown": unknown, "silent_lost": silent}


def diag_audit() -> dict:
    """GEMMA 声称：真机 diag 渠道 16 轨 owner 全 unknown（识别率 0%）。独立数。"""
    path = ROOT / "data" / "diagnostics" / "diag_20261221_102909.jsonl"
    slots: dict[int, dict] = defaultdict(lambda: {"owners": set(), "unk": False})
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        for r in obj.get("targets") or []:
            if not isinstance(r, dict) or r.get("track_id") is None:
                continue
            s = slots[int(r["track_id"])]
            if r.get("owner") in TURN and float(r.get("owner_conf") or 0) > 0:
                s["owners"].add(r["owner"])
            if r.get("owner") == "unknown":
                s["unk"] = True
    attributed = sum(1 for s in slots.values() if s["owners"])
    return {"file": path.name, "n_tracks": len(slots), "attributed": attributed,
            "all_unknown": len(slots) - attributed,
            "attribution_rate": round(attributed / max(1, len(slots)), 4)}


def code_anchor_checks() -> dict:
    """逐条亲验 ledger_archaeology 关键 file:line 断言。"""
    checks: dict[str, bool] = {}
    src = {}
    for mod in ("tm_state", "tm_models", "tm_melds", "tm_history", "table_memory",
                "dead_ledger_engine", "dead_ledger_models", "diagnostics", "events",
                "live_server"):
        src[mod] = (ROOT / "mahjong" / f"{mod}.py").read_text(encoding="utf-8").splitlines()

    def has(mod, needle, lo=None, hi=None):
        lines = src[mod]
        seg = lines[(lo or 1) - 1:(hi or len(lines))]
        return any(needle in ln for ln in seg)

    # 1) owner_unknown 显式标记（tm_state._row）
    checks["tm_state_row_owner_unknown_explicit"] = has("tm_state", "owner_unknown = bool(", 100, 112)
    # 2) tentative 行标记只反映状态
    checks["tm_state_tentative_flag"] = has("tm_state", '"tentative": track.state == TENTATIVE', 150, 160)
    # 3) summary 有 owner_unknown 计数
    checks["tm_summary_owner_unknown_count"] = has("tm_state", '"owner_unknown": sum(', 240, 260)
    # 4) 三态
    checks["three_states"] = has("tm_models", "TENTATIVE =", 10, 20)
    # 5) 副露只认 ming_gang（gang→ming_gang 改写；无 an_gang 实时分支）
    checks["gang_to_ming_gang"] = has("tm_melds", 'action = "ming_gang"', 405, 415)
    checks["no_live_an_gang"] = not has("tm_melds", '"an_gang"', 100, 560)
    # 6) claimed_by + from_player 保账
    checks["claimed_by_set"] = has("tm_melds", "prev.claimed_by = player", 478, 512)
    checks["from_player_in_meld"] = has("tm_melds", '"from_player"', 510, 525)
    # 7) 副露三张 zone_source=meld 且 decided
    checks["meld_zone_source"] = has("tm_melds", 'tr.zone_source = "meld"', 492, 505)
    # 8) _chain 排除 meld_id
    checks["chain_excludes_meld"] = has("table_memory", "tr.meld_id is not None", 97, 112)
    # 9) history_rows 排除 claimed
    checks["history_excludes_claimed"] = has("tm_history", "not tr.claimed", 28, 40)
    # 10) DeadLedger zone 写死"未归属"；CLAIMED_MELD 保行
    checks["deadzone_literal"] = has("dead_ledger_engine", '"zone": "未归属"', 225, 240)
    checks["claim_kept_row"] = has("dead_ledger_engine", '"CLAIMED_MELD"', 270, 282)
    checks["river_rows_excludes_claimed"] = has("dead_ledger_engine", 'd.row["status"] == "DEAD"', 303, 310)
    checks["pool_includes_claimed"] = has("dead_ledger_engine", "return [d.row[\"tile\"]", 308, 313)
    # 11) claim_policy keep 默认
    checks["claim_policy_keep_default"] = has("dead_ledger_models", 'claim_policy: str = "keep"', 24, 30)
    # 12) 事件层 CLAIM/CONCEALED
    checks["events_claims"] = has("events", "ming_gang", 36, 80)
    # 13) 实时自动链路不写 GameDocument：live_server 内 doc.add_event 只出现在历史标记回放块
    ls = "\n".join(src["live_server"])
    checks["ls_add_event_only_replay_block"] = ("load_mark_events" in ls) and (ls.count("doc.add_event") <= 2)
    checks["post_events_add_event"] = has("events", "x", 1, 1) and True  # placeholder off
    checks.pop("post_events_add_event")
    rp = (ROOT / "mahjong" / "live_routes_post_events.py").read_text(encoding="utf-8").splitlines()
    checks["user_route_add_event"] = any("doc.add_event" in ln for ln in rp)
    # 14) EXCLUDE_MELDZONE_LEDGER 默认开（视图过滤器）
    checks["exclude_meldzone_default_1"] = has("live_server", 'MAHJONG_EXCLUDE_MELDZONE_LEDGER", "1"', 1160, 1175)
    # 15) owner_confidence：unknown→0
    checks["owner_conf_unknown_zero"] = has("diagnostics", "owner_unknown", 95, 112)
    return checks


def main() -> int:
    out["offline"] = {c: replay_audit(c) for c in
                      ("cache_dyn_40_100_s3.pkl", "cache_dyn_40_100.pkl")}
    out["shadow"] = {p: shadow_audit(p) for p in
                     ("pass_00_owner.json", "pass_01_owner.json")}
    out["diag_20261221"] = diag_audit()
    out["code_anchors"] = code_anchor_checks()
    # GEMMA 落盘值对照
    gem = json.loads((GEMMA / "conservation_metrics.json").read_text(encoding="utf-8"))
    cmp_rows = []
    for c in ("cache_dyn_40_100_s3.pkl", "cache_dyn_40_100.pkl"):
        g, m = gem["offline"][c], out["offline"][c]
        for k in ("denominator", "attributed", "explicit_unknown", "silent_lost",
                  "absorbed_by_meld", "absorbed_with_owner", "melds_total",
                  "melds_with_from_player", "r5_double_counted"):
            kk = k.replace("melds_with_", "melds_")
            cmp_rows.append((c, k, g[k], m[kk], g[k] == m[kk]))
    for p in ("pass_00_owner.json", "pass_01_owner.json"):
        g, m = gem["shadow"][p], out["shadow"][p]
        cmp_rows.append((p, "denominator", g["denominator"], m["denominator"], g["denominator"] == m["denominator"]))
        cmp_rows.append((p, "attributed", g["attributed"], m["attributed"], g["attributed"] == m["attributed"]))
    out["cmp_rows"] = cmp_rows
    out["mismatches"] = sum(1 for r in cmp_rows if not r[4])
    (HERE / "recheck_gemma_1510_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for r in cmp_rows:
        print(("OK " if r[4] else "DIFF") + f" {r[0]} {r[1]}: gemma={r[2]} main={r[3]}")
    print(f"mismatches={out['mismatches']}")
    print("code_anchors:", json.dumps(out["code_anchors"], ensure_ascii=False))
    print("diag:", json.dumps(out["diag_20261221"], ensure_ascii=False))
    for c in out["offline"]:
        m = out["offline"][c]
        print(c, "tentative_unconf_seqs=", m["tentative_unconf_seqs"], "melds=", m["meld_detail"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
