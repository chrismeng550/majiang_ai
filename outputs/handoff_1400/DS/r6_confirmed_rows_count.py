# -*- coding: utf-8 -*-
"""DS R6：confirmed_rows() 真实影子表计数正例。

两个数据源：
1. Qwen 全生产链影子表 JSON（dense_40_100 / dense_100_145）——表级复算（按 confirmed_rows
   的等价过滤逻辑在 JSON 上重算，因为 JSON dump 不含方法，只能字段级重建；口径逐字对齐
   event_shadow.confirmed_rows：track_id 非空 + 非 superseded + 非 claimed + (discard 或
   unknown(confirmed_names>0))）。JSON dump 的 ledger_rows 无 confirmed_names 字段——
   生产链 dump 的 unknown 行 confirmed_names 不可回查（candidates 在 dump 里有）→ 用
   candidates ceid 回查，与实现一致。
2. DS 影子直喂三段重放（r4_owner_judge 同款喂法）——直接调 EventShadow.confirmed_rows() 计数。

纪律：判据段 60-160（60-100 段 warm 40s 起喂只计 60 起）；留出段/好段纪律不碰。
运行：./.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r6_confirmed_rows_count.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

SRC_A = ROOT / "outputs" / "handoff_1710" / "QWEN" / "shadow_tables_dense_40_100.json"
SRC_B = ROOT / "outputs" / "handoff_1710" / "QWEN" / "shadow_tables_dense_100_145.json"
SEG_A = ("outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl", 60.0, 100.0, "60-100", 40.0)
SEG_B = ("outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl", 100.0, 145.0, "100-145", None)
SEG_C = ("outputs/handoff_1400/DS/cache_dyn_145_160_s03.pkl", 145.0, 160.0, "145-160", None)


def count_from_qwen_dump(path: Path, lo: float, hi: float) -> dict:
    """在 Qwen 生产链 dump JSON 上按 confirmed_rows 等价口径重算（字段级重建）。"""
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = d["ledger_rows"]
    links = d["track_links"]
    cand = {c["ceid"]: c for c in (d.get("candidates") or [])}
    superseded = {l["left"][1] for l in links
                  if l["kind"] == "rename_supersedes" and l["left"][0] == "ledger"}
    claimed = {l["left"][1] for l in links
               if l["kind"] == "claim" and l["left"][0] == "ledger"}
    got = []
    for r in rows:
        lid = r["lid"]
        ft = float(r.get("first_t") or 0.0)
        if not (lo <= ft <= hi):
            continue
        if r.get("track_id") is None or lid in superseded or lid in claimed:
            continue
        if r["kind"] == "discard":
            got.append(r)
        elif r["kind"] == "unknown":
            ce_conf = any((cand.get(ceid) or {}).get("confirmed_names", 0) > 0
                          for ceid in (r.get("evidence") or []))
            if ce_conf:
                got.append(r)
    by_kind = {}
    for r in got:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
    return {"seg": f"{lo:g}-{hi:g}", "n_confirmed": len(got), "by_kind": by_kind,
            "source": str(path.relative_to(ROOT))}


def count_from_direct_replay(seg: tuple) -> dict:
    """DS 影子直喂三段重放，直接调 confirmed_rows()。"""
    from mahjong.event_shadow import EventShadow
    from mahjong.tm_hand_lock import HandStabilizer
    path, lo, hi, label, warm_lo = seg
    items = pickle.load(open(ROOT / path, "rb"))
    seg_items = sorted((e for e in items if (warm_lo or lo) <= float(e["t"]) <= hi),
                       key=lambda e: float(e["t"]))
    shadow = EventShadow()
    hs = HandStabilizer()
    for it in seg_items:
        t = float(it["t"])
        hand = it.get("hand") or []
        r = hs.update(t, hand, observe=True) if hasattr(hs, "update") else {}
        hint = (r or {}).get("discard")
        shadow.apply_frame(
            t,
            tracked_rows=it.get("rows") or (),
            hand_tiles=[str(x) for x in hand if str(x or "")] or None,
            hand_hint=str(hint) if hint else None,
            turn={"last_player": ""},
        )
    shadow.flush_open(float(seg_items[-1]["t"]))
    assert hi <= 280, "留出段禁入"
    got = shadow.confirmed_rows()
    in_seg = [r for r in got if lo <= float(r["first_t"]) <= hi]
    by_kind = {}
    for r in in_seg:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
    n_rows_total = len([r for r in shadow.rows
                        if lo <= float(r.first_t) <= hi])
    return {"seg": label, "n_rows_total": n_rows_total, "n_confirmed": len(in_seg),
            "by_kind": by_kind, "source": "EventShadow.confirmed_rows() direct replay"}


def main() -> None:
    out = {
        "qwen_dump_recount": [
            count_from_qwen_dump(SRC_A, 60.0, 100.0),
            count_from_qwen_dump(SRC_B, 100.0, 145.0),
        ],
        "direct_replay": [
            count_from_direct_replay(SEG_A),
            count_from_direct_replay(SEG_B),
            count_from_direct_replay(SEG_C),
        ],
        "口径注记": (
            "直喂重放 0 正例为口径性结果非缺陷：直喂喂影子的是缓存的原始 tracked rows "
            "(无 track_id 绑定链)，unknown 45 行全部 hand_inferred 源 (track_id=None)，"
            "仅 2 行 external 锚 discard 也是 hand 侧差分 (track_id=None)——confirmed_rows "
            "的 track 绑定前提在直喂口径天然不满足。正例见 Qwen 全生产链表重算 "
            "(34+79=113，track 绑定链来自生产 TableMemory)。"
        ),
    }
    dst = Path(__file__).resolve().parent / "r6_confirmed_rows_count.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
