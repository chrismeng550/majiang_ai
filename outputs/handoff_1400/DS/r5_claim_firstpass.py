# -*- coding: utf-8 -*-
"""DS R5：claim/supersede 真实事件段首翻（C3 supersede + claimed_by link-only）。

数据源：Qwen 全生产链影子表 outputs/handoff_1710/QWEN/shadow_tables_dense_100_145.json
（真实视频 100–145s，判据段内、非 40-100 好段；含 10 条真实 claim link，rename_supersedes 0 条）。

判据（派工单 R4/R5 原口径，link-only 语义）：
- claimed_by link-only：claim 只建 TrackLink 不改行本体——
  a) 被认领行（left lid）的 owner 字段必须为空（行本体不改写）；
  b) 每 claim link 的 left/right lid 都必须真实存在于 ledger_rows（无悬挂 link）；
  c) right（副露行/meld 侧）存在；
  d) 同一 left 行被重复认领需有 distinct right（否则一牌两账风险）。
- C3 supersede：rename_supersedes 链上旧行必须保留（行级字面口径，silent lost=0）。
  本段零 rename_supersedes 事件 → 零事件回归口径（与 r4 相同，如实标注）。

运行：./.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r5_claim_firstpass.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "outputs" / "handoff_1710" / "QWEN" / "shadow_tables_dense_100_145.json"


def main() -> None:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    rows = {r["lid"]: r for r in d["ledger_rows"]}
    links = d["track_links"]
    claims = [l for l in links if l.get("kind") == "claim"]
    sups = [l for l in links if l.get("kind") in ("supersedes", "rename_supersedes")]

    # ---- claimed_by link-only ----
    owner_nonempty = [lid for l in claims for lid in (l["left"][1],)
                      if lid in rows and rows[lid].get("owner")]
    dangling = [l["linkid"] for l in claims
                if l["left"][1] not in rows or l["right"][1] not in rows]
    same_pair = {}
    for l in claims:
        same_pair.setdefault(l["left"][1], set()).add(l["right"][1])
    one_to_many = {k: sorted(v) for k, v in same_pair.items() if len(v) > 1}
    claim_detail = [
        {"linkid": l["linkid"], "t": l["t"],
         "left_tile": rows[l["left"][1]].get("tile") if l["left"][1] in rows else None,
         "left_kind": rows[l["left"][1]].get("kind") if l["left"][1] in rows else None,
         "right_kind": rows[l["right"][1]].get("kind") if l["right"][1] in rows else None,
         "left_owner_empty": (l["left"][1] in rows and not rows[l["left"][1]].get("owner"))}
        for l in claims]

    # ---- C3 supersede（本段零事件回归）----
    lost = sum(1 for l in sups
               if l["left"][1] not in rows or l["right"][1] not in rows)

    out = {
        "source": str(SRC.relative_to(ROOT)),
        "seg": "100-145",
        "n_ledger_rows": len(rows),
        "claim_links": len(claims),
        "claimed_left_owner_nonempty": len(owner_nonempty),
        "claimed_left_owner_nonempty_lids": owner_nonempty,
        "claim_dangling_links": len(dangling),
        "claim_one_to_many": one_to_many,
        "claim_detail": claim_detail,
        "rename_supersedes_links": len(sups),
        "c3_silent_lost": lost,
        "verdicts": {
            "claimed_link_only": "PASS" if not owner_nonempty and not dangling else "FAIL",
            "claim_one_to_many_guard": "PASS" if not one_to_many else "WARN",
            "c3_supersede_silent_lost": "PASS(zero-event)" if not sups and not lost
                                        else ("PASS" if not lost else "FAIL"),
        },
    }
    dst = Path(__file__).resolve().parent / "r5_claim_firstpass.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
