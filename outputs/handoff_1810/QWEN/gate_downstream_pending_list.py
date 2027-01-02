# -*- coding: utf-8 -*-
"""门开下游清单：probe 同名 IoU<0.55 对 + 门开 +独立行（lid 级枚举）。

Qwen 1810 第十一轮任务④：定性**维持待命**——本脚本只枚举 lid 级事实清单
（谁、何时、IoU 多少、门开前后行数差），**AI 零代判**：不给每对/每行下
"利好/噪声"结论，定性选项与裁决归属落同名 md。

输入（全部离线只读，holdout 断言）：
  - trace1x_on/shadow_tables_offline.json      门 关权威表（第八轮）
  - trace1x_on/evidence_*.jsonl                 判据段真机证据（门开重放用）
产物：gate_downstream_pending_report.json

用法:
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/gate_downstream_pending_list.py [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from mahjong.event_shadow import ALIAS_IOU_MIN, boxes_iou, replay_log  # noqa: E402

EV = HERE / "trace1x_on" / "evidence_ded9da47bedf_201709.jsonl"
AUTH = HERE / "trace1x_on" / "shadow_tables_offline.json"
OUT = HERE / "gate_downstream_pending_report.json"
DUP_DT_S = 1.0


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _superseded(rows: list[dict], links: list[dict]) -> set:
    return {l["left"][1] for l in links
            if l["kind"] == "rename_supersedes" and l["left"][0] == "ledger"}


def _recover_box(row: dict, cands: dict[int, dict]):
    for ceid in row.get("evidence") or []:
        c = cands.get(int(ceid))
        if c and c.get("box"):
            return c["box"]
    return None


def probe_pairs(tables: dict) -> list[dict]:
    """判据层 probe：active discard 同名相邻对（首刻窗<1s），lid 级明细+IoU。"""
    rows = tables["ledger_rows"]
    links = tables["track_links"]
    cands = {int(c["ceid"]): c for c in tables["candidates"]}
    sup = _superseded(rows, links)
    disc = sorted((r for r in rows if r.get("kind") == "discard" and r["lid"] not in sup),
                  key=lambda r: (str(r["tile"]), float(r["first_t"])))
    out = []
    for a, b in zip(disc, disc[1:]):
        if str(a["tile"]) != str(b["tile"]) or str(a["tile"]) == "?":
            continue
        if abs(float(a["first_t"]) - float(b["first_t"])) >= DUP_DT_S:
            continue
        ba, bb = _recover_box(a, cands), _recover_box(b, cands)
        iou = boxes_iou(ba, bb)
        out.append({"lid_a": a["lid"], "lid_b": b["lid"], "tile": a["tile"],
                    "t_a": a["first_t"], "t_b": b["first_t"],
                    "box_a": ba, "box_b": bb,
                    "iou": None if iou is None else round(iou, 4)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="门开下游 lid 级清单（只读枚举，AI 零代判）")
    ap.add_argument("--dry-run", action="store_true", help="只列输入路径，不实算")
    args = ap.parse_args()

    inputs = {"auth_gate_off": str(AUTH), "evidence": str(EV)}
    missing = {k: v for k, v in inputs.items() if not Path(v).exists()}
    if args.dry_run:
        print(json.dumps({"inputs": inputs, "missing": missing}, ensure_ascii=False, indent=1))
        print("DRY RUN OK（未实算）")
        return
    assert not missing, f"输入缺失: {missing}"

    ts = [json.loads(x)["t"] for x in EV.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert 60.0 <= min(ts) and max(ts) <= 160.0, f"证据段越界 {min(ts)}-{max(ts)}（holdout 禁入）"

    auth = _load(AUTH)
    os.environ["MAHJONG_SHADOW_ALIAS_IOU"] = "1"
    try:
        gated = replay_log(EV).dump_tables()
    finally:
        os.environ.pop("MAHJONG_SHADOW_ALIAS_IOU", None)

    def active_discard(t):
        sup = _superseded(t["ledger_rows"], t["track_links"])
        return [r for r in t["ledger_rows"] if r.get("kind") == "discard" and r["lid"] not in sup]

    ad_off, ad_on = active_discard(auth), active_discard(gated)
    # lid 编号在门开/关两表间整体漂移（append 顺序随归族变化），因此身份键用
    # (tile, round(first_t,3))——与第八轮"+14 独立行"口径一致。
    def ident(r):
        return (str(r["tile"]), round(float(r["first_t"]), 3))
    set_off = {ident(r) for r in ad_off}
    set_on = {ident(r) for r in ad_on}
    new_idents = sorted(set_on - set_off)
    gone_idents = sorted(set_off - set_on)

    def row_view(t, idents):
        cands = {int(c["ceid"]): c for c in t["candidates"]}
        sup = _superseded(t["ledger_rows"], t["track_links"])
        rows = [r for r in t["ledger_rows"] if ident(r) in idents]
        return [{"lid": r["lid"], "tile": r["tile"], "first_t": r["first_t"],
                 "t_settle": r.get("t_settled"),
                 "track_id": r.get("track_id"),
                 "box": _recover_box(r, cands),
                 "superseded": r["lid"] in sup} for r in sorted(rows, key=lambda r: float(r["first_t"]))]

    new_rows = row_view(gated, set(new_idents))

    pairs_off = probe_pairs(auth)
    pairs_on = probe_pairs(gated)
    n_bad_off = sum(1 for p in pairs_off if p["iou"] is not None and p["iou"] < ALIAS_IOU_MIN)
    n_bad_on = sum(1 for p in pairs_on if p["iou"] is not None and p["iou"] < ALIAS_IOU_MIN)

    out = {
        "caliber": ("probe=active discard 同名相邻对（首刻窗<1s，与 box_coverage_stats 同口径）；"
                    "+行=门开重放表 active discard 与门关权威表按身份键 (tile, first_t 毫秒取整) 的差集"
                    "（lid 编号两表间整体漂移，不作身份键）；AI 零代判，只列事实。"),
        "probe_gate_off": {"pairs_total": len(pairs_off), "iou_lt_055": n_bad_off,
                           "pairs": pairs_off},
        "probe_gate_on": {"pairs_total": len(pairs_on), "iou_lt_055": n_bad_on,
                          "pairs": pairs_on},
        "active_discard_rows": {"gate_off": len(ad_off), "gate_on": len(ad_on),
                                 "new_idents": new_idents, "new_rows": new_rows,
                                 "gone_idents": gone_idents},
        "note_pending": ("定性待命（第十轮裁决项3 沿用）：每对/每行的处置候选——"
                          "A) 感知错牌证据（转感知线诊断）；B) 独立真事件（供给利好）；"
                          "C) 归族窗口参数可救（改归族=影子侧修复）。本脚本不选任何一项。"),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:4000])
    print("written:", OUT)


if __name__ == "__main__":
    main()
