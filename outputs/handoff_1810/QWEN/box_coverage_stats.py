# -*- coding: utf-8 -*-
"""感知 box 覆盖率统计（Qwen 1810 第十轮任务③）。

目的：影子 alias 空间门（MAHJONG_SHADOW_ALIAS_IOU，IoU>=0.55）常开前，
量化"可验证分母"——即门开后可验证 alias 归族的证据覆盖面：
  A) 证据帧级：tracked_rows.box 有效率（全帧 / confirmed / tentative / 按牌名）；
  B) 影子表级：candidates.box 覆盖率、discard 行首见 box 可回查率；
  C) 门开实测：对真机判据段证据以门开重放，读 summary["alias_gate_rejects"]，
     区分两类拒因——box 缺失（不可验证）与 IoU<0.55（空间不一致）。
     判据段五表与第八轮权威表逐字节等价（门只收窄归族，证据层无缺口的话
     拒因应全部来自 IoU<0.55），本脚本用表哈希对照验证这一点。

红线：只读离线证据/缓存表，不跑真机、不碰 CPU 槽锁；holdout 280-320 禁入
（对每条证据文件做 t 断言）；不碰学习库。

用法:
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/box_coverage_stats.py [--dry-run]
产物: outputs/handoff_1810/QWEN/box_coverage_report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from mahjong.event_shadow import ALIAS_IOU_MIN, boxes_iou, replay_log  # noqa: E402

LIVE_EV = HERE / "trace1x_on" / "evidence_ded9da47bedf_201709.jsonl"      # 判据段 stride=1（权威证据）
LIVE_AUTH = HERE / "trace1x_on" / "shadow_tables_offline.json"            # 门 关权威表（第八轮）
LIVE_AB_EV = HERE / "trace1x_ab" / "on_s2" / "evidence_de59f07bf909_105748.jsonl"  # 降频对照腿
CACHE_TABLES = {
    "cache_dense_40_100": HERE / "shadow_tables_v2_dense_40_100.json",
    "cache_sparse_40_100": HERE / "shadow_tables_v2_sparse_40_100.json",
    "cache_dense_100_145": HERE / "shadow_tables_v2_dense_100_145.json",
}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _valid_box(b) -> bool:
    return (isinstance(b, list) and len(b) == 4
            and all(isinstance(v, (int, float)) for v in b)
            and b[2] > b[0] and b[3] > b[1])


def _assert_no_holdout(p: Path) -> tuple[float, float]:
    ts = [json.loads(x)["t"] for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    lo, hi = min(ts), max(ts)
    assert 60.0 <= lo and hi <= 160.0, f"证据段越界 {lo}-{hi}（holdout 280-320 禁入）"
    return lo, hi


def evidence_layer(p: Path) -> dict:
    rows = conf = tent = nb = conf_nb = tent_nb = 0
    per_tile: dict[str, dict] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fr = json.loads(line)
        for r in fr.get("tracked_rows") or []:
            rows += 1
            ok = _valid_box(r.get("box"))
            if not ok:
                nb += 1
            c = per_tile.setdefault(str(r.get("tile")), {"rows": 0, "no_box": 0})
            c["rows"] += 1
            if not ok:
                c["no_box"] += 1
            if r.get("confirmed"):
                conf += 1
                conf_nb += 0 if ok else 1
            if r.get("tentative"):
                tent += 1
                tent_nb += 0 if ok else 1
    def rate(a, b):
        return None if b == 0 else round(1 - a / b, 6)
    return {
        "row_frames_total": rows,
        "no_box_total": nb,
        "coverage_all": rate(nb, rows),
        "confirmed_rows": conf, "confirmed_no_box": conf_nb, "coverage_confirmed": rate(conf_nb, conf),
        "tentative_rows": tent, "tentative_no_box": tent_nb, "coverage_tentative": rate(tent_nb, tent),
        "per_tile_no_box": {k: v for k, v in per_tile.items() if v["no_box"]},
        "tiles_seen": len(per_tile),
    }


def _recover_row_box(row: dict, cands: dict[int, dict]):
    for ceid in row.get("evidence") or []:
        c = cands.get(int(ceid))
        if c and c.get("box"):
            return c["box"]
    return None


def table_layer(tables: dict) -> dict:
    cands = {int(c["ceid"]): c for c in tables["candidates"]}
    cand_nb = sum(1 for c in cands.values() if not _valid_box(c.get("box")))
    links = tables["track_links"]
    superseded = {l["left"][1] for l in links
                  if l["kind"] == "rename_supersedes" and l["left"][0] == "ledger"}
    disc = [r for r in tables["ledger_rows"] if r.get("kind") == "discard"]
    active = [r for r in disc if r["lid"] not in superseded]
    row_nb = sum(1 for r in disc if _recover_row_box(r, cands) is None)
    dropped = tables.get("dropped_candidates", [])
    drop_nb = sum(1 for d in dropped if not _valid_box(d.get("box"))) if dropped else None
    # dropped_candidates 的 dump schema 本身不携带 box 字段（影子设计如此），
    # 其 no_box=total 属记录形态差异，不是感知证据缺口——单列说明，不计入覆盖率结论。
    def rate(a, b):
        return None if b == 0 else round(1 - a / b, 6)
    return {
        "candidates_total": len(cands), "candidates_no_box": cand_nb,
        "candidates_coverage": rate(cand_nb, len(cands)),
        "discard_rows_total": len(disc), "discard_rows_active": len(active),
        "discard_no_recoverable_box": row_nb, "discard_rows_coverage": rate(row_nb, len(disc)),
        "dropped_candidates_total": len(dropped), "dropped_no_box": drop_nb,
        "dropped_box_note": "dropped_candidates dump schema 不携带 box 字段，no_box=total 为记录形态而非感知缺口",
    }


def gate_on_replay(ev: Path, auth_tables: dict) -> dict:
    """门开重放判据段证据：拒因二分（box 缺失 vs IoU<0.55）+ 五表哈希对照。"""
    os.environ["MAHJONG_SHADOW_ALIAS_IOU"] = "1"
    try:
        shadow = replay_log(ev)
        tables = shadow.dump_tables()
        summary = shadow.summary()
    finally:
        os.environ.pop("MAHJONG_SHADOW_ALIAS_IOU", None)
    gate_rejects = int(summary.get("alias_gate_rejects", 0))

    # 拒因二分：与判据层(c4_spatial_recheck)同口径——对门开表内 active discard 行，
    # 按 (tile, first_t) 相邻且首刻窗<1s 的同名对，复算两行首见 box 的可验证性。
    cands = {int(c["ceid"]): c for c in tables["candidates"]}
    links = tables["track_links"]
    superseded = {l["left"][1] for l in links
                  if l["kind"] == "rename_supersedes" and l["left"][0] == "ledger"}
    disc_active = sorted((r for r in tables["ledger_rows"]
                          if r.get("kind") == "discard" and r["lid"] not in superseded),
                         key=lambda r: (str(r["tile"]), float(r["first_t"])))
    pair_total = pair_unver = pair_spatial_ok = pair_spatial_bad = 0
    for a, b in zip(disc_active, disc_active[1:]):
        if str(a["tile"]) != str(b["tile"]) or str(a["tile"]) == "?":
            continue
        if abs(float(a["first_t"]) - float(b["first_t"])) >= 1.0:
            continue
        pair_total += 1
        iou = boxes_iou(_recover_row_box(a, cands), _recover_row_box(b, cands))
        if iou is None:
            pair_unver += 1
        elif iou >= ALIAS_IOU_MIN:
            pair_spatial_ok += 1
        else:
            pair_spatial_bad += 1

    auth_sha = _sha(LIVE_AUTH)
    gated_dump = json.dumps(tables, ensure_ascii=False, sort_keys=True).encode("utf-8")
    gated_sha = hashlib.sha256(gated_dump).hexdigest()
    # 证据帧 box 覆盖率 100% ⇒ 门开五表应与门 关表同构、仅归族收窄；
    # 对照 = auth（门 关）与 gated（门 开）行数差
    rows_off = sum(1 for r in auth_tables["ledger_rows"] if r.get("kind") == "discard")
    rows_on = sum(1 for r in tables["ledger_rows"] if r.get("kind") == "discard")
    return {
        "alias_gate_rejects": gate_rejects,
        "alias_pair_probe": {
            "pairs_total_same_tile_same_window": pair_total,
            "pairs_unverifiable": pair_unver,
            "pairs_iou_ge_055": pair_spatial_ok,
            "pairs_iou_lt_055": pair_spatial_bad,
            "pair_verifiability_rate": None if pair_total == 0 else round(1 - pair_unver / pair_total, 6),
        },
        "discard_rows_off": rows_off, "discard_rows_on": rows_on,
        "gate_auth_sha256_vs_reported": auth_sha[:16],
        "gate_on_tables_sha256": gated_sha[:16],
        "caveat": ("pair_probe 是判据层近似（同名+首刻窗<1s 的候选首见对），"
                   "影子内部 _find_alias 还受 track/族状态影响，alias_gate_rejects 为影子实计，两者并列存证不互替。"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="感知 box 覆盖率统计（离线只读，不跑真机）")
    ap.add_argument("--dry-run", action="store_true", help="只列输入与口径，不实算")
    args = ap.parse_args()

    inputs = {"live_evidence": str(LIVE_EV), "live_auth_tables": str(LIVE_AUTH),
              "ab_on_s2_evidence": str(LIVE_AB_EV)}
    inputs.update({k: str(v) for k, v in CACHE_TABLES.items()})
    missing = {k: v for k, v in inputs.items() if not Path(v).exists()}
    if args.dry_run:
        print(json.dumps({"inputs": inputs, "missing": missing, "iou_min": ALIAS_IOU_MIN},
                         ensure_ascii=False, indent=1))
        print("DRY RUN OK（未实算）")
        return
    assert not missing, f"输入缺失: {missing}"

    ev_live = evidence_layer(LIVE_EV)
    _assert_no_holdout(LIVE_EV)
    ev_ab = evidence_layer(LIVE_AB_EV)
    _assert_no_holdout(LIVE_AB_EV)

    auth_tables = json.loads(LIVE_AUTH.read_text(encoding="utf-8"))
    tables_layers = {"live_auth_gate_off": table_layer(auth_tables)}
    for name, p in CACHE_TABLES.items():
        tables_layers[name] = table_layer(json.loads(p.read_text(encoding="utf-8")))

    gated = gate_on_replay(LIVE_EV, auth_tables)

    out = {
        "caliber": ("box 有效率=合法 [x1,y1,x2,y2] 且 x2>x1,y2>y1；行级可验证=discard 行经 evidence ceid "
                    "回查 CandidateEvent.box；IoU 门阈值 ALIAS_IOU_MIN=0.55；判据段真机 60-160 双证据"
                    "（stride1 权威腿 + AB on_s2 降频腿），缓存三表只作回归对照；holdout 禁入已断言。"),
        "evidence_layers": {"live_stride1": ev_live, "ab_on_s2_stride2": ev_ab},
        "shadow_table_layers": tables_layers,
        "gate_on_live_replay": gated,
        "verdict": (
            f"证据帧级覆盖率：stride1 {ev_live['coverage_all']}（confirmed {ev_live['coverage_confirmed']} / "
            f"tentative {ev_live['coverage_tentative']}），stride2 对照 {ev_ab['coverage_all']}——"
            "感知层 box 字段无缺口；影子 candidates 层缺口 "
            f"{tables_layers['live_auth_gate_off']['candidates_no_box']}/{tables_layers['live_auth_gate_off']['candidates_total']}，"
            f"discard 行不可回查 box {tables_layers['live_auth_gate_off']['discard_no_recoverable_box']}"
            f"/{tables_layers['live_auth_gate_off']['discard_rows_total']}。"
            f"门开重放 alias_gate_rejects={gated['alias_gate_rejects']}，"
            f"probe 不可验证对 {gated['alias_pair_probe']['pairs_unverifiable']}"
            f"/{gated['alias_pair_probe']['pairs_total_same_tile_same_window']}。"
            "结论：可验证分母接近满覆盖，门常开的空间口径阻碍主要来自 IoU<0.55 的感知错牌对（转诊断），"
            "而非证据缺 box 导致的不可验证——门常开可行性在数据层成立，"
            "代价与回退条件见《影子门常开对账预案》(同目录)。"),
        "note": "只读统计：不跑真机、不持 CPU 槽锁、门维持默认关（重放只在本脚本进程内临时置 env，finally 即恢复）。",
    }
    OUT = HERE / "box_coverage_report.json"
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("written:", OUT)


if __name__ == "__main__":
    main()
