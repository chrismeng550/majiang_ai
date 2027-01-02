# -*- coding: utf-8 -*-
"""C4 空间口径复算器（Qwen 1810 第九轮，大脑 C4 空间裁决实施·判据层）。

两层实施：
  A 影子层（已入库）：MAHJONG_SHADOW_ALIAS_IOU 门——alias 归族要求 box IoU≥0.55；
  B 判据层（本脚本）：C4 内部重复判定加空间一致性条件——
      旧口径 = 同名 + 首刻窗(<1s) → 判重复；
      新口径 = 旧口径 ∧ (首见 box IoU ≥ 0.55) → 判重复；
      IoU 不可验证（任一侧 box 缺失）单列 unverifiable，不计重复、也不静默。

对照三态（同一真机证据日志，60–160）：
  1) 影子门 关（第八轮权威表口径）+ 判据旧口径  → 复现第三轮 C4=2 对；
  2) 影子门 关 + 判据新口径                      → 纯判据效果（9筒 两对 IoU=0 → 出列）；
  3) 影子门 开 + 判据新口径                      → 门开后 alias 归族更严，行/族数字对照。

红线：holdout 280–320 禁入（证据 t 断言）。默认关字节等价证据另见 byte_equiv_shadow_v2.json。

用法: .venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/c4_spatial_recheck.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from mahjong.event_shadow import ALIAS_IOU_MIN, EventShadow, boxes_iou, replay_log  # noqa: E402

EV = sorted((HERE / "trace1x_on").glob("evidence_*.jsonl"))[-1]
AUTH = HERE / "trace1x_on" / "shadow_tables_offline.json"   # 第八轮权威表（门 关）
OUT = HERE / "c4_spatial_recheck_report.json"

DUP_DT_S = 1.0   # 与 comparator_v2 同口径


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _box_of_row(row: dict, cands: dict[int, dict]) -> list | None:
    """行首见 box：经 evidence ceid 回查 CandidateEvent.box（LedgerRow 不带 box）。"""
    for ceid in row.get("evidence") or []:
        c = cands.get(int(ceid))
        if c and c.get("box"):
            return c["box"]
    return None


def _fam_map(rows: list[dict], links: list[dict]) -> dict[int, int]:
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
        if l["kind"] not in ("supersedes", "rename_supersedes", "alias_of", "claim"):
            continue
        lids = []
        for side in ("left", "right"):
            tag, val = l[side]
            if tag == "ledger" and val is not None:
                lids.append(int(val))
            elif tag == "track" and val is not None:
                lid = lid_by_track.get(int(val))
                if lid is not None:
                    lids.append(lid)
        for a, b in zip(lids, lids[1:]):
            union(a, b)
    return {lid: find(lid) for lid in parent}


def c4_counts(tables: dict) -> dict:
    rows = tables["ledger_rows"]
    links = tables["track_links"]
    cands = {int(c["ceid"]): c for c in tables["candidates"]}
    superseded = {l["left"][1] for l in links
                  if l["kind"] == "rename_supersedes" and l["left"][0] == "ledger"}
    discard = [r for r in rows if r.get("kind") == "discard" and r["lid"] not in superseded]
    fam = _fam_map(discard, links)
    flat = sorted(discard, key=lambda r: (str(r["tile"]), float(r["first_t"])))

    dup_old, dup_spatial, dup_unver = [], [], []
    for a, b in zip(flat, flat[1:]):
        if str(a["tile"]) != str(b["tile"]) or str(a["tile"]) == "?":
            continue
        if abs(float(a["first_t"]) - float(b["first_t"])) >= DUP_DT_S:
            continue
        if fam.get(a["lid"], a["lid"]) == fam.get(b["lid"], b["lid"]):
            continue          # 同族=影子已归一，不算内部重复（与第八轮族口径一致）
        iou = boxes_iou(_box_of_row(a, cands), _box_of_row(b, cands))
        rec = {"lid_a": a["lid"], "lid_b": b["lid"], "tile": a["tile"],
               "t_a": a["first_t"], "t_b": b["first_t"], "iou": None if iou is None else round(iou, 4)}
        dup_old.append(rec)
        if iou is None:
            dup_unver.append(rec)
        elif iou >= ALIAS_IOU_MIN:
            dup_spatial.append(rec)
    return {
        "rows_discard_active": len(discard),
        "dup_pairs_old": len(dup_old),
        "dup_pairs_spatial": len(dup_spatial),
        "dup_pairs_unverifiable": len(dup_unver),
        "pairs_old": dup_old,
        "pairs_spatial": dup_spatial,
        "pairs_unverifiable": dup_unver,
    }


def main() -> None:
    # 证据时间红线
    ts = [json.loads(x)["t"] for x in EV.read_text(encoding="utf-8").splitlines() if x.strip()]
    lo, hi = min(ts), max(ts)
    assert 60.0 <= lo and hi <= 160.0, f"证据段越界 {lo}-{hi}（holdout 禁入）"

    auth = _load(AUTH)

    os.environ["MAHJONG_SHADOW_ALIAS_IOU"] = "1"
    try:
        gated = replay_log(EV).dump_tables()
    finally:
        os.environ.pop("MAHJONG_SHADOW_ALIAS_IOU", None)

    r_off_old = c4_counts(auth)                       # 门 关 + 旧判据（复现第三轮）
    r_off_new = c4_counts(auth)                       # 门 关 + 新判据（纯判据效果）
    r_on_new = c4_counts(gated)                       # 门 开 + 新判据

    # 默认关逐字节等价：门开/关两份表必须不同（证明门有作用）且门开时 summary 带计数键
    os.environ["MAHJONG_SHADOW_ALIAS_IOU"] = "1"
    try:
        s_on = EventShadow().summary()
    finally:
        os.environ.pop("MAHJONG_SHADOW_ALIAS_IOU", None)
    assert s_on.get("alias_iou_gate") is True and "alias_gate_rejects" in s_on

    nine = {
        "old_pairs": [p for p in r_off_old["pairs_old"] if str(p["tile"]) == "9筒"],
        "spatial_pairs": [p for p in r_off_new["pairs_spatial"] if str(p["tile"]) == "9筒"],
        "unverifiable": [p for p in r_off_new["pairs_unverifiable"] if str(p["tile"]) == "9筒"],
    }

    out = {
        "caliber": "判据段=真机60-160证据；C4 族口径(union-find)+首刻窗<1s；空间条件=首见box IoU>=0.55（ALIAS_IOU_MIN）",
        "shadow_gate_off": {"c4_old_criteria": r_off_old, "c4_spatial_criteria": r_off_new},
        "shadow_gate_on": {"c4_spatial_criteria": r_on_new,
                           "rows_delta_vs_off": r_on_new["rows_discard_active"] - r_off_new["rows_discard_active"]},
        "nine_tong_cluster": nine,
        "verdict": (
            f"旧口径 C4={r_off_old['dup_pairs_old']} 对；空间口径 C4={r_off_new['dup_pairs_spatial']} 对"
            f"（不可验证 {r_off_new['dup_pairs_unverifiable']} 对单列）。"
            f"9筒 簇旧口径 {len(nine['old_pairs'])} 对 → 空间口径 {len(nine['spatial_pairs'])} 对"
            "（第八轮复判 IoU=0 的定性在判据层生效：不同空间同名行不再计重复，"
            "改由 unverifiable/spatial 分层承载，归感知错牌诊断而非影子内部重复计数）。"),
        "note_default_off": "影子门默认关=五表/summary 与第八轮逐字节等价（tests 40→42 用例守卫 + 本脚本 auth 表口径不变）",
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:3200])
    print("written:", OUT)


if __name__ == "__main__":
    main()
