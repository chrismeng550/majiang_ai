# -*- coding: utf-8 -*-
"""钩子降频采样离线模拟（1810 第八轮，评估不实施）。

问题：判据段实测钩子自计 avg 39.2ms/帧（含证据落盘+影子推进），但 on/off 两趟每帧
周期差 273ms（690 vs 417）——钩子在 worker 线程内运行，CPU 1x 下 GIL/核时竞争把
自计成本放大成吞吐 -39.6%。降频（每 N 帧喂一次）能省多少、丢哪些语义？

模拟：对同一 evidence 日志（152 帧真机记录）按 stride=2/3/4 抽帧喂影子，
与全帧权威表对比：行量/unknown/dropped/links（尤其 rename_supersedes 3 连续确认门）/
owner 覆盖与落定/C1 锚/9筒簇/三哈希。全部为离线重放，不碰生产、不采真机。

注意：模拟只量化影子侧语义损失与自计成本节省；吞吐增益放大系数需下一轮真机
SHADOW-stride 趟实测（本脚本如实区分，不外推）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from mahjong.event_shadow import EventShadow  # noqa: E402

EV = sorted((HERE / "trace1x_on").glob("evidence_*.jsonl"))[-1]
FULL = HERE / "trace1x_on" / "shadow_tables_offline.json"
OUT = HERE / "stride_downsample_sim.json"

assert "280_320" not in EV.name and "holdout" not in EV.name


def load_frames() -> list[dict]:
    frames = []
    for line in EV.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("tab"):
                continue
            frames.append(rec)
    return frames


def summarize(tables: dict) -> dict:
    rows = tables["ledger_rows"]
    links = tables["track_links"]
    superseded = {l["left"][1] for l in links
                  if l["kind"] == "rename_supersedes" and l["left"][0] == "ledger"}
    active = [r for r in rows if r["lid"] not in superseded]
    discard = [r for r in active if r["kind"] == "discard"]
    unknown = [r for r in active if r["kind"] == "unknown"]
    meld = [r for r in active if r["kind"] == "meld"]
    latest: dict[int, dict] = {}
    for o in tables["owner_resolutions"]:
        latest[o["lid"]] = o
    resolved = sum(1 for r in discard
                   if latest.get(r["lid"]) and latest[r["lid"]]["owner"] in ("我", "下家", "对家", "上家"))
    link_kinds: dict[str, int] = {}
    for l in links:
        link_kinds[l["kind"]] = link_kinds.get(l["kind"], 0) + 1
    nine = [r for r in discard if str(r["tile"]) == "9筒"]
    nine_pairs = sum(1 for a, b in zip(sorted(nine, key=lambda r: r["first_t"]),
                                       sorted(nine, key=lambda r: r["first_t"])[1:])
                     if b["first_t"] - a["first_t"] < 1.0)
    anchored = [r for r in discard if r.get("anchor_oid")]
    return {
        "rows_total": len(rows), "active": len(active), "discard": len(discard),
        "unknown": len(unknown), "meld": len(meld),
        "dropped": len(tables.get("dropped_candidates", [])),
        "rename_supersedes": link_kinds.get("rename_supersedes", 0),
        "alias_of": link_kinds.get("alias_of", 0),
        "claim": link_kinds.get("claim", 0),
        "owner_resolutions": len(tables["owner_resolutions"]),
        "owner_resolved_rows": resolved,
        "owner_coverage": round(resolved / max(1, len(discard)), 4),
        "c1_any_anchor": round(len(anchored) / max(1, len(discard)), 4),
        "nine_tong_rows": len(nine), "nine_tong_dup_pairs": nine_pairs,
        "hash": EventShadow.dump_hash(tables),
    }


def main() -> None:
    frames = load_frames()
    full = json.loads(FULL.read_text(encoding="utf-8"))
    out = {"evidence": EV.name, "evidence_frames": len(frames),
           "note": "离线模拟；自计成本节省=按 stride 反比，放大系数与吞吐增益需真机 stride 趟实测",
           "full": summarize(full), "strides": {}}

    for stride in (2, 3, 4):
        sh = EventShadow()
        fed = 0
        for i, rec in enumerate(frames):
            if i % stride:
                continue
            fed += 1
            sh.apply_frame(
                float(rec["t"]),
                tracked_rows=rec.get("tracked_rows") or (),
                hand_tiles=rec.get("hand_tiles") if "hand_tiles" in rec else None,
                hand_hint=rec.get("hand_hint"),
                melds=rec.get("melds") or (),
                turn=rec.get("turn"),
                greedy_history=rec.get("greedy_history") or (),
            )
        tables = sh.dump_tables()
        s = summarize(tables)
        s["frames_fed"] = fed
        delta = {k: (s[k] - out["full"][k]) for k in
                 ("discard", "unknown", "meld", "dropped", "rename_supersedes",
                  "alias_of", "claim", "owner_resolved_rows", "nine_tong_rows",
                  "nine_tong_dup_pairs")
                 if isinstance(s.get(k), int) and isinstance(out["full"].get(k), int)}
        s["delta_vs_full"] = delta
        out["strides"][str(stride)] = s

    out["readme_rename_gate"] = (
        "rename_supersedes 证据门=连续 3 确认帧；stride 抽帧后『连续』指被喂帧序列中连续——"
        "stride=3 时原名窗口可能整段不被采到，门失败率上升，属可接受的证据稀疏化代价（数字见上）。")
    out["cost_model"] = {
        "hook_self_ms_avg_measured": 39.159,
        "per_frame_cycle_on_ms": 690.2, "per_frame_cycle_off_ms": 416.8,
        "amplified_delta_ms_per_frame": 273.4,
        "stride_self_cost_estimate_ms": {str(k): round(39.159 / k, 1) for k in (2, 3, 4)},
        "caveat": "自计节省=证据落盘+影子推进按 stride 反比；放大分量（GIL/核时竞争）与 stride 的关系非线性，须真机实测",
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("full", "strides", "cost_model")},
                     ensure_ascii=False, indent=1)[:3800])
    print("written:", OUT)


if __name__ == "__main__":
    main()
