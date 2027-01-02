# -*- coding: utf-8 -*-
"""定性证据包：+14 净行（19新/11失）与门开 8 对 IoU<0.55（Qwen 1810 第十二轮任务①）。

对每个差异条目收集**判别证据**（不是判据结论）：
  几何：IoU、中心、面积占幅、边贴（右缘大框）、牌河分区粗标签；
  持久性：证据日志按 track_id 的帧数/首末刻/确认帧数/**牌名稳定性**（中途改名=A信号）；
  链关系：门关权威表与门开重放表中 supersedes/rename_supersedes/alias_of 链接触达情况；
  GT 近邻：同名 ±2.0s 最近 GT 事件（预案数口径，GT 未定版——第33条待仲裁）。

AI 零代判：脚本只列事实字段与三假说（A感知错牌/B独立真事件/C归族窗口可救）各自的
可证伪预测对照位（prediction_matrix），不给任何条目贴定性标签。

红线：只读离线证据/表；holdout 280-320 禁入（t 断言）；不改 flags；不跑真机。
GT 未定版：本产物一切 GT 相关数字标注 provisional=True（预案数，不得作首个数）。

用法:
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1810/QWEN/qualitative_evidence_pack.py [--dry-run]
产物: outputs/handoff_1810/QWEN/qualitative_evidence_pack.json
"""
from __future__ import annotations

import argparse
import importlib.util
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
OUT = HERE / "qualitative_evidence_pack.json"

W, H = 1920.0, 1080.0     # 素材帧幅（cv2 实测）
GT_DT_S = 2.0


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _gt_events() -> list[dict]:
    spec = importlib.util.spec_from_file_location("cv2q", HERE / "comparator_v2.py")
    cv2q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cv2q)
    return cv2q.gt_events()


def _ident(r: dict):
    return (str(r["tile"]), round(float(r["first_t"]), 3))


def _superseded(tables: dict) -> dict[int, dict]:
    """lid -> 使其 superseded 的 link（kind/reason）。"""
    out: dict[int, dict] = {}
    for l in tables["track_links"]:
        if l["kind"] in ("rename_supersedes", "supersedes") and l["left"][0] == "ledger":
            out[int(l["left"][1])] = {"kind": l["kind"], "reason": l.get("reason", ""),
                                      "right": l["right"]}
    return out


def _links_touching(tables: dict, lid: int | None, track: int | None) -> list[dict]:
    out = []
    for l in tables["track_links"]:
        tags = [(l["left"][0], l["left"][1]), (l["right"][0], l["right"][1])]
        if (lid is not None and ("ledger", lid) in tags) or \
           (track is not None and ("track", track) in tags):
            out.append({"kind": l["kind"], "left": l["left"], "right": l["right"],
                        "t": l["t"], "reason": (l.get("reason") or "")[:80]})
    return out


def _durability(evidence_frames: list[dict]) -> dict:
    d: dict[int, dict] = {}
    for fr in evidence_frames:
        for r in fr.get("tracked_rows") or []:
            tid = int(r["track_id"])
            e = d.setdefault(tid, {"frames": 0, "t_first": fr["t"], "t_last": fr["t"],
                                   "confirmed_frames": 0, "tiles": {}})
            e["frames"] += 1
            e["t_last"] = fr["t"]
            if r.get("confirmed"):
                e["confirmed_frames"] += 1
            e["tiles"][str(r.get("tile"))] = e["tiles"].get(str(r.get("tile")), 0) + 1
    return d


def _geo(box) -> dict | None:
    if box is None:
        return None
    cx, cy = (box[0] + box[2]) / 2 / W, (box[1] + box[3]) / 2 / H
    area = (box[2] - box[0]) * (box[3] - box[1]) / (W * H)
    edge = int(box[0] <= 8) + int(box[2] >= W - 8) + int(box[1] <= 8) + int(box[3] >= H - 8)
    zone_y = "far(y<=0.22)" if cy <= 0.22 else ("near(0.52-0.67)" if 0.52 <= cy <= 0.67 else "mid")
    zone_x = "left(<=0.32)" if cx <= 0.32 else ("right(>=0.70)" if cx >= 0.70 else "mid")
    return {"cx": round(cx, 3), "cy": round(cy, 3), "area_frac": round(area, 4),
            "edge_contact": edge, "zone": f"{zone_y}/{zone_x}"}


def _row_pack(r: dict, tables: dict, dur: dict, gt: list[dict]) -> dict:
    sup = _superseded(tables)
    tid = r.get("track_id")
    tile = str(r["tile"])
    gt_near = None
    for e in gt:
        if str(e["tile"]) != tile or tile == "?":
            continue
        dt = abs(float(e["t"]) - float(r["first_t"]))
        if dt <= GT_DT_S and (gt_near is None or dt < gt_near["dt"]):
            gt_near = {"dt": round(dt, 3), "gt_t": e["t"], "gt_owner": e["owner"]}
    return {
        "lid": r["lid"], "tile": tile, "first_t": r["first_t"],
        "t_settled": r.get("t_settled"), "status_kind": r.get("kind"),
        "track_id": tid,
        "geo": _geo(_recover_box(r, tables)),
        "superseded_by": sup.get(r["lid"]),
        "links": _links_touching(tables, r["lid"], tid),
        "durability": dur.get(int(tid)) if tid is not None else None,
        "gt_near_provisional": gt_near,
    }


def _recover_box(row: dict, tables: dict):
    cands = {int(c["ceid"]): c for c in tables["candidates"]}
    for ceid in row.get("evidence") or []:
        c = cands.get(int(ceid))
        if c and c.get("box"):
            return c["box"]
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="定性证据包（只读枚举判别证据，AI 零代判）")
    ap.add_argument("--dry-run", action="store_true", help="只列输入路径，不实算")
    args = ap.parse_args()

    inputs = {"auth_gate_off": str(AUTH), "evidence": str(EV), "gt": "comparator_v2.gt_events()"}
    missing = {k: v for k, v in inputs.items() if k != "gt" and not Path(v).exists()}
    if args.dry_run:
        print(json.dumps({"inputs": inputs, "missing": missing, "provisional_gt": True},
                         ensure_ascii=False, indent=1))
        print("DRY RUN OK（未实算）")
        return
    assert not missing, f"输入缺失: {missing}"

    evidence_frames = [json.loads(x) for x in EV.read_text(encoding="utf-8").splitlines() if x.strip()]
    ts = [f["t"] for f in evidence_frames]
    assert 60.0 <= min(ts) and max(ts) <= 160.0, f"证据段越界 {min(ts)}-{max(ts)}（holdout 禁入）"

    auth = _load(AUTH)
    os.environ["MAHJONG_SHADOW_ALIAS_IOU"] = "1"
    try:
        gated = replay_log(EV).dump_tables()
    finally:
        os.environ.pop("MAHJONG_SHADOW_ALIAS_IOU", None)

    dur = _durability(evidence_frames)
    gt = _gt_events()

    def active(tables):
        sup = _superseded(tables)
        return [r for r in tables["ledger_rows"] if r.get("kind") == "discard" and r["lid"] not in sup]

    ad_off, ad_on = active(auth), active(gated)
    set_off = {_ident(r) for r in ad_off}
    set_on = {_ident(r) for r in ad_on}

    new_items = [_row_pack(r, gated, dur, gt) for r in sorted(
        (r for r in ad_on if _ident(r) not in set_off), key=lambda r: float(r["first_t"]))]
    gone_items = [_row_pack(r, auth, dur, gt) for r in sorted(
        (r for r in ad_off if _ident(r) not in set_on), key=lambda r: float(r["first_t"]))]

    # probe 8 对（门开 active 同名首刻窗对）：逐侧打包 + 门关侧同身份行对照
    def probe(tables):
        sup = _superseded(tables)
        disc = sorted((r for r in tables["ledger_rows"] if r.get("kind") == "discard"
                       and r["lid"] not in sup), key=lambda r: (str(r["tile"]), float(r["first_t"])))
        pairs = []
        for a, b in zip(disc, disc[1:]):
            if str(a["tile"]) != str(b["tile"]) or str(a["tile"]) == "?":
                continue
            if abs(float(a["first_t"]) - float(b["first_t"])) >= 1.0:
                continue
            iou = boxes_iou(_recover_box(a, tables), _recover_box(b, tables))
            pairs.append((a, b, iou))
        return pairs

    pairs_on = probe(gated)
    off_idx = {}
    for r in auth["ledger_rows"]:
        off_idx.setdefault(_ident(r), r)

    pair_items = []
    for a, b, iou in pairs_on:
        pack = {"tile": a["tile"], "t_a": a["first_t"], "t_b": b["first_t"],
                "iou": None if iou is None else round(iou, 4),
                "side_a": _row_pack(a, gated, dur, gt),
                "side_b": _row_pack(b, gated, dur, gt),
                "gateoff_same_identity": {
                    "a": off_idx.get(_ident(a), {}).get("lid"),
                    "b": off_idx.get(_ident(b), {}).get("lid")}}
        pair_items.append(pack)

    out = {
        "provisional": True,
        "provisional_note": "GT 未定版（第33条待用户仲裁，新3 返工 2671ae1）：本包一切 GT 相关字段为预案数，不得作首个数。",
        "caliber": ("证据只列事实：几何（中心/面积/边贴/分区）、持久性（帧数/确认帧/中途改名=牌名稳定性）、"
                    "两表链接触达、门关同身份对照、GT 近邻(±2.0s 预案)。新/失=active discard 身份差集"
                    "（键 (tile, first_t 毫秒取整)）。AI 零代判。"),
        "counts": {"gate_off_active": len(ad_off), "gate_on_active": len(ad_on),
                   "new_idents": len(new_items), "gone_idents": len(gone_items),
                   "probe_pairs_gate_on": len(pair_items)},
        "new_rows": new_items,
        "gone_rows": gone_items,
        "probe_pairs": pair_items,
        "prediction_matrix": {
            "A_感知错牌": {
                "predictions": [
                    "两侧 box 属不同牌河分区或一侧为异常形态（edge_contact>=1、area_frac 离群、高<=0.055H 细条）",
                    "持久性不对称：一侧 frames<=4 或 confirmed_frames=0（短暂幻象）",
                    "牌名稳定性破裂：track 在证据日志中途换牌名（tiles 字典多键）",
                    "rename/supersedes 链触达任一侧且旧牌名≠现牌名（改名即错名的机内痕迹）",
                    "GT 无同名近邻事件（预案数）"],
                "falsified_if": "两侧均 durable(>=6帧且>=2确认)、牌名全程稳定、分区一致、无改名链，且 GT 有两条独立同名事件"},
            "B_独立真事件": {
                "predictions": [
                    "两侧 durable（confirmed_frames>=2）且门开表内 status settled",
                    "两侧 owner resolution 均落定（可查 owner_resolutions 最新条）",
                    "GT 存在同名近邻事件覆盖两侧时刻（预案数；GT 存活仅 11 事件，覆盖弱）",
                    "分区不同且各自形态正常（无细条/边贴大框）"],
                "falsified_if": "任一侧短暂幻象或改名链触达；或 GT 该牌名全段 0 事件（预案数）且无补漏候选"},
            "C_归族窗口可救": {
                "predictions": [
                    "门关时两 track 曾被 alias_of/supersedes 归一（门关同身份对照存在 + links 触达）",
                    "IoU 处于灰带（0.2<=IoU<0.55）或 box 部分重叠/邻接（cx cy 接近）",
                    "track 生死互补：一侧 t_last ≈ 另一侧 first_t（感知重编号而非两次放牌）",
                    "两侧 owner 解析结果相同（若有）"],
                "falsified_if": "门关时两行本就独立（门关 probe 不含该对）且 track 同时在别的帧各自出现（并生活动）"},
        },
        "note_ai_zero_judgment": "本包不提供任何条目的 A/B/C 定性结论；对照位由大脑逐条勾选后回填。",
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {OUT}  new={len(new_items)} gone={len(gone_items)} pairs={len(pair_items)}")


if __name__ == "__main__":
    main()
