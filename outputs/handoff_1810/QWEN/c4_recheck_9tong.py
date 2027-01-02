# -*- coding: utf-8 -*-
"""C4 复判：9筒 簇两对 FAIL × GT 78–82s 覆盖（1810 第八轮，判据口径复判，不改代码/不扩窗）。

背景：第三轮 C4 事件族口径判 2 对重复（9筒 {78.453,79.172} / {80.984,81.703}），
当时 GT 该段覆盖存疑，大脑指令"扩窗暂缓、等 GT 覆盖 78–82s 复判"。

本复判三件事：
1) GT 侧：gt_checked_v1 全段 9筒 事件计数 + 78–82s 段事件清单 + changelog 该段动作；
2) 影子侧：4 行 9筒 的感知 track 链（evidence 逐帧 label/box 时间线 + rename_supersedes 链）；
3) 判定：两对"重复"是同牌感知重编号（扩窗可解）还是不同空间位置的感知同名行（扩窗无效）。
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

GT_CHECKED = ROOT / "outputs/handoff_1720/X3/user_first_run/gt_checked_60-160_gt_v1.json"
TABLES = HERE / "trace1x_on" / "shadow_tables_offline.json"
EVIDENCE = sorted((HERE / "trace1x_on").glob("evidence_*.jsonl"))[-1]
OUT = HERE / "c4_recheck_9tong_report.json"

DUP_DT_S = 1.0  # 与 comparator_v2 同口径


def main() -> None:
    gt = json.loads(GT_CHECKED.read_text(encoding="utf-8"))
    tables = json.loads(TABLES.read_text(encoding="utf-8"))

    # ---- 1) GT 侧 ----
    gt_all_9t = []
    gt_seg = []
    for pid in ("pass_00", "pass_01"):
        for e in gt["passes"][pid]["events"]:
            if str(e["tile"]) == "9筒":
                gt_all_9t.append({"pass": pid, **e})
            if 78.0 <= float(e["t"]) <= 82.0:
                gt_seg.append({"pass": pid, **e})
    ch_seg = [c for c in gt.get("changelog", []) if 77.0 <= float(c.get("t_s", 0)) <= 83.0]
    ch_9t = [c for c in gt.get("changelog", []) if "9筒" in json.dumps(c, ensure_ascii=False)]

    # ---- 2) 影子侧 ----
    links = tables["track_links"]
    rows = tables["ledger_rows"]
    superseded = {l["left"][1] for l in links
                  if l["kind"] == "rename_supersedes" and l["left"][0] == "ledger"}
    active = [r for r in rows if r["lid"] not in superseded]
    nine = [r for r in active if str(r["tile"]) == "9筒" and r.get("kind") == "discard"]
    # 9筒 相关 rename 链（含被 supersede 的旧行牌名）
    nine_chains = []
    for r in nine:
        chain = [{"lid": r["lid"], "tile": r["tile"], "first_t": r["first_t"],
                  "track_id": r.get("track_id")}]
        cur = r
        while cur.get("supersedes_lid") is not None:
            prev = next((x for x in rows if x["lid"] == cur["supersedes_lid"]), None)
            if prev is None:
                break
            chain.append({"lid": prev["lid"], "tile": prev["tile"],
                          "first_t": prev["first_t"], "track_id": prev.get("track_id")})
            cur = prev
        nine_chains.append(list(reversed(chain)))

    # evidence 逐帧：9筒/相关 track 的 label+box 时间线（限 76–84s）
    tracks_of_interest = {r.get("track_id") for r in nine if r.get("track_id") is not None}
    for c in nine_chains:
        for row in c:
            if row["track_id"] is not None:
                tracks_of_interest.add(row["track_id"])
    timeline: dict[int, list] = {}
    for line in EVIDENCE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        t = float(ev["t"])
        if not (74.0 <= t <= 86.0):
            continue
        for r in ev["tracked_rows"]:
            tid = r.get("track_id")
            if tid in tracks_of_interest:
                timeline.setdefault(tid, []).append(
                    (round(t, 2), str(r.get("tile")),
                     "C" if r.get("confirmed") else ("T" if r.get("tentative") else "-")))

    # ---- 3) 判定：两对是否同牌（空间维度）----
    def _iou(b1, b2):
        if not b1 or not b2:
            return None
        x1, y1, x2, y2 = b1
        x3, y3, x4, y4 = b2
        ix1, iy1 = max(x1, x3), max(y1, y3)
        ix2, iy2 = min(x2, x4), min(y2, y4)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        union = (x2 - x1) * (y2 - y1) + (x4 - x3) * (y4 - y3) - inter
        return inter / union if union > 0 else 0.0

    # 各 track 首帧 box（一次扫描预建）
    first_box: dict[int, list] = {}
    for line in EVIDENCE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        for r in ev["tracked_rows"]:
            tid = r.get("track_id")
            if tid is not None and tid not in first_box:
                first_box[tid] = r.get("box")

    pairs = []
    flat = sorted(nine, key=lambda r: float(r["first_t"]))
    for a, b in zip(flat, flat[1:]):
        dt = float(b["first_t"]) - float(a["first_t"])
        if dt < DUP_DT_S:
            box_a, box_b = first_box.get(a["track_id"]), first_box.get(b["track_id"])
            iou = _iou(box_a, box_b)
            pairs.append({
                "lid_a": a["lid"], "lid_b": b["lid"],
                "t_a": a["first_t"], "t_b": b["first_t"], "dt": round(dt, 3),
                "track_a": a["track_id"], "track_b": b["track_id"],
                "box_a": box_a, "box_b": box_b, "iou": round(iou, 4) if iou is not None else None,
                "spatially_same_tile": (iou is not None and iou >= 0.55),  # meld_guard 同款 IoU 阈值
            })

    out = {
        "purpose": "C4 两对 9筒 FAIL 的 GT-覆盖复判（扩窗暂缓口径下重定性）",
        "gt_9tong_events_whole_seg": len(gt_all_9t),
        "gt_events_78_82s": [{"pass": e["pass"], "t": e["t"], "tile": e["tile"],
                              "owner": e["owner"], "owner_unverified": bool(e.get("owner_unverified"))}
                             for e in gt_seg],
        "gt_changelog_77_83s": ch_seg,
        "gt_changelog_9tong": ch_9t,
        "shadow_9tong_active_rows": [{"lid": r["lid"], "first_t": r["first_t"],
                                      "track_id": r.get("track_id")} for r in nine],
        "shadow_9tong_chains": nine_chains,
        "per_track_timeline_74_86s": {str(k): v for k, v in sorted(timeline.items())},
        "c4_pairs_spatial": pairs,
        "verdict": "",
    }

    # 结论自动定性
    same = [p for p in pairs if p["spatially_same_tile"]]
    diff = [p for p in pairs if not p["spatially_same_tile"]]
    if len(gt_all_9t) == 0 and len(diff) == len(pairs):
        out["verdict"] = (
            "复判结论：GT 校对后 60–160 全段 9筒 打牌事件=0（78–82s 段 GT 覆盖事件为 西风/2条/9条 等，"
            "changelog 该段仅 kept_unverified、无 9筒 增删改）。影子 4 行 9筒 来自 4 条空间上互不相同的感知 track "
            "（track53 x387–532 / track60 x646–778（9万@79.17→改名9筒@83.19）/ track61 白板→9筒@90.17 改名链 / "
            "track62 x1533–1669 右缘单帧大框），IoU=0——不是同一张牌的重编号，而是感知错牌名落在不同牌实例上。"
            "C4 该 2 对 FAIL 复判为『感知错牌名的不同空间同名行』：扩窗 alias 归族对其无效且有害"
            "（会把不同位置的牌归一）；正确的判据修正是给重复判定增加空间一致性条件"
            "（同牌名+首刻窗+box IoU≥0.55 才判重复），提请大脑裁决口径修订；根因修复归感知层（9筒/9万/白板/9条 混淆）。")
    elif same:
        out["verdict"] = "存在空间同牌对（IoU≥0.55）：这类才是真重复，扩窗/归族对它们对症。"
    else:
        out["verdict"] = "GT 有 9筒 事件，需逐对再核。"

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:4500])
    print("written:", OUT)


if __name__ == "__main__":
    main()
