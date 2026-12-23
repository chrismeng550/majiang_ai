# -*- coding: utf-8 -*-
"""模型 C 第二轮：95s 截图 15 条逐条归因 + history_sync 三规则在 60-120s 三 dump 上的评估。

输出：
  outputs/pkg_live/model_c2_attr.csv   逐条归因（截图 15 条 + bench_r8p4c 92-98s 逐帧 history）
  stdout JSON                          汇总数字（报告直接引用）
临时文件放 outputs/pkg_live/model_c2_tmp/，结束前清理。

用法: .venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_history_sync.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mahjong.history_sync import (  # noqa: E402
    dedupe_same_physical, drop_claimed_meld_discards, pool_balance, tile_center_dist,
)

LIVE = Path(__file__).resolve().parent
TMP = LIVE / "model_c2_tmp"
ATTR_CSV = LIVE / "model_c2_attr.csv"
DUMPS = ["bench_r8p4c_60_120", "bench_r8p4b_60_120", "bench_r8p4_60_120"]
DEAL_T = 60.0
PREDEAL_STICKY = 0.5
MELD_WINDOW = 12.0
SHOT_TILES = ["5筒", "西风", "西风", "白板", "白板", "8条", "发财", "北风",
              "8条", "9万", "西风", "3筒", "发财", "2条", "3筒"]
SHOT_HAND = ["5筒", "5筒", "7万", "2筒", "8万", "5条", "2万", "8万", "1筒", "2万", "4万", "7筒", "3条"]
SHOT_MELDS = [{"tile": "白板", "action": "peng", "tiles": ["白板"] * 3, "t": 79.157}]
SHOT_POOL_HUD = {"万": "29/36", "条": "31/36", "筒": "28/36",
                 "东": 4, "南": 4, "西": 0, "北": 1, "中": 4, "发": 2, "白": 0}


def _center(box):
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


def _relabel_tids(dump: list[dict]) -> set[int]:
    seen: dict[int, set[str]] = {}
    for f in dump:
        for r in f.get("rows") or []:
            tid = r.get("tid")
            if tid is not None and r.get("tile"):
                seen.setdefault(tid, set()).add(str(r["tile"]))
        for h in f.get("history") or []:
            tid = h.get("track_id")
            if tid is not None and h.get("tile"):
                seen.setdefault(tid, set()).add(str(h["tile"]))
    return {tid for tid, tiles in seen.items() if len(tiles) > 1}


def _attr_row(h: dict, t: float, melds: list[dict], relabel_tids: set[int],
              peers: list[dict]) -> dict:
    """按 A/B/C/D/E 归因单条 history，附证据。"""
    tile = str(h.get("tile") or "")
    tid = h.get("track_id")
    ft = float(h.get("first_t") or 0.0)
    box = h.get("box") or []
    cx, cy = _center(box) if box else (0.0, 0.0)
    reasons = []
    cat = "E"
    if ft - DEAL_T < PREDEAL_STICKY:
        cat = "A"
        reasons.append(f"first_t={ft:.2f}s 距开会话 60.0s <{PREDEAL_STICKY}s，开会话旧牌/误检")
    else:
        for m in melds or []:
            if str(m.get("tile") or "") != tile or m.get("t") is None:
                continue
            if abs(ft - float(m["t"])) <= MELD_WINDOW:
                cat = "B"
                reasons.append(f"与 {m.get('player','')} {m.get('action','')} {tile}(t={float(m['t']):.3f}s) 同牌近时，claimed={h.get('claimed')} 未生效")
                break
    if cat == "E":
        for p in peers:
            if p.get("track_id") == tid or str(p.get("tile") or "") != tile:
                continue
            pbox = p.get("box") or []
            if not pbox:
                continue
            d = tile_center_dist(box, pbox)
            if d <= 0.9 and abs(ft - float(p.get("first_t") or 0.0)) > 2.0:
                cat = "C"
                reasons.append(f"与 tid{p.get('track_id')}/seq{p.get('seq')} 同牌中心距 {d:.3f} 张、first_t 差 {abs(ft-float(p.get('first_t') or 0)):.2f}s → 重复建轨")
                break
    if cat == "E" and tid in relabel_tids:
        cat = "D"
        reasons.append(f"tid{tid} 在回放中牌名多次变化(relabel)")
    if cat == "E":
        reasons.append("未在旧牌/被碰/重复/relabel 规则中命中，按真牌保留")
    action = {"A": "剔除开会话旧牌(predeal 过滤)", "B": "剔除被碰/吃/杠拿走的弃牌",
              "C": "同物理牌去重，保留 seq/first_t 更早一条", "D": "冻结已确认轨迹牌名，避免 relabel 污染",
              "E": "保留"}[cat]
    return {"t": round(t, 3), "frame": round(t, 3), "tid": tid, "seq": h.get("seq"),
            "tile": tile, "category": cat, "reason": "; ".join(reasons),
            "suggested_action": action, "source": "bench_r8p4c_92_98s",
            "first_t": round(ft, 3), "cx": round(cx, 1), "cy": round(cy, 1)}


def _shot_attribution() -> list[dict]:
    """截图 15 条逐条归因（结合 bench_r8p4c 92-98s 证据 + 用户实拍反馈）。"""
    specs = [
        ("A", "5筒根本没打出、手牌已有 2 张 5筒；开会话时桌面旧牌/误检（对应 first_t=60.0 旧牌类）", "剔除旧牌/误检"),
        ("D", "实为北风被识别成西风；r8p4c 94.66s tid2/tid3 北风 det=南风/8条 cc=0.987/0.970", "修正北风/西风分类"),
        ("D", "实为北风被识别成西风（用户指出西风×3 里 2 条其实是北风）；tid1 60.0s 旧牌 det=南风 cc=0.308", "修正分类并剔除旧牌"),
        ("A", "开会话旧牌：r8p4c 92-98s history 中白板 tid5/6/7 first_t=60.0/60.0/60.3，非本局打出", "剔除开会话旧牌"),
        ("B", "白板打出的那张被上家碰走（meld 上家 peng 白板 t=79.157s），但 claimed 未生效仍留在未归属", "drop_claimed_meld_discards"),
        ("C", "8条实际 1 张却重复 2 条（与第 9 条同牌近距重复建轨）", "dedupe_same_physical"),
        ("C", "发财实际 1 张却重复 2 条（与第 13 条重复）", "dedupe_same_physical"),
        ("E", "真北风（用户确认实际北风 2 张，另 2 张被误认成西风）", "保留"),
        ("C", "8条重复的第 2 条", "dedupe_same_physical"),
        ("E", "真 9万", "保留"),
        ("D", "实为北风被识别成西风（用户指出两个北风被认成西风）", "修正北风/西风分类"),
        ("C", "3筒重复的第 1/2 条之一（同牌名 2 条）", "dedupe_same_physical"),
        ("C", "发财重复的第 2 条", "dedupe_same_physical"),
        ("E", "真 2条", "保留"),
        ("C", "3筒重复的第 2 条", "dedupe_same_physical"),
    ]
    out = []
    for i, (tile, (cat, reason, action)) in enumerate(zip(SHOT_TILES, specs), 1):
        out.append({"t": 95.0, "frame": "screenshot_95s", "tid": f"#{i}", "seq": i,
                    "tile": tile, "category": cat, "reason": reason,
                    "suggested_action": action, "source": "screenshot_95s"})
    return out


def _near_pairs(hist: list[dict]) -> list[dict]:
    out = []
    for i in range(len(hist)):
        for j in range(i + 1, len(hist)):
            a, b = hist[i], hist[j]
            if a.get("tile") == b.get("tile") and a.get("box") and b.get("box"):
                d = tile_center_dist(a["box"], b["box"])
                if d <= 0.9 and abs(float(a.get("first_t") or 0) - float(b.get("first_t") or 0)) > 2.0:
                    out.append({"tile": a["tile"], "tids": [a.get("track_id"), b.get("track_id")],
                                "dist": round(d, 3)})
    return out


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    r8c = json.loads((LIVE / "bench_r8p4c_60_120.json").read_text(encoding="utf-8"))["segments"][0]["results_dump"]
    relabel = _relabel_tids(r8c)

    # 第 1 步：92-98s 逐帧 history 归因 + 截图 15 条
    attr_rows = _shot_attribution()
    for f in r8c:
        if not (92.0 <= f["t"] <= 98.0):
            continue
        h = f.get("history") or []
        melds = f.get("melds") or []
        for x in h:
            attr_rows.append(_attr_row(x, f["t"], melds, relabel, h))
    fields = ["t", "frame", "tid", "seq", "tile", "category", "reason", "suggested_action", "source"]
    with ATTR_CSV.open("w", encoding="utf-8-sig", newline="") as fp:
        wr = csv.DictWriter(fp, fieldnames=fields)
        wr.writeheader()
        for r in attr_rows:
            wr.writerow({k: r.get(k, "") for k in fields})

    shot_rows = [r for r in attr_rows if r["source"] == "screenshot_95s"]
    dump_rows = [r for r in attr_rows if r["source"] != "screenshot_95s"]
    shot_cat = dict(Counter(r["category"] for r in shot_rows))
    dump_cat = dict(Counter(r["category"] for r in dump_rows))

    # 第 2 步：三个 dump 上评估三规则
    per_dump = {}
    for name in DUMPS:
        dump = json.loads((LIVE / f"{name}.json").read_text(encoding="utf-8"))["segments"][0]["results_dump"]
        cur_n = aft_n = near_before = near_after = 0
        eff_meld: list[dict] = []
        eff_dedupe: list[dict] = []
        over_before = over_after = 0
        for f in dump:
            h = f.get("history") or []
            melds = f.get("melds") or []
            hand = f.get("hand") or []
            cur_n += len(h)
            near_before += len(_near_pairs(h))
            b0 = pool_balance(h, hand, melds)
            over_before += b0["over_total"]
            k1, rm1 = drop_claimed_meld_discards(h, melds)
            for x in rm1:
                if len(eff_meld) < 40:
                    eff_meld.append({"t": round(f["t"], 2), "tid": x["row"].get("track_id"),
                                     "tile": x["row"].get("tile"), "reason": x["reason"]})
            k2, rm2 = dedupe_same_physical(k1)
            for x in rm2:
                if len(eff_dedupe) < 40:
                    eff_dedupe.append({"t": round(f["t"], 2), "tid": x["removed"].get("track_id"),
                                       "tile": x["removed"].get("tile"),
                                       "kept_tid": x.get("kept_track_id"), "dist": x["dist"], "dt": x["dt"]})
            aft_n += len(k2)
            near_after += len(_near_pairs(k2))
            b1 = pool_balance(k2, hand, melds)
            over_after += b1["over_total"]
        last = dump[-1]
        lh = last.get("history") or []
        lm = last.get("melds") or []
        lhand = last.get("hand") or []
        lk1, _ = drop_claimed_meld_discards(lh, lm)
        lk2, _ = dedupe_same_physical(lk1)
        lb0 = pool_balance(lh, lhand, lm)
        lb1 = pool_balance(lk2, lhand, lm)
        per_dump[name] = {
            "frames": len(dump),
            "history_sum_all_frames": {"before": cur_n, "after": aft_n, "delta": aft_n - cur_n},
            "near_pairs_sum_all_frames": {"before": near_before, "after": near_after},
            "pool_over_sum_all_frames": {"before": over_before, "after": over_after},
            "last_frame": {"t": round(last["t"], 3), "before": len(lh), "after": len(lk2),
                           "near_before": len(_near_pairs(lh)), "near_after": len(_near_pairs(lk2)),
                           "pool_over_before": lb0["over"], "pool_over_after": lb1["over"],
                           "remaining_before": lb0["remaining"], "remaining_after": lb1["remaining"]},
            "rule_drop_claimed_meld_count": len(eff_meld),
            "rule_dedupe_same_physical_count": len(eff_dedupe),
            "eff_drop_claimed_meld_samples": eff_meld[:12],
            "eff_dedupe_samples": eff_dedupe[:12],
        }

    # 第 3 步：95s 截图牌池核对
    copies = {t: 4 for t in ("万", "条", "筒", "东", "南", "西", "北", "中", "发", "白")}
    shot_balance = pool_balance([{"tile": t} for t in SHOT_TILES], SHOT_HAND, SHOT_MELDS,
                                {t: 4 for t in set(SHOT_TILES) | set(SHOT_HAND) | {"白板", "红中", "北风", "西风", "发财"}})
    out = {
        "step0": {"history_last_n": 28, "near_pairs_last_n": 3, "source": "analyze_history_order.py/ bench_r8p4_60_120.json"},
        "step1": {"screenshot_15_category": shot_cat, "dump_92_98_category": dump_cat,
                  "dump_92_98_rows": len(dump_rows), "attr_csv": str(ATTR_CSV)},
        "step2": per_dump,
        "step3": {"shot_balance": shot_balance, "hud_pool_display": SHOT_POOL_HUD},
    }
    (TMP / "eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
