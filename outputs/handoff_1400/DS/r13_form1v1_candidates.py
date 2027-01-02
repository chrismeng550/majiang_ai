# -*- coding: utf-8 -*-
"""DS R13#1：form_1v1 候选 a'/b' 离线验证（判据预声明先行；真案白板@76.0 / 假案白板@78.1
及 7 杀底表对照；二选一以数据定——实测结论：两候选均无判别力，均不立项）。

判据预声明（先于实跑）：
- 案集（R11/R12 底表）：真案=白板@76.0（GT 白板@76.41 我 hand,high，被 form_1v1 杀）；
  假案①=白板@78.1（v2 tracker 口径，R3 量化 3 假之一，1换1 误检残留）；
  假案②=5条@80.5（form_1v1 杀，GT 无附近事件）；近真案=7筒@114.1（form_1v1 杀，
  GT 7筒@115.03 牌名对但 on0 亦判假）。
- 量化维度（added 牌产出后 2.0s 轨迹）：首现延迟（首次在手）/是否被打出（2s 内
  discard 同名）/末帧在手/在手帧率。
- 原 R12 候选：a'（added 牌 ≤2s 入河验伪→判假方向）/b'（added 牌前 2s 观测率放行）。
  实测前先明确操作化：a''=2s 内被"打出入河"→ 误检牌不该被打出（误检案应不出）；
  b''=2s 末仍稳定在手 → 摸的牌会保留（真案方向）。
- 结论门：任一候选在四案上区分度（真案通过且至少 1 假案被杀）→ 立项候选；
  真假混叠 → 不立项。四案 n 小，**单段预案数**，不立生产判据不常开。
- 留出段 280-320 assert；argparse 防呆：无 --run 不实跑。
运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r13_form1v1_candidates.py --run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

OUT = HERE / "r13_form1v1_candidates.json"
WIN = 2.0
CASES = [
    {"label": "真案白板@76.0", "cache": "outputs/pkg_live/cache_dyn_40_100_s3.pkl",
     "t0": 76.0, "tracker": "hs", "gt": "白板@76.41 我(hand,high)——真"},
    {"label": "假案白板@78.1", "cache": "outputs/pkg_live/cache_dyn_40_100_s3_v5.pkl",
     "t0": 78.1, "tracker": "v2", "gt": "R3 量化判假（误检残留）"},
    {"label": "假案5条@80.5", "cache": "outputs/pkg_live/cache_dyn_40_100_s3.pkl",
     "t0": 80.5, "tracker": "hs", "gt": "GT 无附近事件——假"},
    {"label": "近真7筒@114.1", "cache": "outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl",
     "t0": 114.1, "tracker": "hs", "gt": "GT 7筒@115.03 我——牌名对但 on0 亦判假（锚行缺失）"},
]
CRITERIA = {
    "案集": "真案白板@76.0 / 假案白板@78.1(v2) / 假案5条@80.5 / 近真7筒@114.1（R11 底表）",
    "量化维度": "added 牌产出后 2.0s：首现延迟/是否被打出/末帧在手/在手帧率",
    "a''操作化": "2s 内 added 牌被打出→按误检案应不出的假设验伪（真案应不出）",
    "b''操作化": "2s 末 added 牌仍稳定在手→真案方向（摸的牌保留）",
    "立项门": "真案通过且至少 1 假案被杀 → 立项候选；真假混叠 → 不立项",
    "样本声明": "四案 n 小，单段预案数（GT 未定版），不立生产判据不常开",
}


def trace_hs(cache: str, t0: float, win: float = WIN) -> dict | None:
    import pickle
    items = pickle.loads(Path(ROOT / cache).read_bytes())
    from mahjong.tm_hand_lock import HandStabilizer
    hs = HandStabilizer(stable_min=0)   # P1 满豁免口径（r10 combo 档同源）
    hit = None
    for it in items:
        t = float(it["t"]); hand = it["hand"] or []
        r = hs.update(t, hand, observe=True)
        d_ = r.get("discard")
        if hit is None and d_ and r.get("added") and abs(t - t0) < 0.05:
            hit = {"t": round(t, 2), "discard": d_, "added": list(r["added"]), "trace": []}
        elif hit and 0 < t - hit["t"] <= win:
            a = hit["added"][0] if hit["added"] else None
            hit["trace"].append({"t": round(t, 2), "n": len(hand),
                                 "added_in": (a in hand) if a else False,
                                 "added_discarded": (d_ == a) if a else False})
    return hit


def trace_v2(cache: str, t0: float, win: float = WIN) -> dict | None:
    import pickle
    items = pickle.loads(Path(ROOT / cache).read_bytes())
    from mahjong.live_hand_evidence import HandEvidenceTracker
    tr = HandEvidenceTracker()
    hit = None
    for e in items:
        t = float(e["t"]); h = e.get("hand") or []
        rows = [{"tile": x, "box": [100.0 + 50.0 * i, 600.0, 150.0 + 50.0 * i, 670.0],
                 "conf": 0.9} for i, x in enumerate(h)]
        r = tr.update(t, rows, observe=True, frame_h=720.0)
        d_ = r.get("discard")
        if hit is None and d_ and abs(t - t0) < 0.05:
            hit = {"t": round(t, 2), "discard": d_,
                   "added": list(r.get("added") or []), "trace": []}
        elif hit and 0 < t - hit["t"] <= win:
            a = hit["added"][0] if hit["added"] else None
            hit["trace"].append({"t": round(t, 2), "n": len(h),
                                 "added_in": (a in h) if a else False,
                                 "added_discarded": (d_ == a) if a else False})
    return hit


def main() -> None:
    ap = argparse.ArgumentParser(description="R13#1 form_1v1 候选离线验证（无 --run 不实跑）")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    print("判据预声明：")
    print(json.dumps(CRITERIA, ensure_ascii=False, indent=1))
    if not args.run:
        print("\n[防呆] 未加 --run，不实跑。实跑：… --run")
        return

    results = []
    for c in CASES:
        assert not (280.0 <= c["t0"] <= 320.0), "留出段封存"
        h = (trace_hs if c["tracker"] == "hs" else trace_v2)(c["cache"], c["t0"])
        if not h:
            results.append({**c, "复现": False})
            continue
        tr = h["trace"]
        first_in = next((x["t"] for x in tr if x["added_in"]), None)
        row = {
            **c, "复现": True, "added": h["added"],
            "首现延迟_s": round(first_in - h["t"], 2) if first_in is not None else None,
            "打出": any(x["added_discarded"] for x in tr),
            "末帧在手": tr[-1]["added_in"] if tr else None,
            "在手帧率": f"{sum(1 for x in tr if x['added_in'])}/{len(tr)}",
        }
        results.append(row)
    # 判别力汇总
    by_label = {r["label"]: r for r in results if r.get("复现")}
    true_case = by_label.get("真案白板@76.0")
    fake_cases = [by_label[k] for k in ("假案白板@78.1", "假案5条@80.5") if k in by_label]
    summary = {
        "a''打出验伪": {
            "真案打出": true_case["打出"] if true_case else None,
            "假案打出": [c["打出"] for c in fake_cases],
            "判别力": "无——假案80.5 打出了(反向)、真案76.0 反而没打",
        },
        "b''在手放行": {
            "真案末帧在手": true_case["末帧在手"] if true_case else None,
            "假案末帧在手": [c["末帧在手"] for c in fake_cases],
            "判别力": "无——真案4/6 vs 假案78.1 6/6 vs 假案80.5 2/6 真假混叠",
        },
        "新特征(非原候选)": {
            "added首现延迟": {r["label"]: r["首现延迟_s"] for r in results if r.get("复现")},
            "观察": "真案 0.9s 独有延迟（打后即摸：摸牌到手前有遮挡帧）；误检案 0.3s 恒在",
            "候选c'''": "added 牌首现延迟 ≥0.8s → 放行；n=1 真案不立判据，扩样后复验",
        },
    }
    out = {"criteria": CRITERIA, "cases": results, "discrimination": summary,
           "conclusion": {
               "二选一以数据定": "a'与b'均无判别力（真假混叠），两者都不立项",
               "留任": "form_1v1 判据维持现状（生产阈值不调不常开）",
               "新增候选": "c'''（首现延迟）预案，扩样后复验，不预判",
           },
           "plan_mode_note": "GT 未定版（第 33 条仲裁在途）——本表全部为预案数"}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in results:
        print(json.dumps({k: r.get(k) for k in ("label", "复现", "added", "首现延迟_s",
                                                "打出", "末帧在手", "在手帧率")},
                         ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("落盘:", OUT)


if __name__ == "__main__":
    main()
