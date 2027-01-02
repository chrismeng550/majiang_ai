# -*- coding: utf-8 -*-
"""DS R16#5：框级 join 离线量化——感知错案（7条≠7筒/1筒→1万 家族）翻转实测。

判据（冻结于 r16_frame_join_criteria.md §1，先于实跑）：
- 样本准入：定版 GT（sha16 硬校验）每条事件，|Δt|≤1.0s 缓存窗内全部检测框（不筛牌名）；
  准入门 = 窗内同名框数=0 且窗内框总数≥8（界定"感知错候选"）。
- 错名家族候选：窗内牌名聚类，计数前 K=3 且 ≥窗框数 8% 的牌名。
- off 命中：候选族含 GT 牌名（别名归一）——准入门下预期 0。
- on 命中：对候选族代表框（各簇窗内最高置信框）±0.45s 逐帧喂 CentralRezoomVoter
  （票窗 2.0s，agree_need=2），投票后牌名进候选族再判含 GT。
- 产出：翻转数（off=0→on=1）/打翻数（off=1→on=0）/逐案明细；denom 小样本声明强制同报。
- 翻转=0 时本线按用户令关闭上屏推进（如实申报不凑数）。

留出段 280-320 assert 封存；argparse 防呆：无 --run 只打印判据。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

GT_PATH = ROOT / "outputs/handoff_1720/X3/user_first_run/gt_checked_60-160_gt_v1.json"
GT_SHA16 = "7e876951792313d2"
CACHES = {
    "dense_100_145": ROOT / "outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl",
    "dense_40_100": HERE / "cache_dyn_60_100_s03.pkl",
    "ext_145_160": HERE / "cache_dyn_145_160_s03.pkl",
}
SEG_SPAN = {"dense_100_145": (100.0, 145.0), "dense_40_100": (40.0, 100.0), "ext_145_160": (145.0, 160.0)}
JOIN_WIN = 1.0
FEED_HALF = 0.45
VOTE_WIN_S = 2.0
TOP_K = 3
FAM_MIN_FRAC = 0.08
MIN_BOXES = 8
OUT = HERE / "r16_frame_join_quant.json"

ALIAS = {
    "一萬": "1万", "二萬": "2万", "三萬": "3万", "四萬": "4万", "五萬": "5万",
    "六萬": "6万", "七萬": "7万", "八萬": "8万", "九萬": "9万",
    "東風": "东风", "南風": "南风", "西風": "西风", "北風": "北风",
    "發財": "发财", "紅中": "红中",
}


def _norm(tile: str) -> str:
    return ALIAS.get(str(tile or "").strip(), str(tile or "").strip())


def load_gt_events() -> list[dict]:
    d = json.loads(GT_PATH.read_text(encoding="utf-8"))
    out = []
    for k, v in d["passes"].items():
        for e in v["events"]:
            tile = str(e.get("tile") or "")
            if tile and tile != "?":
                out.append({"t": float(e["t"]), "tile": tile, "owner": str(e.get("owner") or ""),
                            "seg": k})
    out.sort(key=lambda x: x["t"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="R16#5 框级 join 量化（无 --run 不实算）")
    ap.add_argument("--run", action="store_true", help="实算（读缓存+喂投票器，需模型）")
    args = ap.parse_args()
    assert all(not (280.0 <= lo <= 320.0 or 280.0 <= hi <= 320.0)
               for lo, hi in SEG_SPAN.values()), "留出段封存"
    print("判据（冻结）：准入=窗内同名0框+框总数≥8；候选族=top3 且 ≥8%；off=族含GT（准入下恒0）；"
          "on=代表框投票后族含GT。翻转=0→本线关闭上屏推进（用户令）。")
    print("denom 小样本声明（预挂）：准入案个位数 ≪60，案例级证据不构成指标级结论")
    if not args.run:
        print("[防呆] 未加 --run，不实算。命令: … --run")
        return
    sha = hashlib.sha256(GT_PATH.read_bytes()).hexdigest()[:16]
    assert sha == GT_SHA16, f"GT sha 不符：{sha}"
    print("GT sha16 校验通过:", GT_SHA16)

    from mahjong.rezoom_vote import CentralRezoomVoter
    from mahjong.vision_auto import get_vision_engine
    from mahjong.video import VideoFrameReader

    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪：{eng.load_error}")
    events = load_gt_events()
    video = ROOT / "data" / "uploads" / "麻将素材1.mp4"
    reader = VideoFrameReader(str(video))

    out: dict = {"gt_sha16": GT_SHA16, "criteria": {
        "准入": "窗内同名0框 且 框总数≥8", "候选族": "top3 且 ≥窗框数8%",
        "off": "族含GT(准入下恒0)", "on": "代表框投票后族含GT",
        "denom_decl": "准入案个位≪60 案例级证据", "翻转0语义": "本线关闭上屏推进（用户令）",
    }, "cases": []}
    n_flip = n_unflip = 0
    for seg, cpath in CACHES.items():
        lo, hi = SEG_SPAN[seg]
        items = pickle.loads(cpath.read_bytes())
        for ev in events:
            if not (lo <= ev["t"] <= hi):
                continue
            near = []
            for it in items:
                if abs(float(it["t"]) - ev["t"]) <= JOIN_WIN:
                    for r in it.get("rows") or []:
                        near.append({"t": float(it["t"]), "tile": str(r.get("tile") or ""),
                                     "box": [float(x) for x in (r.get("box") or [])[:4]],
                                     "conf": float(r.get("conf") or 0.0)})
            same_n = sum(1 for r in near if _norm(r["tile"]) == _norm(ev["tile"]))
            if same_n != 0 or len(near) < MIN_BOXES:
                continue     # 不准入
            cnt = Counter(r["tile"] for r in near)
            fam = [t for t, c in cnt.most_common(TOP_K)
                   if c >= max(1, int(FAM_MIN_FRAC * len(near)))]
            off_hit = any(_norm(t) == _norm(ev["tile"]) for t in fam)
            # on：候选族各牌名代表框（窗内该名最高置信框）±0.45s 喂票
            fam_after = set(fam)
            detail_rows = []
            for ftile in fam:
                rep = max((r for r in near if r["tile"] == ftile), key=lambda r: r["conf"])
                voter = CentralRezoomVoter(vote_win_s=VOTE_WIN_S, agree_need=2)
                final = None
                feed_ts = sorted({it["t"] for it in items if abs(float(it["t"]) - rep["t"]) <= FEED_HALF})
                for ft in feed_ts:
                    frame = reader.read_at(round(ft, 4))
                    if frame is None:
                        continue
                    final = voter.update(frame, rep["box"], float(ft), "q",
                                         prior_tile=rep["tile"], prior_conf=rep["conf"], engine=eng)
                after_tile = final["tile"] if final else rep["tile"]
                detail_rows.append({"fam_tile": ftile, "rep_t": rep["t"], "rep_conf": rep["conf"],
                                    "on_tile": after_tile,
                                    "n_votes": final["n_votes"] if final else 0})
                fam_after.add(after_tile)
            on_hit = any(_norm(t) == _norm(ev["tile"]) for t in fam_after)
            flipped = (not off_hit) and on_hit
            unflipped = off_hit and (not on_hit)
            n_flip += flipped
            n_unflip += unflipped
            case = {
                "seg": seg, "gt_t": ev["t"], "gt_tile": ev["tile"], "owner": ev["owner"],
                "boxes_n": len(near), "fam": fam, "off_hit": off_hit, "on_hit": on_hit,
                "flipped": flipped, "unflipped": unflipped, "fam_detail": detail_rows,
            }
            out["cases"].append(case)
            mark = "翻转✓" if flipped else ("打翻✗" if unflipped else "未翻转")
            print(f"[{seg}] GT {ev['tile']}@{ev['t']}({ev['owner']}) 框{len(near)} 族={fam} → {mark}"
                  f" 明细={[(d['fam_tile'], d['on_tile'], d['n_votes']) for d in detail_rows]}")
    reader.close()
    out["summary"] = {"n_cases": len(out["cases"]), "flips": n_flip, "unflips": n_unflip,
                      "denom_decl": "准入案个位≪60 案例级证据不构成指标级结论"}
    print(f"\n=== 准入 {len(out['cases'])} 案：翻转 {n_flip} / 打翻 {n_unflip} ===")
    if n_flip == 0:
        print("翻转=0：二次识别对既有错名族无纠偏力——按用户令本线关闭上屏推进（模块保留归档）")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("落盘:", OUT)


if __name__ == "__main__":
    main()
