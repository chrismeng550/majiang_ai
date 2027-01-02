# -*- coding: utf-8 -*-
"""DS R15#5：中央二次识别线离线量化——dense 两段 + 扩段识别率前后对照（判据冻结 §3）。

判据预声明（r15_rezoom_interface.md §3，先于实跑冻结）：
- 主判据：中央河牌识别率（前后对照）。对定版 GT（sha16 硬校验不符即拒跑）每条事件，
  在 |Δt|≤1.0s 缓存窗内取该牌检测行（zone 不限，事件级至多计 1），判"识别对" =
  行牌名与 GT 牌名别名归一后一致（别名表 r13_alias_table.json 16 变体）。
- 前口径（off）：缓存行原 tile。
- 后口径（on）：同缓存行 box 在 ±0.45s 内逐帧喂 CentralRezoomVoter（票窗 2.0s），
  取投票后 tile。
- 产出数：off 识别率 / on 识别率 / 差值（pp）/ 各段 n；denom 小样本声明义务同报
  （GT 我打事件个位数，n≪60 不构成指标级结论，只作方向证据）。
- c''' 维持候选不立判据；不改 form_1v1/不改 TILE_CHECK/不改区域锁定。

段面：dense_100_145（cache_dyn_100_145_s03.pkl）/ dense_40_100（r15_build_cache_60_100.py 产物
cache_dyn_60_100_s03.pkl）/ ext_60_100 与 ext_145_160（同两缓存文件，扩段并入本线）。
留出段 280-320 assert 封存；argparse 防呆：无 --run 只打印判据。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

GT_PATH = ROOT / "outputs/handoff_1720/X3/user_first_run/gt_checked_60-160_gt_v1.json"
GT_SHA16 = "7e876951792313d2"
CACHES = {
    "dense_100_145": ROOT / "outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl",
    "dense_40_100": HERE / "cache_dyn_60_100_s03.pkl",
    "ext_145_160": HERE / "cache_dyn_145_160_s03.pkl",
}
SEG_SPAN = {"dense_100_145": (100.0, 145.0), "dense_40_100": (40.0, 100.0), "ext_145_160": (145.0, 160.0)}
JOIN_WIN = 1.0        # GT 事件 ↔ 缓存行时间窗
FEED_HALF = 0.45      # 投票喂帧半窗（±0.45s）
VOTE_WIN_S = 2.0
OUT = HERE / "r15_rezoom_quant.json"

ALIAS = {
    "一萬": "1万", "二萬": "2万", "三萬": "3万", "四萬": "4万", "五萬": "5万",
    "六萬": "6万", "七萬": "7万", "八萬": "8万", "九萬": "9万",
    "東風": "东风", "南風": "南风", "西風": "西风", "北風": "北风",
    "發財": "发财", "紅中": "红中",
}


def _norm(tile: str) -> str:
    return ALIAS.get(str(tile or "").strip(), str(tile or "").strip())


def check_gt_sha() -> None:
    import hashlib

    h = hashlib.sha256(GT_PATH.read_bytes()).hexdigest()[:16]
    assert h == GT_SHA16, f"GT sha 不符：{h} != {GT_SHA16}（定版产物被变更须新版本）"


def load_gt_events() -> list[dict]:
    d = json.loads(GT_PATH.read_text(encoding="utf-8"))
    out = []
    for k, v in d["passes"].items():
        for e in v["events"]:
            tile = str(e.get("tile") or "")
            if not tile or tile == "?":
                continue          # 无牌名事件不进判据样本（unknown 不强行判）
            out.append({"t": float(e["t"]), "tile": tile, "owner": str(e.get("owner") or ""),
                        "seg": k})
    out.sort(key=lambda x: x["t"])
    return out


def load_cache_rows(path: Path) -> list[dict]:
    items = pickle.loads(path.read_bytes())
    rows = []
    for it in items:
        for r in it.get("rows") or []:
            rows.append({"t": float(it["t"]), "tile": str(r.get("tile") or ""),
                         "box": [float(x) for x in (r.get("box") or [])[:4]],
                         "conf": float(r.get("conf") or 0.0)})
    return rows


def join_events(events: list[dict], rows: list[dict], lo: float, hi: float) -> list[dict]:
    """每 GT 事件至多 join 1 行（|Δt|≤1.0 同牌名别名归一）；返回配对表。"""
    pairs = []
    for ev in events:
        if not (lo <= ev["t"] <= hi):
            continue
        cands = [(abs(r["t"] - ev["t"]), r) for r in rows
                 if _norm(r["tile"]) == _norm(ev["tile"]) and abs(r["t"] - ev["t"]) <= JOIN_WIN]
        if cands:
            cands.sort(key=lambda x: x[0])
            pairs.append({"ev": ev, "row": cands[0][1], "dt": round(cands[0][1]["t"] - ev["t"], 3)})
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description="R15#5 二次识别离线量化（无 --run 不实算）")
    ap.add_argument("--run", action="store_true", help="实算（喂缓存行投票，需模型）")
    args = ap.parse_args()
    assert all(not (280.0 <= lo <= 320.0 or 280.0 <= hi <= 320.0)
               for lo, hi in SEG_SPAN.values()), "留出段封存"
    print("判据预声明：主判据=识别率前后对照（off=缓存行原 tile / on=投票后 tile；"
          "join=(别名归一同牌名, |Δt|≤1.0s, 事件级至多计1)；喂票=±0.45s 票窗 2.0s）")
    print("denom 小样本声明（预挂）：GT 两段+扩段可 join 事件个位数，n≪60 不构成指标级结论只作方向证据")
    if not args.run:
        print("[防呆] 未加 --run，不实算。命令: … --run")
        return
    check_gt_sha()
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
        "join": "(别名归一同牌名, |Δt|<=1.0s, 事件级至多计1)",
        "off": "缓存行原 tile", "on": "投票后 tile（±0.45s 喂帧, 票窗 2.0s）",
        "denom_decl": "n≪60 小样本不构成指标级结论只作方向证据",
        "c3": "维持候选不立判据",
    }, "segs": {}}
    for seg, cpath in CACHES.items():
        lo, hi = SEG_SPAN[seg]
        rows = load_cache_rows(cpath)
        pairs = join_events(events, rows, lo, hi)
        n = len(pairs)
        if n == 0:
            out["segs"][seg] = {"n": 0, "note": "无可 join 事件"}
            print(f"\n== {seg}: 可 join 事件 0，跳过")
            continue
        off_ok = 0
        on_ok = 0
        detail = []
        for p in pairs:
            ev, row = p["ev"], p["row"]
            off_hit = _norm(row["tile"]) == _norm(ev["tile"])
            off_ok += off_hit
            # 后口径：±0.45s 内逐帧读该 box 喂投票器
            voter = CentralRezoomVoter(vote_win_s=VOTE_WIN_S, agree_need=2)
            feed_ts = [r["t"] for r in rows if abs(r["t"] - row["t"]) <= FEED_HALF]
            feed_ts = sorted(set(feed_ts))
            final = None
            for ft in feed_ts:
                frame = reader.read_at(round(ft, 4))
                if frame is None:
                    continue
                final = voter.update(frame, row["box"], ft, "q",
                                     prior_tile=row["tile"], prior_conf=row["conf"],
                                     engine=eng)
            on_tile = final["tile"] if final else row["tile"]
            on_hit = _norm(on_tile) == _norm(ev["tile"])
            on_ok += on_hit
            detail.append({
                "gt_t": ev["t"], "gt_tile": ev["tile"], "owner": ev["owner"],
                "row_t": row["t"], "row_tile": row["tile"], "dt": p["dt"],
                "off_hit": off_hit, "on_tile": on_tile, "on_hit": on_hit,
                "flipped": bool(off_hit != on_hit),
                "n_votes": final["n_votes"] if final else 0,
            })
        rate_off = off_ok / n * 100.0
        rate_on = on_ok / n * 100.0
        out["segs"][seg] = {
            "n": n, "off_hit": off_ok, "on_hit": on_ok,
            "off_rate": round(rate_off, 2), "on_rate": round(rate_on, 2),
            "delta_pp": round(rate_on - rate_off, 2),
            "flips": [d for d in detail if d["flipped"]],
            "detail": detail,
        }
        print(f"\n== {seg} n={n}: off {off_ok}/{n}={rate_off:.1f}% → on {on_ok}/{n}={rate_on:.1f}% "
              f"(Δ{rate_on - rate_off:+.1f}pp)")
        for d in detail:
            mark = "翻转" if d["flipped"] else ("对→对" if d["on_hit"] else "错→错")
            print(f"   GT {d['gt_tile']}@{d['gt_t']} 行 {d['row_tile']}@{d['row_t']} → on={d['on_tile']} [{mark}]")
    reader.close()
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n落盘:", OUT)


if __name__ == "__main__":
    main()
