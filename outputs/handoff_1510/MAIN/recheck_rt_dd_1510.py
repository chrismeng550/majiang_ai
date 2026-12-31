# -*- coding: utf-8 -*-
"""主线 r29 独立复算：RT 1510 K1 门禁数字 + DD 1510 副露解剖 + from_player 打架裁定。

不誊写报告：
  1) RT：直读 offline_ab.json 逐格核对报告表格；吞并总量求和；高频对错对从 detail 重数。
  2) DD：meld JSON 直读核对报告表格数字。
  3) 打架点：稠密 cache_dyn_40_100_s3 的 peng 白板 from_player——GEMMA 1510 重放记"上家"
     （碰自己打的牌，物理不可能），DD 1510 同缓存重放记"下家"。主线自写两套回放口径现场比对：
     GEMMA 喂法（只 hand_tiles）vs DD 喂法（HandStabilizer + hand_discard），各跑两遍看稳定性。
红线：只读；assert 禁 280_320；不写 corrections.db；不改 mahjong/tests。
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PKG = ROOT / "outputs" / "pkg_live"
TURN = ("我", "下家", "对家", "上家")

rt_json = json.loads((ROOT / "outputs/handoff_1510/RT/offline_ab.json").read_bytes())
dd_json = json.loads((ROOT / "outputs/handoff_1510/DD/meld_ledger_anatomy_1510.json").read_bytes())

out: dict = {"rt_rows": [], "dd_rows": [], "swallow_recount": {}, "from_player_probe": {}}

# ---------- 1) RT 表格逐格核对 ----------
gate = rt_json["gate"]
expected = {  # RT report 表格声称值
    "dense_40_100_s3": dict(dP=0.0, dR=0.0, order=0, swallow=(18, 11), pw=True),
    "dense_100_145": dict(dP=5.96, dR=-6.67, order=80, swallow=(308, 219), pw=False),
    "sparse_40_100": dict(dP=0.17, dR=0.32, order=1, swallow=(10, 10), pw=False),
}
for cache, exp in expected.items():
    g = gate[cache]
    sw = rt_json["swallow"][cache]
    got = dict(dP=g["dedup_dP_pp"], dR=g["dedup_dR_pp"], order=g["d_order_inv"],
               swallow=(sw["n_extra_swallow"], sw["n_wrong_label_swallow"]), pass_=g["pass"])
    ok = (got["dP"] == exp["dP"] and got["dR"] == exp["dR"] and got["order"] == exp["order"]
          and got["swallow"] == exp["swallow"] and got["pass_"] == exp["pw"])
    out["rt_rows"].append([cache, got, ok])

tot_extra = sum(v["n_extra_swallow"] for v in rt_json["swallow"].values())
tot_wrong = sum(v["n_wrong_label_swallow"] for v in rt_json["swallow"].values())
det = rt_json["swallow"]["dense_100_145"]["detail"]
pairs = Counter()
sample_keys = list(det[0].keys()) if det else []
for d in det:
    lbl = str(d.get("det_label") or d.get("label") or "")
    lock = str(d.get("locked_label") or d.get("track_label") or "")
    if lbl and lock and lbl != lock:
        pairs[(lbl, lock)] += 1
out["swallow_recount"] = {
    "total_extra": tot_extra, "total_wrong": tot_wrong,
    "wrong_pct": round(100 * tot_wrong / max(1, tot_extra), 1),
    "detail_sample_keys": sample_keys,
    "top_pairs_dense100": [f"{a}x{b}" for (a, b), n in pairs.most_common(8) for _ in (0,)] and
                          [(f"{a}x{b}", n) for (a, b), n in pairs.most_common(8)],
}

# ---------- 2) DD 表格核对 ----------
dd_exp = {
    "cache_dyn_40_100_s3.pkl": dict(melds=1, action={"peng": 1}, claims=3, from_track_hit=1,
                                    traceback=1.0, river_meld_tiles=0),
    "cache_dyn_40_100.pkl": dict(melds=3, action={"peng": 2, "ming_gang": 1}, claims=2,
                                 from_track_hit=1, traceback=0.3333, river_meld_tiles=0),
}
for cache, exp in dd_exp.items():
    c = dd_json["caches"][cache]
    got = dict(melds=c["meld_events_dedup"], action=c["meld_action_dist"],
               claims=c["claimed_tracks_dedup"], from_track_hit=c["meld_from_track_hit"],
               traceback=c["traceback_rate_of_known_player"],
               river_meld_tiles=c["meld_tiles_still_in_river_rows"])
    ok = all(got[k] == v for k, v in exp.items())
    out["dd_rows"].append([cache, got, ok])

# ---------- 3) from_player 打架裁定：主线自写双口径回放 ----------
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(ROOT))
import eval_dynamic_ab as E  # noqa: E402
from mahjong.vision_auto import _box_in_known  # noqa: E402
from mahjong.tm_hand_lock import HandStabilizer  # noqa: E402

CACHE = "cache_dyn_40_100_s3.pkl"
assert "280_320" not in CACHE


def replay(style: str) -> list[dict]:
    """style='gemma'：只喂 hand_tiles；style='dd'：HandStabilizer + hand_discard。"""
    if style == "dd":
        os.environ["MAHJONG_HAND_LABEL_HINT"] = "0"
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97, ownership=True)
    items = pickle.loads((PKG / CACHE).read_bytes())
    hs = HandStabilizer() if style == "dd" else None
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it.get("hand"), it.get("motion")
        eff = None
        if hs is not None:
            eff = hs.update(t, [str(x) for x in (hand or [])], observe=True).get("discard")
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        ri = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        if style == "dd":
            mem.update(t, ri, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=eff)
        else:
            mem.update(t, ri, motion=motion, fast=False, hand_tiles=hand or None)
    melds = [dict(m) for m in mem.melds]
    if style == "dd":
        os.environ.pop("MAHJONG_HAND_LABEL_HINT", None)
    return [{"action": m.get("action"), "tile": m.get("tile"), "player": m.get("player"),
             "from_player": m.get("from_player"), "source": m.get("source"),
             "from_track_id": m.get("from_track_id")} for m in melds]


probe_runs = {}
for style in ("gemma", "gemma", "dd", "dd"):
    probe_runs.setdefault(style, []).append(replay(style))
out["from_player_probe"] = probe_runs

print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
(HERE / "recheck_rt_dd_1510_result.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
