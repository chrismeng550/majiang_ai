# -*- coding: utf-8 -*-
"""独立核对：ledger_keep_on_gap 默认改回 False 对 >30s 视线离开账本保留的影响。

只新增文件，不改任何生产文件，不运行 eval_gaze_ledger.main()（避免覆盖 C6 已交付 json/md）。
自建缓存 outputs/pkg_live/indep_1x_audit/gaze_cache_60_80.pkl。

对照四路：
  G1_away40   : 真实视线离开 40s（逐帧喂空列表，触发 away 冻结，_last_t 连续推进）
  G2_jump40   : 无中间 away 帧的直接 +40s 时间跳变（对应 C6 S3 / seek）
  G3_pause40  : 暂停 40s 后恢复（生产 _auto_worker 暂停期间不喂帧，等价于 G2）
  G4_oldname  : t=10 北风(500,400) → t=100 同位置真西风（旧牌名套新牌风险）
每组均跑 keep=False（当前默认）与 keep=True（R8-P15 默认）两路。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")
LIVE = ROOT / "outputs" / "pkg_live"
OUT = LIVE / "indep_1x_audit"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_gaze_ledger as G  # noqa: E402  (只读复用函数，不调用 main)
import eval_dynamic_ab as E  # noqa: E402

G.TMP = OUT  # 缓存只写自己的目录，不碰 model_c6_tmp/


def _row(tile: str, cx: float, cy: float) -> dict:
    return {"tile": tile, "det_tile": tile, "conf": 0.99, "det_conf": 0.99,
            "cls_conf": 0.99, "cls_tile": tile, "box": [cx - 40.0, cy - 40.0, cx + 40.0, cy + 40.0],
            "quality": 0.9, "sharpness": 500.0, "brightness": 170.0, "contrast": 50.0, "zone": ""}


def make_mem(keep: bool, guard: bool = True):
    kw = dict(row_box_mode="current", refresh_moved=True, strong_refresh=True,
              ownership=False, gaze_guard=guard, ledger_keep_on_gap=keep)
    return E.make_memory(**kw)


def run_g(items, name: str, keep: bool):
    by_t = {round(float(it["t"]), 3): it for it in items}
    mem = make_mem(keep)
    resets = [0]
    orig = mem._reset
    def w():
        resets[0] += 1
        return orig()
    mem._reset = w

    def do(t, rows, hand=None, motion=None):
        G.feed(mem, float(t), rows, hand=hand, motion=motion)
        return G.snapshot_of(mem.history_rows()), G.snapshot_of(mem.rows())

    h0 = None
    t_pre_end = G.T_A
    if name == "G4_oldname":
        # 最小合成序列：t=10 北风，t=100 同位置真西风（模拟跨段不喂中间帧）
        do(10.0, [_row("北风", 500, 400)])
        for k in range(1, 5):
            do(10.0 + k * 0.3, [_row("北风", 500, 400)])
        h0, _ = do(14.2, [_row("北风", 500, 400)])
        for k in range(1, 7):
            do(100.0 + k * 0.3, [_row("西风", 500, 400)])
        h1, tracked = do(102.0, [_row("西风", 500, 400)])
        m = G.calc_metrics(h0, h1, tracked, G.NO_SHIFT, mem)
        return {"name": name, "keep": keep, "resets": resets[0], "t_back": 100.0,
                "view_state": getattr(mem, "view_state", None),
                "h0": h0, "h1": h1, "metrics": m}

    # 共同预热 60.0 → 66.0（与 C6 一致）
    t = G.SEG[0]
    while t <= t_pre_end + 1e-6:
        it = by_t[round(t, 3)]
        do(t, it["rows"], it["hand"], it["motion"])
        t += G.STEP
    h0, _ = do(t_pre_end, by_t[round(t_pre_end, 3)]["rows"],
               by_t[round(t_pre_end, 3)]["hand"], by_t[round(t_pre_end, 3)]["motion"])

    if name == "G1_away40":
        # 真实视线离开：逐帧喂空列表 40s，第 1 帧起触发 away 冻结并持续推进 _last_t
        n_empty = 133
        for k in range(n_empty):
            tt = t_pre_end + (k + 1) * (40.0 / (n_empty + 1))
            do(tt, [], None, None)
        t_back = round(t_pre_end + 40.0 + 0.3, 3)
        view_during = getattr(mem, "view_state", None)
        # 回来：取缓存 76.0s 起的真实帧，时间映射到 t_back
        sel = [it for it in sorted(items, key=lambda x: x["t"]) if float(it["t"]) >= 76.0 - 1e-6]
        t0 = float(sel[0]["t"])
        for it in sel:
            do(round(t_back + (float(it["t"]) - t0), 4), it["rows"], it["hand"], it["motion"])
    elif name in ("G2_jump40", "G3_pause40"):
        # 无中间 away 帧：下一帧直接 +40s（C6 S3 / 暂停后恢复）
        t_back = round(t_pre_end + 40.0, 3)
        view_during = None
        sel = [it for it in sorted(items, key=lambda x: x["t"]) if float(it["t"]) >= 76.0 - 1e-6]
        t0 = float(sel[0]["t"])
        for it in sel:
            do(round(t_back + (float(it["t"]) - t0), 4), it["rows"], it["hand"], it["motion"])
    else:
        raise ValueError(name)

    # 取回来后 +2s 最近帧
    target = t_back + 2.0
    # 用 do 最后一次记录近似：重放时记录 log
    return {"name": name, "keep": keep, "resets": resets[0], "t_back": t_back,
            "view_during_away": view_during,
            "view_state": getattr(mem, "view_state", None),
            "h0": h0, "h_last": G.snapshot_of(mem.history_rows()),
            "realign_info": getattr(mem, "realign_info", None),
            "last_t": mem._last_t, "_note": "see paired metrics below"}


def run_g_with_metrics(items, name: str, keep: bool) -> dict:
    """与 run_g 同构，但用 log 精确取 t_back+2s 快照与 calc_metrics。"""
    by_t = {round(float(it["t"]), 3): it for it in items}
    mem = make_mem(keep)
    resets = [0]
    orig = mem._reset
    def w():
        resets[0] += 1
        return orig()
    mem._reset = w
    log = []
    view_during = None

    def do(t, rows, hand=None, motion=None):
        tr = G.feed(mem, float(t), rows, hand=hand, motion=motion)
        log.append((round(float(t), 4), G.snapshot_of(tr), G.snapshot_of(mem.history_rows())))
        return tr

    if name == "G4_oldname":
        # 独立合成序列：发牌已确立（手牌 13 张），t=10 北风 → t=100 同位置真西风
        mem = make_mem(keep, guard=True)
        mem._mark_deal(9.0, sticky=False)
        hand = ["1万"] * 13
        for k in range(5):
            do(10.0 + k * 0.3, [_row("北风", 500, 400)], hand=hand)
        h0 = G.snapshot_of(mem.history_rows())
        ret_start = len(log)
        for k in range(7):
            do(100.0 + k * 0.3, [_row("西风", 500, 400)], hand=hand)
        at_back = min(log[ret_start:], key=lambda x: abs(x[0] - 100.0))
        at_eval = min(log[ret_start:], key=lambda x: abs(x[0] - 102.0))
        h1 = at_eval[2]
        m = G.calc_metrics(h0, h1, at_eval[1], G.NO_SHIFT, mem)
        return {"name": name, "keep": keep, "resets": resets[0], "t_back": 100.0,
                "view_during_away": None, "h0": h0, "h1": h1,
                "metrics": m, "realign_info": getattr(mem, "realign_info", None)}

    t = G.SEG[0]
    while t <= G.T_A + 1e-6:
        it = by_t[round(t, 3)]
        do(t, it["rows"], it["hand"], it["motion"])
        t += G.STEP
    h0 = G.snapshot_of(mem.history_rows())

    if name == "G1_away40":
        n_empty = 133
        for k in range(n_empty):
            tt = G.T_A + (k + 1) * (40.0 / (n_empty + 1))
            do(tt, [], None, None)
        view_during = getattr(mem, "view_state", None)
        t_back = round(G.T_A + 40.3, 3)
    elif name in ("G2_jump40", "G3_pause40"):
        t_back = round(G.T_A + 40.0, 3)
    else:
        raise ValueError(name)

    ret_start = len(log)
    sel = [it for it in sorted(items, key=lambda x: x["t"]) if float(it["t"]) >= 76.0 - 1e-6]
    t0 = float(sel[0]["t"])
    for it in sel:
        do(round(t_back + (float(it["t"]) - t0), 4), it["rows"], it["hand"], it["motion"])

    at_back = min(log[ret_start:], key=lambda x: abs(x[0] - t_back))
    at_eval = min(log[ret_start:], key=lambda x: abs(x[0] - (t_back + 2.0)))
    m = G.calc_metrics(h0, at_eval[2], at_eval[1], G.NO_SHIFT, mem)
    return {
        "name": name, "keep": keep, "resets": resets[0], "t_back": t_back,
        "view_during_away": view_during, "view_state": getattr(mem, "view_state", None),
        "h0": h0, "h1": at_eval[2], "metrics": m,
        "realign_info": getattr(mem, "realign_info", None),
        "h0_first_t": [round(float(r["first_t"]), 2) for r in h0],
        "h1_first_t": [round(float(r["first_t"]), 2) for r in at_eval[2]],
        "at_back_retention_pos": G.calc_metrics(h0, at_back[2], at_back[1], G.NO_SHIFT, mem)["retention_pos_ok"],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = G.load_cache(reuse=True)
    res = {"cache_frames": len(items), "scenarios": {}}
    for name in ("G1_away40", "G2_jump40", "G3_pause40", "G4_oldname"):
        res["scenarios"][name] = {}
        for keep in (False, True):
            r = run_g_with_metrics(items, name, keep)
            m = r["metrics"]
            res["scenarios"][name][str(keep)] = r
            print(f"{name:11s} keep={str(keep):5s} resets={r['resets']} "
                  f"ret_id={m['retention_track_id']} ret_pair={m['retention_track_and_tile']} "
                  f"pos_ok={m['retention_pos_ok']} dup={m['dup_extra']} "
                  f"N={m['n0']}->{m['n1']} adj={m['order_adj_keep']} tau={m['kendall_tau']}", flush=True)
    (OUT / "indep_gaze_gap.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
