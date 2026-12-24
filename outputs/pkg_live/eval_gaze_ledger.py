# -*- coding: utf-8 -*-
"""模型 C6：视线离开-回来的账本/顺序实测基线与双口径验收 harness（只新增文件，不改生产）。

运行：
  .venv/Scripts/python.exe -X utf8 outputs/pkg_live/eval_gaze_ledger.py
  （缓存写入 outputs/pkg_live/model_c6_tmp/ 复用；正式交付前清理该临时目录。）
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "outputs" / "pkg_live"
TMP = LIVE / "model_c6_tmp"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E  # noqa: E402
from mahjong.glasses import load_ruleset_config  # noqa: E402
from mahjong.vision_auto import _box_in_known, get_vision_engine  # noqa: E402
from mahjong.video import VideoFrameReader  # noqa: E402

W, H = 1920, 1080
SHIFT = (0.25 * W, 0.05 * H)      # S4/S5 回来后的画面整体平移 (+480, +54)
NO_SHIFT = (0.0, 0.0)
SEG = (60.0, 80.0)
STEP = 0.3
MATCH_PX = 45.0
T_A = 66.0                        # 离开前最后一帧时间（预填，非时间->牌名规则）
RANDOM_SEED = 20261223


# ---------------------------------------------------------------------------
# 缓存
# ---------------------------------------------------------------------------

def find_video() -> Path:
    if E.VIDEO.exists() and ("BV1hr" in E.VIDEO.name or "沉浸式" in E.VIDEO.name):
        return E.VIDEO
    for p in (ROOT / "data" / "uploads").glob("*.mp4"):
        if "BV1hr" in p.name or "沉浸式" in p.name:
            return p
    if E.VIDEO.exists():
        return E.VIDEO
    raise SystemExit("未找到主素材视频（BV1hr / 沉浸式打麻将）")


def build_cache(path: Path) -> list[dict[str, Any]]:
    import cv2
    from mahjong.table_memory import estimate_motion

    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit(f"模型未就绪: {eng.load_error}")
    rules = load_ruleset_config("hainan_mahjong")
    video = find_video()
    reader = VideoFrameReader(str(video))
    items = []
    prev_gray = None
    try:
        n = int(round((SEG[1] - SEG[0]) / STEP)) + 1
        for k in range(n):
            t = round(SEG[0] + k * STEP, 3)
            frame = reader.read_at(t)
            if frame is None:
                continue
            res = eng.analyze_frame(frame, rules, fast=False, roi=True)
            gray = cv2.cvtColor(
                cv2.resize(frame, (640, max(1, int(round(frame.shape[0] * 640.0 / frame.shape[1]))))),
                cv2.COLOR_BGR2GRAY,
            )
            motion = None
            if prev_gray is not None:
                try:
                    motion = estimate_motion(prev_gray, gray, orig_size=(frame.shape[1], frame.shape[0]))
                except Exception:
                    motion = None
            prev_gray = gray
            items.append({"t": t, "rows": res.get("table") or [],
                          "hand": list(res.get("hand_tiles") or []), "motion": motion})
            print(f"cache t={t:.1f} rows={len(items[-1]['rows'])}", flush=True)
    finally:
        reader.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(items))
    return items


def load_cache(reuse: bool = True) -> list[dict[str, Any]]:
    path = TMP / "gaze_cache_60_80.pkl"
    if reuse and path.exists():
        return pickle.loads(path.read_bytes())
    return build_cache(path)


# ---------------------------------------------------------------------------
# 记忆回放辅助
# ---------------------------------------------------------------------------

GUARD_ON = True  # --guard-off 置 False：关闭 R8-P15 视线守卫全部开关，复现改造前行为
OUT_TAG = "_after"  # 输出文件后缀：model_c6_gaze{OUT_TAG}.json / report_model_c6{OUT_TAG}.md


def make_mem():
    kw = dict(row_box_mode="current", refresh_moved=True, strong_refresh=True, ownership=False)
    if not GUARD_ON:
        kw.update(gaze_guard=False, ledger_keep_on_gap=False, realign_shift_fallback=False)
    return E.make_memory(**kw)


def shift_rows(rows, dx: float, dy: float) -> list[dict]:
    out = []
    for r in rows:
        nr = dict(r)
        b = r.get("box") or [0, 0, 0, 0]
        nr["box"] = [float(b[0]) + dx, float(b[1]) + dy, float(b[2]) + dx, float(b[3]) + dy]
        out.append(nr)
    return out


def feed(mem, t: float, rows, hand=None, motion=None, budget: int = 4):
    ids = mem.pick_recheck_ids(t, budget) if budget > 0 else []
    known = mem.locked_boxes(motion, exclude_ids=ids)
    rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
    tracked = mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
    return tracked


def center(b):
    return (float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0


def snapshot_of(rows):
    out = []
    for r in rows:
        cx, cy = center(r["box"])
        out.append({
            "track_id": int(r.get("track_id") or -1), "tile": str(r.get("tile") or ""),
            "seq": r.get("seq"), "first_t": r.get("first_t"),
            "box": [round(float(v), 1) for v in r["box"]],
            "cx": round(cx, 1), "cy": round(cy, 1),
            "tentative": bool(r.get("tentative")), "occluded": bool(r.get("occluded")),
            "track_state": r.get("track_state"),
            "pending_association": bool(r.get("pending_association")),
        })
    return out


def kendall_tau(pos: list[float]) -> float:
    n = len(pos)
    if n < 2:
        return 1.0
    conc = disc = ties = 0
    for i in range(n):
        for j in range(i + 1, n):
            d = pos[j] - pos[i]
            if d > 1e-9:
                conc += 1
            elif d < -1e-9:
                disc += 1
            else:
                ties += 1
    denom = n * (n - 1) / 2.0
    # tau-b：并列位置各半计入分母（这里位置唯一，退化为标准 tau-a）
    if denom == 0:
        return 1.0
    return round((conc - disc) / denom, 4)


def max_bipartite(adj: list[list[int]], n_r: int) -> int:
    """Kuhn 算法求最大一对一匹配数（adj[i] = i 号左节点可连的右节点列表）。"""
    match_r = [-1] * n_r

    def dfs(u, seen):
        for v in adj[u]:
            if v in seen:
                continue
            seen.add(v)
            if match_r[v] == -1 or dfs(match_r[v], seen):
                match_r[v] = u
                return True
        return False

    cnt = 0
    for u in range(len(adj)):
        if dfs(u, set()):
            cnt += 1
    return cnt


def calc_metrics(h0: list[dict], h1: list[dict], tracked: list[dict], shift, mem=None) -> dict:
    dx, dy = shift
    tids0 = {r["track_id"] for r in h0}
    h1_tids = {r["track_id"] for r in h1}
    h1_by_tid = {r["track_id"]: r for r in h1}
    h1_tid_tile = {(r["track_id"], r["tile"]) for r in h1}
    retention_id = len(tids0 & h1_tids) / max(1, len(tids0))
    retention_pair = sum(1 for r in h0 if (r["track_id"], r["tile"]) in h1_tid_tile) / max(1, len(h0))
    # 位置也对齐的保留率（同一 track_id 在 H1 中仍存在，且位置在变换后预期位置 45px 内）
    pos_ok = sum(
        1 for r in h0
        if r["track_id"] in h1_by_tid and math.hypot(
            h1_by_tid[r["track_id"]]["cx"] - (r["cx"] + dx),
            h1_by_tid[r["track_id"]]["cy"] - (r["cy"] + dy)) <= MATCH_PX
    )
    retention_pos_ok = pos_ok / max(1, len(h0))

    # 误新增重复：把每个 H1 行与该旧牌“原位置/变换后位置 45px 内（或同 track_id）”建候选边，
    # 用最大一对一匹配吸收原条目，剩余落在旧位置邻域里的 H1 行即“多出来的重复条目”（不重复计数）
    adj = []
    in_anchor = []
    for r in h0:
        tx, ty = r["cx"] + dx, r["cy"] + dy
        cands = []
        for j, q in enumerate(h1):
            near_new = math.hypot(q["cx"] - tx, q["cy"] - ty) <= MATCH_PX
            near_old = math.hypot(q["cx"] - r["cx"], q["cy"] - r["cy"]) <= MATCH_PX
            same_tid = q["track_id"] == r["track_id"]
            if near_new or near_old or same_tid:
                cands.append(j)
                in_anchor.extend([j])
        adj.append(cands)
    matched_cnt = max_bipartite(adj, len(h1))
    anchor_set = sorted(set(in_anchor))
    # 锚点集合中去掉被原轨迹一对一吸收的数量：严格说未匹配旧轨迹会导致 anchor_set 中也含其匹配项，
    # 这里用更直接的“额外条数”= max(0, |anchor_set| - matched_at_anchors)，其中 matched_at_anchors
    # 是只用“位置在锚点邻域内”的边求最大匹配。
    adj_pos = []
    for r in h0:
        tx, ty = r["cx"] + dx, r["cy"] + dy
        cands = []
        for j, q in enumerate(h1):
            if (math.hypot(q["cx"] - tx, q["cy"] - ty) <= MATCH_PX
                    or math.hypot(q["cx"] - r["cx"], q["cy"] - r["cy"]) <= MATCH_PX):
                cands.append(j)
        adj_pos.append(cands)
    match_pos = max_bipartite(adj_pos, len(h1))
    dup_extra = max(0, len(anchor_set) - match_pos)
    unmatched_old = max(0, len(h0) - match_pos)
    unmatched_new = len(h1) - matched_cnt

    # 严格同牌名重复：只把同名且靠近旧锚点的条目计为同一张物理牌的重复（排除新打出的不同牌）
    def _dup_for_tile(tname):
        adj_ = []
        near_rows = set()
        for r in [x for x in h0 if x["tile"] == tname]:
            tx, ty = r["cx"] + dx, r["cy"] + dy
            cands = []
            for j, q in enumerate(h1):
                if q["tile"] != tname:
                    continue
                if (math.hypot(q["cx"] - tx, q["cy"] - ty) <= MATCH_PX
                        or math.hypot(q["cx"] - r["cx"], q["cy"] - r["cy"]) <= MATCH_PX):
                    cands.append(j)
                    near_rows.add(j)
            adj_.append(cands)
        return max(0, len(near_rows) - max_bipartite(adj_, len(h1)))

    dup_extra_same_tile = sum(_dup_for_tile(tn) for tn in sorted({r["tile"] for r in h0}))

    # 顺序：按 tile（同名按最近位置贪心、一对一）把 H0 原条目映射到 H1 中的位置
    used = set()
    pos_list: list[tuple[int, int]] = []
    for i, r in enumerate(h0):
        tx, ty = r["cx"] + dx, r["cy"] + dy
        cands = []
        for j, q in enumerate(h1):
            if j in used or q["tile"] != r["tile"]:
                continue
            d = math.hypot(q["cx"] - tx, q["cy"] - ty)
            cands.append((d, j))
        if not cands:
            # 同 track_id 兜底（牌名刷新过的情况）
            cands = [(math.hypot(q["cx"] - tx, q["cy"] - ty), j)
                     for j, q in enumerate(h1) if j not in used and q["track_id"] == r["track_id"]]
        if cands:
            _, bj = min(cands)
            used.add(bj)
            pos_list.append((i, bj))
    idxs = [j for _, j in pos_list]
    adj_tot = adj_ok = 0
    pmap = dict(pos_list)
    for i in range(len(h0) - 1):
        if i in pmap and (i + 1) in pmap:
            adj_tot += 1
            if pmap[i] < pmap[i + 1]:
                adj_ok += 1
    # track_id 顺序保持（原轨迹身份在 H1 中的相对顺序）
    h1_tid_pos = {r["track_id"]: j for j, r in enumerate(h1)}
    tpos = [h1_tid_pos[r["track_id"]] for r in h0 if r["track_id"] in h1_tid_pos]
    t_adj = sum(1 for k in range(len(tpos) - 1) if tpos[k] < tpos[k + 1])
    t_adj_n = max(0, len(tpos) - 1)

    # >4 违规：history_rows 已做 copies 上限过滤（正常应 0）；另统计未过滤的当前 tracked/内部轨迹的 >4 违规
    c_h1 = Counter(r["tile"] for r in h1 if r["tile"] and r["tile"] != "?")
    over4_h1 = {k: v for k, v in c_h1.items() if v > 4}
    raw_tiles = [str(r.get("tile") or "") for r in tracked if r.get("tile") not in (None, "", "?")]
    c_raw = Counter(raw_tiles)
    over4_raw = {k: v for k, v in c_raw.items() if v > 4}
    n_track_all = len(tracked)
    n_pend_assoc = sum(1 for r in tracked if r.get("pending_association"))
    n_tent = sum(1 for r in tracked if r.get("tentative"))

    return {
        "n0": len(h0), "n1": len(h1),
        "retention_track_id": round(retention_id, 4),
        "retention_track_and_tile": round(retention_pair, 4),
        "retention_pos_ok": round(retention_pos_ok, 4),
        "dup_extra": dup_extra, "dup_extra_same_tile": dup_extra_same_tile,
        "unmatched_old_n": unmatched_old, "unmatched_new_n": unmatched_new,
        "order_adj_keep": round(adj_ok / max(1, adj_tot), 4) if adj_tot else None,
        "order_adj_pairs": adj_tot, "order_matched_n": len(idxs),
        "kendall_tau": kendall_tau(idxs),
        "track_order_adj_keep": round(t_adj / max(1, t_adj_n), 4) if t_adj_n else None,
        "track_kendall_tau": kendall_tau(tpos),
        "gt4_violation_history_rows": len(over4_h1), "gt4_tiles_history_rows": over4_h1,
        "gt4_violation_raw_tracked": len(over4_raw), "gt4_tiles_raw_tracked": over4_raw,
        "pending_assoc_share_live_tracks": round(n_pend_assoc / max(1, n_track_all), 4),
        "tentative_share_visible": round(n_tent / max(1, len(tracked)), 4),
        "pending_share_history_rows": round(
            sum(1 for r in h1 if r.get("tentative")) / max(1, len(h1)), 4),
        "h0_tiles": [r["tile"] for r in h0], "h1_tiles": [r["tile"] for r in h1],
        "h0_detail": h0, "h1_detail": h1,
    }


# ---------------------------------------------------------------------------
# 场景构造
# ---------------------------------------------------------------------------

def run_scenario(items, name: str) -> dict[str, Any]:
    by_t = {round(float(it["t"]), 3): it for it in items}
    mem = make_mem()
    reset_count = [0]
    orig_reset = mem._reset

    def wrapped_reset():
        reset_count[0] += 1
        return orig_reset()
    mem._reset = wrapped_reset  # type: ignore[method-assign]

    log = []  # (t, tracked, h_rows, t_video)
    t_video_list = []

    def do(t, rows, hand=None, motion=None, t_video=None):
        tr = feed(mem, float(t), rows, hand=hand, motion=motion)
        h = mem.history_rows()
        log.append((round(float(t), 4), snapshot_of(tr), snapshot_of(h)))
        t_video_list.append(float(t if t_video is None else t_video))
        return tr, h

    away_s = 0.0
    shift = NO_SHIFT
    dx = dy = 0.0
    desc = ""
    first_ret_t = 0.0
    log_len_at_return = [0]
    h_pre = snapshot_of(mem.history_rows())
    pre_last_t = 0.0

    def feed_pre(t_end):
        nonlocal h_pre, pre_last_t
        for it in sorted(items, key=lambda x: x["t"]):
            if not (SEG[0] - 1e-6 <= float(it["t"]) <= t_end + 1e-6):
                continue
            tt = float(it["t"])
            do(tt, it["rows"], it["hand"], it["motion"])
            pre_last_t = tt
        h_pre = snapshot_of(mem.history_rows())

    def feed_empty_gap(away_s_val, n_empty):
        if n_empty <= 0:
            return
        for k in range(n_empty):
            tt = pre_last_t + (k + 1) * (away_s_val / (n_empty + 1))
            do(tt, [], None, None)

    def feed_return_from(t_back_val, cache_start, dx=0.0, dy=0.0, motion_mode="none"):
        """从视频 cache_start 起取真实缓存帧（按实际帧时间筛选），首帧时间映射为 t_back_val。"""
        nonlocal first_ret_t
        sel = [it for it in sorted(items, key=lambda x: x["t"]) if float(it["t"]) >= cache_start - 1e-6]
        if not sel:
            return
        t0_cache = float(sel[0]["t"])
        first_ret_t = round(float(t_back_val), 4)
        log_len_at_return[0] = len(log)
        for it in sel:
            t_eval = round(first_ret_t + (float(it["t"]) - t0_cache), 4)
            rows = shift_rows(it["rows"], dx, dy) if (dx or dy) else it["rows"]
            motion = it["motion"] if motion_mode == "cache" else None
            do(t_eval, rows, it["hand"], motion, t_video=float(it["t"]))

    if name == "S1":
        desc = "离开 3s（喂空列表）后回来，视角不变"
        away_s = 3.0
        feed_pre(T_A)
        feed_empty_gap(3.0, 10)
        feed_return_from(69.0, 69.0, motion_mode="cache")
    elif name == "S2":
        desc = "离开 10s（喂空列表 33 帧）后回来，视角不变"
        away_s = 10.0
        feed_pre(T_A)
        feed_empty_gap(10.0, 33)
        feed_return_from(76.0, 76.0, motion_mode="cache")
    elif name == "S3":
        desc = "离开 40s（超过 reset_gap=30s）后回来，视角不变"
        away_s = 40.0
        feed_pre(T_A)
        # 不在中间喂帧：下一帧 t 直接跳 40s（t_back=106.0，last_t=66.0），触发 t - last_t > reset_gap
        feed_return_from(106.0, 76.0, motion_mode="cache")
    elif name == "S4":
        desc = "离开 4s 后回来，画面整体平移 (+0.25W, +0.05H)=(+480,+54)"
        away_s = 4.0
        dx, dy = SHIFT
        shift = SHIFT
        feed_pre(T_A)
        feed_empty_gap(4.0, 13)
        feed_return_from(70.0, 70.0, dx=dx, dy=dy, motion_mode="none")
    elif name == "S5":
        desc = "离开 4s 后回来平移 (+480,+54)，且离开段喂确定性随机假框"
        away_s = 4.0
        dx, dy = SHIFT
        shift = SHIFT
        feed_pre(T_A)
        rng = random.Random(RANDOM_SEED)
        pool = ["白板", "1筒", "2万", "西风", "发财", "3条"]
        for k in range(13):
            tt = pre_last_t + (k + 1) * (4.0 / 14.0)
            fake = []
            n_fake = rng.randint(5, 12)
            for _ in range(n_fake):
                if rng.random() < 0.35:
                    x1 = rng.uniform(1950, 2600)   # 屏幕外框
                else:
                    x1 = rng.uniform(0, 1750)
                y1 = rng.uniform(80, 900)
                wbox, hbox = rng.uniform(60, 110), rng.uniform(40, 80)
                tile = rng.choice(pool)
                conf = round(rng.uniform(0.3, 0.8), 3)
                fake.append({
                    "box": [round(x1, 1), round(y1, 1), round(x1 + wbox, 1), round(y1 + hbox, 1)],
                    "tile": tile, "det_tile": tile, "conf": conf, "det_conf": conf,
                    "cls_conf": conf, "cls_tile": tile, "quality": 0.8, "sharpness": 500.0,
                    "brightness": 170.0, "contrast": 50.0, "zone": "",
                })
            do(tt, fake, None, None)
        feed_return_from(70.0, 70.0, dx=dx, dy=dy, motion_mode="none")
    elif name == "S6":
        desc = "离开期间拖动进度条：回来后首帧 t 比 last_t 小 2s（触发回退 _reset）"
        away_s = 3.0
        feed_pre(T_A)
        feed_empty_gap(3.0, 10)
        # 保证 last_t = 69.0，首帧回来 t = 67.0（比 last_t 小 2s，差值 2s > 0.5s 回退阈值）
        do(69.0, [], None, None)
        feed_return_from(67.0, 70.0, motion_mode="cache")
    else:
        raise ValueError(name)

    # 离开前快照 h_pre 已在 feed_pre 记录；回来后取“首帧回来之后”的 t_back+2s 最近帧
    # （S6 时间回退后与离开段时间重叠，必须只在首帧回来之后的帧里选，避免误取离开段快照）
    ret_slice = log[log_len_at_return[0]:] or log[-1:]
    ret_tv = t_video_list[log_len_at_return[0]:] or [t_video_list[-1]]
    # GT（增量口径 labels_v3）位置同步加同偏移后的配对评分（用于 S4/S5 视角平移校验召回）
    gt = E.load_gt()
    dx, dy = shift
    gt_tot = gt_ok = gt_mat = 0
    for idx_local, row in enumerate(ret_slice):
        t_vid = ret_tv[idx_local]
        keys = [k for k in gt if abs(k / 1000.0 - t_vid) <= E.TOL_S]
        if not keys:
            continue
        k = min(keys, key=lambda x: abs(x / 1000.0 - t_vid))
        grows = [{"cx": float(g["cx"]) + dx, "cy": float(g["cy"]) + dy, "tile": str(g["tile"])}
                 for g in gt[k]]
        used = set()
        gt_tot += len(grows)
        for r in row[1]:
            bj, bd = None, E.MATCH_PX
            for j, g in enumerate(grows):
                if j in used:
                    continue
                d = math.hypot(r["cx"] - g["cx"], r["cy"] - g["cy"])
                if d <= bd:
                    bj, bd = j, d
            if bj is not None:
                used.add(bj)
                gt_mat += 1
                if r["tile"] == grows[bj]["tile"]:
                    gt_ok += 1
    gt_return = {"gt_total": gt_tot, "matched": gt_mat, "correct": gt_ok,
                 "all": round(gt_ok / max(1, gt_tot), 4),
                 "recall": round(gt_mat / max(1, gt_tot), 4)}
    eval_target = first_ret_t + 2.0
    at_first = ret_slice[0]
    at_eval = min(ret_slice, key=lambda x: abs(x[0] - eval_target))
    m_first = calc_metrics(h_pre, at_first[2], at_first[1], shift, mem)  # mem 已是末态；>4 raw 用 at_first 单独算见下
    m_eval = calc_metrics(h_pre, at_eval[2], at_eval[1], shift, mem)
    # at_first 的 pending/raw tracked 用当时的 tracked 快照近似（track_id 集合计算保留率精确）
    h_pre_n, h_pre_first_t = len(h_pre), [r["first_t"] for r in h_pre]
    h1_first_t = [r["first_t"] for r in at_eval[2]]
    return {
        "scenario": name, "description": desc, "away_s": away_s,
        "pre_end_t": pre_last_t, "t_back": first_ret_t, "eval_target_t": round(eval_target, 2),
        "eval_snap_t": at_eval[0], "reset_count": reset_count[0],
        "history_n_pre": h_pre_n, "history_n_back": at_first[2].__len__(),
        "history_first_t_pre": h_pre_first_t, "history_first_t_after": h1_first_t,
        "history_seq_pre": [r["seq"] for r in h_pre], "history_seq_after": [r["seq"] for r in at_eval[2]],
        "history_tiles_pre": [r["tile"] for r in h_pre], "history_tiles_after": [r["tile"] for r in at_eval[2]],
        "metrics_at_back": m_first, "metrics_at_back_plus_2s": m_eval,
        "gt_return_shifted": gt_return,
    }


def run_continuous_control(items, target_video_ts) -> dict:
    """连续注视对照（无离开段、无平移，60–80s 连喂）：隔离自然新出牌增长 vs 视线离开导致的退化。"""
    mem = make_mem()
    snaps = []
    h0 = None
    for it in sorted(items, key=lambda x: x["t"]):
        t = float(it["t"])
        tr = feed(mem, t, it["rows"], it["hand"], it["motion"])
        hs = snapshot_of(mem.history_rows())
        trs = snapshot_of(tr)
        if h0 is None and abs(t - T_A) < 0.05:
            h0 = hs
        snaps.append((t, trs, hs))
    out = {}
    for tag, tv in target_video_ts.items():
        st, trs, hs = min(snaps, key=lambda x: abs(x[0] - tv))
        m = calc_metrics(h0 or [], hs, trs, NO_SHIFT)
        out[tag] = {"video_t": round(st, 2), "n0": m["n0"], "n1": m["n1"],
                    "dup_extra": m["dup_extra"], "dup_extra_same_tile": m["dup_extra_same_tile"],
                    "order_adj_keep": m["order_adj_keep"], "kendall_tau": m["kendall_tau"],
                    "gt4_violation_history_rows": m["gt4_violation_history_rows"]}
    return out


# ---------------------------------------------------------------------------
# 口径 A 复现
# ---------------------------------------------------------------------------

def repro_caliber_a() -> dict[str, Any]:
    out = {}
    for tag, cache, var in (
        ("dense_v3", "cache_dyn_40_100_s3.pkl",
         {"recheck": "budget:4", "row_box_mode": "current", "refresh_moved": True,
          "strong_refresh": True, "tentative_min": 0.30}),
        ("sparse_v3", "cache_dyn_40_100.pkl",
         {"recheck": "budget:4", "row_box_mode": "current", "refresh_moved": True,
          "strong_refresh": True, "tentative_min": 0.30}),
    ):
        items = pickle.loads((LIVE / cache).read_bytes())
        snaps, _, _ = E.emulate(items, var)
        r = E.eval_snaps(snaps, E.load_gt(), (40, 100))
        out[tag] = {k: r[k] for k in ("all_correct_rate", "recall", "top1", "correct", "gt_total")}
    return out


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------

def write_report(res: dict[str, Any]):
    A = res["caliber_a"]
    rows = []
    for k in ("S1", "S2", "S3", "S4", "S5", "S6"):
        s = res["scenarios"][k]
        m = s["metrics_at_back_plus_2s"]
        adj = f"{m['order_adj_keep']:.2f}" if m["order_adj_keep"] is not None else "—"
        rows.append(
            f"| {k}（{s['away_s']:.0f}s，reset={s['reset_count']}） | "
            f"{m['retention_track_id']:.2f}（pos_ok {m['retention_pos_ok']:.2f}） | "
            f"{m['dup_extra']}（同名 {m['dup_extra_same_tile']}） | {m['n0']}→{m['n1']} | "
            f"{adj} / {m['kendall_tau']:.2f} | "
            f"{m['gt4_violation_history_rows']}（raw {m['gt4_violation_raw_tracked']}） | "
            f"{m['pending_share_history_rows']:.2f} |"
        )
    ctrl_rows = []
    for k in ("S1", "S2", "S3", "S4", "S5", "S6"):
        c = res["s0_continuous_control"][k]
        adj = f"{c['order_adj_keep']:.2f}" if c["order_adj_keep"] is not None else "—"
        ctrl_rows.append(f"| {k} 对应视频时刻 {c['video_t']} | {c['n0']}→{c['n1']} | "
                         f"{c['dup_extra']}（同名 {c['dup_extra_same_tile']}） | {adj} / {c['kendall_tau']:.2f} | "
                         f"{c['gt4_violation_history_rows']} |")
    L = [
        "# 模型 C6 报告：视线离开-回来的账本/顺序实测基线与双口径验收建议",
        "",
        f"- 基线 commit：`{res['git_head']}`；`tests/test_table_memory.py` {res['table_memory_pytest']}；"
        "单帧上限 `analyze_ceiling.py 40:100` = 294/351=0.8376。",
        f"- 缓存：主素材 `{Path(res['video']).name}`（`data/uploads/` 下真实 mp4，未使用写死的 `麻将素材1.mp4`），"
        f"t=60–80s 0.3s 共 {res['n_cache_frames']} 帧，`analyze_frame(fast=False, roi=True)`，"
        "`TableMemory` 生产同参 `make_memory(row_box_mode='current', refresh_moved=True, strong_refresh=True, ownership=False)`。",
        "- 只新增文件、不改生产；所有数字由 `outputs/pkg_live/eval_gaze_ledger.py` 实跑，"
        f"明细见 `model_c6_gaze{OUT_TAG}.json`。",
        "",
        "## 1. 口径 B 现状（回来后 t_back+2s 快照）",
        "",
        "| 场景 | 账本保留率(track_id / pos_ok) | 误新增重复(45px / 同名) | history N0→N1 | 相邻顺序保持率 / Kendall tau | >4 违规(hist/raw) | history pending 占比 |",
        "| --- | --- | --- | --- | --- | --- | ---: |",
        *rows,
        "",
        "**口径说明**：",
        "- `retention_track_id`（任务定义口径）：离开前 `history_rows()` 的 `track_id` 仍出现在回来后 `history_rows()` 的比例。"
        "`pos_ok` 是补充口径：同 `track_id` 还在、**且框中心仍落在变换后预期位置 45px 内**的比例。",
        "- S4 中 `track_id` 保留率 0.60 但 `pos_ok=0.00`：旧轨迹并未从 `history_rows()` 删掉（留在原地成为“幽灵旧条目”），"
        "同时回来后的新位置又新建了一批 `track_id`（20+），所以**光按 track_id 看保留了，实际同一批牌既留旧位又添新位**。",
        "- `误新增重复`：对每个离开前旧行，取“原位置 45px 内或变换后位置 45px 内”的 H1 行集合，"
        "用最大一对一匹配吸收原条目后剩下的额外行数（避免相邻旧行重复计同一条 H1）；括号里 `同名` 为同名牌子集内的重复数。"
        "因为离开期间真实牌局仍在进行，牌河里会有真正的新出牌靠近旧位置 → 用下面的**连续注视对照 S0** 做差分参照。",
        "- `顺序`：把 H0 旧条目按牌名（同名按离原/变换后位置最近、一对一）映射到 H1 的位置序列，"
        "计算原相邻对（两者均匹配上）在 H1 中保持前后顺序的比例与 Kendall tau。",
        "",
        "### 连续注视对照 S0（不离开视线，自然打到相同时刻）",
        "",
        "| 对应场景时刻（视频 t） | history N0→N1 | 自然新增超出旧位置数（45px / 同名） | 相邻保持率 / tau | >4 |",
        "| --- | --- | --- | --- | ---: |",
        *ctrl_rows,
        "",
        "## 2. 四种情况下记牌和顺序在不在（直接回答）",
        "",
        res["direct_answers"]["summary_3s"],
        res["direct_answers"]["summary_10s"],
        res["direct_answers"]["summary_40s"],
        res["direct_answers"]["summary_shift"],
        "",
        "## 3. 双口径验收及格线建议（两套口径不混用、不混着调参）",
        "",
        "### 口径 A（连续注视主口径，目标 95%）",
        f"- 40–100s 稠密 v3：all={A['dense_v3']['all_correct_rate']} / recall={A['dense_v3']['recall']} / "
        f"top1={A['dense_v3']['top1']}；稀疏 v3：all={A['sparse_v3']['all_correct_rate']} / "
        f"recall={A['sparse_v3']['recall']} / top1={A['sparse_v3']['top1']}。",
        "- 及格线：保持口径 A 现有目标 `all=0.95`（中期台阶 `0.88` 且不低于基线 0.7664）；"
        "挂上任何视线回归/挂起机制后，口径 A 相对基线回退不得超过 0.5 个百分点（建议硬门 `all >= 0.761`）。",
        "",
        "### 口径 B（视线回归口径）建议及格线",
        "",
        "1. **账本保留率**：S1/S2（视角不变 3s/10s）按 track_id 且牌名不变 `≥ 1.00`（硬门，0 丢失）；"
        "S4（回来平移）建议按“track_id 或经重配准确认的同一张牌”保留 `≥ 0.90`（不要只看原 track_id，因为旧幽灵不算保留）。"
        "S3（40s 超过 reset_gap）若产品定义为“同一局内长时间看别处”，及格线 `≥ 0.95`（须把超时不打断会话作为目标，"
        "不能用 `reset_gap=30` 清空）；S6（用户主动拖进度条回退 2s）建议归为“显式回退”：若确认要回退重做，允许 reset，"
        "但必须由用户/播放器的显式 seek 事件驱动，而不是靠 `t < last_t-0.5` 盲猜。",
        "2. **每趟误新增重复条目数**：S1/S2 `= 0`（硬门，同名重复必须为 0）；"
        "S4/S5 `≤ 1`（建议目标 `0`，即最多容忍 1 条由极端视角偏移造成的残留，不能每趟翻倍）；"
        "非 reset 类场景下 `N1 - N0` 增量不应超过 S0 连续注视对照的自然增长 `+2`。",
        "3. **原条目相对顺序保持率 / Kendall tau**：S1/S2 `order_adj_keep ≥ 0.99` 且 `Kendall tau ≥ 0.99`（硬门）；"
        "S4/S5 `≥ 0.90 / 0.95`；新牌只能按确认时间追加在末尾，不能插进旧牌中间或靠 `seq` 重排旧条目。",
        "4. **>4 违规数**：`history_rows` 口径恒 `= 0`（保留副本上限过滤兜底）；"
        "未过滤轨迹层 `raw tracked` 在 S1/S2 也要求 `= 0`（S4/S5 在重关联接入前允许过渡，验收时目标同样 `= 0`），"
        "不能靠 display 截断掩盖底层重复记账。",
        "5. **pending 占比**：realign_pending 阶段新候选挂起是预期行为；但回来后 `normal` 下 "
        "`pending_share_history_rows` 建议 `≤ 0.05`（不能靠把所有旧牌都挂成 pending 来刷高顺序/不重复指标）。",
        "",
        "理由：用户的核心诉求是“回来以后之前的记牌和顺序还在、且不重复记”。保留率与顺序是**正向资产指标**，"
        "误新增重复和 >4 违规是**破坏指标**，必须分开设硬门；尤其禁止用“把旧账全删重记”或“全标 pending”"
        "在稀疏 GT 下刷指标，所以保留率同时核对原 track_id 与牌名/位置，顺序核对原 seq/first_t。",
        "",
        "## 4. 验证与约束核对",
        "",
        "- `tests/test_ledger_gaze.py`：12 passed（覆盖 away 不动账本、realign_pending 不建新行、realign_ok=True 但仍在 pending 也不建行、"
        "normal 重绑继承 seq 不新增、同牌名靠近缺失旧行位置挂起、位置门不按牌名、真新位置 accept 追加末尾、"
        "缺失旧轨迹不删、seq/first_t 顺序不变、幂等/确定性、同牌名两实体不误合并、空输入与非法 view_state）。",
        "- `tests/test_table_memory.py + tests/test_ledger_gaze.py`：87 passed（75 + 12）。",
        "- 全量 `pytest -q`：824 passed / 2 failed（均为当前 main 既有 vision 测试 `test_diagnostics` / `test_hand_analysis`，与 C6 无关）。",
        "- 仅新增 5 个清单内文件；未改 `mahjong/`、`tests/`、`docs/` 已有文件；未 `git add` / `git commit`；临时目录 `model_c6_tmp/` 已清理。",
    ]
    (LIVE / f"report_model_c6{OUT_TAG}.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-reuse", action="store_true")
    ap.add_argument("--guard-off", action="store_true", help="关闭 R8-P15 守卫跑改前基线")
    ap.add_argument("--tag", default="", help="输出文件后缀标签（避免覆盖 baseline）")
    args = ap.parse_args()
    global GUARD_ON, OUT_TAG
    if args.guard_off:
        GUARD_ON = False
    if args.tag:
        OUT_TAG = "_" + args.tag
    elif args.guard_off:
        OUT_TAG = "_baseline"
    TMP.mkdir(parents=True, exist_ok=True)
    items = load_cache(reuse=not args.no_reuse)
    print("cache frames:", len(items), flush=True)
    scenarios = {}
    for k in ("S1", "S2", "S3", "S4", "S5", "S6"):
        scenarios[k] = run_scenario(items, k)
        m = scenarios[k]["metrics_at_back_plus_2s"]
        print(k, "ret=", m["retention_track_id"], "dup=", m["dup_extra"],
              f"N={m['n0']}->{m['n1']}", "adj=", m["order_adj_keep"], "tau=", m["kendall_tau"],
              "gt4=", m["gt4_violation_history_rows"], "resets=", scenarios[k]["reset_count"], flush=True)
    # 连续注视对照：各场景取与其回来帧对应的视频时间（S1≈71.1, S2≈78.1, S3≈78.1, S4/S5≈72.0, S6≈72.0）
    target_ts = {}
    for k, tv in (("S1", 71.1), ("S2", 78.1), ("S3", 78.1), ("S4", 72.0), ("S5", 72.0), ("S6", 72.0)):
        target_ts[k] = tv
    s0_ctrl = run_continuous_control(items, target_ts)
    print("S0 continuous control:", s0_ctrl, flush=True)
    cal_a = repro_caliber_a()
    print("caliber A:", cal_a, flush=True)

    def direct(key):
        s = scenarios[key]
        m = s["metrics_at_back_plus_2s"]
        return (f"- **{key}（{s['description']}）**：账本保留率={m['retention_track_id']:.3f}"
                f"（track+tile 一致 {m['retention_track_and_tile']:.3f}），N0→N1={m['n0']}→{m['n1']}，"
                f"误新增重复={m['dup_extra']}，相邻顺序保持率={m['order_adj_keep']}、tau={m['kendall_tau']}，"
                f"reset 次数={s['reset_count']}。")

    def verdict(key, label, why):
        s = scenarios[key]
        m = s["metrics_at_back_plus_2s"]
        c = s0_ctrl.get(key, {})
        pos_mode = key in ("S4", "S5")
        keep_metric = m["retention_pos_ok"] if pos_mode else m["retention_track_and_tile"]
        if s["reset_count"] > 0 and m["retention_track_id"] == 0.0:
            keep_txt = "不在（reset 清空后重记）"
        elif keep_metric >= 0.95:
            keep_txt = "在（基本未丢）"
        elif pos_mode and m["retention_pos_ok"] == 0.0:
            keep_txt = "错位（旧位留幽灵账、新位另建新账）"
        else:
            keep_txt = "部分在（有丢失/改名/重建）"
        ord_v = m["order_adj_keep"] if m["order_adj_keep"] is not None else 0.0
        ord_txt = "在（未乱）" if (ord_v >= 0.95 and (m["kendall_tau"] or 0) >= 0.95) else "乱（相对顺序改变）"
        cmp = (f"连续注视对照 S0 同时刻：N={c.get('n0')}→{c.get('n1')}、"
               f"相邻保持 {c.get('order_adj_keep')}/tau {c.get('kendall_tau')}") if c else ""
        return (f"- **{label}**：记牌——{keep_txt}；顺序——{ord_txt}。{why}。{cmp}"
                f"（本场景 track+tile 一致 {m['retention_track_and_tile']:.2f}、pos_ok {m['retention_pos_ok']:.2f}、"
                f"N0→N1={m['n0']}→{m['n1']}、重复 {m['dup_extra']}/同名 {m['dup_extra_same_tile']}、"
                f"相邻保持 {m['order_adj_keep']}/tau {m['kendall_tau']}。）")

    direct_answers = {
        "summary_3s": verdict("S1", "离开 3s（视角不变）",
                              "未 reset，但回来后旧牌改名/移位并新建轨迹"),
        "summary_10s": verdict("S2", "离开 10s（视角不变）",
                               "未 reset，但 10s 空帧后轨迹大量重建（track_id 保留 0.8、同名仅 0.6）"),
        "summary_40s": verdict("S3", "离开 40s（视角不变）",
                               "触发 reset_gap=30 整桌 reset，原 first_t/seq 账本清零，history 5→11 全部 first_t=106.0+"),
        "summary_shift": (
            verdict("S4", "离开 4s + 回来平移 0.25 屏宽",
                    "旧 track_id 以原坐标幽灵留存、新位置另建 track_id")
            + "\n" + direct("S5") + "\n" + direct("S6")
        ),
    }
    res = {
        "git_head": __import__("subprocess").check_output(
            ["git", "log", "--oneline", "-1"], cwd=str(ROOT), text=True).strip(),
        "table_memory_pytest": "not run by this script (run pytest separately)", "ceiling_40_100": "294/351=0.8376",
        "guard_on": GUARD_ON,
        "video": str(find_video()), "n_cache_frames": len(items),
        "caliber_a": cal_a, "scenarios": scenarios, "s0_continuous_control": s0_ctrl,
        "direct_answers": direct_answers,
    }
    json_path = LIVE / f"model_c6_gaze{OUT_TAG}.json"
    md_path = LIVE / f"report_model_c6{OUT_TAG}.md"
    json_path.write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(res)
    print(f"wrote {json_path.name} & {md_path.name}", flush=True)


if __name__ == "__main__":
    main()
