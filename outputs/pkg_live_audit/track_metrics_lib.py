# -*- coding: utf-8 -*-
"""只读 track 级指标纯函数库（不依赖 mahjong/、不跑 ONNX、不改任何业务代码）。

供 analyze_track_metrics.py 与 outputs/pkg_live/bench_dynamic.py 共用。
输入仅为 bench_dynamic.py 产出的 results_dump 与 labels_v3 的 GT 字典。

口径与 analyze_dynamic_errors.py 的“去重快照”一致：
  - GT 过滤：排除 zone=="我手牌" 与 tile in ("", "未知")（由调用方 _load_gt 完成）；
  - 每个 gt_t_ms 只取时间最近的 1 个 results_dump 帧，|dt| <= 0.45s；
  - 45px 最近邻、一对一配对（预测行遍历，取未用过的最近 GT）。

指标定义（全部可在报告中原样引用）：
  track_switches      相邻结果帧（间隔 <=1.8s）用 (cx,cy) 45px 最近邻一对一追踪同一实体，
                      若 first_t(ft) 变化 >0.05s 记 1 次（轨迹身份交换/重识别）。
  wrong_merges        同一 ft 在同一帧覆盖两个相距 >45px 或牌名不同的 GT；或相邻帧同一 ft
                      位置未移动（中心位移 <=45px）却换成了另一个相距 >45px 的 GT。
  duplicate_events    相邻帧同一位置（<=45px）同牌名以更新的 ft 再次出现，且 ft 增量 <=1.5s
                      ——即同一物理牌被重复当作“新牌”计数。
  occlusion_recovery  GT 牌在相邻标注帧消失后重现时，是否恢复到原 ft 与原牌名；分子/分母。
  confirm_latency     GT 首次出现时间 → 该位置行稳定（hits>=2 且 src 非空）的时间差；
                      另给 unc==False 的备用口径。仅统计 8s 内可稳定者。
  per_class           GT 牌名分组的 correct/total/top1（total 含 detection_miss）。
  error_stage         每条 GT 互斥归因：detection_miss > dt_or_alignment >
                      stale_lock_or_track > crop_or_cls > owner_or_state > correct。
"""
from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from typing import Any, Iterable

MATCH_PX = 45.0
TOL_S = 0.45
FRAME_GAP_S = 1.8
FT_EPS = 0.05


def _f(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _percentile(values: Iterable[float], q: float) -> float | None:
    vals = sorted(float(v) for v in values)
    if not vals:
        return None
    return round(vals[min(len(vals) - 1, int(len(vals) * q))], 3)


def _frame_input_t(f: dict) -> float:
    """结果帧的对齐时间：优先 input_t（模型实际输入帧），旧 dump 回退结果 t。"""
    v = f.get("input_t")
    return _f(v if v is not None else f.get("t"))


def _center(r: dict) -> tuple[float, float] | None:
    cx, cy = r.get("cx"), r.get("cy")
    if cx is None or cy is None:
        return None
    return _f(cx), _f(cy)


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _gt_rows_near(gt: dict, frame_t: float, tol_s: float = TOL_S) -> list[dict]:
    out = []
    for t_ms, rows in gt.items():
        if abs(t_ms / 1000.0 - frame_t) <= tol_s:
            out.extend(rows)
    return out


def dedup_pairs(gt: dict, results_dump: list[dict], segment: Iterable[float],
                match_px: float = MATCH_PX, tol_s: float = TOL_S) -> list[dict]:
    """去重快照配对；未配上的 GT 也产出一条 pred=None 的记录（用于 detection_miss）。"""
    lo, hi = float(segment[0]), float(segment[1])
    frames = sorted((f for f in (results_dump or []) if f.get("rows") is not None),
                    key=_frame_input_t)
    pairs: list[dict] = []
    if not frames:
        return pairs
    for t_ms, grows in sorted(gt.items()):
        gt_t = t_ms / 1000.0
        if not (lo <= gt_t <= hi):
            continue
        best = min(frames, key=lambda s: abs(_frame_input_t(s) - gt_t))
        dt = abs(_frame_input_t(best) - gt_t)
        if dt > tol_s:
            continue
        rows = best.get("rows") or []
        preds = []
        for r in rows:
            c = _center(r)
            if c:
                preds.append((c, r))
        used_pred, used_gt = set(), set()
        assigned: dict[int, dict] = {}
        # 与参考脚本一致：按预测行遍历，取未用过的最近 GT（45px）
        for pi, (pc, pr) in enumerate(preds):
            best_j, best_d = None, match_px
            for j, g in enumerate(grows):
                if j in used_gt:
                    continue
                d = math.hypot(pc[0] - _f(g.get("cx")), pc[1] - _f(g.get("cy")))
                if d <= best_d:
                    best_j, best_d = j, d
            if best_j is None:
                continue
            used_pred.add(pi)
            used_gt.add(best_j)
            g = grows[best_j]
            assigned[best_j] = {
                "gt": str(g.get("tile") or ""),
                "pred": str(pr.get("tile") or ""),
                "det": str(pr.get("det") or ""),
                "cx": pc[0], "cy": pc[1],
                "gt_cx": _f(g.get("cx")), "gt_cy": _f(g.get("cy")),
                "hits": int(pr.get("hits") or 0),
                "ft": (None if pr.get("ft") is None else _f(pr.get("ft"))),
                "src": str(pr.get("src") or ""),
                "zone": str(pr.get("zone") or ""),
                "unc": bool(pr.get("unc")),
                "dc": _f(pr.get("dc")),
                "cc": _f(pr.get("cc")),
            }
        for j, g in enumerate(grows):
            p = assigned.get(j) or {
                "gt": str(g.get("tile") or ""), "pred": None, "det": "",
                "cx": None, "cy": None,
                "gt_cx": _f(g.get("cx")), "gt_cy": _f(g.get("cy")),
                "hits": 0, "ft": None, "src": "", "zone": "", "unc": False,
                "dc": 0.0, "cc": 0.0,
            }
            p.update({"_t": _frame_input_t(best), "_gt_t": gt_t, "_dt": dt,
                      "_fast": bool(best.get("fast")), "_frame_t": _frame_input_t(best)})
            pairs.append(p)
    return pairs


def _match_across(prev_rows: list[dict], cur_rows: list[dict],
                  match_px: float = MATCH_PX) -> list[tuple[dict, dict]]:
    """相邻帧 45px 一对一最近邻（按当前帧行遍历）。"""
    used, out = set(), []
    for rb in cur_rows:
        cb = _center(rb)
        if cb is None:
            continue
        best, best_d = None, match_px
        for i, ra in enumerate(prev_rows):
            if i in used:
                continue
            ca = _center(ra)
            if ca is None:
                continue
            d = _dist(cb, ca)
            if d <= best_d:
                best, best_d = i, d
        if best is not None:
            used.add(best)
            out.append((prev_rows[best], rb))
    return out


def _adjacent_frames(results_dump: list[dict]) -> list[tuple[dict, dict]]:
    frames = sorted((f for f in (results_dump or []) if f.get("rows") is not None),
                    key=_frame_input_t)
    return [(frames[i - 1], frames[i]) for i in range(1, len(frames))
            if 0 < _frame_input_t(frames[i]) - _frame_input_t(frames[i - 1]) <= FRAME_GAP_S]


def stage_of(p: dict) -> str:
    """互斥错误归因。

    优先级：detection_miss > dt_or_alignment > stale_lock_or_track > crop_or_cls > owner_or_state。
    注意：动态回放里 ft 早于 GT 2s 属常态（牌先在桌上），故“老轨迹”只在 >=4s 且
    pred==det（检测标签直接沿用、没有分类复核纠正）时才计入 stale_lock_or_track，
    避免把分类错误误算成跟踪错误。
    """
    gt, pred, det = p.get("gt"), p.get("pred"), p.get("det")
    if pred is None:
        return "detection_miss"
    if p.get("_dt", 0.0) > 0.20:
        return "dt_or_alignment"
    if pred != gt:
        old_track = (p.get("ft") is not None and
                     p.get("_t", 0.0) - p["ft"] >= 4.0 and pred == det)
        if det == gt or old_track:
            return "stale_lock_or_track"
        return "crop_or_cls"
    if p.get("unc") or not p.get("zone"):
        return "owner_or_state"
    return "correct"


def compute_track_metrics(gt: dict, results_dump: list[dict], segment: Iterable[float],
                          match_px: float = MATCH_PX, tol_s: float = TOL_S,
                          with_cases: bool = True) -> dict:
    """纯函数：给定单段 GT / results_dump / segment，返回 track 级指标字典。"""
    pairs = dedup_pairs(gt, results_dump, segment, match_px, tol_s)
    frames = sorted((f for f in (results_dump or []) if f.get("rows") is not None),
                    key=_frame_input_t)
    adj = _adjacent_frames(results_dump or [])
    cases: dict[str, list] = {"track_switches": [], "wrong_merges": [],
                              "duplicate_events": [], "occlusion_recovery": []}

    # 1) track_switches：相邻帧同一实体轨迹身份变化（优先真实 track_id，旧 dump 回退 ft）
    switches = 0
    for fa, fb in adj:
        for ra, rb in _match_across(fa.get("rows") or [], fb.get("rows") or [], match_px):
            fta, ftb = ra.get("ft"), rb.get("ft")
            ida, idb = ra.get("tid"), rb.get("tid")
            if ida is not None and idb is not None:
                changed = ida != idb
            else:
                changed = not (fta is None or ftb is None or abs(_f(ftb) - _f(fta)) <= FT_EPS)
            if not changed:
                continue
            switches += 1
            if with_cases and len(cases["track_switches"]) < 12:
                cases["track_switches"].append({
                    "t": round(_frame_input_t(fb), 3), "tile": rb.get("tile"),
                    "ft_from": round(_f(fta), 3), "ft_to": round(_f(ftb), 3),
                    "tid_from": ida, "tid_to": idb,
                    "cx": rb.get("cx"), "cy": rb.get("cy"),
                })

    # 2) wrong_merges：同一帧同 ft 覆盖多 GT / 相邻帧同 ft 未移动却换 GT
    merges = 0
    for f in frames:
        near_gt = _gt_rows_near(gt, _frame_input_t(f), tol_s)
        # 轨迹身份优先真实 track_id；旧 dump 回退 (first_t, tile)：冷启动多张牌共享 ft，
        # 单用 ft 会把不同轨迹误并成一条。
        by_ft: dict[tuple, list[dict]] = defaultdict(list)
        for r in f.get("rows") or []:
            c = _center(r)
            if c is None:
                continue
            g = min(near_gt, key=lambda x: _dist(c, (_f(x.get("cx")), _f(x.get("cy")))),
                    default=None)
            if g is None or _dist(c, (_f(g.get("cx")), _f(g.get("cy")))) > match_px:
                continue
            tid = r.get("tid")
            key = ("tid", tid) if tid is not None else (round(_f(r.get("ft")), 2), str(r.get("tile") or ""))
            by_ft[key].append({"r": r, "g": g})
        for (ft, _tile), items in by_ft.items():
            uniq = {}
            for it in items:
                g = it["g"]
                key = (round(_f(g.get("cx")), 1), round(_f(g.get("cy")), 1))
                uniq[key] = str(g.get("tile") or "")
            if len(uniq) < 2:
                continue
            coords = list(uniq.keys())
            far = any(_dist(coords[i], coords[j]) > match_px
                      for i in range(len(coords)) for j in range(i + 1, len(coords)))
            diff_tile = len(set(uniq.values())) > 1
            if not (far or diff_tile):
                continue
            merges += len(uniq) - 1
            if with_cases and len(cases["wrong_merges"]) < 12:
                cases["wrong_merges"].append({
                    "t": round(_frame_input_t(f), 3), "ft": ft,
                    "gt": [{"tile": t, "cx": k[0], "cy": k[1]} for k, t in uniq.items()],
                })
    for fa, fb in adj:
        for ra, rb in _match_across(fa.get("rows") or [], fb.get("rows") or [], match_px):
            ca, cb = _center(ra), _center(rb)
            if ca is None or cb is None or _dist(ca, cb) > match_px:
                continue   # 位置变了 = 真移动，不算错误合并
            ida, idb = ra.get("tid"), rb.get("tid")
            if ida is not None and idb is not None:
                if ida != idb:
                    continue
            else:
                fta, ftb = ra.get("ft"), rb.get("ft")
                if fta is None or ftb is None or abs(_f(ftb) - _f(fta)) > FT_EPS:
                    continue
            if str(ra.get("tile") or "") != str(rb.get("tile") or ""):
                continue
            ga = min(_gt_rows_near(gt, _frame_input_t(fa), tol_s),
                     key=lambda g: _dist(ca, (_f(g.get("cx")), _f(g.get("cy")))), default=None)
            gb = min(_gt_rows_near(gt, _frame_input_t(fb), tol_s),
                     key=lambda g: _dist(cb, (_f(g.get("cx")), _f(g.get("cy")))), default=None)
            if ga is None or gb is None:
                continue
            pa, pb = (_f(ga.get("cx")), _f(ga.get("cy"))), (_f(gb.get("cx")), _f(gb.get("cy")))
            if _dist(pa, pb) > match_px or str(ga.get("tile")) != str(gb.get("tile")):
                merges += 1
                if with_cases and len(cases["wrong_merges"]) < 12:
                    cases["wrong_merges"].append({
                        "t": round(_frame_input_t(fb), 3), "ft": round(_f(rb.get("ft")), 3),
                        "gt_from": str(ga.get("tile")), "gt_to": str(gb.get("tile")),
                    })

    # 3) duplicate_events：相邻帧同位置同牌名以更新的 ft 再出现
    dup = 0
    for fa, fb in adj:
        for ra, rb in _match_across(fa.get("rows") or [], fb.get("rows") or [], match_px):
            ida, idb = ra.get("tid"), rb.get("tid")
            if ida is not None and idb is not None and ida == idb:
                continue   # 同一条真实轨迹的延续不是重复事件
            fta, ftb = ra.get("ft"), rb.get("ft")
            if fta is None or ftb is None:
                continue
            delta = _f(ftb) - _f(fta)
            if str(ra.get("tile") or "") == str(rb.get("tile") or "") and FT_EPS < delta <= 1.5:
                dup += 1
                if with_cases and len(cases["duplicate_events"]) < 12:
                    cases["duplicate_events"].append({
                        "t": round(_frame_input_t(fb), 3), "tile": rb.get("tile"),
                        "ft_from": round(_f(fta), 3), "ft_to": round(_f(ftb), 3),
                        "cx": rb.get("cx"), "cy": rb.get("cy"),
                    })

    # 4) occlusion_recovery：GT 实体（按 45px 位置追踪）消失后重现
    entities: list[dict] = []
    rec_num = rec_den = 0
    for t_ms, grows in sorted(gt.items()):
        gt_t = t_ms / 1000.0
        if not (float(segment[0]) <= gt_t <= float(segment[1])):
            continue
        f = min(frames, key=lambda s: abs(_frame_input_t(s) - gt_t), default=None)
        if f is None or abs(_frame_input_t(f) - gt_t) > tol_s:
            continue
        rows = f.get("rows") or []
        for g in grows:
            gc = (_f(g.get("cx")), _f(g.get("cy")))
            ent = min(entities, key=lambda e: _dist(e["pos"], gc), default=None)
            if ent is None or _dist(ent["pos"], gc) > match_px:
                ent = {"pos": gc, "tile": str(g.get("tile") or ""), "seen": False,
                       "ft": None, "tid": None, "t0": gt_t}
                entities.append(ent)
            def _row_key(x: dict) -> tuple[float, float]:
                c = _center(x)
                return (1e9, 1e9) if c is None else (_dist(c, gc), 0.0)

            r = min(rows, key=_row_key, default=None)
            c = _center(r) if r else None
            matched = bool(r and c and _dist(c, gc) <= match_px)
            if matched:
                cur_ft = None if r.get("ft") is None else _f(r.get("ft"))
                cur_tid = r.get("tid")
                cur_tile = str(r.get("tile") or "")
                if ent["seen"] is False and ent.get("was_seen"):
                    rec_den += 1
                    if cur_tid is not None and ent.get("tid") is not None:
                        same_id = cur_tid == ent["tid"]
                    else:
                        same_id = (cur_ft is not None and ent["ft"] is not None
                                   and abs(cur_ft - ent["ft"]) <= FT_EPS)
                    ok = cur_tile == ent["tile"] and same_id
                    rec_num += int(ok)
                    if with_cases and len(cases["occlusion_recovery"]) < 12:
                        cases["occlusion_recovery"].append({
                            "t": gt_t, "gt_tile": ent["tile"], "ok": ok,
                            "tile": cur_tile, "ft_before": ent["ft"], "ft_after": cur_ft,
                            "tid_before": ent.get("tid"), "tid_after": cur_tid,
                        })
                ent.update({"seen": True, "was_seen": True, "ft": cur_ft, "tid": cur_tid,
                            "tile": cur_tile})
            else:
                ent["seen"] = False

    # 5) confirm_latency：GT 首次出现 → 位置行 hits>=2 && src 非空
    lat_main: list[float] = []
    lat_alt: list[float] = []
    for e in entities:
        for f in frames:
            ft = _frame_input_t(f)
            if ft < e["t0"] - 0.05 or ft > e["t0"] + 8.0:
                continue
            cands = []
            for r in f.get("rows") or []:
                c = _center(r)
                if c and _dist(c, e["pos"]) <= match_px:
                    cands.append(r)
            if not cands:
                continue
            stable = [r for r in cands if int(r.get("hits") or 0) >= 2 and str(r.get("src") or "")]
            if stable:
                lat_main.append(ft - e["t0"])
                break
            if any(not bool(r.get("unc")) for r in cands):
                lat_alt.append(ft - e["t0"])
                break

    # 6) per_class + error stages
    per: dict[str, dict] = defaultdict(lambda: {"correct": 0, "total": 0})
    stage_cnt: Counter = Counter()
    wrong_pairs: Counter = Counter()
    for p in pairs:
        tile = p["gt"]
        per[tile]["total"] += 1
        if p["pred"] == tile:
            per[tile]["correct"] += 1
        stage = stage_of(p)
        stage_cnt[stage] += 1
        if stage != "correct":
            wrong_pairs[(tile, str(p["pred"]), str(p["det"]), stage)] += 1
    per_class = [{"gt_tile": k, "correct": v["correct"], "total": v["total"],
                  "top1": round(v["correct"] / v["total"], 4) if v["total"] else None}
                 for k, v in sorted(per.items())]
    total_errors = sum(v for k, v in stage_cnt.items() if k != "correct")
    # CSV 只列错例环节（correct 留在 totals，不占 error ratio 分母）
    err_stages = {k: {"count": v, "ratio": round(v / total_errors, 4) if total_errors else None}
                  for k, v in sorted(stage_cnt.items()) if k != "correct"}

    return {
        "track_switches": switches,
        "wrong_merges": merges,
        "duplicate_events": dup,
        "occlusion_recovery": {"num": rec_num, "den": rec_den,
                               "rate": round(rec_num / rec_den, 4) if rec_den else None},
        "confirm_latency_p50": _percentile(lat_main, 0.5),
        "confirm_latency_p90": _percentile(lat_main, 0.9),
        "confirm_latency_n": len(lat_main),
        "confirm_latency_alt_p50": _percentile(lat_alt, 0.5),
        "confirm_latency_alt_p90": _percentile(lat_alt, 0.9),
        "confirm_latency_alt_n": len(lat_alt),
        "per_class": per_class,
        "error_stages": err_stages,
        "totals": {
            "gt_rows": len(pairs),
            "matched": sum(1 for p in pairs if p["pred"] is not None),
            "correct": sum(1 for p in pairs if p["pred"] == p["gt"]),
            "errors": total_errors,
            "dump_frames": len(frames),
        },
        "top_wrong_pairs": [{"gt": k[0], "pred": k[1], "det": k[2], "stage": k[3], "count": v}
                            for k, v in wrong_pairs.most_common(12)],
        "cases": cases if with_cases else {},
    }


# ---------------------------------------------------------------------------
# 事件级归属指标（Step 5B）：谁打的牌
# ---------------------------------------------------------------------------
OWNER_ZONES = {"我", "下家", "对家", "上家"}
OWNER_MATCH_PX = 45.0
OWNER_WINDOW_S = 1.5


def load_owner_gt(path) -> list[dict]:
    """读归属事件真值 jsonl（每行一个出牌/副露事件）。缺失文件返回空列表。"""
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _owner_match_row(ev: dict, rows: list[dict]) -> dict | None:
    """框优先、牌名+时间兜底：先在 ±窗口帧内按 track_id / 45px 中心找同一物理牌，再回退牌名。"""
    gc = (ev.get("cx"), ev.get("cy"))
    has_center = gc[0] is not None and gc[1] is not None
    gt_tid = ev.get("track_id")
    tile = str(ev.get("tile") or "")
    # 1) 同 track_id
    if gt_tid is not None:
        for r in rows:
            if r.get("tid") == gt_tid:
                return r
    # 2) 45px 中心最近（不限牌名，物理牌优先）
    if has_center:
        best, best_d = None, OWNER_MATCH_PX
        for r in rows:
            c = _center(r)
            if c is None:
                continue
            d = _dist(c, (_f(gc[0]), _f(gc[1])))
            if d <= best_d:
                best, best_d = r, d
        if best is not None:
            return best
    # 3) 牌名 + 45px 兜底
    if has_center:
        best, best_d = None, OWNER_MATCH_PX
        for r in rows:
            if str(r.get("tile") or "") != tile:
                continue
            c = _center(r)
            if c is None:
                continue
            d = _dist(c, (_f(gc[0]), _f(gc[1])))
            if d <= best_d:
                best, best_d = r, d
        if best is not None:
            return best
    # 4) 无中心/无 tid 的旧 dump：按牌名兜底
    if tile:
        for r in rows:
            if str(r.get("tile") or "") == tile:
                return r
    return None


def compute_owner_metrics(owner_gt: list[dict], results_dump: list[dict],
                          segment: Iterable[float]) -> dict:
    """事件级归属：owner_top1 / wrong_owner_rate / owner_unknown_rate（strict）/
    owner_empty_rate（留空）/ owner_uncertain_rate（有 zone 但待确认）/ chain_break_count。

    可评估事件 = action==discard 且 player 为四家之一。匹配：GT 时刻 ±1.5s 的结果帧里
    框优先找同一物理牌（见 _owner_match_row）。预测归属须 zone 为四家且 unc==False 才算
    correct/wrong，否则计 unknown（strict：zone 非空但待确认也算 unknown）。
    chain_break_count：相邻帧（<=1.8s）同一 track_id 从“确定”降为“不确定/留空”的次数。
    """
    lo, hi = float(segment[0]), float(segment[1])
    frames = sorted((f for f in (results_dump or []) if f.get("rows") is not None),
                    key=_frame_input_t)
    evaluable = [e for e in (owner_gt or [])
                 if str(e.get("action") or "") == "discard"
                 and str(e.get("player") or "") in OWNER_ZONES
                 and lo <= _f(e.get("t")) <= hi]
    correct = wrong = unknown = empty = uncertain = matched = 0
    per_player: dict[str, dict[str, int]] = {p: {"n": 0, "correct": 0, "wrong": 0, "unknown": 0}
                                             for p in sorted(OWNER_ZONES)}
    for ev in evaluable:
        et = _f(ev.get("t"))
        near = [f for f in frames if abs(_frame_input_t(f) - et) <= OWNER_WINDOW_S]
        row = None
        for f in near:
            row = _owner_match_row(ev, f.get("rows") or [])
            if row is not None:
                break
        if row is None:
            continue
        matched += 1
        zone = str(row.get("zone") or "")
        unc = bool(row.get("unc"))
        gp = str(ev.get("player") or "")
        if gp in per_player:
            per_player[gp]["n"] += 1
        if zone in OWNER_ZONES and not unc:
            if zone == gp:
                correct += 1
                if gp in per_player:
                    per_player[gp]["correct"] += 1
            else:
                wrong += 1
                if gp in per_player:
                    per_player[gp]["wrong"] += 1
        else:
            unknown += 1
            if gp in per_player:
                per_player[gp]["unknown"] += 1
            if not zone:
                empty += 1
            else:
                uncertain += 1
    # 链断：相邻帧同 tid 确定→不确定
    breaks = 0
    for fa, fb in _adjacent_frames(results_dump or []):
        if not (lo <= _frame_input_t(fb) <= hi):
            continue
        prev = {r.get("tid"): r for r in (fa.get("rows") or []) if r.get("tid") is not None}
        for r in fb.get("rows") or []:
            tid = r.get("tid")
            if tid is None or tid not in prev:
                continue
            ra = prev[tid]
            za, zb = str(ra.get("zone") or ""), str(r.get("zone") or "")
            ca = za in OWNER_ZONES and not bool(ra.get("unc"))
            cb = zb in OWNER_ZONES and not bool(r.get("unc"))
            if ca and not cb:
                breaks += 1
    n = matched or 1
    # per-player owner_top1（按 GT 出牌人分组）+ certain_rate（预测“确定归属”的占比）
    per_player_out = {}
    for p, v in per_player.items():
        per_player_out[p] = {
            "n": v["n"], "correct": v["correct"], "wrong": v["wrong"], "unknown": v["unknown"],
            "top1": round(v["correct"] / v["n"], 4) if v["n"] else None,
        }
    return {
        "available": True,
        "evaluable": len(evaluable),
        "matched": matched,
        "unmatched": len(evaluable) - matched,
        "correct": correct, "wrong": wrong, "unknown": unknown,
        "owner_top1": round(correct / n, 4) if matched else None,
        "wrong_owner_rate": round(wrong / n, 4) if matched else None,
        "owner_unknown_rate": round(unknown / n, 4) if matched else None,
        "owner_empty_rate": round(empty / n, 4) if matched else None,
        "owner_uncertain_rate": round(uncertain / n, 4) if matched else None,
        "certain_rate": round((correct + wrong) / n, 4) if matched else None,
        "per_player": per_player_out,
        "chain_break_count": breaks,
    }
