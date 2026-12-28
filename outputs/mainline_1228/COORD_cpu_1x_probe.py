# -*- coding: utf-8 -*-
"""协调者一次性诊断探针：本机真实 CPU 1x（无 GPU）同帧配对消融 + 轨迹死因/手牌状态/耗时解剖。

不改任何仓库源文件：仅在当前子进程内 monkeypatch 包装函数/方法，退出即失效。
- 使用独立临时 learning_dir / games_dir，不触碰用户 data/learning/corrections.db；
- 保持 MAHJONG_ALLOW_HISTORY_PRELOAD=0（历史预写铁律），不预写任何识别数据；
- 全程持有 outputs/pkg_live/_cpu_slot/MAIN.lock，结束只删自己的 MAIN.lock；
- 只跑视频 60–100s，绝不读取 cache_dyn_280_320.pkl。
"""
from __future__ import annotations

import collections
import json
import os
import tempfile
import threading
import time
import traceback
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "MAIN.lock"
OUT_JSON = ROOT / "outputs" / "mainline_1228" / "COORD_cpu_1x_probe.json"

START, END = 60.0, 100.0
POLL_GAP = 0.38


def main() -> None:
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK_PATH.exists():
        raise RuntimeError(f"CPU lock already exists: {LOCK_PATH.read_text(encoding='utf-8', errors='ignore')}")
    LOCK_PATH.write_text(
        f"COORD_cpu_1x_probe\nstart={time.strftime('%Y-%m-%dT%H:%M:%S')}\npid={os.getpid()}\n",
        encoding="utf-8",
    )

    # 在拿锁之后再导入重型模块/引擎
    import sys
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))

    import dead_ledger_eval_lib as L
    from mahjong import live_server as LS
    from mahjong.live_server import LiveServer
    from mahjong.vision_auto import get_vision_engine

    # 运行时开关快照（worker 默认环境）
    env_flags_snapshot = {
        "LOCK_RECHECK_budget": LS._lock_recheck_budget(),
        "STRICT_LOCK_V2": LS._env_flag("MAHJONG_STRICT_LOCK_V2", "0"),
        "RIVER_STABILIZER": LS._env_flag("MAHJONG_RIVER_STABILIZER", "1"),
        "BOWL_VIEW_GATE": LS._env_flag("MAHJONG_BOWL_VIEW_GATE", "1"),
        "DEAD_SLOT_LEDGER": LS._env_flag("MAHJONG_DEAD_SLOT_LEDGER", "0"),
        "HAND_PACE_V2": LS._env_flag("MAHJONG_HAND_PACE_V2", "1"),
        "FAST_NEW_CLS": LS._env_flag("MAHJONG_FAST_NEW_CLS", "1"),
        "FAST_TABLE_MODE": os.environ.get("MAHJONG_FAST_TABLE_MODE", "wide_once"),
        "WHITE_GUARD": LS._env_flag("MAHJONG_WHITE_GUARD", "1"),
        "CLUSTER_DUP": LS._env_flag("MAHJONG_CLUSTER_DUP", "1"),
        "FP_FILTER_VIEW": LS._env_flag("MAHJONG_FP_FILTER_VIEW", "1"),
        "DEAD_LEDGER_VIEW": LS._env_flag("MAHJONG_DEAD_LEDGER_VIEW", "1"),
    }

    per_rt: list[dict] = []          # 每个 worker 处理帧在 tail_view 处抓取的同帧多视图快照
    frame_timings: list[dict] = []   # 每帧 analyze_frame 耗时与子阶段耗时
    tail_errors: list[str] = []

    orig_tail_view = LS._apply_river_tail_view

    def wrapped_tail_view(record, hist_out, *, t, motion=None, copies=None, all_tr=(), bowl_box=None):
        out_prod = orig_tail_view(
            record, hist_out, t=t, motion=motion, copies=copies, all_tr=all_tr, bowl_box=bowl_box
        )
        try:
            mem = getattr(record, "table_memory", None)
            # 视图 1：生产原样 table_history（out_prod）
            # 视图 2：同帧过碗门但不过稳定器（pre_stab_bowl）
            h_bowl = list(hist_out)
            if bowl_box and LS._env_flag("MAHJONG_BOWL_VIEW_GATE", "1"):
                bvg = getattr(record, "_bowl_view_gate", None)
                if bvg is not None:
                    h_bowl = bvg.filter_rows(h_bowl, bowl_box)
            # 视图 3：只过 unowned 语义前的 pre_tail（bowl + unowned，不经过稳定器硬冻名/墓碑）
            # 视图 4：当前可见已锁桌面行 mem.rows()（不过历史/视图过滤链，仅作对照上限）
            rows_visible = list(mem.rows()) if mem is not None else []
            hr_now = list(mem.history_rows()) if mem is not None else []

            tr_stats = collections.Counter()
            deal_t = getattr(mem, "_deal_t", None) if mem is not None else None
            if mem is not None:
                for tr in list(getattr(mem, "_tracks", {}).values()):
                    tr_stats["n_tracks_total"] += 1
                    if mem._is_predeal(tr):
                        tr_stats["n_predeal"] += 1
                    if getattr(tr, "claimed", False):
                        tr_stats["claimed"] += 1
                    if getattr(tr, "retracted", False):
                        tr_stats["retracted"] += 1
                    if getattr(tr, "hidden", False):
                        tr_stats["hidden"] += 1
                    if getattr(tr, "removed", False):
                        tr_stats["removed"] += 1
                    if getattr(tr, "meld_id", None) is not None:
                        tr_stats["meld_id"] += 1
                    if getattr(tr, "pending_association", False):
                        tr_stats["pending_assoc"] += 1
                    if getattr(tr, "collision", False):
                        tr_stats["collision"] += 1
                    if getattr(tr, "confirmed", False):
                        tr_stats["confirmed"] += 1
                    if getattr(tr, "label", None):
                        tr_stats["has_label"] += 1
                    st_name = str(getattr(tr, "state", ""))
                    tr_stats[f"state_{st_name}"] += 1

            st_obj = getattr(record, "_river_stabilizer", None)
            st_info = None
            if st_obj is not None:
                st_info = {
                    "n_entries": len(getattr(st_obj, "_entries", [])),
                    "n_tombs": len(getattr(st_obj, "_tombs", [])),
                    "created_count": int(getattr(st_obj, "created_count", 0)),
                    "revive_count": int(getattr(st_obj, "revive_count", 0)),
                }
            per_rt.append({
                "t_exact": float(t),
                "table_history_prod": [dict(x) for x in (out_prod or [])],
                "pre_stab_bowl_raw": [dict(x) for x in h_bowl],
                "pre_tail_unowned": [dict(x) for x in LS.R.unowned_of(h_bowl)] if hasattr(LS, "R") else [
                    dict(r) for r in h_bowl
                    if not r.get("meld") and not r.get("predeal") and not r.get("claimed")
                    and str(r.get("tile") or "") not in ("", "?")
                    and not (r.get("tentative") and not r.get("confirmed"))
                ],
                "history_rows_now_n": len(hr_now),
                "mem_rows_now_n": len(rows_visible),
                "mem_rows_now": [dict(x) for x in rows_visible],
                "deal_t": deal_t,
                "tr_stats": dict(tr_stats),
                "st_info": st_info,
                "bowl_box": list(bowl_box) if bowl_box else None,
            })
        except Exception:
            tail_errors.append(traceback.format_exc())
        return out_prod

    LS._apply_river_tail_view = wrapped_tail_view

    # 包装 analyze_frame 计时
    eng = get_vision_engine()
    eng_cls = type(eng)
    orig_af = eng_cls.analyze_frame

    def wrapped_af(self, *a, **kw):
        t0 = time.perf_counter()
        out = orig_af(self, *a, **kw)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        # a = (frame, rules) 或 kw fast
        fast = kw.get("fast", False)
        rec = {
            "wall_done_perf": time.perf_counter(),
            "ms_total": round(dt_ms, 1),
            "fast": bool(fast),
            "roi_kw": kw.get("roi"),
            "table_detect_mode": kw.get("table_detect_mode"),
            "n_known": len(kw.get("known_boxes") or ()),
            "skip_hand": bool(kw.get("skip_hand")),
            "n_table_out": len(out.get("table") or []) if isinstance(out, dict) else -1,
            "n_cls_evidence": sum(1 for r in (out.get("table") or []) if r.get("cls_tile")) if isinstance(out, dict) else -1,
            "cls_sources": dict(collections.Counter(str(r.get("cls_source") or "none") for r in (out.get("table") or []))) if isinstance(out, dict) else {},
        }
        frame_timings.append(rec)
        return out

    eng_cls.analyze_frame = wrapped_af

    # 包装 known 计算前手牌/记忆输入：通过包装 TableMemory.update 记录 hand_tiles / rows_in 规模
    tm_cls = LS.TableMemory
    orig_mem_update = tm_cls.update
    mem_updates: list[dict] = []

    def wrapped_mem_update(self, t, rows, **kw):
        n_predeal_after = None
        out = orig_mem_update(self, t, rows, **kw)
        try:
            n_predeal_after = sum(1 for tr in self._tracks.values() if self._is_predeal(tr))
        except Exception:
            pass
        mem_updates.append({
            "t": float(t),
            "fast": bool(kw.get("fast")),
            "n_rows_in": len(rows or ()),
            "n_cls_in_rows": sum(1 for r in (rows or ()) if r.get("cls_tile")),
            "n_tile_q_rows": sum(1 for r in (rows or ()) if str(r.get("tile") or "") in ("", "?")),
            "hand_tiles_n": len(kw.get("hand_tiles") or ()),
            "hand_tiles": list(kw.get("hand_tiles") or ()),
            "deal_t_after": getattr(self, "_deal_t", None),
            "n_predeal_tracks": n_predeal_after,
            "n_tracks": len(getattr(self, "_tracks", {})),
        })
        return out

    tm_cls.update = wrapped_mem_update

    tmp_root = tempfile.mkdtemp(prefix="mj_coord_probe_")
    server = None
    raw_by_res_t = {}
    raw_lags = []
    samples = []
    t0_wall = time.time()
    try:
        server = LiveServer(
            "127.0.0.1", 0,
            uploads_dir=str(ROOT / "data" / "uploads"),
            games_dir=str(Path(tmp_root) / "games"),
            learning_dir=str(Path(tmp_root) / "learning"),
        )
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="麻将素材1.mp4",
            start=START, end=END, auto_enabled=True,
        )
        rec = server.get_session(sid)
        tw = time.monotonic()
        while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic() - tw < 90:
            time.sleep(0.5)
        status0 = rec.auto_status

        wall0 = time.monotonic()
        next_poll = wall0
        while True:
            now = time.monotonic()
            t_video = START + (now - wall0)
            if t_video > END:
                break
            if now >= next_poll:
                next_poll = now + POLL_GAP
                url = f"{server.base_url}/api/glasses/{sid}?t={t_video:.3f}"
                try:
                    with urllib.request.urlopen(url, timeout=15) as r:
                        v = json.loads(r.read().decode("utf-8"))
                except Exception as exc:
                    samples.append({"t": t_video, "err": str(exc)})
                    time.sleep(0.02)
                    continue
                ord_rows = list(((v.get("rivers") or {}).get("未归属") or {}).get("ordered") or [])
                samples.append({
                    "t": t_video,
                    "ordered": [(r.get("track_id"), str(r.get("tile"))) for r in ord_rows],
                    "notes": list(v.get("notes") or []) if isinstance(v.get("notes"), list) else None,
                })
                with rec.auto_lock:
                    ar = dict(rec.auto_result or {})
                rt = ar.get("t")
                if rt is not None and ar.get("table_history") is not None:
                    rt = float(rt)
                    raw_by_res_t[round(rt, 4)] = (rt, [dict(x) for x in ar["table_history"]], dict(ar.get("turn") or {}))
                    raw_lags.append(t_video - rt)
            time.sleep(0.02)
        wall_spent = time.monotonic() - wall0

        # 将每个观测到的 rt 对齐到最近的 tail_view 抓取帧（差值 < 0.01s）
        obs_keys = sorted(k for k in raw_by_res_t if START - 0.5 <= raw_by_res_t[k][0] <= END + 1.0)
        aligned: list[tuple[float, dict]] = []
        missing_snap = 0
        for k in obs_keys:
            rt, _rows, _turn = raw_by_res_t[k]
            if not per_rt:
                missing_snap += 1
                continue
            best = min(per_rt, key=lambda d: abs(d["t_exact"] - rt))
            if abs(best["t_exact"] - rt) > 0.01:
                missing_snap += 1
                continue
            aligned.append((rt, best))

        def eval_view(field: str) -> dict:
            fr = [(rt, d[field]) for rt, d in aligned]
            s = L.eval_frames(fr, (START, END))
            lens = [len(rows) for _, rows in fr]
            return {
                "P": round(s["precision"], 4), "R": round(s["recall"], 4),
                "Top1": round(s["top1"], 4), "pos_R": round(s["pos_recall"], 4),
                "pred_rows": s["pred_rows"], "gt_rows": s["gt_rows"], "correct": s["correct"],
                "snaps": s["snap_times"], "len_mean_obs": round(sum(lens) / max(1, len(lens)), 2),
                "last_n": len(fr[-1][1]) if fr else 0,
                "last_tiles": sorted(str(r.get("tile")) for r in (fr[-1][1] if fr else [])),
            }

        variants = {
            "prod_table_history": eval_view("table_history_prod"),
            "pre_stab_bowl_raw": eval_view("pre_stab_bowl_raw"),
            "pre_tail_unowned": eval_view("pre_tail_unowned"),
            "mem_rows_now_visible": eval_view("mem_rows_now"),
        }

        # 汇总轨迹死因时间序列（末次 worker 处理帧与全程均值）
        last_diag = aligned[-1][1] if aligned else (per_rt[-1] if per_rt else None)
        tr_stats_mean: dict[str, float] = {}
        if aligned:
            keys = set().union(*(d["tr_stats"] for _, d in aligned))
            for kk in keys:
                tr_stats_mean[kk] = round(sum(d["tr_stats"].get(kk, 0) for _, d in aligned) / len(aligned), 2)

        # fast 帧 vs 非 fast 帧吞吐与分类证据
        af_used = [r for r in frame_timings if r["ms_total"] > 0]
        f_fast = [r for r in af_used if r["fast"]]
        f_nf = [r for r in af_used if not r["fast"]]

        def tsum(arr):
            if not arr:
                return {}
            return {
                "n": len(arr),
                "ms_mean": round(sum(r["ms_total"] for r in arr) / len(arr), 1),
                "ms_min": round(min(r["ms_total"] for r in arr), 1),
                "ms_max": round(max(r["ms_total"] for r in arr), 1),
                "n_table_mean": round(sum(r["n_table_out"] for r in arr) / len(arr), 2),
                "n_cls_ev_mean": round(sum(r["n_cls_evidence"] for r in arr) / len(arr), 2),
                "skip_hand_frac": round(sum(1 for r in arr if r["skip_hand"]) / len(arr), 3),
                "roi_frac": round(sum(1 for r in arr if r["roi_kw"]) / len(arr), 3),
            }

        hu = mem_updates
        deal_ts = [u["deal_t_after"] for u in hu if u["deal_t_after"] is not None]
        hand_n_zero_frac = round(sum(1 for u in hu if u["hand_tiles_n"] == 0) / max(1, len(hu)), 3)
        hand_n_lt6_frac = round(sum(1 for u in hu if u["hand_tiles_n"] < 6) / max(1, len(hu)), 3)

        # 轮询口径稳定性指标（与 real_1x_abba 一致）
        valid = [s for s in samples if "ordered" in s]
        tid_tiles = {}
        order_viol = over4 = 0
        prev_ids = None
        for s in valid:
            ids = [k for k, _ in s["ordered"]]
            for tid, tname in s["ordered"]:
                tid_tiles.setdefault(tid, set()).add(tname)
            cnt = collections.Counter(tname for _, tname in s["ordered"])
            mc = max(cnt.values()) if cnt else 0
            if mc > 4:
                over4 += 1
            cur_set = set(ids)
            if prev_ids is not None and [x for x in prev_ids if x in cur_set] != [x for x in ids if x in set(prev_ids)]:
                order_viol += 1
            prev_ids = ids

        turn_last = list(raw_by_res_t.values())[-1][2] if raw_by_res_t else {}
        out = {
            "env_flags": env_flags_snapshot,
            "L_TOL_S": L.TOL_S, "L_MATCH_PX": L.MATCH_PX,
            "status_after_warm": status0,
            "wall_spent_s": round(wall_spent, 2),
            "total_elapsed_s": round(time.time() - t0_wall, 1),
            "n_raw_frames_obs": len(raw_by_res_t),
            "n_obs_in_range": len(aligned),
            "missing_tail_snap": missing_snap,
            "res_t_range": [round(raw_by_res_t[k][0], 2) for k in (obs_keys[0], obs_keys[-1])] if obs_keys else None,
            "lag_mean": round(sum(raw_lags) / max(1, len(raw_lags)), 3),
            "variants_paired_same_frames": variants,
            "variants_seg40_100_for_ref": {
                name: (lambda s: {"P": round(s["precision"], 4), "R": round(s["recall"], 4), "Top1": round(s["top1"], 4), "pos_R": round(s["pos_recall"], 4), "pred": s["pred_rows"], "gt": s["gt_rows"], "snaps": s["snap_times"]})(
                    L.eval_frames([(rt, d[field]) for rt, d in aligned], (40, 100))
                )
                for name, field in (("prod", "table_history_prod"), ("pre_stab_bowl_raw", "pre_stab_bowl_raw"), ("mem_rows", "mem_rows_now"))
            },
            "tr_stats_mean_over_obs_frames": tr_stats_mean,
            "deal_t_first_set": min(deal_ts) if deal_ts else None,
            "deal_t_last": max(deal_ts) if deal_ts else None,
            "hand_tiles_zero_frac": hand_n_zero_frac,
            "hand_tiles_lt6_frac": hand_n_lt6_frac,
            "mem_updates_n": len(mem_updates),
            "mem_updates_sample_every5": hu[::5],
            "analyze_fast_timing": tsum(f_fast),
            "analyze_nonfast_timing": tsum(f_nf),
            "analyze_all_timing": tsum(af_used),
            "tail_errors_count": len(tail_errors),
            "tail_errors_sample": tail_errors[:2],
            "poll_river": {
                "river_unique_ids": len(tid_tiles),
                "order_viol": order_viol, "over4": over4,
                "turn_last_summary": {k: turn_last.get(k) for k in ("predeal", "hand_seen", "tracks", "confirmed", "tentative") if k in turn_last},
                "sample_notes_last": (valid[-1].get("notes") if valid else None),
            },
            "per_rt_final_tr_stats": (last_diag.get("tr_stats") if isinstance(last_diag, dict) else None),
            "st_final": (last_diag.get("st_info") if isinstance(last_diag, dict) else None),
        }
        OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(json.dumps(out, ensure_ascii=False, indent=2, default=str), flush=True)
    finally:
        eng_cls.analyze_frame = orig_af
        tm_cls.update = orig_mem_update
        LS._apply_river_tail_view = orig_tail_view
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
        if LOCK_PATH.exists():
            txt = LOCK_PATH.read_text(encoding="utf-8", errors="ignore")
            if txt.startswith("COORD_cpu_1x_probe"):
                LOCK_PATH.unlink()
        print("Probe finished and MAIN.lock released.", flush=True)


if __name__ == "__main__":
    main()
