# -*- coding: utf-8 -*-
"""协调者 CPU 1x 独立子进程 A/B 复验器（本机无 GPU，CPU 串行；纯运行时插桩，零源文件改动）。

父进程模式：
  .venv/Scripts/python.exe -X utf8 outputs/mainline_1228/COORD_cpu_1x_ab.py \
      --seq baseline,stab_off,stab_off,baseline --tag ab_stab_check

特性：
- 父进程全程持有 outputs/pkg_live/_cpu_slot/MAIN.lock（启动前要求槽位目录无任何锁），结束后只删自己的 MAIN.lock；
- 每个 pass 独立子进程（--child）+ 独立临时 learning_dir/games_dir，跑完退出；不改仓库文件；
- 支持内置模式：baseline（生产默认）、stab_off（MAHJONG_RIVER_STABILIZER=0）；
  以及模型交付后的候选模式：p3 / p4 / p3p4（按提示词硬契约 import P3_lock_anchor_policy / P4_view_policy）；
- 每个 pass 落盘完整观测帧序列（res_t -> table_history 全行 + fast 标志 + lag），主进程用
  `COORD_paired_eval.compare_arms` 在「两 pass 共同命中的 GT 快照」上做配对对比（消除跨 pass 吞吐波动造成的分母偏差）；
- 严禁任何历史预写；绝不读取 cache_dyn_280_320.pkl。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "outputs" / "mainline_1228"
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "MAIN.lock"

BUILTIN_PRESETS = {
    "baseline": {},
    "stab_off": {"MAHJONG_RIVER_STABILIZER": "0"},
    "strict_off": {"MAHJONG_STRICT_LOCK_V2": "0"},  # 仅为显式占位，不与 baseline 混淆：strict_off 别名 recheck 见下
}
# 移除可能造成误解的 strict_off 占位，保持语义干净
BUILTIN_PRESETS.pop("strict_off", None)


def _clean_rows_json(rows):
    out = []
    for r in rows or ():
        if not isinstance(r, dict):
            continue
        b = r.get("box") or []
        if len(b) < 4:
            continue
        d = {
            "tile": str(r.get("tile") or ""),
            "box": [round(float(v), 2) for v in b[:4]],
        }
        for k in ("track_id", "table_track_id", "slot_id", "seq"):
            if r.get(k) is not None:
                try:
                    d[k] = int(r.get(k))
                except Exception:
                    pass
        out.append(d)
    return out


def run_child(mode: str, out_path: str, start: float, end: float, extra_env: dict[str, str]) -> None:
    # 环境变量由父进程通过子进程 env 传入（在 import mahjong 之前就已生效）
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))
    sys.path.insert(0, str(HERE))

    import collections
    import dead_ledger_eval_lib as L
    from mahjong import live_server as LS
    from mahjong.live_server import LiveServer

    # 校验禁止读留出缓存（本进程根本不读 pkl）
    use_p3 = mode in ("p3", "p3p4")
    use_p4 = mode in ("p4", "p3p4")

    last_hb_cell: list[list] = [[]]
    orig_hb_fn = LS._filter_hand_band_history

    def wrapped_hb(hist_raw, hb, fw, fh):
        last_hb_cell[0] = list(hb or [])
        return orig_hb_fn(hist_raw, hb, fw, fh)

    LS._filter_hand_band_history = wrapped_hb

    # P3 安装：在 worker 调用 apply_strict_lock_policy(memory) 之后立即叠加
    if use_p3:
        import P3_lock_anchor_policy as P3Mod

        orig_strict = LS.apply_strict_lock_policy

        def wrapped_strict(memory):
            out = orig_strict(memory)
            P3Mod.apply_p3_lock_anchor_policy(memory, enabled=True, config=None)
            return out

        LS.apply_strict_lock_policy = wrapped_strict

    # P4 视图会话：替换 _apply_river_tail_view（有 record 参数可取 record.table_memory）
    p4_session = None
    if use_p4:
        import P4_view_policy as P4Mod
        p4_session = P4Mod.create_p4_view_session(v4_enabled=True, config=None, bowl_enabled=True)

    orig_tail_view = LS._apply_river_tail_view
    tail_frames: list[dict] = []
    tail_errors: list[str] = []

    def wrapped_tail_view(record, hist_out, *, t, motion=None, copies=None, all_tr=(), bowl_box=None):
        try:
            if use_p4 and p4_session is not None:
                out = p4_session.compute(
                    record.table_memory, t=float(t), motion=motion, copies=copies,
                    hand_boxes=last_hb_cell[0], bowl_box=bowl_box,
                    bowl_gate=getattr(record, "_bowl_view_gate", None),
                )
                out = [dict(x) for x in (out or [])]
            else:
                out = orig_tail_view(
                    record, hist_out, t=t, motion=motion, copies=copies, all_tr=all_tr, bowl_box=bowl_box
                )
            # 同时记录 tail 输入帧号（诊断用）
            tail_frames.append({"t": float(t), "n_in": len(hist_out or ()), "n_out": len(out or ())})
            return out
        except Exception:
            import traceback
            tail_errors.append(traceback.format_exc())
            raise

    LS._apply_river_tail_view = wrapped_tail_view

    # 记录每帧 memory.update 收到的 fast 标志与分类证据覆盖（只读旁路，不改参数）
    mem_updates_by_t: dict[str, dict] = {}
    tm_cls = LS.TableMemory
    orig_mem_update = tm_cls.update

    def wrapped_mem_update(self, t, rows, **kw):
        out = orig_mem_update(self, t, rows, **kw)
        try:
            mem_updates_by_t[str(round(float(t), 3))] = {
                "t": float(t), "fast": bool(kw.get("fast")),
                "n_rows": len(rows or ()),
                "n_cls": sum(1 for r in (rows or ()) if isinstance(r, dict) and r.get("cls_tile")),
                "deal_t": getattr(self, "_deal_t", None),
            }
        except Exception:
            pass
        return out

    tm_cls.update = wrapped_mem_update

    tmp_root = tempfile.mkdtemp(prefix=f"mj_coord_ab_{mode}_")
    server = None
    raw_by_res_t: dict[float, tuple[float, list[dict]]] = {}
    raw_lags: list[float] = []
    samples: list[dict] = []
    t_start_wall = time.time()
    try:
        server = LiveServer(
            "127.0.0.1", 0,
            uploads_dir=str(ROOT / "data" / "uploads"),
            games_dir=str(Path(tmp_root) / "games"),
            learning_dir=str(Path(tmp_root) / "learning"),
        )
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name=os.environ.get("MAHJONG_AB_VIDEO", "麻将素材1.mp4"),
            start=start, end=end, auto_enabled=True,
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
            t_video = start + (now - wall0)
            if t_video > end:
                break
            if now >= next_poll:
                next_poll = now + 0.38
                url = f"{server.base_url}/api/glasses/{sid}?t={t_video:.3f}"
                try:
                    with urllib.request.urlopen(url, timeout=15) as r:
                        v = json.loads(r.read().decode("utf-8"))
                except Exception as exc:
                    samples.append({"t": t_video, "err": str(exc)})
                    time.sleep(0.02)
                    continue
                ord_rows = list(((v.get("rivers") or {}).get("未归属") or {}).get("ordered") or [])
                samples.append({"t": t_video, "ordered": [(r.get("track_id"), str(r.get("tile"))) for r in ord_rows]})
                with rec.auto_lock:
                    ar = dict(rec.auto_result or {})
                rt = ar.get("t")
                if rt is not None and ar.get("table_history") is not None:
                    rt = float(rt)
                    raw_by_res_t[round(rt, 4)] = (rt, _clean_rows_json(ar["table_history"]))
                    raw_lags.append(t_video - rt)
            time.sleep(0.02)

        wall_spent = time.monotonic() - wall0
        pairs_res = sorted(raw_by_res_t.values(), key=lambda x: x[0])
        pairs_in = [(t, rows) for t, rows in pairs_res if start - 0.5 <= t <= end + 1.0]
        s_off = L.eval_frames(pairs_in, (start, end))

        fast_flags = []
        cls_counts = []
        for rt, _rows in pairs_in:
            mu = mem_updates_by_t.get(str(round(rt, 3)))
            if mu is None and mem_updates_by_t:
                mu = min(mem_updates_by_t.values(), key=lambda d: abs(d["t"] - rt))
            if mu is not None and abs(mu["t"] - rt) < 0.02:
                fast_flags.append(bool(mu["fast"]))
                cls_counts.append(mu["n_cls"])

        valid = [x for x in samples if "ordered" in x]
        order_viol = over4 = 0
        prev_ids = None
        tid_tiles: dict = {}
        ever_keys, first_done, banner_new = set(), True, 0
        for sd in valid:
            ids = [k for k, _ in sd["ordered"]]
            for tid, tname in sd["ordered"]:
                tid_tiles.setdefault(tid, set()).add(tname)
            cnt = collections.Counter(tname for _, tname in sd["ordered"])
            if max(cnt.values() or [0]) > 4:
                over4 += 1
            cur_set = set(ids)
            if prev_ids is not None and [x for x in prev_ids if x in cur_set] != [x for x in ids if x in set(prev_ids)]:
                order_viol += 1
            prev_ids = ids
            cur = {f"t{k}" for k in ids}
            if first_done:
                ever_keys = set(cur)
                first_done = False
            else:
                add = cur - ever_keys
                banner_new += len(add)
                ever_keys |= cur

        auto_err = str(getattr(rec, "auto_error", "") or "")
        auto_st = str(getattr(rec, "auto_status", "") or "")
        summary = {
            "mode": mode,
            "auto_status_end": auto_st,
            "auto_error_end": auto_err[-600:],
            "mem_updates_count": len(mem_updates_by_t),
            "effective_env": {k: os.environ.get(k) for k in (
                "MAHJONG_RIVER_STABILIZER", "MAHJONG_BOWL_VIEW_GATE", "MAHJONG_LOCK_RECHECK",
                "MAHJONG_STRICT_LOCK_V2", "MAHJONG_FAST_ROI_GAP", "MAHJONG_WHITE_GUARD", "MAHJONG_CLUSTER_DUP",
                "MAHJONG_CPU_SPEEDUP", "MAHJONG_CLEAN_COPIES_FIXES", "MAHJONG_HAND_V2_GAP_S", "MAHJONG_ROI_GAP",
            )},
            "status_after_warm": status0,
            "wall_s": round(wall_spent, 2),
            "elapsed_s": round(time.time() - t_start_wall, 1),
            "n_raw_frames": len(pairs_in),
            "res_t_range": [round(pairs_in[0][0], 2), round(pairs_in[-1][0], 2)] if pairs_in else None,
            "lag_mean": round(sum(raw_lags) / max(1, len(raw_lags)), 3),
            "fast_frac_matched": round(sum(fast_flags) / max(1, len(fast_flags)), 3) if fast_flags else None,
            "n_cls_mean_matched": round(sum(cls_counts) / max(1, len(cls_counts)), 2) if cls_counts else None,
            "P": round(s_off["precision"], 4), "R": round(s_off["recall"], 4),
            "Top1": round(s_off["top1"], 4), "pos_R": round(s_off["pos_recall"], 4),
            "pred_rows": s_off["pred_rows"], "gt_rows": s_off["gt_rows"], "correct": s_off["correct"],
            "snaps": s_off["snap_times"],
            "churn": s_off["churn"],
            "river_unique_ids": len(tid_tiles),
            "river_label_flip_tids": sum(1 for st in tid_tiles.values() if len(st) > 1),
            "order_violation_polls": order_viol, "over4_polls": over4, "banner_new": banner_new,
            "tail_errors_count": len(tail_errors),
            "tail_errors_sample": tail_errors[:1],
        }
        payload = {
            "summary": summary,
            # 存全量帧供主进程跨 pass 做共同快照配对比较
            "frames": [[round(float(t), 4), rows] for t, rows in pairs_in],
        }
        Path(out_path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        print(f"[child {mode}] {json.dumps(summary, ensure_ascii=False)}", flush=True)
        if len(pairs_in) < 10 or tail_errors:
            raise RuntimeError(
                f"Pass {mode} unhealthy: n_raw_frames={len(pairs_in)}, mem_updates={len(mem_updates_by_t)}, "
                f"auto_status={auto_st}, auto_error={auto_err[-600:]}, tail_errors={len(tail_errors)}"
            )
    finally:
        tm_cls.update = orig_mem_update
        LS._apply_river_tail_view = orig_tail_view
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass


def run_parent(seq: list[str], tag: str, start: float, end: float, extra_env: dict[str, str]) -> None:
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(SLOT_DIR.iterdir())
    if existing:
        raise RuntimeError(f"CPU slot dir not empty, refusing to start: {[p.name for p in existing]}")
    LOCK_PATH.write_text(
        f"COORD_cpu_1x_ab\nseq={seq}\ntag={tag}\nstart={time.strftime('%Y-%m-%dT%H:%M:%S')}\npid={os.getpid()}\n",
        encoding="utf-8",
    )
    passes: dict[str, list[dict]] = {m: [] for m in dict.fromkeys(seq)}
    out_dir = HERE / f"COORD_ab_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        for idx, mode in enumerate(seq):
            ppath = out_dir / f"pass_{idx:02d}_{mode}.json"
            # 每次运行前刷新锁文件时间戳，避免被误判孤儿锁
            LOCK_PATH.write_text(
                f"COORD_cpu_1x_ab\npass={idx}/{len(seq)} mode={mode}\nupdated={time.strftime('%Y-%m-%dT%H:%M:%S')}\npid={os.getpid()}\n",
                encoding="utf-8",
            )
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            env.pop("MAHJONG_STRICT_LOCK_V2", None)  # 默认保证 v2 关（除非显式 extra_env 指定）
            preset_env = dict(BUILTIN_PRESETS.get(mode, {}))
            preset_env.update(extra_env)
            env.update(preset_env)
            t0 = time.time()
            subprocess.run(
                [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--child",
                 "--mode", mode, "--out", str(ppath), "--start", str(start), "--end", str(end)],
                cwd=str(ROOT), env=env, timeout=420, check=True,
            )
            data = json.loads(ppath.read_text(encoding="utf-8"))
            passes[mode].append(data)
            print(f"Pass {idx} ({mode}) done in {time.time()-t0:.1f}s wall.", flush=True)

        # 汇总同 mode 多 pass 均值 + 跨 mode 两两配对（用每次 pass 的 frames 合并平均配对 delta）
        sys.path.insert(0, str(HERE))
        import COORD_paired_eval as CE

        agg: dict[str, dict] = {}
        for m, plist in passes.items():
            sums = plist[0]["summary"]
            keys = ("P", "R", "Top1", "pos_R", "pred_rows", "correct", "snaps", "n_raw_frames", "lag_mean", "banner_new")
            agg[m] = {k: round(sum(p["summary"][k] for p in plist) / len(plist), 4) for k in keys}

        # 两两配对：对 modeA 的第 i 次与 modeB 的第 j 次求配对 delta 后平均（若只有 1 次则单配对）
        pairwise = {}
        modes_order = list(dict.fromkeys(seq))
        for ia, a in enumerate(modes_order):
            for b in modes_order[ia + 1:]:
                diffs = []
                nct = []
                for pa in passes[a]:
                    for pb in passes[b]:
                        comp = CE.compare_arms(pa["frames"], pb["frames"], seg=(start, end))
                        d = comp["paired"]["dedup_gt"]["m45"]["delta"]
                        dr = comp["paired"]["raw_gt"]["m45"]["delta"]
                        diffs.append({
                            "dedup_dP_pp": d["dP_pp"], "dedup_dR_pp": d["dR_pp"], "dedup_dTop1_pp": d["dTop1_pp"],
                            "raw_dP_pp": dr["dP_pp"], "raw_dR_pp": dr["dR_pp"], "raw_dTop1_pp": dr["dTop1_pp"],
                            "n_common_snaps": comp["n_common_snaps"],
                        })
                        nct.append(comp["n_common_snaps"])
                if diffs:
                    pairwise[f"{b} - {a}"] = {
                        "n_pairs": len(diffs),
                        "common_snaps_mean": round(sum(nct) / len(nct), 1),
                        **{k: round(sum(x[k] for x in diffs) / len(diffs), 3) for k in diffs[0] if k != "n_common_snaps"},
                    }

        result = {
            "tag": tag, "seq": seq, "seg": [start, end], "extra_env": extra_env,
            "agg_unpaired_mean_per_mode": agg,
            "pairwise_paired_delta_mean_over_pass_pairs": pairwise,
            "pass_summaries": {m: [p["summary"] for p in plist] for m, plist in passes.items()},
            "out_dir": str(out_dir),
        }
        out_json = HERE / f"COORD_ab_{tag}_summary.json"
        out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("=== SUMMARY ===", flush=True)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    finally:
        if LOCK_PATH.exists():
            txt = LOCK_PATH.read_text(encoding="utf-8", errors="ignore")
            if txt.startswith("COORD_cpu_1x_ab"):
                LOCK_PATH.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--mode", default="baseline")
    ap.add_argument("--out", default="")
    ap.add_argument("--seq", default="baseline,stab_off,stab_off,baseline")
    ap.add_argument("--tag", default="ab_stab_check")
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--end", type=float, default=100.0)
    ap.add_argument("--env", action="append", default=[], help="额外 KEY=VAL 环境变量（仅实验子进程生效）")
    ap.add_argument("--video", default=os.environ.get("MAHJONG_AB_VIDEO", "麻将素材1.mp4"),
                    help="data/uploads 下的视频文件名（同时传给各独立子进程）")
    args = ap.parse_args()
    os.environ["MAHJONG_AB_VIDEO"] = args.video

    extra_env = {}
    for kv in args.env:
        k, _, v = kv.partition("=")
        extra_env[k] = v

    if args.child:
        run_child(args.mode, args.out, args.start, args.end, extra_env)
    else:
        seq = [x.strip() for x in args.seq.split(",") if x.strip()]
        run_parent(seq, args.tag, args.start, args.end, extra_env)


if __name__ == "__main__":
    main()
