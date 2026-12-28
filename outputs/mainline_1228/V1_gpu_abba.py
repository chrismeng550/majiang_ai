# -*- coding: utf-8 -*-
"""V1：GPU 机 / 任意机器真机复验独立脚本（三臂 A/B/ABBA；纯运行时插桩，零源文件改动）。

用法（真机执行；本文件只写不跑——本机禁止加载 ONNX/跑 1x/占锁）::

    # 近中景（60–100s）：三臂拉丁方/ABBA
    .venv/Scripts/python.exe -X utf8 outputs/mainline_1228/V1_gpu_abba.py ^
        --seq prod_default,cpu_river_fast,wide_auto,wide_auto,cpu_river_fast,prod_default ^
        --tag gpu_near --start 60 --end 100 --video 麻将素材1.mp4

    # 远景（280–320s 留出段：必须显式 --allow-holdout，且只在参数冻结后一次性复验）
    .venv/Scripts/python.exe -X utf8 outputs/mainline_1228/V1_gpu_abba.py ^
        --seq prod_default,cpu_river_fast,wide_auto --tag gpu_far --start 280 --end 320 --allow-holdout

    # 自定义 --env 覆盖（仅实验子进程生效）
    ... --seq prod_default --env MAHJONG_WHITE_GUARD=0

三臂语义（都通过**会话级** `flag_overrides` 传给 `create_glasses_session`，不写全局环境变量）：
  - prod_default   : 生产默认（稳定器开、NORMAL_TABLE_MODE=default、手牌复核 1.2/0.6s、FAST_BUCKET_FIX=0、
                     CPU_SPEEDUP=0、CLEAN_COPIES_FIXES=0、RIVER_DISPLAY_HOLD=0、SURGICAL_REFRESH=0、
                     STRICT_LOCK_V2=0、LOCK_RECHECK=0）；
  - cpu_river_fast : `mahjong.river_live_preset.cpu_river_preset_env()`（NORMAL_TABLE_MODE=wide_once）；
  - wide_auto      : cpu_river_fast 为底，但 NORMAL_TABLE_MODE=default（关掉静态钩子），由子进程里
                     安装的 `V1_wide_auto_policy.WideAutoPolicy` 对**每个非 fast 帧**因果决定
                     wide_once / default（实例级包装 engine.analyze_frame，不改文件/类定义）。

工程约束：
  - 父进程独占 `outputs/pkg_live/_cpu_slot/MAIN.lock`：槽位目录已有任何锁就报错退出，绝不覆盖；
  - 每个 pass 独立子进程 + 独立 tempfile 学习库/games 目录，绝不污染 data/learning；每趟 finally 清自己的锁；
  - 健康门：单趟 `len(frames) < 10` 或 `auto_error` 非空 → 子进程非零退出并打印 auto_error；
  - 子进程记录 `onnxruntime.get_available_providers()` / `CUDA_VISIBLE_DEVICES`（验证 GPU 机真跑在 CUDA 上）；
  - 留出段硬保护：`start >= 280 and end <= 320` 且未传 `--allow-holdout` → 立即拒绝；脚本任何部分都不读
    `cache_dyn_280_320.pkl`。

GPU 机说明：GPU 机吞吐高、fast 帧少，wide_once 省掉一次检测的收益可能缩水甚至因少整帧检测掉 R。
建议先在 GPU 上跑 `prod_default` vs `cpu_river_fast`（近中景 60–100s 与远景 280–320s 分开）裁决
"wide_once 在 GPU 高吞吐下是否仍有正收益"，再跑 `prod_default,cpu_river_fast,wide_auto` 三臂看
自适应门能否在远景回收召回（预期：近中景 auto≈cpu_river_fast 且 default 调用占比降 ≥30%；远景 auto 更接近 prod_default）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "MAIN.lock"
OWNER_TAG = "V1_gpu_abba"

MODES = ("prod_default", "cpu_river_fast", "wide_auto", "cpu_river_fast_rel", "wide_auto_rel")
WIDE_AUTO_MODES = ("wide_auto", "wide_auto_rel")

PROD_DEFAULT_OV: dict[str, str] = {
    "MAHJONG_RIVER_STABILIZER": "1",
    "MAHJONG_NORMAL_TABLE_MODE": "default",
    "MAHJONG_HAND_RECHECK_GAP": "1.2",
    "MAHJONG_HAND_V2_GAP_S": "0.6",
    "MAHJONG_FAST_BUCKET_FIX": "0",
    "MAHJONG_CPU_SPEEDUP": "0",
    "MAHJONG_CLEAN_COPIES_FIXES": "0",
    "MAHJONG_RIVER_DISPLAY_HOLD": "0",
    "MAHJONG_SURGICAL_REFRESH": "0",
    "MAHJONG_STRICT_LOCK_V2": "0",
    "MAHJONG_LOCK_RECHECK": "0",
}


def build_preset_env(mode: str, extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """构建某一模式的会话级 flag_overrides 字典（纯函数；不读文件、不写环境）。"""
    if mode == "prod_default":
        ov = dict(PROD_DEFAULT_OV)
    elif mode == "cpu_river_fast":
        from mahjong.river_live_preset import cpu_river_preset_env
        ov = {str(k): str(v) for k, v in cpu_river_preset_env().items()}
    elif mode in ("cpu_river_fast_rel", "wide_auto_rel"):
        from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env
        ov = {str(k): str(v) for k, v in cpu_river_fast_rel_preset_env().items()}
        if mode == "wide_auto_rel":
            ov["MAHJONG_NORMAL_TABLE_MODE"] = "default"
    elif mode == "wide_auto":
        from mahjong.river_live_preset import cpu_river_preset_env
        ov = {str(k): str(v) for k, v in cpu_river_preset_env().items()}
        ov["MAHJONG_NORMAL_TABLE_MODE"] = "default"   # 关静态钩子，交给 WideAutoPolicy 逐帧决定
    else:
        raise ValueError(f"unknown mode: {mode!r} (expected one of {MODES})")
    if extra_env:
        ov.update({str(k): str(v) for k, v in extra_env.items()})
    return ov


def validate_seg_args(start: float, end: float, allow_holdout: bool = False) -> str | None:
    """参数安全门：返回 None 表示通过，否则返回拒绝原因（纯函数）。"""
    start = float(start)
    end = float(end)
    if not (end > start):
        return f"end ({end}) 必须大于 start ({start})"
    if start < 0:
        return f"start ({start}) 不能为负"
    if start < 320.0 and end > 280.0 and not allow_holdout:
        return "280–320s 为留出段（含任何与其相交的区间），需冻结参数后才允许一次性复验，请加 --allow-holdout"
    return None


def check_health(n_frames: int, auto_error: str | None) -> str | None:
    """健康门：返回 None 表示健康，否则返回原因（纯函数）。"""
    err = str(auto_error or "").strip()
    if err:
        return f"auto_error: {err[-400:]}"
    if int(n_frames) < 10:
        return f"n_raw_frames too small: {int(n_frames)} < 10"
    return None


def resolve_video_path(video: str) -> tuple[str, str]:
    """把 --video 解析成 (uploads_dir, video_name)：支持 uploads 下文件名或绝对/相对文件路径。"""
    p = Path(video)
    if p.is_file():
        return str(p.resolve().parent), p.name
    default_uploads = ROOT / "data" / "uploads"
    cand = default_uploads / video
    if cand.is_file():
        return str(default_uploads), video
    raise FileNotFoundError(f"找不到视频: {video!r}（既不是文件路径，也不在 {default_uploads} 下）")


def _clean_rows_json(rows) -> list[dict]:
    out = []
    for r in rows or ():
        if not isinstance(r, dict):
            continue
        b = r.get("box") or []
        if len(b) < 4:
            continue
        d = {"tile": str(r.get("tile") or ""),
             "box": [round(float(v), 2) for v in b[:4]]}
        for k in ("track_id", "table_track_id", "slot_id", "seq"):
            if r.get(k) is not None:
                try:
                    d[k] = int(r.get(k))
                except Exception:
                    pass
        out.append(d)
    return out


# --------------------------------------------------------------------------- child


def run_child(mode: str, out_path: str, start: float, end: float, poll_gap: float,
              video: str, extra_env: dict[str, str]) -> None:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))
    sys.path.insert(0, str(HERE))

    import dead_ledger_eval_lib as L
    from mahjong import live_server as LS
    from mahjong.live_server import LiveServer

    ov = build_preset_env(mode, extra_env)
    uploads_dir, video_name = resolve_video_path(video)

    dev: dict = {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        import onnxruntime as ort
        dev["onnxruntime_providers"] = list(ort.get_available_providers())
    except Exception as exc:  # pragma: no cover
        dev["onnxruntime_providers_error"] = str(exc)

    tmp_root = tempfile.mkdtemp(prefix=f"mj_v1_{mode}_")
    server = None
    uninstall = None
    policy = None
    try:
        server = LiveServer(
            "127.0.0.1", 0,
            uploads_dir=uploads_dir,
            games_dir=str(Path(tmp_root) / "games"),
            learning_dir=str(Path(tmp_root) / "learning"),
        )
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name=video_name, start=float(start), end=float(end),
            auto_enabled=False, flag_overrides=ov,
        )
        rec = server.get_session(sid)
        if mode in WIDE_AUTO_MODES:
            from mahjong.vision_auto import get_vision_engine
            from V1_wide_auto_policy import WideAutoPolicy, install_wide_auto_engine_hook
            engine = get_vision_engine()
            # 先同步预热完成再装策略钩子：杜绝预热与 worker 线程并发调用 analyze_frame 时序交错
            engine.warmup()
            policy = WideAutoPolicy()
            holder = {"rec": rec}

            def _clock() -> float:
                try:
                    return float(holder["rec"].target_t)
                except Exception:
                    return time.monotonic()

            uninstall = install_wide_auto_engine_hook(engine, policy, clock=_clock)
        server._start_auto_worker(rec)
        tw = time.monotonic()
        while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic() - tw < 120:
            time.sleep(0.5)

        import collections
        raw_by_res_t: dict[float, tuple[float, list[dict]]] = {}
        fast_by_t: dict[float, bool] = {}
        input_t_by_t: dict[float, float] = {}
        lags: list[float] = []
        samples: list[dict] = []
        wall0 = time.monotonic()
        next_poll = wall0
        while True:
            now = time.monotonic()
            t_video = float(start) + (now - wall0)
            if t_video > float(end):
                break
            if now >= next_poll:
                next_poll = now + float(poll_gap)
                url = f"{server.base_url}/api/glasses/{sid}?t={t_video:.3f}"
                try:
                    import urllib.request
                    with urllib.request.urlopen(url, timeout=15) as r:
                        v = json.loads(r.read().decode("utf-8"))
                    ord_rows = list(((v.get("rivers") or {}).get("未归属") or {}).get("ordered") or [])
                    samples.append({"t": t_video, "ordered": [(r.get("track_id"), str(r.get("tile"))) for r in ord_rows]})
                except Exception:
                    time.sleep(0.02)
                    continue
                with rec.auto_lock:
                    ar = dict(rec.auto_result or {})
                rt = ar.get("t")
                if rt is not None and ar.get("table_history") is not None:
                    rt = float(rt)
                    key = round(rt, 4)
                    raw_by_res_t[key] = (rt, _clean_rows_json(ar["table_history"]))
                    fast_by_t[key] = bool(ar.get("fast", False))
                    if ar.get("input_t") is not None:
                        try:
                            input_t_by_t[key] = float(ar["input_t"])
                        except (TypeError, ValueError):
                            pass
                    lags.append(t_video - rt)
            time.sleep(0.02)

        wall_spent = time.monotonic() - wall0
        pairs = sorted(raw_by_res_t.values(), key=lambda x: x[0])
        frames_in = [(t, rows) for t, rows in pairs if float(start) - 0.5 <= t <= float(end) + 1.0]
        s_eval = L.eval_frames(frames_in, (float(start), float(end)))
        fast_vals = [fast_by_t.get(round(t, 4), False) for t, _ in frames_in]
        auto_err = str(getattr(rec, "auto_error", "") or "")
        auto_st = str(getattr(rec, "auto_status", "") or "")

        # 与 COORD_cpu_1x_ab 完全一致的 HUD ordered 健康/播报指标（未归属栏 chips）
        order_viol = over4 = 0
        prev_ids = None
        tid_tiles: dict = {}
        ever_keys, first_done, banner_new = set(), True, 0
        for sd in samples:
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
                banner_new += len(cur - ever_keys)
                ever_keys |= cur

        reason_counts: dict[str, int] = {}
        if policy is not None:
            for ev in policy.events:
                r0 = str(ev.get("reason") or "").split("(")[0]
                reason_counts[r0] = reason_counts.get(r0, 0) + 1

        summary = {
            "mode": mode, "seg": [float(start), float(end)], "flag_overrides": ov,
            "device": dev,
            "auto_status_end": auto_st, "auto_error_end": auto_err[-600:],
            "wall_s": round(wall_spent, 2),
            "n_raw_frames": len(frames_in),
            "res_t_range": [round(frames_in[0][0], 2), round(frames_in[-1][0], 2)] if frames_in else None,
            "lag_mean": round(sum(lags) / max(1, len(lags)), 3) if lags else None,
            "fast_frac": round(sum(1 for x in fast_vals if x) / max(1, len(fast_vals)), 4) if fast_vals else None,
            "fast_count": sum(1 for x in fast_vals if x),
            "input_t_missing": sum(1 for t, _ in frames_in if round(t, 4) not in input_t_by_t),
            "P": round(s_eval["precision"], 4), "R": round(s_eval["recall"], 4),
            "Top1": round(s_eval["top1"], 4), "pos_R": round(s_eval["pos_recall"], 4),
            "pred_rows": s_eval["pred_rows"], "gt_rows": s_eval["gt_rows"], "correct": s_eval["correct"],
            "snaps": s_eval["snap_times"], "churn": s_eval["churn"],
            "removed_events": s_eval["churn"]["removed_events"],
            "order_inversions": s_eval["churn"]["order_inversions"],
            "banner_new": banner_new,
            "order_violation_polls": order_viol, "over4_polls": over4,
            "river_label_flip_tids": sum(1 for st in tid_tiles.values() if len(st) > 1),
            "policy_stats": policy.stats() if policy is not None else None,
            "policy_reason_counts_tail200": reason_counts,
            "policy_events_tail": (policy.events[-40:] if policy is not None else None),
        }
        payload = {"summary": summary,
                   "frames": [[round(float(t), 4), rows] for t, rows in frames_in]}
        Path(out_path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        print(f"[child {mode}] {json.dumps(summary, ensure_ascii=False)}", flush=True)

        bad = check_health(len(frames_in), auto_err)
        if bad is not None:
            print(f"[child {mode}] HEALTH GATE FAILED: {bad}", file=sys.stderr, flush=True)
            raise SystemExit(2)
    finally:
        if uninstall is not None:
            try:
                uninstall()
            except Exception:
                pass
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass


# --------------------------------------------------------------------------- parent


def run_parent(seq: list[str], tag: str, start: float, end: float, poll_gap: float,
               video: str, extra_env: dict[str, str], timeout_s: float = 420.0) -> None:
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(SLOT_DIR.iterdir())
    if existing:
        raise RuntimeError(f"CPU slot dir not empty, refusing to start: {[p.name for p in existing]}")

    def _write_lock(body: str) -> None:
        LOCK_PATH.write_text(f"{OWNER_TAG}\n{body}\npid={os.getpid()}\n", encoding="utf-8")

    _write_lock(f"seq={seq}\ntag={tag}\nstart={time.strftime('%Y-%m-%dT%H:%M:%S')}")
    out_dir = HERE / f"V1_ab_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    passes: dict[str, list[dict]] = {m: [] for m in dict.fromkeys(seq)}
    try:
        for idx, mode in enumerate(seq):
            ppath = out_dir / f"pass_{idx:02d}_{mode}.json"
            _write_lock(f"pass={idx}/{len(seq)} mode={mode}\nupdated={time.strftime('%Y-%m-%dT%H:%M:%S')}")
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            for k in list(env):
                if k.startswith("MAHJONG_"):
                    env.pop(k, None)   # 清掉继承的全局开关；预设只走子进程里的会话级 flag_overrides
            t0 = time.time()
            cmd = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--child",
                   "--mode", mode, "--out", str(ppath), "--start", str(start), "--end", str(end),
                   "--poll-gap", str(poll_gap), "--video", video]
            for k, v in extra_env.items():
                cmd += ["--env", f"{k}={v}"]
            subprocess.run(cmd, cwd=str(ROOT), env=env, timeout=float(timeout_s), check=True)
            data = json.loads(ppath.read_text(encoding="utf-8"))
            passes[mode].append(data)
            print(f"Pass {idx} ({mode}) done in {time.time() - t0:.1f}s wall.", flush=True)

        sys.path.insert(0, str(HERE))
        import COORD_paired_eval as CE

        agg: dict[str, dict] = {}
        for m, plist in passes.items():
            keys = ("P", "R", "Top1", "pos_R", "pred_rows", "correct", "snaps", "n_raw_frames",
                    "lag_mean", "fast_frac", "removed_events", "order_inversions", "banner_new")
            agg[m] = {k: round(sum(float(p["summary"][k] or 0.0) for p in plist) / len(plist), 4) for k in keys}

        pairwise: dict[str, dict] = {}
        order = list(dict.fromkeys(seq))
        for ia, a in enumerate(order):
            for b in order[ia + 1:]:
                diffs = []
                for pa in passes[a]:
                    for pb in passes[b]:
                        comp = CE.compare_arms(pa["frames"], pb["frames"], seg=(float(start), float(end)))
                        d = comp["paired"]["dedup_gt"]["m45"]["delta"]
                        dr = comp["paired"]["raw_gt"]["m45"]["delta"]
                        diffs.append({"dedup_dP_pp": d["dP_pp"], "dedup_dR_pp": d["dR_pp"],
                                      "dedup_dTop1_pp": d["dTop1_pp"], "raw_dP_pp": dr["dP_pp"],
                                      "raw_dR_pp": dr["dR_pp"], "raw_dTop1_pp": dr["dTop1_pp"],
                                      "n_common_snaps": comp["n_common_snaps"]})
                if diffs:
                    pairwise[f"{b} - {a}"] = {
                        "n_pairs": len(diffs),
                        "common_snaps_mean": round(sum(x["n_common_snaps"] for x in diffs) / len(diffs), 1),
                        **{k: round(sum(x[k] for x in diffs) / len(diffs), 3)
                           for k in diffs[0] if k != "n_common_snaps"},
                    }
        result = {"tag": tag, "seq": seq, "seg": [float(start), float(end)], "extra_env": extra_env,
                  "agg_unpaired_mean_per_mode": agg,
                  "pairwise_paired_delta_mean_over_pass_pairs": pairwise,
                  "pass_summaries": {m: [p["summary"] for p in plist] for m, plist in passes.items()},
                  "out_dir": str(out_dir)}
        out_json = HERE / f"V1_ab_{tag}_summary.json"
        out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("=== SUMMARY ===", flush=True)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    finally:
        if LOCK_PATH.exists():
            txt = LOCK_PATH.read_text(encoding="utf-8", errors="ignore")
            if txt.startswith(OWNER_TAG):
                LOCK_PATH.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description="V1 GPU/任意机器真机复验独立脚本（三臂 ABBA）")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--mode", default="prod_default", help=argparse.SUPPRESS)
    ap.add_argument("--out", default="", help=argparse.SUPPRESS)
    ap.add_argument("--seq", default="prod_default,cpu_river_fast,wide_auto")
    ap.add_argument("--tag", default="v1_gpu")
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--end", type=float, default=100.0)
    ap.add_argument("--poll-gap", type=float, default=0.38)
    ap.add_argument("--video", default="麻将素材1.mp4",
                    help="uploads 目录下的文件名，或视频文件绝对/相对路径（脚本会自动把 uploads_dir 设为其所在目录）")
    ap.add_argument("--env", action="append", default=[], help="额外 KEY=VAL 会话级覆盖（仅本脚本子进程生效）")
    ap.add_argument("--allow-holdout", action="store_true",
                    help="允许对 280–320s 留出段做一次性复验（参数冻结后才可用）")
    ap.add_argument("--timeout", type=float, default=420.0, help="单个 pass 子进程超时（秒）")
    args = ap.parse_args()

    extra_env: dict[str, str] = {}
    for kv in args.env:
        k, _, v = kv.partition("=")
        if k:
            extra_env[k] = v

    if args.child:
        run_child(args.mode, args.out, args.start, args.end, args.poll_gap, args.video, extra_env)
        return

    bad = validate_seg_args(args.start, args.end, bool(args.allow_holdout))
    if bad:
        print(f"REFUSED: {bad}", file=sys.stderr, flush=True)
        raise SystemExit(3)
    seq = [x.strip() for x in str(args.seq).split(",") if x.strip()]
    unknown = [m for m in seq if m not in MODES]
    if unknown:
        print(f"REFUSED: unknown modes {unknown}; expected subset of {MODES}", file=sys.stderr, flush=True)
        raise SystemExit(3)
    run_parent(seq, args.tag, args.start, args.end, args.poll_gap, args.video, extra_env, timeout_s=args.timeout)


if __name__ == "__main__":
    main()
