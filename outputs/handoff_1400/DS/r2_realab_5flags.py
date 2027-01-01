# -*- coding: utf-8 -*-
"""DS 修复轮 R2#5：六开关真机 A/B 脚本（方案见同目录 r2_realab_plan.md）。

组合表 7 臂（A0/A1/A2/A3/A4/A5/A6），主对 A0<->A4 走 ABBA；其余单臂各 1 趟。
子进程框架复用 outputs/handoff_1500/MAIN/label_hint_1x_abba.py（LiveServer 视频段影子）。
口径铁律：跨趟对齐（牌名, first_t±2s），严禁 seq。
纪律：独占 _cpu_slot/DS_AB.lock；tempfile 学习库；禁读 280_320；禁 git 写；GT 未完成时只出
锚覆盖/供给/剧露三个不依赖 GT 的指标（GT 对照判读在 gt_checked json 就绪后由 analyze 阶段补）。

用法（真机窗口到位后）：
  ./.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r2_realab_5flags.py --start 60 --end 160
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "DS_AB.lock"
OWNER = "ds_r2_realab_5flags"
assert "280_320" not in str(HERE), "HOLDOUT_FORBIDDEN"

# 开关注册名必须与 mahjong/flags.py 登记一致
FLAGS = {
    "F1": "MAHJONG_HAND_HINT_LOWER_BOUND",
    "F2": "MAHJONG_HAND_HINT_PREDEAL_NO_CONSUME",
    "F4": "MAHJONG_HAND_HINT_KEEP_FIRST",
    "F56": "MAHJONG_HAND_HINT_LABEL_MATCH_CLEAR",
    "F3": "MAHJONG_HAND_V2_MANUAL_RESET",
}

# 臂 -> 开关位图（F1, F2, F4, F56, F3）
ARMS = {
    "A0": (0, 0, 0, 0, 0),   # 全关 base
    "A1": (1, 0, 0, 0, 0),   # 单开 F1
    "A2": (0, 0, 1, 0, 0),   # 单开 F4
    "A3": (0, 0, 0, 1, 0),   # 单开 F5/F6
    "A4": (1, 1, 1, 1, 1),   # 全开
    "A5": (1, 1, 0, 1, 1),   # 全开 - F4
    "A6": (0, 0, 0, 0, 1),   # 手动链单开 F3
}
# DS 修复轮 R4：A7 臂（大脑裁决采纳）——A4 基础上叠加 R3 两开关（hint 牌名校验 + undo 同步）
EXTRA_FLAGS = {
    "A7": {"MAHJONG_HAND_HINT_TILE_CHECK": "1", "MAHJONG_HAND_V2_UNDO_SYNC": "1"},
}
ARMS["A7"] = (1, 1, 1, 1, 1)   # 位图同 A4 + EXTRA_FLAGS 叠加
# 主对 ABBA + 定位臂（R4：追加 A7 两趟——ABBA 主对照 A4/A7 差值即 TILE_CHECK+UNDO_SYNC 增量）
RUN_PLAN = ["A0", "A4", "A0", "A4", "A1", "A2", "A3", "A5", "A6", "A7", "A7"]

# DS 修复轮 R3 终版补充：定位臂加趟触发条件（派工单）——
# 定位臂（A1/A2/A3/A5/A6）某项指标与 A0 的差落入 |Δ| ≤ 3pp 且跨臂判读线附近（±5pp）时，
# 该臂追加 2 趟（共 3 趟）以压缩方差后再判读；落判读线外（|Δ| > 5pp）不加趟（结论已可判）。
# 实现：--retrigger-threshold 参数（默认 0.03），判读脚本读取 results 自动列出需加趟的臂。


# ------------------------------------------------------------------ child（视频段影子 1x）

def run_child(out_path: str, arm: str, start: float, end: float, video: str,
              poll_gap: float) -> None:
    sys.path.insert(0, str(ROOT))
    import urllib.request
    from mahjong.live_server import LiveServer
    from mahjong.river_live_preset import cpu_river_preset_env

    os.environ["MAHJONG_USER_TIER"] = "intermediate"
    os.environ["MAHJONG_OWNER_ENABLED"] = "1"
    os.environ["MAHJONG_HAND_DISCARD_LABEL_HINT"] = "0"  # 旧兼容路显式关，避免干扰
    bitmap = ARMS[arm]
    for (fname, bit) in zip(("F1", "F2", "F4", "F56", "F3"), bitmap):
        os.environ[FLAGS[fname]] = str(bit)
    for k, v in (EXTRA_FLAGS.get(arm) or {}).items():   # R4：A7 叠加开关
        os.environ[k] = str(v)
    rel = {str(k): str(v) for k, v in cpu_river_preset_env().items()}
    rel["MAHJONG_RELEASE_DRIFTED_LOCK"] = "1"
    for (fname, bit) in zip(("F1", "F2", "F4", "F56", "F3"), bitmap):
        rel[FLAGS[fname]] = str(bit)
    for k, v in (EXTRA_FLAGS.get(arm) or {}).items():
        rel[k] = str(v)
    rel["MAHJONG_USER_TIER"] = "intermediate"
    rel["MAHJONG_OWNER_ENABLED"] = "1"
    rel["MAHJONG_HAND_DISCARD_LABEL_HINT"] = "0"

    try:
        import onnxruntime as ort
        dev = {"onnxruntime_providers": list(ort.get_available_providers())}
    except Exception as exc:  # pragma: no cover
        dev = {"providers_error": str(exc)}

    tmp = tempfile.mkdtemp(prefix="mj_ds_r2ab_")
    server = None
    snaps: dict[float, list] = {}
    try:
        server = LiveServer("127.0.0.1", 0, uploads_dir=str(ROOT / "data" / "uploads"),
                            games_dir=str(Path(tmp) / "games"),
                            learning_dir=str(Path(tmp) / "learning"))
        sid = server.create_glasses_session("hainan_mahjong", video_name=video,
                                            start=float(start), end=float(end),
                                            auto_enabled=True, flag_overrides=rel)
        rec = server.get_session(sid)
        tw = time.monotonic()
        while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic() - tw < 120:
            time.sleep(0.5)

        def snapshot():
            mem = getattr(rec, "table_memory", None)
            if mem is None:
                return None
            rows = mem.history_rows()
            extra: dict[int, dict] = {}
            try:
                with mem._lock:
                    for tr in mem._tracks.values():
                        seq = int(getattr(tr, "seq", -1))
                        extra[seq] = {
                            "owner_locked": bool(getattr(tr, "owner_locked", False)),
                            "label_source": str(getattr(tr, "label_source", "") or ""),
                            "label_now": str(getattr(tr, "label", "") or ""),
                            "first_t": round(float(getattr(tr, "first_t", 0.0) or 0.0), 3),
                        }
            except Exception:
                pass
            out = []
            for r in rows:
                seq = r.get("seq")
                if not isinstance(seq, int):
                    continue
                ex = extra.get(seq, {})
                out.append({
                    "seq": seq, "tile": str(r.get("tile") or ""),
                    "owner": str(r.get("zone") or ""),
                    "owner_source": str(r.get("owner_source") or r.get("zone_source") or ""),
                    "owner_conf": round(float(r.get("owner_conf") or 0.0), 3),
                    "owner_locked": bool(ex.get("owner_locked", False)),
                    "label_source": ex.get("label_source", ""),
                    "label_now": ex.get("label_now", ""),
                    "first_t": ex.get("first_t", 0.0),
                    "origin_side": str(r.get("origin_side") or ""),
                    "origin_conf": round(float(r.get("origin_conf") or 0.0), 3),
                    "origin_ambiguous": bool(r.get("origin_ambiguous")),
                    "origin_samples": int(r.get("origin_samples") or 0),
                    "track_id": r.get("track_id"), "confirmed": bool(r.get("confirmed")),
                })
            return out

        wall0 = time.monotonic()
        next_poll = wall0
        while True:
            now = time.monotonic()
            t_video = float(start) + (now - wall0)
            if t_video > float(end):
                break
            if now >= next_poll:
                next_poll = now + float(poll_gap)
                try:
                    with urllib.request.urlopen(
                            f"{server.base_url}/api/glasses/{sid}?t={t_video:.3f}", timeout=15) as r:
                        r.read()
                except Exception:
                    pass
                with rec.auto_lock:
                    ar = dict(rec.auto_result or {})
                rt = ar.get("t")
                if rt is not None:
                    snap = snapshot()
                    if snap is not None:
                        snaps[round(float(rt), 4)] = snap
            time.sleep(0.02)

        frames = [[t, snaps[t]] for t in sorted(snaps)]
        auto_err = str(getattr(rec, "auto_error", "") or "")
        summary = {"arm": arm, "flags_bitmap": dict(zip(("F1", "F2", "F4", "F56", "F3"), bitmap)),
                   "seg": [float(start), float(end)], "video": video, "device": dev,
                   "poll_gap": float(poll_gap),
                   "auto_status_end": str(getattr(rec, "auto_status", "")),
                   "auto_error": auto_err[-500:], "n_frames": len(frames),
                   "wall_s": round(time.monotonic() - wall0, 2)}
        Path(out_path).write_text(json.dumps({"summary": summary, "frames": frames},
                                             ensure_ascii=False), encoding="utf-8")
        print(f"[child {arm}] {json.dumps(summary, ensure_ascii=False)}", flush=True)
        if len(frames) < 10 or auto_err:
            print(f"[child {arm}] HEALTH FAIL frames={len(frames)} err={auto_err[-300:]}",
                  file=sys.stderr, flush=True)
            raise SystemExit(2)
    finally:
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass


# ------------------------------------------------------------------ parent

def _acquire_lock() -> None:
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK_PATH.exists():
        raise SystemExit(f"[lock] {LOCK_PATH} 已被占用（非空即拒跑）；确认无并行方后删除重试")
    LOCK_PATH.write_text(OWNER, encoding="utf-8")


def _release_lock() -> None:
    try:
        LOCK_PATH.unlink(missing_ok=True)
    except Exception:
        pass


def arm_metrics(pass_json: dict) -> dict:
    """不依赖 GT 的三指标：锚覆盖 / hint 剧露 / 落定分布。"""
    settles = {}
    hand_slots = 0
    spoilers = []
    seqs = set()
    for t, rows in pass_json["frames"]:
        for r in rows:
            seq = r["seq"]
            seqs.add(seq)
            if r.get("owner_source") == "hand":
                hand_slots += 1
            if r.get("label_source") == "hand" and seq not in {s[0] for s in spoilers}:
                spoilers.append((seq, r.get("label_now") or "", float(t),
                                 r.get("first_t") or float(t)))
            if seq not in settles and r.get("owner_locked"):
                settles[seq] = r
    n_slots = max(1, len(seqs))
    return {
        "n_slots": len(seqs),
        "hand_anchor_slots": hand_slots,
        "hand_anchor_rate": round(hand_slots / n_slots, 4),
        "n_settled_locked": len(settles),
        "n_spoiler_slots": len(spoilers),
        "spoiler_expose_lag_mean_s": (
            round(sum(s[2] - s[3] for s in spoilers) / len(spoilers), 3) if spoilers else None),
        "settled_owner_dist": _dist([r["owner"] for r in settles.values()]),
    }


def _dist(items) -> dict:
    out: dict[str, int] = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--end", type=float, default=160.0)
    ap.add_argument("--video", default="麻将素材1.mp4")
    ap.add_argument("--poll-gap", type=float, default=0.30)
    ap.add_argument("--passes-abba", type=int, default=2, help="A0/A4 各跑几趟（ABBA 主对）")
    args = ap.parse_args()

    _acquire_lock()
    results: dict[str, list] = {}
    out_dir = HERE
    try:
        runs: list[str] = []
        for _ in range(args.passes_abba):
            runs += ["A0", "A4"]
        runs += [a for a in RUN_PLAN if a not in ("A0", "A4")]
        for i, arm in enumerate(runs):
            out_path = str(out_dir / f"r2_realab_{arm}_{i}.json")
            print(f"[parent] 趟 {i + 1}/{len(runs)} 臂 {arm} -> {out_path}", flush=True)
            rc = subprocess.call([sys.executable, "-X", "utf8", __file__, "--child",
                                  "--out", out_path, "--arm", arm,
                                  "--start", str(args.start), "--end", str(args.end),
                                  "--video", args.video, "--poll-gap", str(args.poll_gap)])
            if rc != 0:
                print(f"[parent] 臂 {arm} 趟 {i} HEALTH FAIL rc={rc}（继续下一臂）", flush=True)
                continue
            pj = json.loads(Path(out_path).read_text(encoding="utf-8"))
            results.setdefault(arm, []).append(arm_metrics(pj))
    finally:
        _release_lock()

    # 汇总：跨臂对比（锚覆盖/剧露/落定），GT 对照判读待 gt_checked json 就绪后补
    summary = {"plan": runs, "seg": [args.start, args.end], "arms": {}}
    for arm, ms in results.items():
        cov = [m["hand_anchor_rate"] for m in ms]
        sp = [m["n_spoiler_slots"] for m in ms]
        summary["arms"][arm] = {
            "n_passes": len(ms),
            "hand_anchor_rate_mean": round(sum(cov) / len(cov), 4) if cov else None,
            "n_spoiler_slots_mean": round(sum(sp) / len(sp), 2) if sp else None,
            "per_pass": ms,
        }
    out_res = out_dir / "r2_realab_results.json"
    out_res.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    # DS 修复轮 R3 终版：定位臂加趟触发判定（见文件头说明）
    a0 = summary["arms"].get("A0") or {}
    retrigger = []
    for arm in ("A1", "A2", "A3", "A5", "A6"):
        m = summary["arms"].get(arm)
        if not m or a0.get("hand_anchor_rate_mean") is None or m.get("hand_anchor_rate_mean") is None:
            continue
        delta = abs(m["hand_anchor_rate_mean"] - a0["hand_anchor_rate_mean"])
        if delta <= 0.05:
            retrigger.append({"arm": arm, "delta_vs_A0": round(delta, 4),
                              "action": "加趟2次（|Δ|≤5pp 落判读线附近，单趟方差不足）" if delta <= 0.03
                              else "观察（|Δ|≤5pp 但 >3pp，视 GT 判读需要决定加趟）"})
    summary["retrigger_advice"] = retrigger
    out_res.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("=== RESULT（GT 无关三指标；GT 校对完成后补判读） ===", flush=True)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_pass"}
                      for k, v in summary["arms"].items()}, ensure_ascii=False, indent=1),
          flush=True)
    if retrigger:
        print("=== 定位臂加趟建议 ===", flush=True)
        print(json.dumps(retrigger, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    if "--child" in sys.argv:
        idx = sys.argv.index("--child")
        _out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else ""
        _arm = sys.argv[sys.argv.index("--arm") + 1] if "--arm" in sys.argv else "A0"
        _start = float(sys.argv[sys.argv.index("--start") + 1]) if "--start" in sys.argv else 60.0
        _end = float(sys.argv[sys.argv.index("--end") + 1]) if "--end" in sys.argv else 160.0
        _video = sys.argv[sys.argv.index("--video") + 1] if "--video" in sys.argv else "麻将素材1.mp4"
        _pg = float(sys.argv[sys.argv.index("--poll-gap") + 1]) if "--poll-gap" in sys.argv else 0.30
        run_child(_out, _arm, _start, _end, _video, _pg)
    else:
        main()
