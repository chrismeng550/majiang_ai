# -*- coding: utf-8 -*-
"""DD R17（第十三轮）：真机归属影子终审 —— 带 origin/hand 强锚的真机 1x 数据。

真机跑 2 趟 60–100s（持 DD.lock 独占槽位、subprocess+timeout、健康门），每趟逐帧从真实
TableMemory(ownership=True) 读 history_rows 的 owner 字段 + 从 _tracks 补 owner_locked，落 pass JSON；
再用 R16 的纯函数（settle_info/cross_phase_consistency/aggregate/anatomy）按 seq 槽位测：
跨趟归属一致率、落定后改写率、落定率、owner_source 分布（origin/hand 锚是否真出现）。

开归属：子进程 env 设 MAHJONG_USER_TIER=intermediate（授予 PLAYER_OWNERSHIP）+ MAHJONG_OWNER_ENABLED=1；
其余走生产 rel 预设 flag_overrides。绝不改生产代码；禁读留出段。

用法（父进程）：
  python outputs/handoff_1360/DD/owner_shadow_1x.py --passes 2 --start 60 --end 100 --video 麻将素材1.mp4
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

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "DD.lock"
OWNER = "owner_shadow_1x"
R16_DIR = ROOT / "outputs" / "handoff_1350" / "DD"

OWNER_ROW_KEYS = ("seq", "tile", "owner", "owner_source", "owner_conf", "owner_locked",
                  "origin_side", "origin_conf", "origin_ambiguous", "track_id", "confirmed")


# ------------------------------------------------------------------ child (real 1x)


def run_child(out_path: str, start: float, end: float, video: str, poll_gap: float) -> None:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))
    import urllib.request
    from mahjong.live_server import LiveServer
    from mahjong.river_live_preset import cpu_river_preset_env

    # 归属开关（env，session 创建时 runtime_config_from_env 读取）
    os.environ["MAHJONG_USER_TIER"] = "intermediate"
    os.environ["MAHJONG_OWNER_ENABLED"] = "1"
    rel = {str(k): str(v) for k, v in cpu_river_preset_env().items()}
    rel["MAHJONG_RELEASE_DRIFTED_LOCK"] = "1"   # 对齐生产 cpu_river_fast_rel

    dev = {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        import onnxruntime as ort
        dev["onnxruntime_providers"] = list(ort.get_available_providers())
    except Exception as exc:  # pragma: no cover
        dev["providers_error"] = str(exc)

    tmp = tempfile.mkdtemp(prefix="mj_dd_owner_")
    server = None
    snaps: dict[float, list] = {}
    try:
        server = LiveServer("127.0.0.1", 0, uploads_dir=str(ROOT / "data" / "uploads"),
                            games_dir=str(Path(tmp) / "games"), learning_dir=str(Path(tmp) / "learning"))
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
            locked_by_seq = {}
            try:
                with mem._lock:
                    for tr in mem._tracks.values():
                        locked_by_seq[int(getattr(tr, "seq", -1))] = bool(getattr(tr, "owner_locked", False))
            except Exception:
                pass
            out = []
            for r in rows:
                seq = r.get("seq")
                if not isinstance(seq, int):
                    continue
                out.append({
                    "seq": seq, "tile": str(r.get("tile") or ""),
                    "owner": str(r.get("zone") or ""),
                    "owner_source": str(r.get("owner_source") or r.get("zone_source") or ""),
                    "owner_conf": round(float(r.get("owner_conf") or 0.0), 3),
                    "owner_locked": bool(locked_by_seq.get(seq, False)),
                    "origin_side": str(r.get("origin_side") or ""),
                    "origin_conf": round(float(r.get("origin_conf") or 0.0), 3),
                    "origin_ambiguous": bool(r.get("origin_ambiguous")),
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
                    with urllib.request.urlopen(f"{server.base_url}/api/glasses/{sid}?t={t_video:.3f}", timeout=15) as r:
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
        summary = {"seg": [float(start), float(end)], "video": video, "device": dev,
                   "auto_status_end": str(getattr(rec, "auto_status", "")), "auto_error": auto_err[-500:],
                   "n_frames": len(frames), "wall_s": round(time.monotonic() - wall0, 2)}
        Path(out_path).write_text(json.dumps({"summary": summary, "frames": frames}, ensure_ascii=False), encoding="utf-8")
        print(f"[child] {json.dumps(summary, ensure_ascii=False)}", flush=True)
        if len(frames) < 10 or auto_err:
            print(f"[child] HEALTH FAIL frames={len(frames)} err={auto_err[-300:]}", file=sys.stderr, flush=True)
            raise SystemExit(2)
    finally:
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass


# ------------------------------------------------------------------ analysis (pure, reuse R16)


def _import_r16():
    if str(R16_DIR) not in sys.path:
        sys.path.insert(0, str(R16_DIR))
    import owner_chain_eval as OC  # noqa
    return OC


def build_slot_timeline(pass_json: dict) -> dict:
    """seq -> timeline [(t, owner, owner_source, owner_conf, unknown)]，unknown=非(locked或conf>0且owner∈ZONES)。"""
    OC = _import_r16()
    tl = {}
    meta = {}
    for t, rows in pass_json["frames"]:
        for r in rows:
            seq = r["seq"]
            owner = r["owner"]
            unk = (owner not in OC.ZONES) or (r["owner_conf"] <= 0.0 and not r["owner_locked"])
            tl.setdefault(seq, []).append((float(t), owner, r["owner_source"], float(r["owner_conf"]), bool(unk)))
            if seq not in meta:
                meta[seq] = {"seq": seq, "tile": r["tile"], "first_box": [0, 0, 0, 0]}
    return tl, meta


def analyze(pass_paths: list[str]) -> dict:
    OC = _import_r16()
    passes = [json.loads(Path(p).read_text(encoding="utf-8")) for p in pass_paths]
    timelines = [build_slot_timeline(p)[0] for p in passes]
    per_pass = []
    for tl in timelines:
        settles, sources, oamb, gamb = [], [], [], []
        for seq, timeline in tl.items():
            s = OC.settle_info(sorted(timeline, key=lambda x: x[0]))
            settles.append(s)
            if s:
                sources.append(s["settle_source"])
            oamb.append(s is None)
            gamb.append(any(x[2] == "origin_ambiguous" for x in timeline))
        per_pass.append({"n_slots": len(tl), "metrics": OC.aggregate(settles, sources, oamb, gamb)})
    # 跨趟：按 seq 对齐（同一 worker 顺序，seq 可比；辅以 tile 校验）
    cross = cross_pass_owner(timelines)
    return {"n_passes": len(passes), "per_pass": per_pass, "cross_pass": cross}


def cross_pass_owner(timelines: list[dict]) -> dict:
    """同一 seq 槽位跨趟 settled_owner 一致率 + 落定后改写合并统计。"""
    OC = _import_r16()
    ref = timelines[0]
    match = tot = 0
    for seq, tl0 in ref.items():
        s0 = OC.settle_info(sorted(tl0, key=lambda x: x[0]))
        if not s0:
            continue
        owners = [s0["settled_owner"]]
        for other in timelines[1:]:
            if seq in other:
                s1 = OC.settle_info(sorted(other[seq], key=lambda x: x[0]))
                if s1:
                    owners.append(s1["settled_owner"])
        if len(owners) >= 2:
            tot += 1
            match += int(len(set(owners)) == 1)
    return {"compared_slots": tot, "cross_pass_consistency": round(match / tot, 4) if tot else None}


# ------------------------------------------------------------------ parent


def run_parent(n_passes: int, start: float, end: float, video: str, poll_gap: float, timeout_s: float) -> None:
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(SLOT_DIR.iterdir())
    if existing:
        raise RuntimeError(f"CPU slot not empty, refusing: {[p.name for p in existing]}")
    LOCK_PATH.write_text(f"{OWNER}\nstart={time.strftime('%Y-%m-%dT%H:%M:%S')}\npid={os.getpid()}\n", encoding="utf-8")
    pass_paths = []
    try:
        for i in range(n_passes):
            pp = HERE / f"pass_{i:02d}_owner.json"
            LOCK_PATH.write_text(f"{OWNER}\npass={i}/{n_passes}\nupdated={time.strftime('%Y-%m-%dT%H:%M:%S')}\npid={os.getpid()}\n", encoding="utf-8")
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--child",
                            "--out", str(pp), "--start", str(start), "--end", str(end),
                            "--video", video, "--poll-gap", str(poll_gap)],
                           cwd=str(ROOT), env=env, timeout=timeout_s, check=True)
            pass_paths.append(str(pp))
            print(f"pass {i} done -> {pp}", flush=True)
    finally:
        if LOCK_PATH.exists():
            if LOCK_PATH.read_text(encoding="utf-8", errors="ignore").startswith(OWNER):
                LOCK_PATH.unlink()
    result = analyze(pass_paths)
    (HERE / "owner_shadow_1x_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("=== RESULT ===", flush=True)
    print(json.dumps(result, ensure_ascii=False, indent=1), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="DD R17 真机归属影子终审")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out", default="")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--end", type=float, default=100.0)
    ap.add_argument("--video", default="麻将素材1.mp4")
    ap.add_argument("--poll-gap", type=float, default=0.38)
    ap.add_argument("--timeout", type=float, default=420.0)
    a = ap.parse_args()
    if a.child:
        run_child(a.out, a.start, a.end, a.video, a.poll_gap)
    else:
        run_parent(a.passes, a.start, a.end, a.video, a.poll_gap, a.timeout)


if __name__ == "__main__":
    main()
