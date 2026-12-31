# -*- coding: utf-8 -*-
"""GEMMA 1610 轮——真机内部账本 R2/副露审计（视频段影子 × 2 趟，纯只读）。

复用 outputs/handoff_1360/DD/owner_shadow_1x.py 的子进程/锁/健康门框架，dump 的不是
history_rows 视图（claimed/meld 被视图排除，R2 在真机至今没审过），而是 TableMemory
内部账本：
  - mem.melds 全字典（player/action/tile/from_player/from_tile/from_track_id/uncertain/source）
  - claimed 轨迹（claimed_by/claimed/seq/tile/zone_before/zone_source/first_t/track_id）
  - 漏网轨迹（confirmed=False 非 predeal；tentative_dropped 同口径，1600 轮新计数真机首测）
口径铁律：跨趟对齐一律（牌名, 首次出现时刻 ±2s），严禁 seq 口径（1500 轮教训）。
红线：独占 _cpu_slot 锁跑完释放；tempfile 学习库；不写 corrections.db；禁读 280_320 缓存；
不跑真机眼镜（视频段影子可以）；禁 git 写。

用法（父进程）：
  python outputs/handoff_1610/GEMMA/realmachine_meld_audit.py --passes 2 --start 60 --end 160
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
LOCK_PATH = SLOT_DIR / "GEMMA_1610.lock"
OWNER = "gemma_1610_meld_audit"
assert "280_320" not in str(HERE), "HOLDOUT_FORBIDDEN"

TURN = ("我", "下家", "对家", "上家")


# ------------------------------------------------------------------ child（真机 1x 视频段影子）


def run_child(out_path: str, start: float, end: float, video: str, poll_gap: float) -> None:
    sys.path.insert(0, str(ROOT))
    import urllib.request
    from mahjong.live_server import LiveServer
    from mahjong.river_live_preset import cpu_river_preset_env

    os.environ["MAHJONG_USER_TIER"] = "intermediate"
    os.environ["MAHJONG_OWNER_ENABLED"] = "1"
    rel = {str(k): str(v) for k, v in cpu_river_preset_env().items()}
    rel["MAHJONG_RELEASE_DRIFTED_LOCK"] = "1"   # 对齐生产 cpu_river_fast_rel

    dev = {}
    try:
        import onnxruntime as ort
        dev["onnxruntime_providers"] = list(ort.get_available_providers())
    except Exception as exc:
        dev["providers_error"] = str(exc)

    tmp = tempfile.mkdtemp(prefix="mj_gemma1610_")
    server = None
    ledger_snaps: dict[float, dict] = {}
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

        def snapshot_ledger():
            mem = getattr(rec, "table_memory", None)
            if mem is None:
                return None
            with mem._lock:
                all_tr = list(mem._tracks.values()) + list(mem._gone)
                melds = [dict(m) for m in mem.melds]
                # claimed 弃牌轨迹（被吃/碰/明杠拿走）：保留"谁打的"证据字段
                claimed = [{
                    "track_id": int(tr.track_id), "seq": int(tr.seq),
                    "tile": str(tr.label or "?"),
                    "claimed_by": str(tr.claimed_by or ""),
                    "zone": str(tr.zone or ""), "zone_source": str(tr.zone_source or ""),
                    "zone_uncertain": bool(tr.zone_uncertain),
                    "owner_unknown": bool(tr.owner_unknown),
                    "first_t": round(float(tr.first_t), 3),
                    "meld_id": tr.meld_id,
                } for tr in all_tr if tr.claimed and tr.confirmed and tr.meld_id is None]
                # 漏网轨迹（一闪而过/上游过滤）：confirmed=False 非 predeal
                dropped = [{
                    "track_id": int(tr.track_id), "seq": int(tr.seq),
                    "tile": str(tr.label or ""), "first_t": round(float(tr.first_t), 3),
                    "hits": int(tr.hits), "state": str(tr.state),
                } for tr in all_tr if not tr.confirmed and not getattr(tr, "predeal", False)]
                # confirmed 槽位（牌名+first_t 口径，跨趟对齐键）
                slots = {}
                for tr in all_tr:
                    if tr.confirmed and not getattr(tr, "predeal", False):
                        s = int(tr.seq)
                        cur = slots.get(s)
                        if cur is None or tr.first_t < cur["first_t"]:
                            slots[s] = {"tile": str(tr.label or "?"),
                                        "first_t": round(float(tr.first_t), 3),
                                        "owner": str(tr.zone or ""),
                                        "owner_source": str(tr.zone_source or ""),
                                        "owner_unknown": bool(tr.owner_unknown)}
            return {
                "melds": melds, "claimed": claimed, "dropped": dropped, "slots": slots,
                "tentative_dropped": len(dropped),
            }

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
                    snap = snapshot_ledger()
                    if snap is not None:
                        ledger_snaps[round(float(rt), 4)] = snap
            time.sleep(0.02)

        # 账本只增不减（melds/claimed/漏网单调），取时间戳最末快照为终局账；
        # slots 用终局（_tracks+_gone 全量）。逐快照只留终局，减小落盘体积。
        final = ledger_snaps[max(ledger_snaps)] if ledger_snaps else {}
        auto_err = str(getattr(rec, "auto_error", "") or "")
        summary = {"seg": [float(start), float(end)], "video": video, "device": dev,
                   "auto_status_end": str(getattr(rec, "auto_status", "")),
                   "auto_error": auto_err[-500:], "n_ledger_snaps": len(ledger_snaps),
                   "wall_s": round(time.monotonic() - wall0, 2)}
        Path(out_path).write_text(json.dumps({"summary": summary, "ledger": final},
                                             ensure_ascii=False), encoding="utf-8")
        print(f"[child] {json.dumps(summary, ensure_ascii=False)}", flush=True)
        if auto_err or not final:
            print(f"[child] HEALTH FAIL snaps={len(ledger_snaps)} err={auto_err[-300:]}", file=sys.stderr, flush=True)
            raise SystemExit(2)
    finally:
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass


# ------------------------------------------------------------------ analysis（纯函数，牌名+时刻口径）


def load_ledger(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["ledger"]


def audit_melds(ledger: dict) -> dict:
    melds = ledger.get("melds") or []
    n = len(melds)
    return {
        "n_melds": n,
        "n_from_player_set": sum(1 for m in melds if m.get("from_player")),
        "n_from_tile_set": sum(1 for m in melds if m.get("from_tile")),
        "n_uncertain": sum(1 for m in melds if m.get("uncertain")),
        "action_dist": {a: sum(1 for m in melds if m.get("action") == a)
                        for a in ("chi", "peng", "ming_gang", "an_gang", "bu_gang")},
        "detail": [{k: m.get(k) for k in ("id", "t", "player", "action", "tile",
                                          "from_player", "from_tile", "uncertain", "source")}
                   for m in melds],
    }


def audit_claimed(ledger: dict) -> dict:
    claimed = ledger.get("claimed") or []
    n = len(claimed)
    with_by = [c for c in claimed if c.get("claimed_by")]
    with_owner = [c for c in claimed if c.get("zone") in TURN]
    return {
        "n_claimed_discards": n,
        "n_with_claimed_by": len(with_by),
        "n_with_owner": len(with_owner),
        "keep_rate": round(len(with_by) / n, 4) if n else None,     # R2 吸收保账率
        "detail": claimed,
    }


def audit_dropped(ledger: dict) -> dict:
    dropped = ledger.get("dropped") or []
    return {
        "tentative_dropped": len(dropped),
        "n_with_label": sum(1 for d in dropped if d.get("tile")),
        "detail": dropped[:40],
    }


def cross_pass_by_tile_time(pass_a: dict, pass_b: dict, tol: float = 2.0) -> dict:
    """跨趟对齐（牌名, 首现时刻 ±2s）——严禁 seq 口径（1500 轮教训）。"""
    def keyed(ledger):
        out = {}
        for s, v in (ledger.get("slots") or {}).items():
            key = (v.get("tile"), round(float(v.get("first_t") or 0) / tol) * tol)
            cur = out.get(key)
            if cur is None or v.get("first_t", 0) < cur.get("first_t", 9e9):
                out[key] = v
        return out
    a, b = keyed(pass_a), keyed(pass_b)
    common = set(a) & set(b)
    owner_agree = sum(1 for k in common if a[k].get("owner") == b[k].get("owner")
                      and a[k].get("owner") in TURN)
    melds_a = {(m.get("action"), m.get("tile")) for m in (pass_a.get("melds") or [])}
    melds_b = {(m.get("action"), m.get("tile")) for m in (pass_b.get("melds") or [])}
    return {
        "align_key": "(tile, first_t±2s) 严禁 seq",
        "slots_a": len(a), "slots_b": len(b), "common_slots": len(common),
        "owner_cross_agree": round(owner_agree / len(common), 4) if common else None,
        "melds_a": sorted(melds_a), "melds_b": sorted(melds_b),
        "melds_common": sorted(melds_a & melds_b),
    }


def run_parent(n_passes: int, start: float, end: float, video: str, poll_gap: float, timeout_s: float) -> None:
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    existing = [p for p in SLOT_DIR.iterdir() if p.is_file()]
    if existing:
        raise RuntimeError(f"CPU slot not empty, refusing: {[p.name for p in existing]}")
    LOCK_PATH.write_text(f"{OWNER}\nstart={time.strftime('%Y-%m-%dT%H:%M:%S')}\npid={os.getpid()}\n", encoding="utf-8")
    pass_paths = []
    try:
        for i in range(n_passes):
            pp = HERE / f"ledger_pass_{i:02d}.json"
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
    ledgers = [load_ledger(p) for p in pass_paths]
    result = {
        "passes": [audit_melds(l) for l in ledgers],
        "claimed": [audit_claimed(l) for l in ledgers],
        "dropped": [audit_dropped(l) for l in ledgers],
        "cross_pass": cross_pass_by_tile_time(ledgers[0], ledgers[1]) if len(ledgers) >= 2 else None,
        "offline_baseline": {
            "cache_dyn_40_100_s3": {"absorbed": 3, "melds": 1, "from_player_empty": 0, "tentative_dropped": 2},
            "cache_dyn_40_100": {"absorbed": 11, "melds": 3, "from_player_empty": 2, "tentative_dropped": 3},
            "note": "1510 落盘数字；离线为 60-100s 好段，真机 60-160s 更长",
        },
    }
    out = HERE / "realmachine_meld_audit.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("=== RESULT ===", flush=True)
    print(json.dumps(result, ensure_ascii=False, indent=1), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="GEMMA 1610 真机内部账本 R2/副露审计")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out", default="")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--end", type=float, default=160.0)
    ap.add_argument("--video", default="麻将素材1.mp4")
    ap.add_argument("--poll-gap", type=float, default=0.38)
    ap.add_argument("--timeout", type=float, default=900.0)
    a = ap.parse_args()
    if a.child:
        run_child(a.out, a.start, a.end, a.video, a.poll_gap)
    else:
        run_parent(a.passes, a.start, a.end, a.video, a.poll_gap, a.timeout)


if __name__ == "__main__":
    main()
