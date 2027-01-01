# -*- coding: utf-8 -*-
"""DD 主线 r22 接线后真机 1x 验收：hand 出牌锚归属解耦（方案①）两趟 ABBA。

背景：接线后 live_server 恒喂 hand_discard 给 TableMemory（归属常开），MAHJONG_HAND_LABEL_HINT
      门控牌名写入。本脚本在真机视频上跑两趟 ABBA（A=默认不剧透、B=牌名可写），按设计稿 v5 §4
      五条口径验收：hand 锚槽率 ≥15%、跨趟一致率 ≥0.80、owner_locked 可复现、无剧透、身份层不回退。

红线（硬性）：
- 独占 outputs/pkg_live/_cpu_slot/MAIN.lock（启动前槽目录必须为空，结束只删自己的锁）；
- 独立子进程，临时 learning_dir/games_dir（严禁写 data/learning/corrections.db）；
- 会话 ownership 显式开：MAHJONG_USER_TIER=intermediate + MAHJONG_OWNER_ENABLED=1；
- 绝不读取 cache_dyn_280_320.pkl；280-320s 留出段禁调参；
- 不改仓库任何源文件（只写本脚本所在 outputs 目录）。

用法（父进程，持锁）：
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1380/DD1390/owner_1x_abba.py \
      --seq A,B,B,A --tag dd1390_owner_abba --start 60 --end 100 --video 麻将素材1.mp4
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
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]   # .../outputs/handoff_1380/DD1390 → mahjong_ai_v1
HERE = Path(__file__).resolve().parent
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "MAIN.lock"


def run_child(mode: str, out_path: str, start: float, end: float) -> None:
    """单趟子进程：建真实会话（ownership 开）、采集归属/身份观测、落盘 JSON。"""
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))
    sys.path.insert(0, str(HERE))

    import collections
    import dead_ledger_eval_lib as L
    from mahjong import live_server as LS
    from mahjong.live_server import LiveServer

    # 旁路采集 TableMemory 归属状态（只读，不改任何判定）
    owner_snapshots: list[dict] = []
    tm_cls = LS.TableMemory
    orig_mem_update = tm_cls.update

    def wrapped_mem_update(self, t, rows, **kw):
        out = orig_mem_update(self, t, rows, **kw)
        try:
            trs = list(getattr(self, "_tracks", {}).values()) + list(getattr(self, "_gone", []) or [])
            owner_snapshots.append({
                "t": round(float(t), 3),
                "n_tracks": len(trs),
                "owner_locked": sum(1 for x in trs if getattr(x, "owner_locked", False)),
                "owner_unlocked": sum(1 for x in trs if x.decided and not getattr(x, "owner_locked", False)),
                "hand_anchored": sum(1 for x in trs if str(getattr(x, "zone_source", "") or "") == "hand"),
                "labels": [(x.track_id, str(getattr(x, "label", "") or ""), str(getattr(x, "label_source", "") or ""))
                           for x in trs if getattr(x, "label_source", "") == "hand"],
                "zones": [(x.track_id, str(getattr(x, "zone", "") or ""), str(getattr(x, "zone_source", "") or ""),
                           bool(getattr(x, "zone_uncertain", False)))
                          for x in trs if x.decided],
            })
        except Exception:
            pass
        return out

    tm_cls.update = wrapped_mem_update

    tmp_root = tempfile.mkdtemp(prefix=f"mj_owner_1x_{mode}_")
    server = None
    samples: list[dict] = []
    raw_by_res_t: dict[float, tuple[float, list[dict]]] = {}
    raw_lags: list[float] = []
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
        # 显式确认会话 ownership=开（GEMMA 第二道闸：否则整条归属链不跑、修复不可测）
        cfg_v = LS._record_runtime_config(rec)
        owner_allowed = bool(cfg_v.owner_toggle_allowed())
        owner_on = bool(getattr(rec, "owner_enabled", False))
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

        # 归属口径（v5 §4）
        decided = [s for s in owner_snapshots if s["zones"]]
        # 槽率：hand 锚槽 / 已判定槽（按 track_id 去重后，出现 zone_source=hand 的轨迹数）
        track_zones: dict[int, list] = defaultdict(list)
        for s in owner_snapshots:
            for tid, zone, zsrc, unc in s["zones"]:
                track_zones[tid].append((s["t"], zone, zsrc, unc))
        hand_anchor_tids = {tid for tid, rows in track_zones.items()
                            if any(zsrc == "hand" for _, _, zsrc, _ in rows)}
        decided_tids = {tid for tid, rows in track_zones.items() if any(not unc for _, _, _, unc in rows)}
        n_slots = len(decided_tids)
        hand_anchor_slot_rate = round(len(hand_anchor_tids) / n_slots, 4) if n_slots else None
        owner_locked_tids = {tid for tid, rows in track_zones.items()
                             if any(s["owner_locked"] for s in owner_snapshots
                                    if any(t == tid for t, _, _, _ in rows))}

        summary = {
            "mode": mode,
            "auto_status_end": str(getattr(rec, "auto_status", "") or ""),
            "auto_error_end": str(getattr(rec, "auto_error", "") or "")[-600:],
            "owner_toggle_allowed": owner_allowed,
            "owner_enabled": owner_on,
            "label_hint_env": os.environ.get("MAHJONG_HAND_LABEL_HINT", "(unset)"),
            "user_tier_env": os.environ.get("MAHJONG_USER_TIER", "(unset)"),
            "status_after_warm": status0,
            "wall_s": round(wall_spent, 2),
            "n_raw_frames": len(pairs_in),
            "lag_mean": round(sum(raw_lags) / max(1, len(raw_lags)), 3),
            "P": round(s_off["precision"], 4), "R": round(s_off["recall"], 4),
            "Top1": round(s_off["top1"], 4), "pos_R": round(s_off["pos_recall"], 4),
            "churn": s_off["churn"],
            # 归属口径（v5 §4）
            "owner_decided_tids": n_slots,
            "owner_hand_anchor_tids": len(hand_anchor_tids),
            "hand_anchor_slot_rate": hand_anchor_slot_rate,
            "owner_locked_tids": len(owner_locked_tids),
            "owner_locked_rate": round(len(owner_locked_tids) / n_slots, 4) if n_slots else None,
            "hand_label_writes": sum(len(s["labels"]) for s in owner_snapshots),
            "hand_label_spoil_sample": [s["labels"] for s in owner_snapshots if s["labels"]][:3],
        }
        Path(out_path).write_text(json.dumps({"summary": summary, "owner_snapshots": owner_snapshots[-2000:],
                                              "frames": [[round(float(t), 4), rows] for t, rows in pairs_in]},
                                             ensure_ascii=False), encoding="utf-8")
        print(f"[child {mode}] {json.dumps(summary, ensure_ascii=False)}", flush=True)
        if len(pairs_in) < 10:
            raise RuntimeError(f"Pass {mode} unhealthy: n_raw_frames={len(pairs_in)}")
    finally:
        tm_cls.update = orig_mem_update
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass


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


def run_parent(seq: list[str], tag: str, start: float, end: float, video: str) -> None:
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(SLOT_DIR.iterdir())
    if existing:
        raise RuntimeError(f"CPU slot dir not empty, refusing to start: {[p.name for p in existing]}")
    LOCK_PATH.write_text(
        f"owner_1x_abba\ntag={tag}\nstart={time.strftime('%Y-%m-%dT%H:%M:%S')}\npid={os.getpid()}\n",
        encoding="utf-8",
    )
    out_dir = HERE / f"owner_abba_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["MAHJONG_AB_VIDEO"] = video
        env["MAHJONG_USER_TIER"] = "intermediate"   # 档位硬顶放行（INTERMEDIATE 开放 ownership）
        env["MAHJONG_OWNER_ENABLED"] = "1"          # 会话 ownership 显式开（第二道闸）
        # A 臂默认：MAHJONG_HAND_LABEL_HINT=0（不设即默认 0，牌名不剧透）
        # B 臂：MAHJONG_HAND_LABEL_HINT=1（牌名可写，对照）
        passes = {}
        for idx, mode in enumerate(seq):
            ppath = out_dir / f"pass_{idx:02d}_{mode}.json"
            LOCK_PATH.write_text(
                f"owner_1x_abba\npass={idx}/{len(seq)} mode={mode}\nupdated={time.strftime('%Y-%m-%dT%H:%M:%S')}\npid={os.getpid()}\n",
                encoding="utf-8",
            )
            e2 = dict(env)
            e2["MAHJONG_HAND_LABEL_HINT"] = "1" if mode == "B" else "0"
            t0 = time.time()
            subprocess.run(
                [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--child",
                 "--mode", mode, "--out", str(ppath), "--start", str(start), "--end", str(end)],
                cwd=str(ROOT), env=e2, timeout=420, check=True,
            )
            data = json.loads(ppath.read_text(encoding="utf-8"))
            passes.setdefault(mode, []).append(data)
            print(f"Pass {idx} ({mode}) done in {time.time()-t0:.1f}s wall.", flush=True)

        # 跨趟一致率（v5 §4-2）：同 mode 两趟的 owner 判定逐槽对比（owner_locked/zone 一致比例）
        result = {"tag": tag, "seq": seq, "seg": [start, end], "pass_summaries": {},
                  "cross_trip_consistency": {}, "no_spoil": {}, "identity_vs_baseline": {}}
        for m, plist in passes.items():
            result["pass_summaries"][m] = [p["summary"] for p in plist]
            if len(plist) >= 2:
                result["cross_trip_consistency"][m] = _cross_trip(plist[0], plist[1])
        # 无剧透：A 臂默认 label_hint=0，hand_label_writes 应为 0
        a_passes = passes.get("A", [])
        result["no_spoil"] = {
            "A_hand_label_writes": sum(p["summary"]["hand_label_writes"] for p in a_passes),
            "A_hand_label_spoil_sample": [s for p in a_passes for s in p["summary"].get("hand_label_spoil_sample", [])][:3],
        }
        out_json = HERE / f"owner_abba_{tag}_summary.json"
        out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("=== SUMMARY ===", flush=True)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    finally:
        if LOCK_PATH.exists():
            txt = LOCK_PATH.read_text(encoding="utf-8", errors="ignore")
            if txt.startswith("owner_1x_abba"):
                LOCK_PATH.unlink()


def _cross_trip(a: dict, b: dict) -> dict:
    """两趟 owner 判定逐槽一致性：对两条快照序列共同时刻的 track zone 判定对比。"""
    def _map(p):
        m = {}
        for s in p.get("owner_snapshots") or []:
            for tid, zone, zsrc, unc in s.get("zones") or []:
                m.setdefault(tid, []).append((s["t"], zone, zsrc, unc))
        return m
    ma, mb = _map(a), _map(b)
    common = set(ma) & set(mb)
    if not common:
        return {"n_common_tids": 0, "consistency": None}
    same = 0
    for tid in common:
        za = [z for _, z, _, _ in ma[tid] if z]
        zb = [z for _, z, _, _ in mb[tid] if z]
        if za and zb and (za[-1] == zb[-1]):
            same += 1
    return {"n_common_tids": len(common), "consistency": round(same / len(common), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--mode", default="A")
    ap.add_argument("--out", default="")
    ap.add_argument("--seq", default="A,B,B,A")
    ap.add_argument("--tag", default="dd1390_owner_abba")
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--end", type=float, default=100.0)
    ap.add_argument("--video", default="麻将素材1.mp4")
    args = ap.parse_args()
    if args.child:
        run_child(args.mode, args.out, args.start, args.end)
    else:
        seq = [x.strip() for x in args.seq.split(",") if x.strip()]
        run_parent(seq, args.tag, args.start, args.end, args.video)


if __name__ == "__main__":
    main()
