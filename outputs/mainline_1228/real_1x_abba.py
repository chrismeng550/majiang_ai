# -*- coding: utf-8 -*-
"""阶段 A：真实 LiveServer + 1x 墙钟轮询 ABBA（A=当前生产严格锁名 v1，B=v2 先认熟再冻名）。

每个 pass 在独立子进程里跑（跑完即退出，确保 worker 线程与学习库不跨 pass 残留）。
指标：官方 L.eval_frames 的 P/R/Top1（60–100s，覆盖 39 个 GT 快照）+ 稳定性 + 1x 吞吐/延迟。
"""
from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "outputs" / "pkg_live"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

START, END = 60.0, 100.0
POLL_GAP = 0.38
OUT_JSON = HERE / "real_1x_abba_results.json"


def run_pass(out_path: str) -> None:
    import dead_ledger_eval_lib as L
    from mahjong.live_server import LiveServer

    tmp_root = tempfile.mkdtemp(prefix="mj_abba_")
    server = LiveServer(
        "127.0.0.1", 0,
        uploads_dir=str(ROOT / "data" / "uploads"),
        games_dir=str(Path(tmp_root) / "games"),
        learning_dir=str(Path(tmp_root) / "learning"),
    )
    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name=os.environ.get("MAHJONG_AB_VIDEO", "麻将素材1.mp4"),
            start=START, end=END, auto_enabled=True,
        )
        rec = server.get_session(sid)
        tw = time.monotonic()
        while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic() - tw < 90:
            time.sleep(0.5)
        status0 = rec.auto_status

        samples = []
        raw_by_res_t = {}     # 按真实识别帧 res_t 去重后的生产原始 table_history
        raw_lags = []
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
                    continue
                ord_rows = list(((v.get("rivers") or {}).get("未归属") or {}).get("ordered") or [])
                samples.append({
                    "t": t_video,
                    "ordered": [(r.get("track_id"), str(r.get("tile"))) for r in ord_rows],
                })
                with rec.auto_lock:
                    ar = dict(rec.auto_result or {})
                rt = ar.get("t")
                if rt is not None and ar.get("table_history") is not None:
                    rt = float(rt)
                    raw_by_res_t[round(rt, 4)] = (rt, [dict(x) for x in ar["table_history"]])
                    raw_lags.append(t_video - rt)
            time.sleep(0.02)
        wall_spent = time.monotonic() - wall0

        valid = [s for s in samples if "ordered" in s]
        # 按实际返回的 auto 帧时间对齐真值（过滤掉非当前帧的陈旧结果更诚实；同时给 wall t 口径对照）
        tid_tiles: dict = {}
        order_viol = over4 = max_same = banner_new = 0
        ever_keys, prev_ids, first_done = set(), None, False
        for s in valid:
            ids = [k for k, _ in s["ordered"]]
            for tid, tname in s["ordered"]:
                tid_tiles.setdefault(tid, set()).add(tname)
            cnt = collections.Counter(tname for _, tname in s["ordered"])
            mc = max(cnt.values()) if cnt else 0
            max_same = max(max_same, mc)
            if mc > 4:
                over4 += 1
            cur_set = set(ids)
            if prev_ids is not None:
                if [x for x in prev_ids if x in cur_set] != [x for x in ids if x in set(prev_ids)]:
                    order_viol += 1
            prev_ids = ids
            cur = {f"t{k}" for k in ids}
            if not first_done:
                ever_keys = set(cur)
                first_done = True
            else:
                add = cur - ever_keys
                banner_new += len(add)
                ever_keys |= cur
        flips = sum(1 for st in tid_tiles.values() if len(st) > 1)

        pairs_res = sorted(raw_by_res_t.values(), key=lambda x: x[0])
        # 去掉明显不在窗口内处理的帧（比如刚预热时的起始帧），保留 60–100s 内实际算到的帧
        pairs_res_in = [(t, rows) for t, rows in pairs_res if START - 0.5 <= t <= END + 1.0]
        r_wall = L.eval_frames(pairs_res_in, (START, END))
        r_auto = None
        stales = raw_lags
        summary = {
            "status_after_warm": status0,
            "n_raw_frames": len(pairs_res_in),
            "res_t_range": [round(pairs_res_in[0][0], 2), round(pairs_res_in[-1][0], 2)] if pairs_res_in else None,
            "wall_s": round(wall_spent, 2),
            "n_polls": len(valid),
            "polls_per_s": round(len(valid) / max(0.1, wall_spent), 3),
            "wall_P": r_wall["precision"], "wall_R": r_wall["recall"], "wall_Top1": r_wall["top1"],
            "wall_pos_R": r_wall["pos_recall"], "wall_correct": r_wall["correct"],
            "wall_pred_rows": r_wall["pred_rows"], "wall_gt_rows": r_wall["gt_rows"],
            "wall_snaps": r_wall["snap_times"],
            "auto_t_P": r_auto["precision"] if r_auto else None,
            "auto_t_R": r_auto["recall"] if r_auto else None,
            "auto_t_Top1": r_auto["top1"] if r_auto else None,
            "auto_t_snaps": r_auto["snap_times"] if r_auto else None,
            "churn": [r_wall["churn"]["removed_events"], r_wall["churn"]["renamed_at_pos_events"],
                      r_wall["churn"]["order_inversions"]],
            "river_label_flip_tids": flips, "order_violation_polls": order_viol,
            "over4_frames": over4, "max_same_tile": max_same,
            "banner_new": banner_new, "everSeen_banner_new_items_total": banner_new,
            "river_unique_slots": len(tid_tiles),
            "river_len_mean": round(sum(len(s["ordered"]) for s in valid) / max(1, len(valid)), 2),
            "stale_s_mean": round(sum(stales) / len(stales), 3) if stales else None,
            "lag_req_minus_res_mean": round(sum(raw_lags) / len(raw_lags), 2) if raw_lags else None,
            "final_river": sorted(str(x.get("tile")) for x in pairs_res_in[-1][1]) if pairs_res_in else [],
            "v2flag": os.environ.get("MAHJONG_STRICT_LOCK_V2"),
        }
    finally:
        with __import__("contextlib").suppress(Exception):
            server.stop()
    Path(out_path).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    # 阶段 1：主进程串行拉起 4 个子进程（ABBA），每个子进程跑完退出
    seq = [("A1", "0"), ("B1", "1"), ("B2", "1"), ("A2", "0")]
    results = {}
    for tag, flag in seq:
        p = HERE / f"abba_{tag}.json"
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        if flag == "1":
            env["MAHJONG_STRICT_LOCK_V2"] = "1"
        else:
            env.pop("MAHJONG_STRICT_LOCK_V2", None)
        t0 = time.time()
        subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--one", str(p)],
                       cwd=str(ROOT), env=env, timeout=360, check=True)
        r = json.loads(p.read_text(encoding="utf-8"))
        r["label"] = tag
        results[tag] = r
        OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{tag} flag={flag}] {json.dumps({k: r.get(k) for k in ('wall_P', 'wall_R', 'wall_Top1', 'wall_pos_R', 'wall_correct', 'wall_pred_rows', 'wall_gt_rows', 'wall_snaps', 'n_raw_frames', 'res_t_range', 'lag_req_minus_res_mean', 'churn', 'river_label_flip_tids', 'order_violation_polls', 'over4_frames', 'banner_new', 'final_river')}, ensure_ascii=False)} (用时{round(time.time()-t0,1)}s)", flush=True)

    # 汇总 A vs B（各两次均值）
    a = [results["A1"], results["A2"]]
    b = [results["B1"], results["B2"]]
    for k in ("wall_P", "wall_R", "wall_Top1", "river_label_flip_tids", "order_violation_polls", "banner_new", "polls_per_s"):
        am = round(sum(x[k] for x in a) / len(a), 4)
        bm = round(sum(x[k] for x in b) / len(b), 4)
        print(f"A均值={am}  B均值={bm}  B-A={round(bm-am,4)}  ({k})", flush=True)


if __name__ == "__main__":
    if "--one" in sys.argv:
        run_pass(sys.argv[sys.argv.index("--one") + 1])
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    main()
