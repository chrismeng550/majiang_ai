# -*- coding: utf-8 -*-
"""真实 LiveServer + GPU 1x 模拟浏览器播放验收（临时空 learning_dir，不碰用户库）。

完全模拟 glasses_js.py 的前端轮询：视频时钟按真实墙钟 1x 前进，每 ~0.38s 请求
`/api/glasses/<sid>?t=<视频当前时刻>`（后端同时把 record.target_t 设为该时刻）。
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mahjong.live_server import LiveServer


def run_window(start: float, end: float) -> dict:
    tmp_dir = tempfile.mkdtemp(prefix="mj_http_verify_")
    server = LiveServer(
        "127.0.0.1", 0,
        uploads_dir=str(ROOT / "data" / "uploads"),
        games_dir=str(Path(tmp_dir) / "games"),
        learning_dir=str(Path(tmp_dir) / "learning"),
    )
    samples = []
    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="麻将素材1.mp4",
            start=start, end=end, auto_enabled=True,
        )
        # 等模型预热到 running（最多 60s）
        rec = server.get_session(sid)
        t_warm = time.monotonic()
        while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic() - t_warm < 60:
            time.sleep(0.5)
        # 先让 worker 预热到 start 附近画面，模拟用户点播放前页面已加载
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
                    with urllib.request.urlopen(url, timeout=10) as r:
                        v = json.loads(r.read().decode("utf-8"))
                except Exception as exc:
                    samples.append({"t": t_video, "error": str(exc)})
                    time.sleep(0.05)
                    continue
                ord_rows = list(((v.get("rivers") or {}).get("未归属") or {}).get("ordered") or [])
                tt = list(v.get("table_tiles") or [])
                samples.append({
                    "t": round(t_video, 3),
                    "status": v.get("auto_status") or (v.get("rivers") and "ok"),
                    "stale_s": v.get("stale_s") if "stale_s" in v else (v.get("auto") or {}).get("stale_s"),
                    "has_auto": bool(tt or ord_rows or v.get("own_hand")),
                    "ordered": [(r.get("track_id"), str(r.get("tile"))) for r in ord_rows],
                    "ordered_boxes": {r.get("track_id"): r.get("box") for r in ord_rows},
                    "table_tiles": [(r.get("track_id"), str(r.get("tile"))) for r in tt if not r.get("meld") and not r.get("predeal")],
                })
            time.sleep(0.02)
    finally:
        server.stop()

    valid = [s for s in samples if "ordered" in s]
    # 指标1：河流每 track_id 改名次数、相对顺序违规
    tid_tiles: dict = {}
    river_label_flips = 0
    order_viol = 0
    prev_ids = None
    over4_frames = 0
    max_same_tile = 0
    lens = []
    new_slot_events = 0
    seen_ever = set()
    for s in valid:
        ids = [k for k, _ in s["ordered"]]
        for tid, tname in s["ordered"]:
            tid_tiles.setdefault(tid, set()).add(tname)
        cnt = Counter(tname for _, tname in s["ordered"])
        mc = max(cnt.values()) if cnt else 0
        max_same_tile = max(max_same_tile, mc)
        if mc > 4:
            over4_frames += 1
        lens.append(len(ids))
        cur_set = set(ids)
        for tid in cur_set:
            if tid not in seen_ever:
                seen_ever.add(tid)
        if prev_ids is not None:
            cprev = [x for x in prev_ids if x in cur_set]
            ccur = [x for x in ids if x in set(prev_ids)]
            if cprev != ccur:
                order_viol += 1
        prev_ids = ids
    river_label_flips = sum(1 for tid, st in tid_tiles.items() if len(st) > 1)

    # 指标2：桌面叠加框 table_tiles 每条轨迹改名次数（追踪“每次重认”）
    tt_tiles: dict = {}
    for s in valid:
        for tid, tname in s["table_tiles"]:
            tt_tiles.setdefault(tid, set()).add(tname)
    tt_flipped_tids = sum(1 for st in tt_tiles.values() if len(st) > 1)
    tt_total_tids = len(tt_tiles)

    # 首见 river 牌的节奏（真新增播报次数 = everSeen 口径）
    ever_keys = set()
    first_render_done = False
    banner_new = 0
    for s in valid:
        cur = {f"t{k}" for k, _ in s["ordered"]}
        if not first_render_done:
            ever_keys |= cur
            first_render_done = True
            continue
        add = cur - ever_keys
        if add:
            banner_new += len(add)
            ever_keys |= cur

    final_river = valid[-1]["ordered"] if valid else []
    return {
        "window": [start, end],
        "n_polls": len(valid),
        "has_auto_polls": sum(1 for s in valid if s["has_auto"]),
        "river_unique_slots": len(tid_tiles),
        "river_label_flip_tids": river_label_flips,
        "order_violation_polls": order_viol,
        "over4_frames": over4_frames,
        "max_same_tile": max_same_tile,
        "river_len_mean": round(sum(lens) / max(1, len(lens)), 1),
        "river_len_max": max(lens) if lens else 0,
        "everSeen_banner_new_items_total": banner_new,
        "table_tracks_total": tt_total_tids,
        "table_tracks_label_changed_tids": tt_flipped_tids,
        "final_river_tiles": [t for _, t in final_river],
        "learning_dir_tmp": tmp_dir,
    }


if __name__ == "__main__":
    out = {}
    for name, (a, b) in [("bare_bowl_40_70s", (40.0, 70.0)), ("2_10_window_110_145s", (110.0, 145.0))]:
        r = run_window(a, b)
        out[name] = r
        print(name, json.dumps(r, ensure_ascii=False), flush=True)
    Path("outputs/proposal_eval_1227/verify_real_http_1x.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
