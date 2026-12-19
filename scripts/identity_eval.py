# -*- coding: utf-8 -*-
"""真实视频评测：牌桌移动/遮挡/身份追踪专项（物理轨迹层 + 牌局事件层）。

用法（项目根目录，模型在 models/ 下）：
    python scripts/identity_eval.py --segments 52:63,90:100,300:312 --out report.json

指标（不依赖人工标签的部分只报告稳定性/占比，不宣称准确率）：
- label_changes：同一 track_id 在连续帧里显示牌名发生变化的次数（锁定后改判/跳标签）；
- new_tracks：出现过的不同 track_id 数；
- owner_unknown_ratio：已确认桌面牌中 owner_unknown 的占比；
- events / duplicate_events：保存的牌局事件数 / 同一时刻 1 秒内出现多条事件的组数；
- per_frame_s：从请求目标时间到拿到该时刻新鲜结果的耗时（含轮询间隔，前后对比用同一口径）。
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong import learning  # noqa: E402
from mahjong.live_server import LiveServer  # noqa: E402


def _get(base: str, sid: str, t: float) -> dict:
    with urllib.request.urlopen(f"{base}/api/glasses/{sid}?t={t:.3f}", timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def _parse_segments(text: str) -> list[tuple[float, float]]:
    out = []
    for part in text.split(","):
        a, b = part.split(":")
        out.append((float(a), float(b)))
    return out


def run_segment(server: LiveServer, video: str, ldir: Path, start: float, end: float) -> dict:
    base = server.base_url
    sid = server.create_glasses_session(
        "hainan_mahjong", video_name=Path(video).name, start=start, end=end, auto_enabled=True,
    )
    rec = server.get_session(sid)
    # 等模型预热
    for _ in range(80):
        v = _get(base, sid, start)
        if v.get("recognition", {}).get("status") == "running":
            break
        time.sleep(0.5)
    status = v.get("recognition", {}).get("status")

    frames = []
    t_list = list(range(int(start), int(end) + 1))
    for t in t_list:
        t0 = time.time()
        got = None
        for _ in range(60):
            v = _get(base, sid, float(t))
            recog = v.get("recognition", {})
            if recog.get("auto") and recog.get("auto_t") is not None and abs(float(recog["auto_t"]) - t) <= 1.2:
                got = v
                break
            time.sleep(0.35)
        dt = time.time() - t0
        if got is None:
            continue
        rows = [r for r in (got.get("table_tiles") or []) if not r.get("tentative")]
        frames.append({
            "t": t,
            "latency_s": round(dt, 2),
            "own_hand": len(got.get("own_hand") or []),
            "rows": rows,
            "pending": len(got.get("pending") or []),
            "turn": got.get("turn") or {},
        })

    # 同一 track_id 跨帧的牌名变化
    last_label: dict = {}
    label_changes = 0
    confirmed_changes = 0
    seen_ids: set = set()
    owner_sources: Counter = Counter()
    unknown = total_conf = 0
    for fr in frames:
        for r in fr["rows"]:
            tid = r.get("track_id")
            tile = str(r.get("tile") or "?")
            if tid is None:
                continue
            seen_ids.add(tid)
            prev = last_label.get(tid)
            if prev is not None and prev != tile and tile != "?":
                label_changes += 1
                if r.get("locked") and r.get("confirmed"):
                    confirmed_changes += 1
            if tile != "?":
                last_label[tid] = tile
            if r.get("confirmed"):
                total_conf += 1
                unknown_flag = r.get("owner_unknown")
                if unknown_flag is None:
                    unknown_flag = r.get("zone_uncertain")   # 旧版本没有 owner_unknown 字段，用等价口径
                if unknown_flag:
                    unknown += 1
                owner_sources[str(r.get("zone_source") or "")] += 1

    events = learning.list_recognition_events(video, t_min=start - 0.5, t_max=end + 0.5, learning_dir=ldir)
    events.sort(key=lambda e: float(e.get("t") or 0.0))

    def _same_spot(ea, eb) -> bool:
        ba, bb = ea.get("box"), eb.get("box")
        if ba and bb and len(ba) >= 4 and len(bb) >= 4:
            acx, acy = (ba[0] + ba[2]) / 2.0, (ba[1] + ba[3]) / 2.0
            bcx, bcy = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
            w = max(1.0, max(ba[2] - ba[0], bb[2] - bb[0]))
            h = max(1.0, max(ba[3] - ba[1], bb[3] - bb[1]))
            return max(abs(acx - bcx) / w, abs(acy - bcy) / h) <= 0.30
        return str(ea.get("tile")) == str(eb.get("tile"))

    # 同一位置/同一张牌在 1 秒内被记了多条 = 重复事件（同一张物理牌被写成两条）
    dup_events = 0
    for a, ea in enumerate(events):
        for eb in events[a + 1:]:
            if float(eb["t"]) - float(ea["t"]) > 1.0:
                break
            if _same_spot(ea, eb):
                dup_events += 1
    dup_groups = dup_events

    lat = [f["latency_s"] for f in frames] or [0.0]
    return {
        "segment": f"{start:g}-{end:g}",
        "status": status,
        "frames": len(frames),
        "own_hand_avg": round(sum(f["own_hand"] for f in frames) / max(1, len(frames)), 2),
        "table_rows_avg": round(sum(len(f["rows"]) for f in frames) / max(1, len(frames)), 2),
        "new_tracks": len(seen_ids),
        "label_changes": label_changes,
        "confirmed_label_changes": confirmed_changes,
        "owner_unknown_ratio": round(unknown / max(1, total_conf), 3),
        "owner_sources": dict(owner_sources),
        "pending_avg": round(sum(f["pending"] for f in frames) / max(1, len(frames)), 2),
        "collision_max": max([int((f["turn"] or {}).get("collision") or 0) for f in frames] or [0]),
        "pending_association_max": max(
            [int((f["turn"] or {}).get("pending_association") or 0) for f in frames] or [0]
        ),
        "moving_max": max([int((f["turn"] or {}).get("moving") or 0) for f in frames] or [0]),
        "transfers": sum(len((f["turn"] or {}).get("transfers") or []) for f in frames[:1]),
        "events_saved": len(events),
        "events_unknown_player": sum(1 for e in events if str(e.get("player") or "?") == "?"),
        "duplicate_event_groups": dup_groups,
        "events_sample": [(round(float(e["t"]), 1), e["tile"], e["player"], e["source"]) for e in events[:12]],
        "latency_avg_s": round(sum(lat) / len(lat), 2),
        "latency_max_s": round(max(lat), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(ROOT / "data" / "uploads" / "麻将素材1.mp4"))
    ap.add_argument("--segments", default="52:63,90:100,300:312")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="mj_identity_eval_"))
    ldir = tmp / "learning"
    video_path = Path(args.video).resolve()
    srv = LiveServer(
        "127.0.0.1", 0, uploads_dir=video_path.parent,
        games_dir=tmp / "games", learning_dir=ldir,
    )
    report = {"video": args.video, "segments": []}
    try:
        for start, end in _parse_segments(args.segments):
            res = run_segment(srv, args.video, ldir, start, end)
            report["segments"].append(res)
            print(json.dumps(res, ensure_ascii=False))
    finally:
        srv.stop()
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
