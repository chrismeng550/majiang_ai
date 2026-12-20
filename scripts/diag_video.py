# -*- coding: utf-8 -*-
"""真实视频逐帧识别诊断（不改变算法，只跑诊断模式并汇总证据）。

用法（项目根目录）：
    python scripts/diag_video.py --start 70 --end 85 --step 1

说明：
- 用**临时 learning_dir** 跑 LiveServer，不写 data/learning/corrections.db；
- 会话开启识别诊断（POST /diag），逐帧 JSONL 写到 <临时学习目录>/diagnostics/，
  运行结束后复制到 data/diagnostics/ 供检查；
- 每个目标时间点等到“新鲜”的识别结果（auto_t 与 t 相差 ≤ 1.2s），同时记录端到端时延；
- 输出 data/diagnostics/<时间戳>_summary.json，包含检测框重叠、分类 Top3、轨迹/状态变化、
  归属分布、事件绑定/跳过原因、逆时针轮转校验等指标。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.live_server import LiveServer  # noqa: E402

OUT_DIR = ROOT / "data" / "diagnostics"


def _get(base: str, path: str, timeout: int = 30) -> dict:
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(base: str, path: str, data: dict, timeout: int = 30) -> dict:
    req = urllib.request.Request(
        base + path, data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) < 4 or len(b) < 4:
        return 0.0
    x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def _overlap_pairs(boxes: Sequence[Sequence[float]], thr: float = 0.30) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            v = _iou(boxes[i], boxes[j])
            if v > thr:
                out.append({"i": i, "j": j, "iou": round(v, 3),
                            "a": boxes[i], "b": boxes[j]})
    return out


def _number(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def analyze_log(frames: Sequence[Mapping[str, Any]], views: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """把逐帧诊断 JSONL + 视图 order_check 汇总成“问题定位”指标。"""
    n = len(frames)
    all_targets: list[dict[str, Any]] = []
    all_dets: list[dict[str, Any]] = []
    trans: Counter[str] = Counter()
    trans_details: list[dict[str, Any]] = []
    skip_reasons: Counter[str] = Counter()
    created_event_ids: list[int] = []
    created: list[dict[str, Any]] = []
    status: Counter[str] = Counter()
    owner_src: Counter[str] = Counter()
    motion: Counter[str] = Counter()
    top1_conf: list[float] = []
    det_cls_mismatch = 0
    overlap_det: list[dict[str, Any]] = []
    overlap_track: list[dict[str, Any]] = []
    owner_unknown = 0
    per_frame: list[dict[str, Any]] = []

    for f in frames:
        targets = [x for x in (f.get("targets") or []) if isinstance(x, Mapping)]
        dets = [x for x in (f.get("raw_dets") or []) if isinstance(x, Mapping)]
        all_targets.extend(targets)
        all_dets.extend(dets)
        for t in targets:
            status[str(t.get("event_status") or "")] += 1
            owner_src[str(t.get("owner_source") or "")] += 1
            motion[str(t.get("motion_state") or "")] += 1
            if str(t.get("owner")) == "unknown":
                owner_unknown += 1
            conf = _number(t.get("class_conf"))
            if conf > 0:
                top1_conf.append(conf)
            top3 = t.get("class_top3") or []
            det_tile = str(t.get("det_tile") or "")
            if det_tile and top3 and isinstance(top3[0], Mapping) and str(top3[0].get("tile") or "") != det_tile:
                det_cls_mismatch += 1
        for x in f.get("transitions") or []:
            if not isinstance(x, Mapping):
                continue
            typ = str(x.get("type") or "")
            trans[typ] += 1
            if typ in (
                "moved", "jump", "tile_changed", "owner_changed", "collision",
                "pending_association", "occluded", "reappeared", "event_bound", "new_track",
            ):
                trans_details.append({"t": f.get("t"), **dict(x)})
        ev = f.get("events") or {}
        for s in ev.get("skipped") or []:
            if isinstance(s, Mapping):
                skip_reasons[str(s.get("reason") or "")] += 1
        for c in ev.get("created") or []:
            if isinstance(c, Mapping):
                created.append({"t": f.get("t"), **dict(c)})
                if c.get("event_id") is not None:
                    created_event_ids.append(int(c["event_id"]))
        ovd = _overlap_pairs([d.get("bbox") for d in dets if d.get("bbox")])
        ovt = _overlap_pairs([t.get("bbox") for t in targets if t.get("bbox")])
        overlap_det.extend({"t": f.get("t"), **x} for x in ovd)
        overlap_track.extend({"t": f.get("t"), **x} for x in ovt)
        per_frame.append({
            "t": f.get("t"),
            "targets": len(targets),
            "raw_dets": len(dets),
            "det_overlap_pairs": len(ovd),
            "track_overlap_pairs": len(ovt),
            "transitions": dict(Counter(str(x.get("type") or "") for x in (f.get("transitions") or []) if isinstance(x, Mapping))),
            "events_created": len(ev.get("created") or []),
            "events_skipped": len(ev.get("skipped") or []),
            "owner_unknown": sum(1 for t in targets if str(t.get("owner")) == "unknown"),
        })

    order_checks = []
    for v in views:
        oc = v.get("order_check") or {}
        if oc:
            order_checks.append({
                "t": v.get("time"),
                "ok": bool(oc.get("ok")),
                "counts": oc.get("counts"),
                "violations": [x.get("type") for x in (oc.get("violations") or [])],
                "summary": oc.get("summary"),
            })
    dup_ids = [k for k, v in Counter(created_event_ids).items() if v > 1]

    return {
        "frames": n,
        "t_range": [frames[0].get("t") if frames else None, frames[-1].get("t") if frames else None],
        "counts": {
            "targets": len(all_targets),
            "raw_dets": len(all_dets),
            "owner_unknown": owner_unknown,
            "owner_unknown_ratio": round(owner_unknown / max(1, len(all_targets)), 3),
            "det_cls_top1_mismatch": det_cls_mismatch,
            "class_conf_min": round(min(top1_conf), 3) if top1_conf else None,
            "class_conf_mean": round(sum(top1_conf) / len(top1_conf), 3) if top1_conf else None,
            "class_conf_max": round(max(top1_conf), 3) if top1_conf else None,
        },
        "motion_states": dict(motion),
        "event_status": dict(status),
        "owner_sources": dict(owner_src),
        "transitions": dict(trans),
        "transition_details": trans_details[:120],
        "events": {
            "created": created[:80],
            "created_total": len(created),
            "unique_event_ids": len(set(created_event_ids)),
            "duplicate_event_ids": dup_ids,
            "skip_reasons": dict(skip_reasons),
        },
        "overlap": {
            "det_pairs": len(overlap_det),
            "det_examples": overlap_det[:25],
            "track_pairs": len(overlap_track),
            "track_examples": overlap_track[:25],
        },
        "turn_order": {
            "checked_views": len(order_checks),
            "failed_views": sum(1 for x in order_checks if not x["ok"]),
            "entries": order_checks,
        },
        "per_frame": per_frame,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="真实视频逐帧识别诊断")
    parser.add_argument("--video", default=str(ROOT / "data" / "uploads" / "麻将素材1.mp4"))
    parser.add_argument("--start", type=float, default=70.0)
    parser.add_argument("--end", type=float, default=85.0)
    parser.add_argument("--step", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=90.0, help="单个时间点等待新鲜结果的秒数")
    args = parser.parse_args()

    video = Path(args.video)
    if not video.exists():
        print(f"视频不存在：{video}")
        return 2
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="mahjong_diag_"))
    ldir = tmp / "learning"
    ldir.mkdir()
    games = tmp / "games"
    games.mkdir()
    server = LiveServer("127.0.0.1", 0, uploads_dir=video.parent, games_dir=games, learning_dir=ldir)
    views: list[dict[str, Any]] = []
    log_path: Path | None = None
    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name=video.name,
            start=float(args.start), end=float(args.end), auto_enabled=True,
        )
        base = server.base_url
        print(f"会话 {sid}；临时学习目录 {ldir}；等待模型预热…", flush=True)
        status = ""
        for _ in range(120):
            v = _get(base, f"/api/glasses/{sid}?t={args.start:.3f}")
            status = str((v.get("recognition") or {}).get("status") or "")
            if status == "running":
                break
            time.sleep(0.5)
        print(f"识别状态：{status}", flush=True)
        if status != "running":
            print("模型未就绪，停止诊断")
            return 3

        res = _post(base, f"/api/glasses/{sid}/diag", {"t": args.start, "on": True})
        print(f"诊断开：{res.get('message')}", flush=True)
        log_path = Path(res["view"]["diag_summary"]["path"])

        n = int(round((float(args.end) - float(args.start)) / float(args.step))) + 1
        for i in range(n):
            t = round(float(args.start) + i * float(args.step), 3)
            t0 = time.time()
            got: dict[str, Any] | None = None
            while time.time() - t0 < float(args.timeout):
                try:
                    v = _get(base, f"/api/glasses/{sid}?t={t:.3f}")
                except Exception:
                    time.sleep(0.3)
                    continue
                rec = v.get("recognition") or {}
                auto_t = rec.get("auto_t")
                if rec.get("auto") and auto_t is not None and abs(float(auto_t) - t) <= 1.2:
                    got = v
                    break
                time.sleep(0.3)
            if got is None:
                print(f"t={t:.1f}s 超时（{args.timeout}s）未拿到新鲜结果", flush=True)
                continue
            views.append(got)
            n_diag = len(((got.get("diagnostics") or {}).get("targets") or []))
            print(
                f"t={t:.1f}s 用时 {time.time() - t0:.1f}s｜诊断目标 {n_diag} 个｜"
                f"牌河顺序校验 {'通过' if (got.get('order_check') or {}).get('ok') else '未通过'}",
                flush=True,
            )

        dinfo = _get(base, f"/api/glasses/{sid}/diag?n=1")
        print(f"诊断记录：{dinfo['summary']}", flush=True)
    finally:
        server.stop()

    if log_path is None or not log_path.exists():
        print("没有产生诊断 JSONL")
        return 4
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = OUT_DIR / f"diag_{stamp}.jsonl"
    shutil.copy2(log_path, dest)
    frames = []
    with open(dest, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                frames.append(json.loads(line))
            except Exception:
                continue
    summary = analyze_log(frames, views)
    summary["video"] = video.name
    summary["segment"] = [float(args.start), float(args.end)]
    summary["log"] = str(dest)
    summary["learning_dir"] = str(ldir) + "（临时目录，未写用户学习库）"
    summary_path = OUT_DIR / f"diag_{stamp}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n诊断帧 {summary['frames']} 个；日志 {dest}；汇总 {summary_path}")
    print(json.dumps({
        "counts": summary["counts"],
        "transitions": summary["transitions"],
        "events": {k: summary["events"][k] for k in ("created_total", "unique_event_ids", "duplicate_event_ids", "skip_reasons")},
        "overlap": {"det_pairs": summary["overlap"]["det_pairs"], "track_pairs": summary["overlap"]["track_pairs"]},
        "turn_order": {
            "checked_views": summary["turn_order"]["checked_views"],
            "failed_views": summary["turn_order"]["failed_views"],
        },
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
