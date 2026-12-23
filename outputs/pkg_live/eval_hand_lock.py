# -*- coding: utf-8 -*-
"""本家手牌锁定（HandEvidenceTracker + HandLock）离线确定性回放。

固定时间网格上重放实时链路的手牌分支：
  analyze_frame → _filter_hand_rows → HandEvidenceTracker.update → HandLock.update/reset
（与 mahjong/live_server.py `_run` 的手牌段同逻辑；不含 tile_voter 与事件层，只评估手牌锁定）。

输出：
  - 锁定变化时间线（首次锁定 / 重锁 / 摸牌 / 出牌减牌）；
  - 每个 labels_v3 `我手牌` 关键帧时刻：锁定手牌 vs GT（13 张整手；副露后 GT 仍含 3 张副露牌时，
    锁定 10 张是 GT 去掉 3 张同牌副露后的子集，记为 subset_meld）。

用法：python eval_hand_lock.py [start:end] [step]
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"


def _load_hand_gt() -> dict[float, list[str]]:
    out: dict[float, list[str]] = defaultdict(list)
    for line in LABELS.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if str(r.get("zone") or "") != "我手牌" or str(r.get("tile") or "") in ("", "未知"):
            continue
        out[round(float(r["t_ms"]) / 1000.0, 1)].append(str(r["tile"]))
    return dict(out)


def _cmp(lock: list[str], gt: list[str]) -> str:
    a, b = Counter(lock), Counter(gt)
    if a == b:
        return "match"
    if not lock:
        return "empty"
    if len(lock) == len(gt) - 3:
        diff = b - a
        if not (a - b) and sum(diff.values()) == 3 and len(set(diff)) == 1:
            return "subset_meld"
    if len(lock) == len(gt) and sum((a - b).values()) == 1 and sum((b - a).values()) == 1:
        return "1swap"
    return "mismatch"


def main() -> None:
    seg = tuple(float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "60:120").split(":"))
    step = float(sys.argv[2]) if len(sys.argv) > 2 else 0.9
    from mahjong.glasses import load_ruleset_config
    from mahjong.live_server import HandEvidenceTracker, _filter_hand_rows, _hand_tile_sort_key
    from mahjong.table_memory import HandLock
    from mahjong.vision_auto import get_vision_engine
    from mahjong.video import VideoFrameReader

    eng = get_vision_engine()
    if not eng.warmup():
        raise SystemExit("模型未就绪")
    rules = load_ruleset_config("hainan_mahjong")
    reader = VideoFrameReader(str(VIDEO))
    tracker = HandEvidenceTracker()
    lock = HandLock()
    timeline: list[tuple[float, str]] = []
    last_sig = None
    times: list[float] = []
    t = seg[0]
    while t <= seg[1] + 1e-6:
        times.append(round(t, 3))
        t += step
    states: list[tuple[float, list[str], bool, str, str]] = []
    for tt in times:
        frame = reader.read_at(tt)
        if frame is None:
            continue
        frame_h = frame.shape[0]
        res = eng.analyze_frame(frame, rules, fast=False)
        hand_rows_v2 = _filter_hand_rows(res.get("hand") or [], tracker.band(), frame_h=frame_h)[0]
        hs = tracker.update(tt, hand_rows_v2, observe=True, frame_h=frame_h)
        if hs.get("reason") == "state_reset":
            lock.reset(hs.get("tiles") or [], locked=True)
            hl = {"locked": True, "just_locked": False, "relocked": False}
        else:
            lock_rows_v2 = hand_rows_v2 if hs.get("full") else []
            hl = lock.update(tt, lock_rows_v2)
        if lock.locked:
            if hl.get("just_locked") or hl.get("relocked"):
                tracker.reset(lock.tiles)
                timeline.append((tt, f"lock({len(lock.tiles)}) " + " ".join(lock.tiles)))
            else:
                added = [str(x) for x in (hs.get("added") or [])]
                discard = hs.get("discard")
                if hs.get("reason") == "draw_jitter":
                    # R8-P5：与 live_server 同步——摸牌只看到 1 帧（抖动）时证据层已撤回，锁定手牌也拿掉
                    for _just in [str(x) for x in (hs.get("removed") or [])]:
                        if _just in lock.tiles:
                            lock.apply_discard(tt, _just)
                if added and (not hs.get("removed") or discard):
                    for a in added:
                        lock.apply_draw(tt, a)
                if discard and lock.apply_discard(tt, discard):
                    tracker.reset(lock.tiles)
                    timeline.append((tt, f"discard {discard} -> {len(lock.tiles)}"))
        sig = (len(lock.tiles), tuple(sorted(lock.tiles)))
        if sig != last_sig and lock.locked:
            last_sig = sig
            if not timeline or timeline[-1][0] != tt:
                timeline.append((tt, f"state({len(lock.tiles)}) " + " ".join(lock.tiles)))
        states.append((tt, list(lock.tiles), bool(lock.locked), str(hs.get("reason") or ""), str(hs.get("discard") or "")))
    print("== 锁定变化时间线 ==")
    for tt, msg in timeline:
        print(f"  t={tt:7.2f}  {msg}")
    gt = _load_hand_gt()
    print("== GT 手牌关键帧对照（只统计完整 13 张标注帧；残缺/重复标注帧仅打印） ==")
    n_ok = n_tot = 0
    for gtt in sorted(gt):
        if not (seg[0] <= gtt <= seg[1]):
            continue
        near = min(states, key=lambda x: abs(x[0] - gtt)) if states else None
        if near is None:
            continue
        lock_tiles = near[1]
        status = _cmp(lock_tiles, gt[gtt])
        if len(gt[gtt]) == 13:
            n_tot += 1
            if status in ("match", "subset_meld"):
                n_ok += 1
        print(f"  gt_t={gtt:6.1f}  frame_t={near[0]:6.2f}  {status:11s} locked={near[2]} "
              f"lock({len(lock_tiles)})={' '.join(lock_tiles)}")
        print(f"      gt({len(gt[gtt])})={' '.join(gt[gtt])}")
    print(f"== 汇总：完整 13 张 GT 帧一致 {n_ok}/{n_tot}（match 或 subset_meld） ==")


if __name__ == "__main__":
    main()
