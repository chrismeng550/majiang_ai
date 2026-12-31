# -*- coding: utf-8 -*-
"""主线大脑（r27）亲自跑：MAHJONG_HAND_LABEL_HINT 0/1 真机视频段 ABBA（4 趟）。

为什么大脑亲自跑：DD 1400 离线四臂已证回填开比回填关高 +8.9pp(稠密)/+6.0pp(稀疏)，
但"未翻亮先显牌名"（剧露）是用户实测抱怨过的行为，主线裁决默认 0 —— 这个决策必须真机数据 +
用户观感才能定。DD/RT/GEMMA/DS 都在忙，本项不依赖任何模型，主线直接产出第一份真机数字。

臂与序列：base（HAND_LABEL_HINT=0，现网默认）/ hint（=1，回填开），SEQ = base,hint,base,hint（ABBA）。
归属链必须开：MAHJONG_USER_TIER=intermediate + MAHJONG_OWNER_ENABLED=1（GEMMA 考古：ownership 关时整条锚链不跑）。
旧开关 MAHJONG_HAND_DISCARD_LABEL_HINT 显式 0（避免兼容路干扰）。
poll_gap=0.30 对齐本轮已入库的前端提频（380→300）。

产出（label_hint_abba_result.json）：
1. 每臂跨趟归属一致率（同臂 2 趟配对）+ 跨臂 delta（hint vs base，同 seq+同 tile 对齐）；
2. hand 锚真机首次实测：owner_source 分布里 "hand" 出现次数与槽率（v5 §4 验收口径第一项）；
3. 剧露计数：label_source=="hand" 的槽位数、暴露时刻（首显时刻 − 槽首现时刻）、回填名与终名不符数；
4. origin 观测（DD 1390 已接线导出 origin_side/ambiguous/samples）→ 供 GEMMA 1510 的 votes 分析。

纪律：独占 outputs/pkg_live/_cpu_slot/MAIN.lock（槽位非空即拒跑）；每趟独立子进程 + tempfile
learning_dir（严禁写 data/learning/corrections.db）；禁读 cache_dyn_280_320.pkl（不引用）；
零生产代码改动；不 git 写（产物由主线后续提交）。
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
LOCK_PATH = SLOT_DIR / "MAIN.lock"
OWNER = "label_hint_abba_brain"
R16_DIR = ROOT / "outputs" / "handoff_1350" / "DD"

SEQ = ["base", "hint", "base", "hint"]


# ---------------------------------------------------------------- child (real 1x)

def run_child(out_path: str, start: float, end: float, video: str, poll_gap: float,
              label_hint: int) -> None:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))
    import urllib.request
    from mahjong.live_server import LiveServer
    from mahjong.river_live_preset import cpu_river_preset_env

    os.environ["MAHJONG_USER_TIER"] = "intermediate"
    os.environ["MAHJONG_OWNER_ENABLED"] = "1"
    os.environ["MAHJONG_HAND_LABEL_HINT"] = str(label_hint)
    os.environ["MAHJONG_HAND_DISCARD_LABEL_HINT"] = "0"
    rel = {str(k): str(v) for k, v in cpu_river_preset_env().items()}
    rel["MAHJONG_RELEASE_DRIFTED_LOCK"] = "1"
    rel["MAHJONG_HAND_LABEL_HINT"] = str(label_hint)
    rel["MAHJONG_HAND_DISCARD_LABEL_HINT"] = "0"

    dev = {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        import onnxruntime as ort
        dev["onnxruntime_providers"] = list(ort.get_available_providers())
    except Exception as exc:  # pragma: no cover
        dev["providers_error"] = str(exc)

    tmp = tempfile.mkdtemp(prefix="mj_brain_hint_")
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
                   "label_hint": int(label_hint), "poll_gap": float(poll_gap),
                   "auto_status_end": str(getattr(rec, "auto_status", "")),
                   "auto_error": auto_err[-500:], "n_frames": len(frames),
                   "wall_s": round(time.monotonic() - wall0, 2)}
        Path(out_path).write_text(json.dumps({"summary": summary, "frames": frames}, ensure_ascii=False),
                                  encoding="utf-8")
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


# ---------------------------------------------------------------- analysis

def _import_r16():
    if str(R16_DIR) not in sys.path:
        sys.path.insert(0, str(R16_DIR))
    import owner_chain_eval as OC  # noqa: E402
    return OC


def build_timeline(pass_json: dict):
    OC = _import_r16()
    tl: dict[int, list] = {}
    meta: dict[int, dict] = {}
    first_hand_label: dict[int, tuple] = {}
    for t, rows in pass_json["frames"]:
        for r in rows:
            seq = r["seq"]
            owner = r["owner"]
            unk = (owner not in OC.ZONES) or (r["owner_conf"] <= 0.0 and not r["owner_locked"])
            tl.setdefault(seq, []).append((float(t), owner, r["owner_source"], float(r["owner_conf"]), bool(unk)))
            if seq not in meta:
                meta[seq] = {"tile": r["tile"], "first_t": r.get("first_t") or float(t)}
            if r.get("label_source") == "hand" and seq not in first_hand_label:
                first_hand_label[seq] = (float(t), r.get("label_now") or "")
    return tl, meta, first_hand_label


def arm_report(timelines, metas, spoilers) -> dict:
    OC = _import_r16()
    per_pass = []
    hand_src_total = 0
    for tl in timelines:
        settles, sources, oamb = [], [], []
        for seq, timeline in tl.items():
            s = OC.settle_info(sorted(timeline, key=lambda x: x[0]))
            settles.append(s)
            if s:
                sources.append(s["settle_source"])
            oamb.append(s is None)
        dist = {k: sources.count(k) for k in sorted(set(sources))}
        hand_src_total += sources.count("hand")
        per_pass.append({"n_slots": len(tl), "owner_source_dist": dist,
                         "metrics": OC.aggregate(settles, sources, oamb, [])})
    cross = _cross(timelines)
    sp = []
    for seq, (t, name) in sorted(spoilers.items()):
        final_tile = metas[seq]["tile"]
        sp.append({"seq": seq, "hand_label": name, "final_tile": final_tile,
                   "expose_lag_s": round(t - metas[seq]["first_t"], 3),
                   "spoil_then_wrong": bool(name and final_tile and name != final_tile)})
    n_slots = max((len(t) for t in timelines), default=0)
    return {"per_pass": per_pass, "cross_pass": cross,
            "hand_anchor_slots_total": hand_src_total,
            "hand_anchor_rate_per_pass": round(hand_src_total / max(1, len(timelines)) / max(1, n_slots), 4),
            "n_spoiler_slots": len(sp), "spoilers": sp}


def _aligned_settles(tl: dict, meta: dict) -> dict:
    """seq -> (tile, first_t, settled_owner, settle_source)，只保留落定且有归属的槽。
    跨趟对齐用 (tile, first_t) 而非 seq：真机检测顺序不稳，seq 会漂移（r27 实测 18 张共同牌 13 张 seq 全不重合）。"""
    OC = _import_r16()
    out = {}
    for seq, timeline in tl.items():
        s = OC.settle_info(sorted(timeline, key=lambda x: x[0]))
        if not s or s.get("settled_owner") not in OC.ZONES:
            continue
        m = meta.get(seq, {})
        out[seq] = (str(m.get("tile") or ""), round(float(m.get("first_t") or 0.0), 1),
                    s["settled_owner"], s.get("settle_source"))
    return out


def aligned_cross(pass_sets: list[dict], tol_s: float = 2.0) -> dict:
    """(tile, first_t) 对齐的跨趟归属一致率。返回一致率与对齐槽数。"""
    if len(pass_sets) < 2:
        return {"aligned_slots": 0, "aligned_consistency": None}
    ref, others = pass_sets[0], pass_sets[1:]
    match = tot = 0
    for _, (tile, ft, owner, _src) in ref.items():
        for other in others:
            best = None
            for _, (t2, f2, o2, _s2) in other.items():
                if t2 != tile or abs(f2 - ft) > tol_s:
                    continue
                if best is None or abs(f2 - ft) < abs(best[1] - ft):
                    best = (t2, f2, o2)
            if best:
                tot += 1
                match += int(owner == best[2])
    return {"aligned_slots": tot, "aligned_consistency": round(match / tot, 4) if tot else None}


def aligned_pair(a: dict, b: dict, tol_s: float = 2.0) -> dict:
    match = tot = 0
    for _, (tile, ft, owner, _src) in a.items():
        best = None
        for _, (t2, f2, o2, _s2) in b.items():
            if t2 != tile or abs(f2 - ft) > tol_s:
                continue
            if best is None or abs(f2 - ft) < abs(best[1] - ft):
                best = (t2, f2, o2)
        if best:
            tot += 1
            match += int(owner == best[2])
    return {"aligned_slots": tot, "aligned_consistency": round(match / tot, 4) if tot else None}


def _cross(timelines: list[dict]) -> dict:
    OC = _import_r16()
    if len(timelines) < 2:
        return {"compared_slots": 0, "cross_pass_consistency": None}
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


def main() -> None:
    ap = argparse.ArgumentParser(description="大脑 r27：LABEL_HINT 0/1 真机 ABBA")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out", default="")
    ap.add_argument("--label-hint", type=int, default=0)
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--end", type=float, default=100.0)
    ap.add_argument("--video", default="麻将素材1.mp4")
    ap.add_argument("--poll-gap", type=float, default=0.30)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--analyze-only", action="store_true")
    a = ap.parse_args()

    if a.child:
        run_child(a.out, a.start, a.end, a.video, a.poll_gap, a.label_hint)
        return

    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    if not a.analyze_only:
        existing = list(SLOT_DIR.iterdir())
        if existing:
            raise RuntimeError(f"CPU slot not empty, refusing: {[p.name for p in existing]}")
        LOCK_PATH.write_text(f"{OWNER}\nstart={time.strftime('%Y-%m-%dT%H:%M:%S')}\npid={os.getpid()}\n",
                             encoding="utf-8")
    pass_paths: list[str] = []
    try:
        for i, mode in enumerate(SEQ):
            pp = HERE / f"lh_pass_{i:02d}_{mode}.json"
            if not a.analyze_only:
                LOCK_PATH.write_text(f"{OWNER}\npass={i}/{len(SEQ)} mode={mode}\n"
                                     f"updated={time.strftime('%Y-%m-%dT%H:%M:%S')}\npid={os.getpid()}\n",
                                     encoding="utf-8")
                env = dict(os.environ)
                env["PYTHONIOENCODING"] = "utf-8"
                subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--child",
                                "--out", str(pp), "--label-hint", "1" if mode == "hint" else "0",
                                "--start", str(a.start), "--end", str(a.end),
                                "--video", a.video, "--poll-gap", str(a.poll_gap)],
                               cwd=str(ROOT), env=env, timeout=a.timeout, check=True)
            if pp.exists():
                pass_paths.append(str(pp))
            print(f"pass {i} ({mode}) -> {pp}", flush=True)
    finally:
        if not a.analyze_only and LOCK_PATH.exists() and \
                LOCK_PATH.read_text(encoding="utf-8", errors="ignore").startswith(OWNER):
            LOCK_PATH.unlink()

    timelines: dict[str, list] = {"base": [], "hint": []}
    metas_per_pass: dict[str, list] = {"base": [], "hint": []}
    metas: dict[str, dict] = {"base": {}, "hint": {}}
    spoilers: dict[str, dict] = {"base": {}, "hint": {}}
    for p in pass_paths:
        pj = json.loads(Path(p).read_text(encoding="utf-8"))
        mode = "hint" if Path(p).name.endswith("_hint.json") else "base"
        tl, meta, spl = build_timeline(pj)
        timelines[mode].append(tl)
        metas_per_pass[mode].append(meta)
        metas[mode].update(meta)
        spoilers[mode].update(spl)

    out = {"seq": SEQ, "seg": [a.start, a.end], "video": a.video, "poll_gap": a.poll_gap,
           "n_passes": {m: len(v) for m, v in timelines.items()},
           "arms": {m: arm_report(timelines[m], metas[m], spoilers[m]) for m in ("base", "hint")}}

    # ===== 口径 A（可靠）：(tile, first_t) 对齐 —— 真机 seq 编号跨趟漂移，seq 对齐会低估 =====
    sets = {m: [_aligned_settles(tl, metas[m]) for tl in timelines[m]] for m in ("base", "hint")}
    out["aligned_metric_note"] = ("对齐键=(牌名, 首次出现时刻±2s)；seq 编号在真机各趟不稳定"
                                  "（r27 实测 18 张共同牌中 13 张 seq 完全不重合），故 seq 口径仅作对照")
    aligned_arms = {}
    for m in ("base", "hint"):
        aligned_arms[m] = aligned_cross(sets[m])
    aligned_pairs = []
    for tb, th in zip(sets["base"], sets["hint"]):
        aligned_pairs.append(aligned_pair(tb, th))
    vals = [p["aligned_consistency"] for p in aligned_pairs if p["aligned_consistency"] is not None]
    amean = round(sum(vals) / len(vals), 4) if vals else None
    asd = round((sum((v - amean) ** 2 for v in vals) / len(vals)) ** 0.5, 4) if len(vals) > 1 and amean is not None else None
    ab, ah = aligned_arms["base"]["aligned_consistency"], aligned_arms["hint"]["aligned_consistency"]
    out["aligned"] = {"arms": aligned_arms,
                      "cross_arm_pairs": aligned_pairs, "cross_arm_mean": amean, "cross_arm_sd": asd,
                      "hint_minus_base_pp": round((ah - ab) * 100, 2) if (ah is not None and ab is not None) else None}

    # ===== 口径 B（对照，已知受 seq 漂移污染）：同 seq 配对 =====
    OC = _import_r16()
    pairs = []
    for tb, th in zip(timelines["base"], timelines["hint"]):
        match = tot = 0
        for seq, tl0 in tb.items():
            s0 = OC.settle_info(sorted(tl0, key=lambda x: x[0]))
            if not s0 or seq not in th:
                continue
            s1 = OC.settle_info(sorted(th[seq], key=lambda x: x[0]))
            if not s1:
                continue
            tot += 1
            match += int(s0["settled_owner"] == s1["settled_owner"])
        pairs.append({"compared": tot, "consistency": round(match / tot, 4) if tot else None})
    vals = [p["consistency"] for p in pairs if p["consistency"] is not None]
    mean = round(sum(vals) / len(vals), 4) if vals else None
    sd = round((sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5, 4) if len(vals) > 1 and mean is not None else None
    base_c = out["arms"]["base"]["cross_pass"]["cross_pass_consistency"]
    hint_c = out["arms"]["hint"]["cross_pass"]["cross_pass_consistency"]
    out["cross_arm_seq_aligned"] = {"pairs": pairs, "paired_mean": mean, "paired_sd": sd,
                                    "base_cross": base_c, "hint_cross": hint_c,
                                    "hint_minus_base_pp": round((hint_c - base_c) * 100, 2) if (hint_c is not None and base_c is not None) else None}

    (HERE / "label_hint_abba_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("=== RESULT ===", flush=True)
    print(json.dumps({"arms": {m: {k: v[k] for k in ("cross_pass", "hand_anchor_slots_total",
                                                     "hand_anchor_rate_per_pass", "n_spoiler_slots")}
                               for m, v in out["arms"].items()},
                      "aligned": out["aligned"]}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
