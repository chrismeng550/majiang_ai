# -*- coding: utf-8 -*-
"""RT 第十五轮：帧率解剖（只测不改）——持 RT.lock 生产臂 60–100s 一趟，逐段计时旁路。

记录每处理帧：_detect 各次调用（整帧/宽ROI/中央ROI/副露ROI/手牌YOLO 分开）、分类复核
（cls）调用数与耗时、motion 估计耗时、read_at 解码耗时、fast 标志与判定输入
（chase/dt_target/last_bucket 差）、_run 总耗时、桌面行数。
产出 outputs/handoff_1380/RT/frame_budget.json。
纪律：禁 git 写、禁读留出段、跑完放锁；零 mahjong/ 源码改动（全部运行时包装）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "outputs" / "handoff_1390" / "RT"
SLOT_DIR = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
LOCK_PATH = SLOT_DIR / "RT.lock"
CHILD = ROOT / ".venv" / "Scripts" / "python.exe"
SELF = Path(__file__).resolve()

START, END = 60.0, 100.0
VIDEO = "麻将素材1.mp4"
LOCK_TTL_S = 2 * 3600


def _lock_fresh(path: Path) -> bool:
    try:
        return time.time() - path.stat().st_mtime < LOCK_TTL_S
    except OSError:
        return False


def run_child(out_budget: Path, out_pass: Path, start: float, end: float) -> None:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "outputs" / "pkg_live"))
    sys.path.insert(0, str(ROOT / "outputs" / "mainline_1228"))

    import mahjong.vision_analyze as VA
    import mahjong.tm_geometry as TG
    from mahjong import live_server as LS
    from mahjong.live_server import LiveServer
    import mahjong.video as VID

    budget: list[dict] = []
    cur: dict = {}

    def _rec(seg: str, ms: float, **extra) -> None:
        cur[seg] = cur.get(seg, 0.0) + float(ms)
        cur.setdefault(f"{seg}_n", 0)
        cur[f"{seg}_n"] += 1
        if extra:
            cur.setdefault("_extra", {}).update(extra)

    # ---- 旁路 1：_detect（D-FINE 检测）与 _detect_hand_yolo（手牌 YOLO）----
    vd_cls = type(VA.GlassesVisionDetectMixin) if hasattr(VA, "GlassesVisionDetectMixin") else None
    orig_detect = LS.GlassesVision._detect if hasattr(LS, "GlassesVision") else None
    from mahjong.vision_auto import GlassesVision
    orig_det = GlassesVision._detect
    orig_yolo = GlassesVision._detect_hand_yolo

    def wrapped_det(self, frame):
        a = time.perf_counter()
        out = orig_det(self, frame)
        _rec("detect_ms", (time.perf_counter() - a) * 1000.0)
        return out

    def wrapped_yolo(self, frame):
        a = time.perf_counter()
        out = orig_yolo(self, frame)
        _rec("hand_yolo_ms", (time.perf_counter() - a) * 1000.0)
        return out

    GlassesVision._detect = wrapped_det
    GlassesVision._detect_hand_yolo = wrapped_yolo

    # ---- 旁路 2：分类复核推理（_classify_tensors 是 cls ONNX 的唯一推理入口；
    # 另包 vision_features.classify_visibility 计七态可视性成本）----
    import mahjong.vision_features as VF
    from mahjong.vision_classify import GlassesVisionClassifyMixin as _CV
    orig_cls_t = _CV._classify_tensors
    orig_cls = VF.classify_visibility

    def wrapped_cls_t(self, tensors, *a, **kw):
        s = time.perf_counter()
        out = orig_cls_t(self, tensors, *a, **kw)
        ms = (time.perf_counter() - s) * 1000.0
        # 用调用方函数名区分 cls 时间归属：stage1手牌 / tta / 桌面refine批次
        site = "other"
        try:
            fr = sys._getframe(1)
            name = fr.f_code.co_filename
            if "vision_analyze" in name:
                site = "stage1_analyze"
            elif "vision_classify" in name:
                site = "table_refine"
        except Exception:
            pass
        _rec("cls_ms", ms)
        key = f"cls_ms__{site}"
        cur[key] = cur.get(key, 0.0) + ms
        cur.setdefault(f"{key}_n", 0)
        cur[f"{key}_n"] += 1
        cur["cls_n_tensors"] = cur.get("cls_n_tensors", 0) + len(tensors or ())
        return out

    # ---- 旁路 2b：_refine_table_rows 入口统计 known_boxes 跳过率（cls_skipped 已在
    # _stage_table_refine 标好）——任务书④要求 known_boxes 实际命中率 ----
    orig_refine = _CV._refine_table_rows

    def wrapped_refine(self, frame, rows, *a, **kw):
        try:
            rows_in = len(rows or ())
            skipped = sum(1 for r in (rows or ()) if r.get("cls_skipped"))
            if rows_in:
                cur["refine_rows_in"] = cur.get("refine_rows_in", 0) + rows_in
                cur["refine_rows_skipped"] = cur.get("refine_rows_skipped", 0) + skipped
        except Exception:
            pass
        return orig_refine(self, frame, rows, *a, **kw)

    _CV._refine_table_rows = wrapped_refine

    # ---- 旁路 2c：_stage_table_refine 入口测 known_boxes 命中率（跳过发生在此层）----
    from mahjong.vision_analyze import _box_in_known

    orig_str_refine = GlassesVision._stage_table_refine

    def wrapped_stage_refine(self, frame, table_rows, allowed, known_boxes, *a, **kw):
        try:
            rows_all = len(table_rows or ())
            known_list = [list(b[:4]) for b in (known_boxes or ()) if b is not None and len(b) >= 4]
            hit = sum(1 for r in (table_rows or ()) if _box_in_known(r["box"], known_list))
            cur["refine_all_rows"] = cur.get("refine_all_rows", 0) + rows_all
            cur["refine_known_hit"] = cur.get("refine_known_hit", 0) + hit
        except Exception:
            pass
        return orig_str_refine(self, frame, table_rows, allowed, known_boxes, *a, **kw)

    GlassesVision._stage_table_refine = wrapped_stage_refine

    def wrapped_cls(*a, **kw):
        s = time.perf_counter()
        out = orig_cls(*a, **kw)
        _rec("vis_ms", (time.perf_counter() - s) * 1000.0)
        return out

    _CV._classify_tensors = wrapped_cls_t
    VF.classify_visibility = wrapped_cls

    # ---- 旁路 3：motion 估计 ----
    orig_motion = TG.estimate_motion

    def wrapped_motion(*a, **kw):
        s = time.perf_counter()
        out = orig_motion(*a, **kw)
        _rec("motion_ms", (time.perf_counter() - s) * 1000.0)
        return out

    TG.estimate_motion = wrapped_motion
    # live_server 顶层 from .table_memory import estimate_motion 也指到同一函数对象，
    # 但 _run 内按名字查找的是 live_server 模块 globals —— 保险起见两处都包（同一函数对象幂等）。
    if getattr(LS, "estimate_motion", None) is orig_motion:
        LS.estimate_motion = wrapped_motion

    # ---- 旁路 4：解码 read_at ----
    orig_read_at = VID.VideoFrameReader.read_at

    def wrapped_read_at(self, ts):
        s = time.perf_counter()
        out = orig_read_at(self, ts)
        _rec("decode_ms", (time.perf_counter() - s) * 1000.0)
        return out

    VID.VideoFrameReader.read_at = wrapped_read_at

    # ---- 旁路 5：fast 判定输入 + _run 总耗时 + 桌面行数 ----
    orig_fast_decision = LS.live_worker._fast_decision
    store_mark = {"t0": None}

    def wrapped_fast(chase, last_t_seen, last_bucket, run_t, _afl, bucket_fix):
        # 帧工作起点打点：wrapped_fast 是 _auto_worker 每帧识别工作的第一个计时锚点
        store_mark["t0"] = time.perf_counter()
        s = time.perf_counter()
        out = orig_fast_decision(chase, last_t_seen, last_bucket, run_t, _afl, bucket_fix)
        cur["fast"] = bool(out)
        cur["fast_ms"] = round((time.perf_counter() - s) * 1000.0, 3)
        cur["fast_inputs"] = {"chase": chase, "dt_target": (round(run_t - last_t_seen, 3)
                                  if last_t_seen is not None else None),
                              "afl": _afl, "bucket_fix": bool(bucket_fix)}
        return out

    LS.live_worker._fast_decision = wrapped_fast

    # _run 是 _auto_worker 内的闭包，无法直接包装；用 _store 时间差近似帧总耗时：
    # wrapped_fast 已在开头打 store_mark["t0"]（帧工作起点），
    # 到 _store_stage 被调用的墙钟差 = 该帧全部识别工作耗时。
    orig_store_stage = LS.live_worker._store_stage

    def wrapped_store(record, res, bucket, fast, t=None, input_t=None):
        try:
            if store_mark["t0"] is not None:
                cur["frame_total_ms"] = round((time.perf_counter() - store_mark["t0"]) * 1000.0, 1)
            cur["t"] = round(float(t if t is not None else 0.0), 3)
            cur["n_table"] = len(res.get("table") or [])
            cur["hand_skipped"] = bool(res.get("hand_skipped"))
            cur["lag"] = round((res.get("t") or 0) - (res.get("input_t") or 0), 3) if res.get("t") else None
            budget.append(dict(cur))
        except Exception:
            pass
        cur.clear()
        store_mark["t0"] = None
        return orig_store_stage(record, res, bucket, fast, t, input_t)

    LS.live_worker._store_stage = wrapped_store

    tmp_root = None
    server = None
    try:
        import tempfile
        tmp_root = tempfile.mkdtemp(prefix="mj_rt_1390_budget_")
        server = LiveServer(
            "127.0.0.1", 0,
            uploads_dir=str(ROOT / "data" / "uploads"),
            games_dir=str(Path(tmp_root) / "games"),
            learning_dir=str(Path(tmp_root) / "learning"),
        )
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name=os.environ.get("MAHJONG_AB_VIDEO", VIDEO),
            start=start, end=end, auto_enabled=True,
        )
        rec = server.get_session(sid)
        tw = time.monotonic()
        while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic() - tw < 90:
            time.sleep(0.5)
        wall0 = time.monotonic()
        while True:
            now = time.monotonic()
            t_video = start + (now - wall0)
            if t_video > end:
                break
            # 驱动播放：像前端一样每 0.38s 把目标时间推前（否则 target 停在 start → 暂停分支）
            rec.target_t = t_video
            time.sleep(0.38)
        out_budget.write_text(json.dumps({"frames": budget}, ensure_ascii=False), encoding="utf-8")
        n = len(budget)
        print(f"[child budget] frames={n} -> {out_budget}", flush=True)
    finally:
        GlassesVision._detect = orig_det
        GlassesVision._detect_hand_yolo = orig_yolo
        try:
            _CV._classify_tensors = orig_cls_t
            _CV._refine_table_rows = orig_refine
            VF.classify_visibility = orig_cls
        except Exception:
            pass
        TG.estimate_motion = orig_motion
        if getattr(LS, "estimate_motion", None) is wrapped_motion:
            LS.estimate_motion = orig_motion
        VID.VideoFrameReader.read_at = orig_read_at
        LS.live_worker._fast_decision = orig_fast_decision
        LS.live_worker._store_stage = orig_store_stage
        GlassesVision._stage_table_refine = orig_str_refine
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
        if tmp_root:
            import shutil
            shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> None:
    import argparse
    sys.path.insert(0, str(ROOT))
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--out-budget", default="")
    ap.add_argument("--out-pass", default="")
    ap.add_argument("--start", type=float, default=START)
    ap.add_argument("--end", type=float, default=END)
    args = ap.parse_args()

    HERE.mkdir(parents=True, exist_ok=True)
    if args.child:
        run_child(Path(args.out_budget), Path(args.out_pass), args.start, args.end)
        return

    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    existing = [p.name for p in SLOT_DIR.iterdir() if p.is_file() and _lock_fresh(p)]
    if existing:
        raise SystemExit(f"CPU slot has unexpired lock(s): {existing}")
    budget_path = HERE / "frame_budget.json"
    LOCK_PATH.write_text(json.dumps({
        "owner": "RT_1390_budget", "pid": os.getpid(), "ts": time.time(),
        "seg": [START, END], "video": VIDEO,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["MAHJONG_AB_VIDEO"] = VIDEO
        from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env
        env.update({k: str(v) for k, v in cpu_river_fast_rel_preset_env().items()})
        for k in ("MAHJONG_STRICT_LOCK_V2", "MAHJONG_SURGICAL_REFRESH", "MAHJONG_CLEAN_COPIES_FIXES",
                  "MAHJONG_RT_DETECT_SCHED", "MAHJONG_DEAD_TILE_REBIND", "MAHJONG_RELEASE_TO_GONE",
                  "MAHJONG_REID_POOL_HYGIENE", "MAHJONG_MISS_DECAY", "MAHJONG_RIVER_DISPLAY_HOLD",
                  "MAHJONG_DEAD_SLOT_LEDGER", "MAHJONG_OCCLUDED_KEEP", "MAHJONG_BLIND_FRAME_GUARD"):
            env.setdefault(k, "0")
        env.setdefault("MAHJONG_ML_R12_RELEASE", "0")
        env.setdefault("MAHJONG_ML_R12_REID_EVIDENCE", "1")
        r = subprocess.run(
            [str(CHILD), "-X", "utf8", str(SELF), "--child",
             "--out-budget", str(budget_path), "--out-pass", str(HERE / "telemetry_pass.json"),
             "--start", str(START), "--end", str(END)],
            cwd=str(ROOT), env=env, timeout=600)
        if r.returncode != 0:
            raise SystemExit(f"child rc={r.returncode}")
        print(f"frame budget done: {budget_path}", flush=True)
    finally:
        if LOCK_PATH.exists():
            try:
                meta = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
                if meta.get("owner") == "RT_1390_budget":
                    LOCK_PATH.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    main()
