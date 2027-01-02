# -*- coding: utf-8 -*-
"""DS R10#2：P1 组合真机腿采集脚本（RT 统一窗口块四执行器，本轮只准备未执行）。

对接 RT v2 总协调清单（outputs/handoff_1710/RT/真机窗口执行清单_v2_总协调.md）§4 块四：
- 腿：--leg off（HS_STABLE_MIN 空=2，TILE_CHECK 不设）/ --leg combo（HS_STABLE_MIN=0 +
  HAND_HINT_TILE_CHECK=1）。两开关均读进程级 os.environ（live_server.py:665 构造点 +
  :1102 TILE_CHECK 消费点），经子进程 env 传递；**会话 flag_overrides 不承载这两个开关**。
- 采集（实例级包装，零生产改动）：
  1) rec.hand_tracker.update（v2 原始产出：discard/reason/added）；
  2) rec.table_memory.update（喂锚行：hand_discard 非 None = TILE_CHECK 筛后 hint）；
  3) 采样线程每 2.0s 读 meld_ledger_rows_observational()（MELD_LEDGER 三开关=1），
     (t, tile) 去重累计 = ever_seen obs_river 真值锚（段末快照漏退役轨，R9 已证）；
  4) rejected = 原始 discard − 喂锚（对齐 ±0.05s 同牌名）。
- 判读（R10 派工单口径，预声明）：毛供给=fed/百秒（RT 清单口径并报）；**有效供给=
  fed 中 ±1.2s 内 obs_river (tile) 命中（真）/百秒，C1a≥6 按有效供给判**；假阳性率=
  筛后假/筛后总数；RT 判读线：有效供给 ≥6 且假阳性 ≤0.35 → 生产候选；<6 → 判假误杀
  回 DS 调阈值；>0.5 → 组合不成立。离线预演（r10_p1_combo_probe.json）已示两口径
  dense 段均不达线，本腿为真机录制素材复测。
- 红线：留出段 280–320 禁入（--start/--end 与之相交即拒，硬断言）；判据段 60–160
  默认启用（--no-criterion-seg 解除，真机录制无固定段时用）；argparse 防呆：
  **无 --run 只打印配置不实跑**（Qwen R9 --help 误实跑先例）；临时 learning/games 目录
  严禁写用户学习库；跑完 server.stop() + 还原包装 + 清理 tmp。

用法（窗口执行时）：
  .venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r10_p1_combo_realtake.py \
      --run --leg combo --video 麻将素材1.mp4 --start 60 --end 160 \
      --out outputs/handoff_1710/RT
冒烟（不实跑）：同命令去掉 --run。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CHILD = ROOT / ".venv" / "Scripts" / "python.exe"
SELF = Path(__file__).resolve()
LEGS = {
    "off": {"MAHJONG_HS_STABLE_MIN": None, "MAHJONG_HAND_HINT_TILE_CHECK": None},
    "combo": {"MAHJONG_HS_STABLE_MIN": "0", "MAHJONG_HAND_HINT_TILE_CHECK": "1"},
}
HOLDOUT = (280.0, 320.0)
CRITERIA = {
    "毛供给": "fed hint 条数/百秒（RT 清单块四口径，并报）",
    "有效供给": "fed 中 ±1.2s 内 obs_river (tile) 命中（真）条数/百秒；C1a≥6 按有效供给判（DS R10 派工单口径）",
    "假阳性率": "筛后假 / 筛后总数（筛后=fed=TILE_CHECK 放行的喂锚 hint）",
    "RT 判读线": "有效供给 ≥6 且假阳性 ≤0.35 → 生产候选；<6 → 判假误杀回 DS 调阈值；>0.5 → 组合不成立",
    "rejected": "v2 原始 discard − fed（对齐 ±0.05s 同牌名）= TILE_CHECK 杀数",
}


def run_child(out_dir: Path, leg: str, video: str, start: float, end: float,
              criterion_seg: bool) -> None:  # pragma: no cover (真机窗口执行)
    # ---- 红线断言（子进程内二次校验，父进程同样拦）----
    assert not (start < HOLDOUT[1] and end > HOLDOUT[0]), f"留出段 {HOLDOUT} 禁入"
    if criterion_seg:
        assert 60.0 <= start < end <= 160.0, "判据段封线：只许 60–160（--no-criterion-seg 解除）"
    # ---- 开关（进程级 env；_leg_leg 在父进程已设，这里兜底自证）----
    want = LEGS[leg]
    for k, v in want.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    for k in ("MAHJONG_MELD_LEDGER", "MAHJONG_GANG_SOURCE_LEDGER", "MAHJONG_MELD_LEDGER_OBS"):
        os.environ[k] = "1"
    from mahjong.locked_label_audit import cpu_river_fast_rel_preset_env
    for k, v in cpu_river_fast_rel_preset_env().items():
        os.environ[k] = str(v)
    for k in ("MAHJONG_STRICT_LOCK_V2", "MAHJONG_SURGICAL_REFRESH", "MAHJONG_CLEAN_COPIES_FIXES",
              "MAHJONG_RT_DETECT_SCHED", "MAHJONG_DEAD_TILE_REBIND", "MAHJONG_RELEASE_TO_GONE",
              "MAHJONG_REID_POOL_HYGIENE", "MAHJONG_MISS_DECAY", "MAHJONG_RIVER_DISPLAY_HOLD",
              "MAHJONG_DEAD_SLOT_LEDGER", "MAHJONG_OCCLUDED_KEEP", "MAHJONG_BLIND_FRAME_GUARD"):
        os.environ.setdefault(k, "0")
    os.environ.setdefault("MAHJONG_ML_R12_RELEASE", "0")
    os.environ.setdefault("MAHJONG_ML_R12_REID_EVIDENCE", "1")

    import tempfile
    from mahjong.live_server import LiveServer

    tmp_root = tempfile.mkdtemp(prefix="mj_ds_r10_realtake_")
    wraps: list = []
    raw_discards: list[dict] = []    # v2 原始 discard（TILE_CHECK 前）
    fed_hints: list[dict] = []       # 喂锚 hint（TILE_CHECK 后）
    obs_river: set[tuple[float, str]] = set()   # ever_seen 累计去重
    server = None
    try:
        server = LiveServer(
            "127.0.0.1", 0,
            uploads_dir=str(ROOT / "data" / "uploads"),
            games_dir=str(Path(tmp_root) / "games"),
            learning_dir=str(Path(tmp_root) / "learning"),
        )
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name=video, start=start, end=end, auto_enabled=True,
        )
        rec = server.get_session(sid)
        tw = time.monotonic()
        while rec.auto_status not in ("running", "error", "unavailable") and time.monotonic() - tw < 120:
            time.sleep(0.5)
        assert rec.auto_status == "running", f"auto_status={rec.auto_status}"

        # ---- 实例级包装（零生产改动；worker 线程同实例生效）----
        # 1) v2 原始 discard
        _ht = rec.hand_tracker
        if _ht is not None:
            orig_ht_update = _ht.update

        def ht_update(t, rows, **kw):
            r = orig_ht_update(t, rows, **kw)
            try:
                d = r.get("discard")
                # observe=False = 锁定手牌回填帧（非新观测），与生产 1010 注释同口径，不记
                if d and kw.get("observe", True):
                    raw_discards.append({"t": round(float(t), 3), "tile": str(d),
                                         "reason": str(r.get("reason") or ""),
                                         "added": list(r.get("added") or [])})
            except Exception:
                pass
            return r

            _ht.update = ht_update
            wraps.append((_ht, "update", orig_ht_update))
        # 2) 喂锚行（TILE_CHECK 筛后）
        mem = rec.table_memory
        assert mem is not None, "table_memory 未就绪"
        orig_mem_update = mem.update

        def mem_update(t, rows, **kw):
            hd = kw.get("hand_discard")
            try:
                if hd:
                    fed_hints.append({"t": round(float(t), 3), "tile": str(hd)})
            except Exception:
                pass
            return orig_mem_update(t, rows, **kw)

        mem.update = mem_update
        wraps.append((mem, "update", orig_mem_update))
        # 3) obs_river 采样（2.0s；每帧全量读拖慢 worker，采样折中）
        import threading
        sampling = {"on": True}

        def sampler():
            while sampling["on"]:
                try:
                    for r in mem.meld_ledger_rows_observational():
                        if r.get("kind") == "obs_river":
                            obs_river.add((round(float(r["t"]), 3), str(r["tile"])))
                except Exception:
                    pass
                time.sleep(2.0)

        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        # ---- 追帧主循环（同 RT 探针口径 0.30s）----
        wall0 = time.monotonic()
        n_poll = 0
        n_err = 0
        while True:
            now = time.monotonic()
            t_video = start + (now - wall0)
            if t_video > end:
                break
            rec.target_t = t_video
            n_poll += 1
            time.sleep(0.30)
        sampling["on"] = False
        th.join(timeout=3.0)
        time.sleep(1.0)   # 尾帧 worker 收尾
        # 尾批 obs_river 补采
        try:
            for r in mem.meld_ledger_rows_observational():
                if r.get("kind") == "obs_river":
                    obs_river.add((round(float(r["t"]), 3), str(r["tile"])))
        except Exception:
            pass
        # ---- 汇总（判读在交付报告，脚本只出数）----
        dur = end - start
        anchors = sorted(obs_river)
        win = 1.2
        true_hits, false_hits = [], []
        for h in fed_hints:
            ok = any(h["tile"] == tl and abs(h["t"] - ot) <= win for ot, tl in anchors)
            (true_hits if ok else false_hits).append(h)
        n = len(fed_hints)
        # rejected 对账（±0.05s 同牌名未喂锚）
        rejected = []
        used = set()
        for i, rd in enumerate(raw_discards):
            m = any(j for j, fh in enumerate(fed_hints)
                    if fh["tile"] == rd["tile"] and abs(fh["t"] - rd["t"]) <= 0.05
                    and (i, j) not in used)
            if not m:
                rejected.append(rd)
        summary = {
            "leg": leg, "video": video, "seg": [start, end], "criterion_seg": criterion_seg,
            "duration_s": round(dur, 1),
            "env": {k: os.environ.get(k) for k in LEGS["combo"]},
            "n_raw_discard": len(raw_discards),
            "n_fed_hints": n,
            "n_rejected": len(rejected),
            "n_obs_river_everseen": len(anchors),
            "supply_per_100s": round(n / max(0.001, dur) * 100, 2),
            "effective_supply_per_100s": round(len(true_hits) / max(0.001, dur) * 100, 2),
            "c1a_ge6_effective": bool(len(true_hits) / max(0.001, dur) * 100 >= 6),
            "false_positive_rate": round(len(false_hits) / n, 4) if n else None,
            "true_detail": true_hits, "false_detail": false_hits,
            "rejected_detail": rejected[:24],
            "criteria": CRITERIA,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        out_p = out_dir / f"real_p1_combo_{leg}_{time.strftime('%Y%m%d')}_{int(time.time())}.json"
        out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        slim = {k: v for k, v in summary.items()
                if k not in ("true_detail", "false_detail", "rejected_detail")}
        print(json.dumps(slim, ensure_ascii=False), flush=True)
        print("落盘:", out_p, flush=True)
    finally:
        for owner, attr, fn in wraps:
            try:
                setattr(owner, attr, fn)
            except Exception:
                pass
        if server is not None:
            try:
                server.stop()
            except Exception:
                pass
        import shutil
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="DS R10#2 P1 组合真机腿（块四执行器；无 --run 只打印配置不实跑）")
    ap.add_argument("--run", action="store_true", help="实际执行采集（防 --help/冒烟误实跑）")
    ap.add_argument("--leg", choices=sorted(LEGS), required=True, help="off=默认 / combo=P1+TILE_CHECK")
    ap.add_argument("--video", default="麻将素材1.mp4", help="data/uploads 下视频文件名（真机腿=对局录制文件）")
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--end", type=float, default=160.0)
    ap.add_argument("--no-criterion-seg", action="store_true",
                    help="解除 60–160 判据段约束（真机录制无固定段时用；holdout 仍禁入）")
    ap.add_argument("--out", default=str(HERE), help="产物目录（窗口执行建议 outputs/handoff_1710/RT）")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)  # 内部：子进程分支
    ap.add_argument("--criterion-seg", dest="criterion_seg", action="store_true", default=not False,
                    help=argparse.SUPPRESS)  # 内部：与 --no-criterion-seg 配对传递
    args = ap.parse_args()

    print("判读标准（预声明）：")
    print(json.dumps(CRITERIA, ensure_ascii=False, indent=1))
    criterion_seg = not args.no_criterion_seg
    print(f"配置: leg={args.leg} env={ {k: v for k, v in LEGS[args.leg].items()} } "
          f"video={args.video} seg=[{args.start},{args.end}] criterion_seg={criterion_seg}")
    # 红线先行（父进程即拦）
    if args.start < HOLDOUT[1] and args.end > HOLDOUT[0]:
        print(f"[红线] 段与留出段 {HOLDOUT} 相交，拒绝", file=sys.stderr)
        return 2
    if criterion_seg and not (60.0 <= args.start < args.end <= 160.0):
        print("[红线] 判据段只许 60–160（--no-criterion-seg 解除）", file=sys.stderr)
        return 2
    if args.child:
        run_child(Path(args.out), args.leg, args.video, args.start, args.end, criterion_seg)
        return 0
    if not args.run:
        print("\n[防呆] 未加 --run，不实跑。窗口执行命令示例：")
        print(f"  .venv/Scripts/python.exe -X utf8 {SELF.relative_to(ROOT)} --run --leg combo "
              f"--video {args.video} --start {args.start:g} --end {args.end:g} --out outputs/handoff_1710/RT")
        return 0
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    for k, v in LEGS[args.leg].items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    r = subprocess.run(
        [str(CHILD), "-X", "utf8", str(SELF), "--run", "--child",
         "--leg", args.leg, "--video", args.video,
         "--start", str(args.start), "--end", str(args.end),
         "--no-criterion-seg" if args.no_criterion_seg else "--criterion-seg",
         "--out", args.out],
        cwd=str(ROOT), env=env, timeout=1800)
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
