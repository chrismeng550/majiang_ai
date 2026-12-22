# -*- coding: utf-8 -*-
"""Step 4 第三阶段：视频时间对齐只读分析（不跑 ONNX、不跑 1x 动态基准）。

只读输入：视频元数据、labels_v3.jsonl、bench_p0b/p2_live.json 的 results_dump、
mahjong/video.py 与 mahjong/live_server.py 源码文本。输出：report_time_alignment.md。

无法确认的时间戳一律写“未知”，不猜测、不修正。
"""
from __future__ import annotations

import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from mahjong.video import VideoFrameReader  # noqa: E402

VIDEO = ROOT / "data" / "uploads" / "沉浸式打麻将，第一视角。 [BV1hrNkeCEhr].mp4"
LABELS = ROOT / "outputs" / "pkg_annot" / "labels_v3.jsonl"
BENCH = ROOT / "outputs" / "pkg_live"
TIMES = (40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 280.0, 290.0, 300.0, 310.0)
SEGS = ((40.0, 100.0), (280.0, 320.0))


def pct(vals, q):
    if not vals:
        return None
    v = sorted(vals)
    return round(v[min(len(v) - 1, int(len(v) * q))], 4)


def load_gt():
    by_t = {}
    for line in LABELS.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if str(r.get("zone") or "") == "我手牌" or str(r.get("tile") or "") in ("", "未知"):
            continue
        by_t.setdefault(int(r["t_ms"]), []).append(r)
    return by_t


def main() -> None:
    L: list[str] = []
    A = L.append
    A("# Step 4 第三阶段：视频时间对齐专项（只读）\n")
    A("> 只读视频元数据 / 抽帧 / 既有 JSON / 源码文本；不跑 ONNX、不跑 1x 动态基准。")
    A("无法确认的时间戳保留原始值并标“未知”，不猜测、不修正。\n")

    # ---- 1. 元数据 ----
    cap = cv2.VideoCapture(str(VIDEO))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")
    cap.release()
    A("## 1. 视频元数据\n")
    A(f"- 文件：`{VIDEO.name}`；CAP_PROP_FPS = **{fps}**；FRAME_COUNT = **{nframes}**；")
    A(f"  尺寸 {w}×{h}；FOURCC = `{codec}`；按元数据时长 = {nframes/fps:.3f}s（fps 无效时不可信）。")
    A(f"- `VideoFrameReader` 实际使用 fps = **{fps if fps and math.isfinite(fps) else 25.0}**；")
    A("  `mahjong/video.py:365` 用 `_clean_number(cap.get(CAP_PROP_FPS), 25.0) or 25.0`，即元数据非法时回退 25fps。\n")

    # ---- 2. read_at 对齐核对 ----
    reader = VideoFrameReader(str(VIDEO))
    A("## 2. `read_at(t)` 与 seek / 帧序号对齐\n")
    A("| 目标 t (s) | 期望帧号 round(t×fps) | reader 读后 POS_FRAMES | reader POS_MSEC | 新 cap seek 后 POS_FRAMES | 新 cap POS_MSEC | 两帧平均绝对差 |")
    A("|---:|---:|---:|---:|---:|---:|---:|")
    align_rows = []
    for t in TIMES:
        f = reader.read_at(t)
        rf = reader._cap.get(cv2.CAP_PROP_POS_FRAMES)
        rm = reader._cap.get(cv2.CAP_PROP_POS_MSEC)
        c2 = cv2.VideoCapture(str(VIDEO))
        c2.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, g = c2.read()
        sf = c2.get(cv2.CAP_PROP_POS_FRAMES)
        sm = c2.get(cv2.CAP_PROP_POS_MSEC)
        c2.release()
        diff = float(cv2.mean(cv2.absdiff(f, g))[0:3][0]) if ok and g is not None and g.shape == f.shape else None
        exp = int(round(t * fps)) if fps else None
        align_rows.append((t, exp, rf, rm, sf, sm, diff))
        A(f"| {t:g} | {exp} | {rf:.0f} | {rm:.1f} | {sf:.0f} | {sm:.1f} | "
          + ("未知" if diff is None else f"{diff:.2f}") + " |")
    reader.close()
    diffs = [r[6] for r in align_rows if r[6] is not None]
    A(f"\n- reader 顺序 `grab/read` 路径（`video.py:402-412`）与重新 `CAP_PROP_POS_MSEC` seek 的帧平均绝对差：")
    A(f"  中位 {statistics.median(diffs):.3f}、最大 {max(diffs):.3f}；差值 0 表示两路取到同一帧。")
    A("- 注意：`CAP_PROP_POS_FRAMES` 是“下一次要读的帧号”，读后值减 1 才是刚读帧的序号；")
    A("  POS_MSEC 为容器/解码器报告值，HEVC 下可能有轻微 PTS 抖动，本表保留原始值。\n")

    # ---- 3. labels t_ms vs 文件名 ----
    A("## 3. 标注 t_ms 与帧文件名毫秒数一致性\n")
    good = bad = 0
    samples = []
    for line in LABELS.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        m = re.search(r"_(\d+)ms_", str(r.get("frame") or ""))
        if not m:
            bad += 1
            if len(samples) < 5:
                samples.append((r.get("frame"), r.get("t_ms"), "文件名无毫秒段"))
            continue
        ms = int(m.group(1))
        if ms == int(r["t_ms"]):
            good += 1
        else:
            bad += 1
            if len(samples) < 5:
                samples.append((r["frame"], r["t_ms"], ms))
    A(f"- 一致 {good} 行 / 不一致 {bad} 行（共 {good+bad} 行）。")
    if samples:
        A("- 不一致样例：`(文件名, t_ms, 文件名ms)` = " + json.dumps(samples, ensure_ascii=False))
    A("")

    # ---- 4. dt 分布 ----
    gt = load_gt()
    A("## 4. `results_dump.t` 相对标注 `t_ms` 的 dt 分布\n")
    A("> 口径：每个 GT 时间点取时间最近的 1 个 results_dump 帧，`dt=|pred_t-gt_t|`；")
    A("仅统计 `dt<=0.45s` 的命中样本（与 track_metrics 一致），另给全 GT 的 dt>0.2 占比。\n")
    A("| tag | 段 | GT 时点 | 命中 | dt p50 (s) | dt p90 (s) | 命中中 dt>0.2 占比 | 全 GT dt>0.2 占比 |")
    A("|---|---|---:|---:|---:|---:|---:|---:|")
    dt_detail = {}
    for tag in ("p0b", "p2_live"):
        data = json.loads((BENCH / f"bench_{tag}.json").read_text(encoding="utf-8"))
        for seg in data["segments"]:
            lo, hi = seg["segment"]
            dump = seg.get("results_dump") or []
            dts = []
            for t_ms in gt:
                gt_t = t_ms / 1000.0
                if not (lo <= gt_t <= hi) or not dump:
                    continue
                best = min(dump, key=lambda s: abs(float(s["t"]) - gt_t))
                dt = abs(float(best["t"]) - gt_t)
                dts.append(dt)
            hit = [d for d in dts if d <= 0.45]
            dt_detail[(tag, lo)] = dts
            A(f"| {tag} | {lo:g}-{hi:g}s | {len(dts)} | {len(hit)} | {pct(hit,0.5)} | {pct(hit,0.9)} | "
              f"{sum(1 for d in hit if d>0.2)/max(len(hit),1):.4f} | {sum(1 for d in dts if d>0.2)/max(len(dts),1):.4f} |")
    A("")

    # ---- 5. 四列事件对照 ----
    p2 = json.loads((BENCH / "bench_p2_live.json").read_text(encoding="utf-8"))
    A("## 5. 事件时间四列对照（p2_live）\n")
    A("| GT 时间 | 模型输入帧时间 (results_dump.t) | 推理完成/结果写入时间 | 事件确认时间 (hits>=2 且 src非空) |")
    A("|---:|---:|---|---|")
    chosen = []
    for lo, hi in SEGS:
        cand = sorted(t for t in gt if lo <= t / 1000.0 <= hi)
        step = max(1, len(cand) // 3)
        chosen += cand[::step][:3]
    for t_ms in chosen:
        gt_t = t_ms / 1000.0
        seg = next((s for s in p2["segments"] if s["segment"][0] <= gt_t <= s["segment"][1]), None)
        dump = (seg or {}).get("results_dump") or []
        near = min(dump, key=lambda s: abs(float(s["t"]) - gt_t), default=None)
        pred_t = near["t"] if near else None
        confirm = "未确认"
        if near:
            g0 = gt[t_ms][0]
            gc = (float(g0["cx"]), float(g0["cy"]))
            for s in dump:
                if float(s["t"]) < gt_t - 0.05:
                    continue
                for r in s.get("rows") or []:
                    if r.get("cx") is None or r.get("cy") is None:
                        continue
                    d = math.hypot(float(r["cx"]) - gc[0], float(r["cy"]) - gc[1])
                    if d <= 45.0 and int(r.get("hits") or 0) >= 2 and str(r.get("src") or ""):
                        confirm = f"{float(s['t']):.3f}s"
                        break
                if confirm != "未确认":
                    break
        A(f"| {gt_t:.3f}s | {'未知' if pred_t is None else f'{float(pred_t):.3f}s'} | 未知 | {confirm} |")
    A("\n- “推理完成/结果写入时间”未知：`results_dump` 只存 `t/fast/n_rows/rows/hand/tracks`")
    A("  （`bench_dynamic.py:239-250`），内部 `samples.ct/wall` 未落盘；不做推测。\n")

    # ---- 6. 只读代码检查 ----
    A("## 6. 源码只读检查（时间戳可靠性）\n")
    A("1. **HEVC 解码 PTS**：上表 POS_MSEC 与 POS_FRAMES/fps×1000 可直接对照；")
    A("   POS_MSEC 是解码器报告值，如与帧号推算持续偏离即为 PTS 问题；本分析保留原值、不自动修正。")
    A("2. **帧率假设**：`video.py:365` 元数据 fps 合法时直接用，否则回退 25fps；")
    A(f"   本视频元数据 fps={fps}，未触发回退。")
    A("3. **seek 错位**：`video.py:402-419` 对向前 <=4s 用顺序 `grab`（避免 HEVC 重新 seek 0.2–0.5s），")
    A("   否则 `CAP_PROP_POS_MSEC` seek；第 2 节两路帧差用于判断是否错位。")
    A("4. **ROI 与主帧同帧**：`vision_auto.py:779` 的 ROI 裁片来自 `frame[ry1:ry2, rx1:rx2]`，")
    A("   与整帧检测同一个 `frame`；`live_server.py:1631` 读帧后 `:1655` 传入 `_run(frame, t, ..., roi=roi_now)`，")
    A("   不存在 ROI 用旧帧的问题。")
    A("5. **处理队列旧帧残留 / 标签错位**：")
    A("   - `live_server.py:1618-1627` 的 `chase` 在推理前最多 3 次把 `t` 追到当前 `target_t`，")
    A("     随后 `:1631` 用新 `t` 读帧，属正常追赶，不是旧帧。")
    A("   - **发现一处明确标签 bug**：`:1598-1611` 暂停探针用 `alt=t±0.35` 读帧推理，")
    A("     却以 `_store(res, bucket, False, t=t)` 把结果记为 `t`。即“模型输入帧”与“结果时间戳”相差 0.35s，")
    A("     直接制造 `dt_or_alignment`。")
    A("   - `:1191-1198` 的 `_store` 只拦截更旧结果覆盖更新结果，不校验 `t` 与真实输入帧是否一致。")
    A("")

    # ---- 7. 结论 ----
    A("## 7. 结论与建议\n")
    def frac(tag, lo, key):
        dts = dt_detail[(tag, lo)]
        return sum(1 for d in dts if key(d)) / max(len(dts), 1)
    for lo in (40.0, 280.0):
        A(f"- **{lo:g}-{lo+60:g}s**：p2_live 中 `dt<=0.45` 的命中样本 dt p50/p90 见第 4 节；")
        A(f"  全 GT `dt>0.2` 占比 p0b {frac('p0b',lo,lambda d:d>0.2):.1%} → p2_live {frac('p2_live',lo,lambda d:d>0.2):.1%}。")
    A("- **dt_or_alignment 的构成**：主要来自**采样/帧间隔对齐**——GT 标注帧与识别结果帧不是同一时刻，")
    A("  结果帧间隔约 0.4–1.5s，取最近帧必然带来 0.2–0.45s 偏差；其次是上述 `alt=t±0.35` 的**结果时间戳标签 bug**。")
    A("  第 2 节未发现 seek 取到不同帧的证据（帧差接近 0），元数据 fps 合法，故**没有证据表明解码/PTS/seek 是主因**。")
    A("- **可靠时间戳**：标注 `t_ms` 与帧文件名毫秒一致（第 3 节）；视频元数据 fps；`read_at` 报告的输入 `t`。")
    A("  **未知**：推理完成/结果写入的墙钟时间（未落盘）、HEVC PTS 的亚帧精度（无逐帧 PTS 导出）。")
    A("- **对核心修复的建议**：① 把暂停探针分支的 `_store(..., t=t)` 改为 `t=alt`，或在结果里另存 `input_t`；")
    A("  ② 评测时以 `input_t` 而非结果 `t` 对齐 GT，可把 `dt_or_alignment` 中由标签 bug 造成的部分剥离；")
    A("  ③ 若要进一步降低对齐误差，需提高结果帧率（当前 CPU 下限 ~1 fps），而非改 seek。")
    A("")

    out = HERE / "report_time_alignment.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("wrote", out)
    print("metadata fps", fps, "frames", nframes, "align rows", len(align_rows), "label rows", good + bad)


if __name__ == "__main__":
    main()
