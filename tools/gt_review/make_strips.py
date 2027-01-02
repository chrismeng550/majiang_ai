#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""make_strips.py —— 盲判 strip 包生成工具（新3 第十六轮 · 接口冻结 v1 · 并行上屏）

背景
----
第九/十轮的 5 帧时间条（strips_nt9/ 62 张法）是 OpenCV 一次性脚本，从未入库。
本轮按大脑派工"标注工具线（并行上屏）"冻结为 argparse CLI，供后续：
  1) gt_v2 扩段盲判校对（B0 步复用，预案见 docs/交付报告/gt_v2扩段校对队列预案_新3第十五轮.md）；
  2) 中央/归属盲判仲裁（对 GT 存活事件与分歧条目出帧级证据包）。

接口冻结承诺（v1，变更须新版本并报告声明）
------------------------------------------
- CLI 参数面：--work/--video/--out 必需；--seg/--verdicts/--batch-size/--frames/
  --start/--end/--limit 可选（默认值见 build_parser，defaults=DEFAULTS）。
- 时间条规格：每条目抽 FRAMES_LO=-1.5s ~ FRAMES_HI=+1.0s 窗口共 N 帧
  （N≤5 横排 512×288/帧 → 2560×288；N>6 用 3 列网格 1536×864），
  帧左上角黄字时间戳 t=<秒>2位小数，帧序从左到右/从上到下时间递增。
- 条图命名：strip_t<g>s.jpg（%g 去尾零，如 strip_t101.83s.jpg）。
- 判定表 CSV（utf-8-sig）：列与 apply_verdicts.py 契约逐字一致——
  条号,idx,t_s,预标牌名,预标owner,判定,改后牌名,改后owner,note
  其中 条号/idx/t_s/预标牌名/预标owner 由本工具从 work 直读预填（条号=work 全局
  idx+1，批次切片不重编——apply_verdicts 四元断言按 work 全局口径校验），
  用户只填 判定/改后牌名/改后owner/note 四列。
- 产物目录：<out>/batch_<k>/（strip 图 + 判定表.csv + README.txt）。
- 退出码：0 成功；1 数据拒绝（无条目/留出段触发/--limit 越界等）；2 环境
  （缺 opencv-python / 视频打不开）。

纪律
----
- work 只读（gt_items.json 零写入）；GEMMA 预标原文件零接触。
- 留出段封存防线：任何待产出条目落入封存窗口即整体拒绝（复用
  gt_review.HOLDOUT_WINDOW 符号，不重抄数值）。
- 生产链路零改动、零 flags 新增；不 import mahjong 生产包。
- 依赖：Python 标准库 + opencv-python（软依赖，缺失时退出码 2 并给出安装提示）。

用法（三步闭环，详见 盲判strip包接口.md）
------------------------------------------
    1) 生成:  .venv/Scripts/python.exe -X utf8 tools/gt_review/make_strips.py \
                --work tools/gt_review/user_first_run_work \
                --video data/uploads/麻将素材1.mp4 \
                --out outputs/handoff_1720/X3/strip_pack_v1
    2) 盲判:  用户看图填 判定表.csv 的 判定/改后牌名/改后owner/note 四列
       （判定 ∈ keep/delete/edit/不确定删；判定标准：留=人+牌名都看清 /
        删=明确无打牌 / 不确定删=有动作但看不清）
    3) 落库:  .venv/Scripts/python.exe -X utf8 tools/gt_review/apply_verdicts.py \
                --work <同上> --file <out>/batch_1/判定表.csv [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from gt_review import HOLDOUT_WINDOW, infer_seg  # noqa: E402  (复用封存窗口符号)

# ---- 接口冻结常量（v1）----------------------------------------------------
TOOL_VERSION = "strip_pack_v1"   # v1.1 增补 --time-anchor actual（增量参数，默认 entry 向后兼容 v1）
FRAMES_LO = -1.5          # 窗口起点（秒，相对条目 t_s）
FRAMES_HI = 1.0           # 窗口终点
DEFAULT_BATCH_SIZE = 62   # 第九/十轮实测用户吞吐：62 张/批
DEFAULT_FRAMES = 5        # 5 帧时间条（九轮用户反馈"能看到动作连贯"）
DEFAULT_VERDICTS = "pending"   # 默认只出未决条目（校对主场景）
FRAME_W, FRAME_H = 512, 288
TS_COLOR_BGR = (0, 255, 255)   # 黄字（BGR）
JUDGE_COLUMNS = ["条号", "idx", "t_s", "预标牌名", "预标owner",
                 "判定", "改后牌名", "改后owner", "note"]
JUDGE_VALUES = "keep/delete/edit/不确定删"
DEFAULTS = {  # 接口冻结面：默认值集中声明（selfcheck/单测对拍用）
    "batch_size": DEFAULT_BATCH_SIZE,
    "frames": DEFAULT_FRAMES,
    "verdicts": DEFAULT_VERDICTS,
    "seg": "",
    "start": None, "end": None, "limit": 0,
}

EXIT_OK, EXIT_REJECT, EXIT_ENV = 0, 1, 2


# ---------------------------------------------------------------------------
# work 只读加载（顶层键全读，items 只取所需字段；零写入）
# ---------------------------------------------------------------------------

def load_work(work: str) -> tuple:
    """读校对工作目录 gt_items.json（只读）。返回 (items, meta)。
    缺文件返回 (None, None)——由 run() 统一转拒绝退出码。"""
    path = os.path.join(os.path.abspath(work), "gt_items.json")
    if not os.path.isfile(path):
        print(f"[FAIL] {work} 里没有 gt_items.json——先跑 gt_review.py init 导入预标清单。")
        return None, None
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    meta = {"src_meta": doc.get("src_meta", {}), "video": doc.get("video", ""),
            "columns": doc.get("columns", []), "has_seg": doc.get("has_seg", False)}
    return doc["items"], meta


def select_items(items: list, args: argparse.Namespace) -> list:
    """按 --seg/--verdicts/--start/--end 过滤条目（返回 (idx, it) 对，idx=work 全局序号）。

    --time-anchor actual 时：过滤/出图/命名均以 actual_t_s（双记真实打牌时刻）为锚，
    无 actual_t_s 的条目跳过（不硬造锚点）。"""
    verdicts = {v.strip() for v in str(args.verdicts).split(",") if v.strip()}
    want_pending = "pending" in verdicts
    named = verdicts - {"pending", "all"}
    anchor_actual = getattr(args, "time_anchor", "entry") == "actual"
    picked = []
    for i, it in enumerate(items):
        if args.seg and it.get("seg", "") != args.seg:
            continue
        v = it.get("verdict")
        if "all" in verdicts:
            pass
        elif want_pending and v is None:
            pass
        elif v in named:
            pass
        else:
            continue
        if anchor_actual and it.get("actual_t_s") is None:
            continue
        t_eff = float(it["actual_t_s"]) if anchor_actual else it["t_s"]
        if args.start is not None and t_eff < float(args.start):
            continue
        if args.end is not None and t_eff > float(args.end):
            continue
        picked.append((i, it))
    return picked


def anchor_t(it: dict, time_anchor: str = "entry") -> float:
    """条目出图锚时刻：entry=条名 t_s（v1 默认）；actual=双记真实打牌时刻（缺 actual 回退条名）。"""
    if time_anchor == "actual" and it.get("actual_t_s") is not None:
        return float(it["actual_t_s"])
    return it["t_s"]


def reject_holdout_pairs(picked: list, out: str, time_anchor: str = "entry") -> None:
    """留出段封存防线：任何待产出条目落入封存窗口即整体拒绝（不产任何文件）。
    触发时抛 HoldoutError——run() 统一转拒绝退出码。
    锚口径与出图一致（--time-anchor actual 按真实打牌时刻判窗，双保险两口径都查）。"""
    lo, hi = HOLDOUT_WINDOW
    bad = [it for _, it in picked
           if lo <= anchor_t(it, time_anchor) <= hi or lo <= it["t_s"] <= hi]
    if bad:
        raise HoldoutError(
            f"[FAIL] 留出段封存防线触发：{len(bad)} 条落在 [{lo:g},{hi:g}s] 封存窗口"
            f"（示例 t={bad[0]['t_s']:g}s）。留出段不抽条不出图不标注，"
            f"请改用 --start/--end 排除后重试。（请求输出目录未写入任何文件）")


class HoldoutError(Exception):
    """留出段封存防线触发（run() 捕获后转拒绝退出码）。"""


# ---------------------------------------------------------------------------
# 视频抽帧 + 时间条拼图（cv2 软依赖）
# ---------------------------------------------------------------------------

def _need_cv2() -> "module":
    try:
        import cv2  # noqa: PLC0415  (软依赖，用到才 import)
    except ImportError:
        print("[FAIL] 未安装 opencv-python（本工具唯一非标准库依赖）。")
        print("       安装: .venv/Scripts/python.exe -m pip install opencv-python")
        raise EnvironmentError("no opencv")
    return cv2


def open_video(cv2, video: str):
    """打开视频并校验可读。返回 VideoCapture（已定位帧 0）。"""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print(f"[FAIL] 视频打不开: {video}")
        raise EnvironmentError("video unreadable")
    return cap


def grab_frames(cv2, cap, t_s: float, n: int, fps: float, total: int) -> list:
    """取 t_s+FRAMES_LO ~ t_s+FRAMES_HI 等距 n 帧，统一缩放 512×288
    （BGR 图列表；取不到的帧为 None）。"""
    offsets = [FRAMES_LO + (FRAMES_HI - FRAMES_LO) * k / (n - 1) for k in range(n)]
    frames = []
    for off in offsets:
        ts = max(0.0, t_s + off)
        fi = int(round(ts * fps))
        frame = None
        if 0 <= fi < total:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok:
                frame = None
        if frame is not None and (frame.shape[1], frame.shape[0]) != (FRAME_W, FRAME_H):
            frame = cv2.resize(frame, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
        frames.append((ts, frame))
    return frames


def compose_strip(cv2, grabbed: list, n: int) -> "numpy.ndarray":
    """拼时间条：n≤5 横排（每帧 512×288，n=5 → 2560×288）；n>5 按 3 列网格。
    每帧左上角黄字时间戳 t=<秒>；缺帧画灰底（不中断整条）。"""
    def stamp(img, ts):
        cv2.putText(img, f"t={ts:.2f}s", (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, TS_COLOR_BGR, 2, cv2.LINE_AA)
    if n <= 5:
        cols = []
        for ts, f in grabbed:
            if f is None:
                f = _placeholder(cv2)
            stamp(f, ts)
            cols.append(f)
        import numpy as np  # noqa: PLC0415  cv2 已在则 numpy 必在
        return np.hstack(cols)
    # 网格模式（3 列）
    import numpy as np  # noqa: PLC0415
    rows = []
    for r0 in range(0, n, 3):
        row_imgs = []
        for ts, f in grabbed[r0:r0 + 3]:
            if f is None:
                f = _placeholder(cv2)
            stamp(f, ts)
            row_imgs.append(f)
        while len(row_imgs) < 3:
            row_imgs.append(_placeholder(cv2))
        rows.append(np.hstack(row_imgs))
    return np.vstack(rows)


def _placeholder(cv2):
    import numpy as np  # noqa: PLC0415
    ph = np.full((FRAME_H, FRAME_W, 3), 96, dtype="uint8")
    cv2.putText(ph, "NO FRAME", (120, FRAME_H // 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return ph


def strip_name(t_s: float) -> str:
    """条图命名（接口冻结）：strip_t<g>s.jpg，%g 去尾零。"""
    return f"strip_t{t_s:g}s.jpg"


# ---------------------------------------------------------------------------
# 判定表 CSV（apply_verdicts 契约预填）
# ---------------------------------------------------------------------------

def judge_rows(picked: list) -> list:
    """从 (idx, it) 生成判定表行——前五列预填，后四列留空待用户。"""
    rows = []
    for i, it in picked:
        rows.append({"条号": i + 1, "idx": i, "t_s": f"{it['t_s']:g}",
                     "预标牌名": it.get("tile", ""), "预标owner": it.get("owner", ""),
                     "判定": "", "改后牌名": "", "改后owner": "", "note": ""})
    return rows


def write_judge_csv(path: str, rows: list) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=JUDGE_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def write_readme(path: str, batch_dir_name: str, picked: list, args, video: str) -> None:
    time_anchor = getattr(args, "time_anchor", "entry")
    lo = min(anchor_t(it, time_anchor) for _, it in picked) if picked else 0
    hi = max(anchor_t(it, time_anchor) for _, it in picked) if picked else 0
    anchor_txt = ("锚=双记真实打牌时刻 actual_t_s（条名时刻见判定表 t_s 列）"
                  if time_anchor == "actual" else "锚=条名时刻 t_s")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"""盲判 strip 包 {batch_dir_name}（{TOOL_VERSION}，生成于 {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}）

本批条目: {len(picked)} 条（锚时刻 {lo:g}~{hi:g}s，seg 过滤={args.seg or "无"}，verdict 过滤={args.verdicts}，{anchor_txt}）
条图窗口: 锚-1.5s ~ 锚+1.0s 共 {args.frames} 帧（黄字时间戳，帧序时间递增）
work 来源: {os.path.abspath(args.work)}（只读未动）
视频: {os.path.abspath(video)}

判定标准（第九/十轮沿用，AI 零代判）:
  留   = 人和牌名都看清了（条号填 keep）
  删   = 明确没有打牌动作（填 delete）
  不确定删 = 有动作但看不清牌名（填 不确定删）
  改   = 牌名或归属错了（填 edit + 改后牌名/改后owner 列；owner 存疑填 unknown）

填表规则: 只填 判定/改后牌名/改后owner/note 四列；前五列是落库防呆键，不要改。
条号是校对工作目录的全局序号（第几条），分批不重编。

落库命令（四元断言防呆）:
  .venv/Scripts/python.exe -X utf8 tools/gt_review/apply_verdicts.py --work {os.path.abspath(args.work)} --file <本目录>/判定表.csv --dry-run
  （dry-run 无误后去掉 --dry-run 正式落库）
""")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="make_strips.py",
        description="盲判 strip 包生成（5 帧时间条 + apply_verdicts 判定表；接口冻结 v1）")
    ap.add_argument("--work", required=True, help="校对工作目录（gt_items.json 只读）")
    ap.add_argument("--video", required=True, help="视频文件路径（只读抽帧）")
    ap.add_argument("--out", required=True, help="输出目录（batch_<k>/ 产物落这里）")
    ap.add_argument("--seg", default=DEFAULTS["seg"], help="只出指定段（如 160-260；缺省全部）")
    ap.add_argument("--verdicts", default=DEFAULTS["verdicts"],
                    help=f"条目判定状态过滤（缺省 {DEFAULT_VERDICTS}）："
                         f"pending / keep,edit（存活，中央评测用）/ all / 逗号组合")
    ap.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"],
                    help=f"每批条图数（缺省 {DEFAULT_BATCH_SIZE}，第九/十轮实测吞吐）")
    ap.add_argument("--frames", type=int, default=DEFAULTS["frames"],
                    help=f"每条帧数（缺省 {DEFAULT_FRAMES}；≤5 横排 2560px，>5 3列网格；密集仲裁用 --frames 9）")
    ap.add_argument("--start", type=float, default=DEFAULTS["start"], help="只出 t_s≥start 的条目")
    ap.add_argument("--end", type=float, default=DEFAULTS["end"], help="只出 t_s≤end 的条目")
    ap.add_argument("--limit", type=int, default=DEFAULTS["limit"],
                    help="最多出多少条（0=不限；验收样例用）")
    ap.add_argument("--time-anchor", choices=("entry", "actual"), default="entry",
                    help="出图锚时刻（v1.1 增补，默认 entry=条名 t_s 向后兼容）："
                         "actual=双记真实打牌时刻 actual_t_s（无该字段的条目跳过；"
                         "条图命名/窗口/留出段判窗均按锚时刻，判定表 t_s 列仍=条名时刻防呆键不动）")
    return ap


def run(args: argparse.Namespace) -> int:
    if args.frames < 2:
        print("[FAIL] --frames 至少 2 帧（时间条语义）。")
        return EXIT_REJECT
    if args.batch_size < 1:
        print("[FAIL] --batch-size 至少 1。")
        return EXIT_REJECT
    work_abs = os.path.abspath(args.work)
    out_abs = os.path.abspath(args.out)
    if out_abs == work_abs or out_abs.startswith(work_abs + os.sep):
        print("[FAIL] --out 不能落在 --work 里面（work 只读纪律）。")
        return EXIT_REJECT
    if not os.path.isfile(args.video):
        print(f"[FAIL] 找不到视频: {args.video}")
        return EXIT_ENV

    items, meta = load_work(args.work)
    if items is None:
        return EXIT_REJECT
    time_anchor = getattr(args, "time_anchor", "entry")
    picked = select_items(items, args)
    if not picked:
        print(f"[FAIL] 过滤后没有条目（verdicts={args.verdicts}, seg={args.seg or '无'}, "
              f"start={args.start}, end={args.end}, time_anchor={time_anchor}）。")
        return EXIT_REJECT
    try:
        reject_holdout_pairs(picked, out_abs, time_anchor)
    except HoldoutError as e:
        print(str(e))
        return EXIT_REJECT
    if args.limit and args.limit > 0:
        picked = picked[:args.limit]

    try:
        cv2 = _need_cv2()
        cap = open_video(cv2, args.video)
    except EnvironmentError:
        return EXIT_ENV
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    os.makedirs(out_abs, exist_ok=True)
    batches = [picked[i:i + args.batch_size] for i in range(0, len(picked), args.batch_size)]
    made = 0
    for bi, batch in enumerate(batches, 1):
        bdir = os.path.join(out_abs, f"batch_{bi}")
        os.makedirs(bdir, exist_ok=True)
        for i, it in batch:
            t_anchor = anchor_t(it, time_anchor)
            grabbed = grab_frames(cv2, cap, t_anchor, args.frames, fps, total)
            strip = compose_strip(cv2, grabbed, args.frames)
            cv2.imwrite(os.path.join(bdir, strip_name(t_anchor)), strip)
            made += 1
        write_judge_csv(os.path.join(bdir, "判定表.csv"), judge_rows(batch))
        write_readme(os.path.join(bdir, "README.txt"), f"batch_{bi}", batch, args, args.video)
        print(f"[OK] batch_{bi}: {len(batch)} 张条图 + 判定表.csv + README.txt -> {bdir}")
    cap.release()

    seg_stat = {}
    for _, it in picked:
        seg = it.get("seg", "") or infer_seg(it["t_s"])
        seg_stat[seg] = seg_stat.get(seg, 0) + 1
    print(f"[OK] 共 {made} 条 / {len(batches)} 批（seg 分布 {seg_stat}）；"
          f"判定表前五列已按 work 预填（条号=work 全局序号，四元断言对齐 apply_verdicts）。")
    print(f"     下一步: 用户盲判填表 -> apply_verdicts.py --work {work_abs} --file <批目录>/判定表.csv")
    return EXIT_OK


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
