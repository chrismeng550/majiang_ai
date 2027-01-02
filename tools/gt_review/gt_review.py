# -*- coding: utf-8 -*-
"""GT 校对工具（新3 · 改版 v2）—— 逐条校对 GEMMA 预标清单，产出 gt_checked_v1。

改版要点（对齐 GT校对协议_v2.md 与派工单改版清单）
----------------------------------------------------
1. 命名改版：导出产物 gt_checked_v1（JSON gt_version 字段值），文件名
   `{out}_gt_checked_{seg}_gt_v1.json`（对齐 DS A/B 引用 gt_checked_60-160_gt_v1.json），
   废止旧候选叫法（gt_v2 专指 GEMMA 扩段预标，校对产物不得混用该词）。
2. owner 未核防线（协议 v2 §2 owner 逐条核）：未核条目**进候选但逐条标记**
   `owner_unverified=true`，导出 JSON 文件头 `owner_unverified_declaration` 显式声明条数；
   未校条目（--allow-pending 保留）判定列留空、单独计数，绝不静默。
3. 扩段适配：CSV 可选 `seg` 列（11 列），缺列时按 t_s 推断（<160→60-160 / [160,260)→160-260 /
   ≥260→260-360）；JSON 兼容 gt_v1（passes.pass.events）与 gt_v2 扩段（passes.pass.seg.events）；
   `review --seg` 按段过滤。
4. 独立事件计数：`count-events` 子命令，跨 pass（牌名,t±2s）一对一 used 最近匹配去重
   （协议 v2 §1 口径，两趟）。
5. 留出段防线：导入条目 t∈[280,320] 直接拒收（留出段封存，上游漏剔除时工具兜底）。
6. 存疑约定（协议 §4/§5）：owner 存疑填 `unknown`；仲裁位 `arb` ∈ {空, disputed, arbitrated}。

定位：纯离线 CLI，只依赖 Python 标准库。只读导入 GEMMA 预标（原文件零写入），
进度存 --work 目录。不碰生产链路、不碰留出段。

三步上手（大白话见同目录 README.md）
------------------------------------
    1) 导入:  .venv/Scripts/python.exe -X utf8 tools/gt_review/gt_review.py init --src <GEMMA清单.csv> --work work_A
    2) 校对:  .venv/Scripts/python.exe -X utf8 tools/gt_review/gt_review.py review --work work_A [--video 麻将素材1.mp4] [--seg 160-260]
       （中断后重跑同一条命令即从上次的条目继续）
    3) 导出:  .venv/Scripts/python.exe -X utf8 tools/gt_review/gt_review.py export --work work_A --out work_A/export_A --reviewer 名字
       产出 {out}.json（双人对比用全量）+ 每 seg 一个 {out}_gt_checked_{seg}_gt_v1.json + {out}_校对后.csv

对接字段（GT校对协议_v2.md §5 冻结，双方不得改名）
--------------------------------------------------
    pass[,seg],t_s,tile,owner,owner_source,conf,needs_tile,needs_owner_check,用户判定(留/删/改),改后值
    - 改后值格式: tile=3条 / owner=上家 / tile=3条;owner=上家（k=v 分号分隔，可只改一个）
    - owner 存疑填 unknown（不是 ?）
    - 补漏: pass 照抄、t_s 精确到秒、写清谁打的什么牌（owner_source=manual_add、conf=user）
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime

# Windows 控制台 GBK 兜底：全部按 UTF-8 输出
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

WINDOW_S = 2.0          # 视频对照提示窗口：t_s 前后各 2 秒（派工单要求）
MATCH_WINDOW_S = 2.0    # 独立事件计数/双人补漏匹配窗口（协议 v2 §1：t±2s）
GT_REVIEW_FLAG = "MAHJONG_GT_REVIEW_TOOL"   # flags.py 已登记，默认关
HOLDOUT_WINDOW = (280.0, 320.0)             # 留出段封存窗口：导入条目落入即拒收（只判数值，不读任何留出段数据）
GT_CHECKED_VERSION_DEFAULT = "gt_v1"        # 校对产物版本（gt_checked_<seg>_<version>.json）

# 协议 v2 §5 冻结字段（双方不得改名）。seg 列可选：首段 10 列，扩段 11 列。
CSV_COLUMNS_BASE = ["pass", "t_s", "tile", "owner", "owner_source", "conf",
                    "needs_tile", "needs_owner_check", "用户判定(留/删/改)", "改后值"]
CSV_COLUMNS_SEG = ["pass", "seg", "t_s", "tile", "owner", "owner_source", "conf",
                   "needs_tile", "needs_owner_check", "用户判定(留/删/改)", "改后值"]
ARB_COLUMN = "arb"      # 仲裁回填位（协议 §5）：空 / disputed / arbitrated
VERDICTS = ("keep", "delete", "edit")
VERDICT_CN = {"keep": "留", "delete": "删", "edit": "改"}


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _flag_open() -> bool:
    """工具内本地开关读取（与 mahjong.flags.env_flag 同语义；不 import 生产包，保持工具独立）。"""
    return str(os.environ.get(GT_REVIEW_FLAG, "0")).strip().lower() not in ("0", "false", "off", "no", "")


def infer_seg(t_s: float) -> str:
    """seg 列缺省时按 t_s 推断（边界与 GEMMA 扩段一致：160/260/360/460）。"""
    if t_s < 160.0:
        return "60-160"
    if t_s < 260.0:
        return "160-260"
    if t_s < 360.0:
        return "260-360"
    if t_s < 460.0:
        return "360-460"
    return "460-560"


def seg_from_range(seg_range) -> str:
    """JSON 顶层 seg 数值区间 [360.0, 460.0] -> 段名 '360-460'。"""
    try:
        lo, hi = float(seg_range[0]), float(seg_range[1])
        return f"{lo:g}-{hi:g}"
    except (TypeError, ValueError, IndexError):
        return ""


def reject_holdout(items: list, src: str) -> None:
    """留出段封存防线：任何条目落入 [280,320] 即拒收（上游漏剔除时工具兜底）。"""
    lo, hi = HOLDOUT_WINDOW
    bad = [it for it in items if lo <= it["t_s"] <= hi]
    if bad:
        raise SystemExit(
            f"[FAIL] 留出段封存防线触发：{src} 中有 {len(bad)} 条落在 [{lo:g},{hi:g}s] 留出段窗口"
            f"（示例 t={bad[0]['t_s']:g}s）。留出段不标注不进 GT，请上游剔除后再导入。")


# ---------------------------------------------------------------------------
# 改后值 / 导入（只读 GEMMA 原文件）
# ---------------------------------------------------------------------------

def parse_edits(text: str) -> dict:
    """解析改后值: 'tile=3条;owner=上家' -> {'tile': '3条', 'owner': '上家'}（协议 §5 格式）。"""
    edits = {}
    for part in str(text or "").replace("；", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"改后值片段缺 '=': {part!r}（格式 tile=3条;owner=上家）")
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        if k not in ("owner", "tile"):
            raise ValueError(f"改后值只允许改 owner/tile，收到 {k!r}")
        if not v:
            raise ValueError(f"改后值 {k}= 右侧为空")
        edits[k] = v
    return edits


def format_edits(edits: dict) -> str:
    """导出改后值列：按协议 §5 示例顺序 tile 在前 owner 在后。"""
    parts = []
    if "tile" in edits:
        parts.append(f"tile={edits['tile']}")
    if "owner" in edits:
        parts.append(f"owner={edits['owner']}")
    return ";".join(parts)


def _seg_of(row: dict, has_seg: bool, t_s: float) -> str:
    if has_seg:
        return str(row.get("seg", "")).strip() or infer_seg(t_s)
    return infer_seg(t_s)


def load_gemma_csv(path: str) -> tuple:
    """读 GEMMA 校对清单 CSV（utf-8-sig 吃 BOM）。返回 (items, columns, has_seg)。

    表头扩展兼容：允许多出未知列（DictReader 按列名取值，其余忽略）；
    seg 列可选，缺列按 t_s 推断。"""
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        has_seg = "seg" in fieldnames
        required = [c for c in CSV_COLUMNS_BASE if c not in fieldnames]
        if required:
            raise SystemExit(f"[FAIL] CSV 缺少协议 §5 约定列: {required}（表头需与 GT校对协议_v2.md §5 一致）")
        items = []
        for row in reader:
            verdict_raw = (row.get("用户判定(留/删/改)") or "").strip()
            verdict = {"留": "keep", "删": "delete", "改": "edit"}.get(verdict_raw)
            t_s = float(row["t_s"])
            items.append({
                "pass_id": (row.get("pass") or "").strip(),
                "seg": _seg_of(row, has_seg, t_s),
                "src_index": len(items),
                "t_s": t_s,
                "tile": (row.get("tile") or "").strip(),
                "owner": (row.get("owner") or "").strip(),
                "owner_source": (row.get("owner_source") or "").strip(),
                "conf": (row.get("conf") or "").strip(),
                "needs_tile": (row.get("needs_tile") or "").strip().upper() == "Y",
                "needs_owner_check": (row.get("needs_owner_check") or "").strip().upper() == "Y",
                "arb": (row.get(ARB_COLUMN) or "").strip(),
                "verdict": verdict,
                "edited": parse_edits(row.get("改后值") or "") if verdict == "edit" else {},
            })
    return items, fieldnames, has_seg


def _ev_to_item(ev: dict, pass_id: str, seg: str, i: int) -> dict:
    return {
        "pass_id": pass_id,
        "seg": seg,
        "src_index": i,
        "t_s": float(ev["t"]),
        "tile": str(ev.get("tile", "")).strip(),
        "owner": str(ev.get("owner", "")).strip(),
        "owner_source": str(ev.get("owner_source", "")).strip(),
        "conf": str(ev.get("conf", "")).strip(),
        "needs_tile": bool(ev.get("needs_tile", False)),
        "needs_owner_check": bool(ev.get("needs_owner_check", False)),
        "arb": str(ev.get("arb", "") or "").strip(),
        "verdict": None,
        "edited": {},
    }


def load_gemma_json(path: str) -> tuple:
    """读 GEMMA 预标 JSON。兼容三种结构（协议 v2 版本链）：
    gt_v1:      passes{pass_id: {events: [...]}}
    gt_v2 扩段: passes{pass_id: {seg: {events: [...]}}}
    gt_v3 抽查: passes{pass_id: {events: [...]}} + 顶层 seg 数值区间 [360.0, 460.0]
    返回 (items, gt_version)。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    gt_version = str(data.get("gt_version", ""))
    # 顶层 seg 数值区间（gt_v3 形态）优先：平铺事件的段名取自它，不做 per-event 推断
    top_seg = seg_from_range(data.get("seg")) if isinstance(data.get("seg"), (list, tuple)) else ""
    passes = data.get("passes", {})
    items = []
    for pass_id, block in passes.items():
        if "events" in block:                      # gt_v1 / gt_v3 平铺
            for i, ev in enumerate(block["events"]):
                seg = top_seg or infer_seg(float(ev["t"]))
                items.append(_ev_to_item(ev, pass_id, seg, i))
        else:                                      # gt_v2 扩段：pass -> seg -> {events}
            for seg, sub in block.items():
                for i, ev in enumerate(sub.get("events", [])):
                    items.append(_ev_to_item(ev, pass_id, str(seg), i))
    return items, gt_version


def cmd_init(args) -> None:
    src = os.path.abspath(args.src)
    if not os.path.isfile(src):
        raise SystemExit(f"[FAIL] 找不到预标文件: {src}")
    work = os.path.abspath(args.work)
    if os.path.exists(os.path.join(work, "gt_items.json")) and not args.force:
        raise SystemExit(f"[FAIL] {work} 里已有校对进度（断点保护）。要重开请加 --force（会清空旧进度）。")
    ext = os.path.splitext(src)[1].lower()
    if ext == ".csv":
        items, columns, has_seg = load_gemma_csv(src)
        src_version = "csv:" + ("seg" if has_seg else "noseg")
    elif ext == ".json":
        items, src_version = load_gemma_json(src)
        columns = CSV_COLUMNS_BASE
        has_seg = "seg" in columns
    else:
        raise SystemExit(f"[FAIL] 只支持 .csv / .json，收到 {ext}（GEMMA 原文件保持只读，未改动）")
    reject_holdout(items, src)          # 留出段封存防线
    os.makedirs(work, exist_ok=True)
    src_meta = {"src": src, "src_sha256": _sha256(src), "imported_at": _now(),
                "src_format": ext, "src_gt_version": src_version}
    with open(os.path.join(work, "gt_items.json"), "w", encoding="utf-8") as f:
        json.dump({"src_meta": src_meta, "video": args.video or "", "columns": columns,
                   "has_seg": has_seg, "items": items}, f, ensure_ascii=False, indent=1)
    save_progress(work, cursor=0)
    seg_stat = {}
    for it in items:
        seg_stat[it["seg"]] = seg_stat.get(it["seg"], 0) + 1
    print(f"[OK] 导入 {len(items)} 条预标 -> {work}")
    print(f"     来源(只读未动): {src} (gt_version={src_version})")
    print(f"     seg 分布: {seg_stat}")
    print(f"     下一步: python tools/gt_review/gt_review.py review --work {work}")


def save_progress(work: str, cursor: int) -> None:
    items = load_items(work)
    done = sum(1 for it in items if it["verdict"] is not None)
    with open(os.path.join(work, "progress.json"), "w", encoding="utf-8") as f:
        json.dump({"cursor": cursor, "done": done, "total": len(items),
                   "updated_at": _now()}, f, ensure_ascii=False, indent=1)


def load_items(work: str) -> list:
    with open(os.path.join(work, "gt_items.json"), "r", encoding="utf-8") as f:
        return json.load(f)["items"]


def load_doc(work: str) -> dict:
    with open(os.path.join(work, "gt_items.json"), "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# owner 未核判定（协议 v2 §2：owner 逐条核，无抽查豁免）
# ---------------------------------------------------------------------------

def owner_unverified(it: dict) -> bool:
    """owner 未人工确认的判定（保守口径）：
    - 未校条目（verdict=None，allow-pending 保留）：未核；
    - GEMMA 明示归属待核（needs_owner_check=Y）且用户没有改 owner（keep / 只改 tile）：未核；
    - 其余（edit 改了 owner，或 needs_owner_check=N 的 keep/delete）：已核（delete 无 owner 概念）。"""
    if it["verdict"] is None:
        return True
    if it["verdict"] == "delete":
        return False
    if it["verdict"] == "edit" and "owner" in it.get("edited", {}):
        return False
    return bool(it["needs_owner_check"])


def unverified_report(items: list) -> dict:
    alive = [it for it in items if it["verdict"] in ("keep", "edit") or it["verdict"] is None]
    unv = [it for it in alive if owner_unverified(it)]
    kept_unverified = [it for it in alive if it["verdict"] is None]
    flagged = [it for it in alive if it["verdict"] is not None and owner_unverified(it)]
    return {"alive": len(alive),
            "owner_unverified_count": len(unv),
            "kept_unverified_count": len(kept_unverified),
            "flagged_unverified_count": len(flagged)}


# ---------------------------------------------------------------------------
# 校对会话（类形式暴露给 selfcheck 非交互驱动）
# ---------------------------------------------------------------------------

class ReviewSession:
    """逐条校对状态机。selfcheck 直接调方法；CLI review 循环包在外面。"""

    def __init__(self, work: str, video: str = "", seg: str = ""):
        self.work = os.path.abspath(work)
        doc = load_doc(self.work)
        self.src_meta = doc["src_meta"]
        self.items = doc["items"]
        self.columns = doc.get("columns", CSV_COLUMNS_BASE)
        self.has_seg = doc.get("has_seg", "seg" in self.columns)
        self.video = video or doc.get("video", "")
        self.seg_filter = seg.strip()
        prog_path = os.path.join(self.work, "progress.json")
        self.cursor = 0
        if os.path.isfile(prog_path):          # 断点续校
            with open(prog_path, "r", encoding="utf-8") as f:
                prog = json.load(f)
            self.cursor = int(prog.get("cursor", 0))

    def view(self) -> list:
        """当前视图（--seg 过滤后）的条目索引列表。"""
        if not self.seg_filter:
            return list(range(len(self.items)))
        return [i for i, it in enumerate(self.items) if it["seg"] == self.seg_filter]

    # -- 状态写操作 ----------------------------------------------------------
    def set_verdict(self, idx: int, verdict: str, edited: dict | None = None, note: str = "") -> None:
        if verdict not in VERDICTS:
            raise ValueError(f"判定只能是 keep/delete/edit，收到 {verdict!r}")
        it = self.items[idx]
        it["verdict"] = verdict
        if verdict == "edit":
            if not edited:
                raise ValueError("edit 必须带改后值（tile=...;owner=...）")
            it["edited"] = dict(edited)
        elif verdict == "keep":
            it["edited"] = {}
        if note:
            it["note"] = note
        self.save(cursor=idx + 1 if idx + 1 <= len(self.items) else idx)

    def add_item(self, pass_id: str, t_s: float, tile: str, owner: str, seg: str = "",
                 owner_source: str = "manual_add", conf: str = "user") -> int:
        idx = len(self.items)
        self.items.append({
            "pass_id": pass_id, "seg": seg.strip() or infer_seg(float(t_s)),
            "src_index": None, "t_s": float(t_s),
            "tile": tile.strip(), "owner": owner.strip(),
            "owner_source": owner_source, "conf": conf,
            "needs_tile": tile.strip() in ("", "?", "看不清"),
            "needs_owner_check": False,
            "arb": "",
            "verdict": "keep", "edited": {}, "note": "补漏新增",
        })
        self.save()
        return idx

    def counts(self) -> dict:
        c = {"total": len(self.items), "keep": 0, "delete": 0, "edit": 0, "pending": 0, "added": 0}
        for it in self.items:
            if it.get("src_index") is None:
                c["added"] += 1
            if it["verdict"] in VERDICTS:
                c[it["verdict"]] += 1
            else:
                c["pending"] += 1
        return c

    def save(self, cursor: int | None = None) -> None:
        if cursor is not None:
            self.cursor = cursor
        with open(os.path.join(self.work, "gt_items.json"), "w", encoding="utf-8") as f:
            json.dump({"src_meta": self.src_meta, "video": self.video, "columns": self.columns,
                       "has_seg": self.has_seg, "items": self.items}, f, ensure_ascii=False, indent=1)
        save_progress(self.work, self.cursor)

    # -- 视频对照提示 --------------------------------------------------------
    def video_hint(self, it: dict) -> str:
        t = it["t_s"]
        base = f"跳到 {t:g}s，重点看 {max(0.0, t - WINDOW_S):g}~{t + WINDOW_S:g}s（前后各2秒）"
        if self.video:
            name = os.path.basename(self.video)
            return f"[视频对照] {name} -> {base}"
        return f"[视频对照] 未配视频路径（--video 可配） -> {base}"

    def open_video(self) -> str:
        """o 命令：用系统默认播放器打开视频。受 MAHJONG_GT_REVIEW_TOOL 门控（默认关）。
        调用路径由 selfcheck 的 mock os.startfile 证明；人工验证步骤见 README。"""
        if not _flag_open():
            return f"[提示] 打开视频动作默认关。设 {GT_REVIEW_FLAG}=1 后再用 o 命令。"
        if not self.video or not os.path.isfile(self.video):
            return "[提示] 未配置视频路径或文件不存在（init --video 或 review --video）。"
        os.startfile(self.video)  # noqa: S606 - Windows 默认播放器，仅工具内使用
        return f"[OK] 已用系统默认播放器打开: {self.video}（请手动拖到提示时间点）"

    # -- 导出 ---------------------------------------------------------------
    def export(self, out_prefix: str, reviewer: str = "",
               checked_version: str = GT_CHECKED_VERSION_DEFAULT,
               exact_filename: bool = False) -> list:
        """导出三件套（不改 GEMMA 原文件；协议 v2 §5 命名）：
        <prefix>.json                          双人对比用全量判定（items/changelog/owner_unverified 声明）
        gt_checked_<seg>_<ver>.json            GT 校对产物。缺省前缀模式 <prefix>_gt_checked_...；
                                               --exact-filename 精确模式=文件名恰为 gt_checked_<seg>_<ver>.json
                                               （对齐派工单"文件名精确"要求，前缀不得再叠加）
        <prefix>_校对后.csv                    协议 §5 表头（含 seg 时 11 列）+ arb 回填列（精确模式下命名
                                               gt_checked_<seg>_<ver>_校对后.csv）
        """
        out_prefix = os.path.abspath(out_prefix)
        os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
        changelog = []
        for it in self.items:
            rec = {"pass_id": it["pass_id"], "seg": it["seg"], "src_index": it["src_index"],
                   "t_s": it["t_s"], "action": it["verdict"] or "kept_unverified",
                   "owner_unverified": owner_unverified(it),
                   "at": _now(), "reviewer": reviewer}
            if it["verdict"] == "delete":
                rec["old"] = {"t": it["t_s"], "tile": it["tile"], "owner": it["owner"]}
            elif it["verdict"] == "edit":
                rec["old"] = {"t": it["t_s"], "tile": it["tile"], "owner": it["owner"]}
                rec["new"] = {"t": it["t_s"],
                              "tile": it["edited"].get("tile", it["tile"]),
                              "owner": it["edited"].get("owner", it["owner"])}
            elif it["verdict"] == "keep" and it.get("src_index") is None:
                rec["new"] = {"t": it["t_s"], "tile": it["tile"], "owner": it["owner"],
                              "owner_source": it["owner_source"], "conf": it["conf"]}
            changelog.append(rec)

        ur = unverified_report(self.items)
        declaration = {
            "rule": "协议 v2 §2 owner 逐条核（无抽查豁免）；未核条目进候选但逐条标记 owner_unverified=true，不静默",
            "owner_unverified_definition": (
                "未校条目(allow-pending 保留)；或 GEMMA needs_owner_check=Y 而校对未改 owner 的条目"),
            "owner_unverified_count": ur["owner_unverified_count"],
            "kept_unverified_count": ur["kept_unverified_count"],
            "flagged_unverified_count": ur["flagged_unverified_count"],
        }
        full = {
            "tool": "tools/gt_review v2",
            "reviewer": reviewer,
            "exported_at": _now(),
            "src_meta": self.src_meta,
            "video": self.video,
            "columns": self.columns,
            "has_seg": self.has_seg,
            "counts": self.counts(),
            "owner_unverified_declaration": declaration,
            "items": self.items,
            "changelog": changelog,
        }
        full_path = out_prefix + ".json"
        with open(full_path, "w", encoding="utf-8") as f:
            json.dump(full, f, ensure_ascii=False, indent=1)

        # 每 seg 一个 gt_checked_<seg>_<version>.json（协议 §5：GT 生成命名）
        seg_passes: dict = {}
        for it in self.items:
            if it["verdict"] == "delete":
                continue
            ev = {"t": it["t_s"],
                  "tile": it["edited"].get("tile", it["tile"]) if it["verdict"] == "edit" else it["tile"],
                  "owner": it["edited"].get("owner", it["owner"]) if it["verdict"] == "edit" else it["owner"],
                  "owner_source": it["owner_source"],
                  "conf": it["conf"],
                  "needs_tile": bool(it["needs_tile"]),
                  "needs_owner_check": bool(it["needs_owner_check"]),
                  "arb": it.get("arb", ""),
                  "owner_unverified": owner_unverified(it)}
            if it.get("actual_t_s") is not None:
                ev["actual_t_s"] = it["actual_t_s"]  # 双记Y：实际打牌时刻（条名 t_s 之外，新3 第十三轮 X+Y 方案）
            if it["verdict"] == "edit":
                ev["edited_fields"] = sorted(it["edited"].keys())
            seg_passes.setdefault(it["seg"], {}).setdefault(it["pass_id"], []).append(ev)
        cand_paths = []
        out_dir = os.path.dirname(out_prefix) or "."
        for seg, by_pass in sorted(seg_passes.items()):
            cand = {
                "gt_version": "gt_checked_v1",
                "checked_version": checked_version,
                "file_naming": "gt_checked_<seg>_<checked_version>.json（协议 v2 §5，对齐 gt_checked_60-160_gt_v1.json）",
                "derived_from": {"gt_version": self.src_meta.get("src_gt_version", "gt_v1"),
                                 "src": self.src_meta["src"], "src_sha256": self.src_meta["src_sha256"]},
                "video": os.path.basename(self.video) if self.video else "",
                "seg": seg,
                "protocol": "半自动预标+用户校对(gt_review v2)；只标打牌事件(时间,打牌者,牌名)；每事件=一次打牌",
                "owner_unverified_declaration": declaration,
                "passes": {pid: {"events": evs} for pid, evs in by_pass.items()},
                "changelog": [r for r in changelog if r["seg"] == seg],
            }
            if exact_filename:
                # 精确模式：文件名恰为 gt_checked_<seg>_<version>.json（不得再叠加任何前缀）
                cand_path = os.path.join(out_dir, f"gt_checked_{seg}_{checked_version}.json")
            else:
                cand_path = f"{out_prefix}_gt_checked_{seg}_{checked_version}.json"
            with open(cand_path, "w", encoding="utf-8") as f:
                json.dump(cand, f, ensure_ascii=False, indent=1)
            cand_paths.append(cand_path)

        csv_path = out_prefix + "_校对后.csv"
        if exact_filename:
            csv_path = os.path.join(out_dir, f"gt_checked_{sorted(seg_passes)[0]}_{checked_version}_校对后.csv") if len(seg_passes) == 1 else csv_path
        columns = (list(self.columns) if self.has_seg else list(CSV_COLUMNS_BASE))
        if ARB_COLUMN not in columns:
            columns = columns + [ARB_COLUMN]
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(columns)
            for it in self.items:
                verdict_raw = VERDICT_CN.get(it["verdict"], "") if it["verdict"] else ""
                edits_txt = format_edits(it["edited"]) if it["verdict"] == "edit" else ""
                if it["verdict"] == "keep" and it.get("src_index") is None:
                    edits_txt = format_edits({"tile": it["tile"], "owner": it["owner"]})  # 补漏行：新增值进改后值列
                base = {"pass": it["pass_id"], "t_s": f"{it['t_s']:g}", "tile": it["tile"],
                        "owner": it["owner"], "owner_source": it["owner_source"], "conf": it["conf"],
                        "needs_tile": "Y" if it["needs_tile"] else "",
                        "needs_owner_check": "Y" if it["needs_owner_check"] else "",
                        "用户判定(留/删/改)": verdict_raw, "改后值": edits_txt,
                        ARB_COLUMN: it.get("arb", "")}
                if self.has_seg:
                    base["seg"] = it["seg"]
                w.writerow([base.get(c, "") for c in columns])
        return [full_path] + cand_paths + [csv_path]


# ---------------------------------------------------------------------------
# 独立事件计数（协议 v2 §1：校对后存活事件，跨 pass（牌名,t±2s）一对一带 used 去重，两趟口径）
# ---------------------------------------------------------------------------

def count_independent_events(items: list) -> dict:
    """存活事件（verdict in {keep,edit} 或 None→按原值存活）跨 pass 去重计数。
    匹配键 = tile 相等（'?' 只与 '?' 配）且 |Δt| ≤ 2s，一对一带 used 贪心最近（禁多对一）。
    两趟口径：以第一个 pass 为基准池，其余 pass 逐个与基准池未匹配项配对。"""
    alive = [it for it in items if it["verdict"] in ("keep", "edit") or it["verdict"] is None]
    passes = []
    for it in alive:
        if it["pass_id"] not in passes:
            passes.append(it["pass_id"])
    by_pass = {p: [it for it in alive if it["pass_id"] == p] for p in passes}
    base_pool = list(by_pass.get(passes[0], [])) if passes else []
    used = [False] * len(base_pool)
    pairs = []
    for other in passes[1:]:
        for it in by_pass[other]:
            best, best_dt = None, None
            for j, cand in enumerate(base_pool):
                if used[j] or cand["tile"] != it["tile"]:
                    continue
                dt = abs(cand["t_s"] - it["t_s"])
                if dt <= MATCH_WINDOW_S and (best_dt is None or dt < best_dt):
                    best, best_dt = j, dt
            if best is not None:
                used[best] = True
                pairs.append({"a": {"pass_id": base_pool[best]["pass_id"], "t_s": base_pool[best]["t_s"],
                                    "tile": base_pool[best]["tile"]},
                              "b": {"pass_id": it["pass_id"], "t_s": it["t_s"], "tile": it["tile"]}})
    unique = len(alive) - len(pairs)
    return {"alive_events": len(alive), "cross_pass_pairs": len(pairs),
            "independent_events": unique,
            "by_pass": {p: len(v) for p, v in by_pass.items()},
            "rule": f"协议 v2 §1：跨 pass（牌名,t±{MATCH_WINDOW_S:g}s）一对一带 used 最近匹配去重；两趟口径"}


# ---------------------------------------------------------------------------
# CLI 交互循环
# ---------------------------------------------------------------------------

HELP = """命令（单字母回车）:
  k  留（这条是对的）        d  删（这条不是打牌）       e  改（信息错了，填改后值）
  a  补漏（加一条漏掉的打牌） g <序号>  跳到第 n 条
  n / 回车 下一条            b 上一条                  v 重看本条信息
  o 打开视频（需 MAHJONG_GT_REVIEW_TOOL=1）             s 保存     w 看进度统计
  h 帮助                     q 保存并退出
改后值格式: tile=3条;owner=上家（分号分隔，可只改一个，比如只写 owner=上家；owner 存疑填 unknown）"""


def _fmt_item(idx: int, it: dict) -> str:
    marks = []
    if it["needs_tile"]:
        marks.append("待补牌名")
    if it["needs_owner_check"]:
        marks.append("待核归属")
    if it.get("src_index") is None:
        marks.append("补漏新增")
    mark_txt = ("  [" + "+".join(marks) + "]") if marks else ""
    seg_txt = f" seg={it['seg']}" if it.get("seg") else ""
    verdict_txt = VERDICT_CN.get(it["verdict"], "未校")
    if it["verdict"] == "edit":
        verdict_txt += " " + format_edits(it["edited"])
    return (f"第{idx + 1}条 [{it['pass_id']}{seg_txt}] t={it['t_s']:g}s 牌={it['tile'] or '?'} "
            f"谁打的={it['owner']} (来源={it['owner_source']}, 置信={it['conf']}){mark_txt}"
            f"  当前判定: {verdict_txt}")


def cmd_review(args) -> None:
    work = os.path.abspath(args.work)
    if not os.path.isfile(os.path.join(work, "gt_items.json")):
        raise SystemExit(f"[FAIL] {work} 没有校对进度，先跑 init 导入预标清单。")
    sess = ReviewSession(work, video=args.video or "", seg=args.seg or "")
    n = len(sess.items)
    view = sess.view()
    if args.seg and not view:
        raise SystemExit(f"[FAIL] --seg {args.seg} 在清单里没有条目。可用 seg: "
                         f"{sorted({it['seg'] for it in sess.items})}")
    c = sess.counts()
    seg_note = f"（--seg {args.seg} 过滤视图 {len(view)}/{n} 条）" if args.seg else ""
    print(f"[OK] 载入 {n} 条{seg_note}（已校 {c['keep'] + c['delete'] + c['edit']} 条），"
          f"从第 {sess.cursor + 1} 条继续。{HELP}")
    while True:
        if not view:
            print("[FAIL] 过滤视图为空。")
            return
        pos = min(sess.cursor, len(view) - 1)
        idx = view[pos]
        it = sess.items[idx]
        print("-" * 60)
        print(_fmt_item(idx, it))
        print(sess.video_hint(it))
        try:
            raw = input(f"[{pos + 1}/{len(view)}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            sess.save()
            print(f"\n[OK] 已保存进度到 {work}，重跑同命令可断点续校。")
            return
        cmd = raw.lower()
        try:
            if cmd in ("", "n"):
                sess.cursor = min(pos + 1, len(view) - 1)
                sess.save()
            elif cmd == "b":
                sess.cursor = max(pos - 1, 0)
                sess.save()
            elif cmd == "k":
                sess.set_verdict(idx, "keep")
                print(f"[OK] 第{idx + 1}条: 留")
                if it["needs_owner_check"]:
                    print("     [提醒] 此条 GEMMA 标记归属待核，直接留会记为 owner 未核"
                          "（协议 v2 owner 逐条核）。若已核对无误请忽略；不确定请 e 改 owner（存疑填 unknown）。")
                sess.cursor = min(pos + 1, len(view) - 1)
                sess.save()
            elif cmd == "d":
                sess.set_verdict(idx, "delete")
                print(f"[OK] 第{idx + 1}条: 删（导出时不进 GT，变更记录留痕）")
                sess.cursor = min(pos + 1, len(view) - 1)
                sess.save()
            elif cmd == "e":
                val = input("改后值（格式 tile=3条;owner=上家，可只改一个；owner 存疑填 unknown）> ").strip()
                edits = parse_edits(val)
                sess.set_verdict(idx, "edit", edited=edits)
                print(f"[OK] 第{idx + 1}条: 改 -> {edits}")
                sess.cursor = min(pos + 1, len(view) - 1)
                sess.save()
            elif cmd == "a":
                pid = input(f"pass 名（回车=照抄 {it['pass_id']}）> ").strip() or it["pass_id"]
                seg = input(f"seg 名（回车=照抄 {it['seg']}）> ").strip() or it["seg"]
                t_s = float(input("视频时间点秒数（如 87.5）> ").strip())
                tile = input("牌名（如 5条；看不清就写 ?）> ").strip()
                owner = input("谁打的（我/下家/对家/上家；存疑填 unknown）> ").strip()
                new_idx = sess.add_item(pid, t_s, tile, owner, seg=seg)
                print(f"[OK] 补漏新增第{new_idx + 1}条: [{pid}/{sess.items[new_idx]['seg']}] "
                      f"{t_s:g}s {tile or '?'} {owner or '?'}")
            elif cmd == "g":
                target = int(raw[1:].strip() or pos + 1) - 1
                sess.cursor = max(0, min(target, len(view) - 1))
                sess.save()
            elif cmd == "v":
                pass  # 重新打印本条（循环顶部自动打印）
            elif cmd == "o":
                print(sess.open_video())
            elif cmd == "s":
                sess.save()
                print(f"[OK] 已保存（第 {sess.cursor + 1} 条，断点续校就绪）")
            elif cmd == "w":
                c2 = sess.counts()
                ur = unverified_report(sess.items)
                print(f"进度: 共{c2['total']} 留{c2['keep']} 删{c2['delete']} 改{c2['edit']} "
                      f"补漏{c2['added']} 未决{c2['pending']}；owner 未核 {ur['owner_unverified_count']} 条"
                      f"（导出时会逐条标记并文件头声明）")
            elif cmd == "h":
                print(HELP)
            elif cmd == "q":
                sess.save()
                ur = unverified_report(sess.items)
                print(f"[OK] 已保存退出。当前 owner 未核 {ur['owner_unverified_count']} 条"
                      f"（导出时会逐条标记并文件头声明）。下一步导出: "
                      f"python tools/gt_review/gt_review.py export --work {work} --out {work}/export --reviewer 你的名字")
                return
            else:
                print("没看懂这个命令，h 看帮助。")
        except ValueError as e:
            print(f"[输入有误] {e}")
        except Exception as e:  # noqa: BLE001 - 交互循环兜底，进度已保存
            sess.save()
            print(f"[意外错误，进度已保存] {type(e).__name__}: {e}")


def cmd_export(args) -> None:
    work = os.path.abspath(args.work)
    if not os.path.isfile(os.path.join(work, "gt_items.json")):
        raise SystemExit(f"[FAIL] {work} 没有校对进度，先跑 init + review。")
    sess = ReviewSession(work, video=args.video or "")
    c = sess.counts()
    ur = unverified_report(sess.items)
    if c["pending"] and not args.allow_pending:
        raise SystemExit(f"[FAIL] 还有 {c['pending']} 条未校。先 review 走完；或加 --allow-pending"
                         f"（未校条目判定列留空、逐条标 owner_unverified=true、文件头声明计数，绝不静默进入）。")
    checked_version = args.checked_version or GT_CHECKED_VERSION_DEFAULT
    paths = sess.export(os.path.abspath(args.out), reviewer=args.reviewer,
                        checked_version=checked_version,
                        exact_filename=bool(getattr(args, "exact_filename", False)))
    print(f"[OK] 导出（gt_checked_v1 命名；GEMMA 原文件未动）:")
    for p in paths:
        print(f"     {p}")
    print(f"     统计: 共{c['total']} 留{c['keep']} 删{c['delete']} 改{c['edit']} 补漏{c['added']}"
          f"；owner 未核 {ur['owner_unverified_count']}"
          f"（其中 allow-pending 保留 {ur['kept_unverified_count']}、已校但归属待核未改 {ur['flagged_unverified_count']}）")
    if ur["owner_unverified_count"]:
        print("     [声明] 协议 v2 §2 owner 逐条核：上述未核条目已在 JSON 文件头 declaration 与逐条标记中显式落盘。")


def cmd_count_events(args) -> None:
    """独立事件计数（协议 v2 §1）。--src 可为 work 目录（校对中/后）或预标/校对产物 JSON。"""
    src = os.path.abspath(args.src)
    if os.path.isdir(src):
        items = load_items(src)
        origin = f"work 目录 {src}（校对态）"
    elif os.path.isfile(src):
        with open(src, "r", encoding="utf-8") as f:
            doc = json.load(f)
        if "items" in doc:                 # reviewer 全量导出
            items = doc["items"]
            origin = f"reviewer 导出 {src}"
        else:                              # GEMMA 预标 JSON（gt_v1 / gt_v2 扩段）
            items, gv = load_gemma_json(src)
            origin = f"预标 JSON {src} (gt_version={gv}，未校对口径)"
    else:
        raise SystemExit(f"[FAIL] 找不到: {src}")
    result = count_independent_events(items)
    print(f"[独立事件计数] {origin}")
    print(f"  存活事件 {result['alive_events']}（by_pass {result['by_pass']}）")
    print(f"  跨 pass 配对 {result['cross_pass_pairs']} -> 独立事件 {result['independent_events']}")
    print(f"  口径: {result['rule']}")
    if args.report:
        with open(os.path.abspath(args.report), "w", encoding="utf-8") as f:
            json.dump({"source": origin, **result}, f, ensure_ascii=False, indent=1)
        print(f"  [OK] 计数报告落盘: {args.report}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="GT 校对工具（新3 改版 v2）：只读导入 GEMMA 预标，逐条校对，导出 gt_checked_v1")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="只读导入 GEMMA 预标清单（CSV/JSON），建校对工作目录")
    p.add_argument("--src", required=True, help="GEMMA 预标文件（校对清单 CSV 或预标 JSON），只读不改动")
    p.add_argument("--work", required=True, help="校对工作目录（进度/结果都存这里）")
    p.add_argument("--video", default="", help="本地视频文件路径（可配，用于对照提示）")
    p.add_argument("--force", action="store_true", help="目录已有进度时清空重开")
    p.set_defaults(fn=cmd_init)

    p = sub.add_parser("review", help="逐条校对（中断后重跑同命令即断点续校）")
    p.add_argument("--work", required=True)
    p.add_argument("--video", default="", help="视频路径覆盖（也可 init 时配好）")
    p.add_argument("--seg", default="", help="只校指定段（如 160-260 / 260-360；缺省全部）")
    p.set_defaults(fn=cmd_review)

    p = sub.add_parser("export", help="导出 gt_checked_v1（JSON+CSV，含变更记录与 owner 未核声明）；GEMMA 原文件不动")
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True, help="输出前缀，如 work_A/export_A")
    p.add_argument("--reviewer", default="", help="校对人名字（进 review_meta 与 changelog）")
    p.add_argument("--video", default="")
    p.add_argument("--checked-version", default="", help="校对产物版本号（默认 gt_v1，命名 gt_checked_<seg>_<version>）")
    p.add_argument("--allow-pending", action="store_true",
                   help="未校条目判定列留空并逐条标 owner_unverified（文件头声明，不静默）")
    p.add_argument("--exact-filename", action="store_true",
                   help="精确模式：GT 产物文件名恰为 gt_checked_<seg>_<version>.json（不叠加前缀）")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("count-events", help="独立事件计数（协议 v2 §1：跨 pass 牌名,t±2s used 去重）")
    p.add_argument("--src", required=True, help="work 目录 / reviewer 导出 JSON / GEMMA 预标 JSON")
    p.add_argument("--report", default="", help="计数报告 JSON 落盘路径（可选）")
    p.set_defaults(fn=cmd_count_events)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
