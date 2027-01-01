# -*- coding: utf-8 -*-
"""GT 校对工具（新3 · 最小可用版 v1）—— 逐条校对 GEMMA 预标清单。

定位
----
纯离线 CLI 工具，只依赖 Python 标准库（json/csv/os/sys/argparse/hashlib/datetime）。
只读导入 GEMMA 预标（CSV 或 JSON，原文件零写入），校对进度存在 --work 目录，
导出全新的 gt_v2 候选文件（含变更记录 changelog）。不碰生产链路、不碰留出段。

三步上手（大白话见同目录 README.md）
------------------------------------
    1) 导入:  .venv/Scripts/python.exe -X utf8 tools/gt_review/gt_review.py init --src <GEMMA清单.csv> --work work_A
    2) 校对:  .venv/Scripts/python.exe -X utf8 tools/gt_review/gt_review.py review --work work_A [--video 麻将素材1.mp4]
       （中断后重跑同一条命令即从上次的条目继续）
    3) 导出:  .venv/Scripts/python.exe -X utf8 tools/gt_review/gt_review.py export --work work_A --out work_A/reviewer_A --reviewer 名字
       产出 <out>.json（双人对比用全量判定）+ <out>_gt_v2_candidate.json（GT 候选）+ <out>_校对后.csv

对接字段（GEMMA 20261231_2036 附录 A + CSV 表头，逐列一致）
----------------------------------------------------------
    pass,t_s,tile,owner,owner_source,conf,needs_tile,needs_owner_check,用户判定(留/删/改),改后值
    - 改后值格式: k=v 分号分隔，可只写一个 k。例: owner=上家  /  tile=5条  /  owner=上家;tile=5条
    - 补漏: pass 照抄、t_s 精确到秒、写清谁打的什么牌（owner_source 记 manual_add、conf 记 user）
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
GT_REVIEW_FLAG = "MAHJONG_GT_REVIEW_TOOL"   # flags.py 已登记，默认关
CSV_COLUMNS = ["pass", "t_s", "tile", "owner", "owner_source", "conf",
               "needs_tile", "needs_owner_check", "用户判定(留/删/改)", "改后值"]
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


# ---------------------------------------------------------------------------
# 导入（只读 GEMMA 原文件）
# ---------------------------------------------------------------------------

def parse_edits(text: str) -> dict:
    """解析改后值: 'owner=上家;tile=5条' -> {'owner': '上家', 'tile': '5条'}。"""
    edits = {}
    for part in str(text or "").replace("；", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"改后值片段缺 '=': {part!r}（格式 owner=上家;tile=5条）")
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        if k not in ("owner", "tile"):
            raise ValueError(f"改后值只允许改 owner/tile，收到 {k!r}")
        if not v:
            raise ValueError(f"改后值 {k}= 右侧为空")
        edits[k] = v
    return edits


def load_gemma_csv(path: str) -> list:
    """读 GEMMA 校对清单 CSV（utf-8-sig 吃 BOM），返回内部条目列表。"""
    items = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in CSV_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"[FAIL] CSV 缺少 GEMMA 约定列: {missing}（表头需与 GEMMA 报告附录 A 一致）")
        for row in reader:
            verdict_raw = (row.get("用户判定(留/删/改)") or "").strip()
            verdict = {"留": "keep", "删": "delete", "改": "edit"}.get(verdict_raw)
            items.append({
                "pass_id": (row.get("pass") or "").strip(),
                "src_index": len(items),
                "t_s": float(row["t_s"]),
                "tile": (row.get("tile") or "").strip(),
                "owner": (row.get("owner") or "").strip(),
                "owner_source": (row.get("owner_source") or "").strip(),
                "conf": (row.get("conf") or "").strip(),
                "needs_tile": (row.get("needs_tile") or "").strip().upper() == "Y",
                "needs_owner_check": (row.get("needs_owner_check") or "").strip().upper() == "Y",
                "verdict": verdict,
                "edited": parse_edits(row.get("改后值") or "") if verdict == "edit" else {},
            })
    return items


def load_gemma_json(path: str) -> list:
    """读 GEMMA 预标 JSON（passes.{pass_id}.events[]），返回内部条目列表。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = []
    for pass_id, block in data.get("passes", {}).items():
        for i, ev in enumerate(block.get("events", [])):
            items.append({
                "pass_id": pass_id,
                "src_index": i,
                "t_s": float(ev["t"]),
                "tile": str(ev.get("tile", "")).strip(),
                "owner": str(ev.get("owner", "")).strip(),
                "owner_source": str(ev.get("owner_source", "")).strip(),
                "conf": str(ev.get("conf", "")).strip(),
                "needs_tile": bool(ev.get("needs_tile", False)),
                "needs_owner_check": bool(ev.get("needs_owner_check", False)),
                "verdict": None,
                "edited": {},
            })
    return items


def cmd_init(args) -> None:
    src = os.path.abspath(args.src)
    if not os.path.isfile(src):
        raise SystemExit(f"[FAIL] 找不到预标文件: {src}")
    if args.work:
        work = os.path.abspath(args.work)
    else:
        work = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    if os.path.exists(os.path.join(work, "gt_items.json")) and not args.force:
        raise SystemExit(f"[FAIL] {work} 里已有校对进度（断点保护）。要重开请加 --force（会清空旧进度）。")
    ext = os.path.splitext(src)[1].lower()
    if ext == ".csv":
        items = load_gemma_csv(src)
    elif ext == ".json":
        items = load_gemma_json(src)
    else:
        raise SystemExit(f"[FAIL] 只支持 .csv / .json，收到 {ext}（GEMMA 原文件保持只读，未改动）")
    os.makedirs(work, exist_ok=True)
    src_meta = {"src": src, "src_sha256": _sha256(src), "imported_at": _now(), "src_format": ext}
    video = args.video or ""
    with open(os.path.join(work, "gt_items.json"), "w", encoding="utf-8") as f:
        json.dump({"src_meta": src_meta, "video": video, "items": items}, f, ensure_ascii=False, indent=1)
    save_progress(work, cursor=0)
    print(f"[OK] 导入 {len(items)} 条预标 -> {work}")
    print(f"     来源(只读未动): {src}")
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
# 校对会话（类形式暴露给 selfcheck 非交互驱动）
# ---------------------------------------------------------------------------

class ReviewSession:
    """逐条校对状态机。selfcheck 直接调方法；CLI review 循环包在外面。"""

    def __init__(self, work: str, video: str = ""):
        self.work = os.path.abspath(work)
        doc = load_doc(self.work)
        self.src_meta = doc["src_meta"]
        self.items = doc["items"]
        self.video = video or doc.get("video", "")
        prog_path = os.path.join(self.work, "progress.json")
        self.cursor = 0
        if os.path.isfile(prog_path):          # 断点续校
            with open(prog_path, "r", encoding="utf-8") as f:
                prog = json.load(f)
            self.cursor = int(prog.get("cursor", 0))
        self.added_since_save = 0

    # -- 状态写操作 ----------------------------------------------------------
    def set_verdict(self, idx: int, verdict: str, edited: dict | None = None, note: str = "") -> None:
        if verdict not in VERDICTS:
            raise ValueError(f"判定只能是 keep/delete/edit，收到 {verdict!r}")
        it = self.items[idx]
        it["verdict"] = verdict
        if verdict == "edit":
            if not edited:
                raise ValueError("edit 必须带改后值（owner=...;tile=...）")
            it["edited"] = dict(edited)
        elif verdict == "keep":
            it["edited"] = {}
        if note:
            it["note"] = note
        self.save(cursor=idx + 1 if idx + 1 <= len(self.items) else idx)

    def add_item(self, pass_id: str, t_s: float, tile: str, owner: str,
                 owner_source: str = "manual_add", conf: str = "user") -> int:
        idx = len(self.items)
        self.items.append({
            "pass_id": pass_id, "src_index": None, "t_s": float(t_s),
            "tile": tile.strip(), "owner": owner.strip(),
            "owner_source": owner_source, "conf": conf,
            "needs_tile": tile.strip() in ("", "?", "看不清"),
            "needs_owner_check": False,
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
            json.dump({"src_meta": self.src_meta, "video": self.video, "items": self.items},
                      f, ensure_ascii=False, indent=1)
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
        """o 命令：用系统默认播放器打开视频。受 MAHJONG_GT_REVIEW_TOOL 门控（默认关）。"""
        if not _flag_open():
            return f"[提示] 打开视频动作默认关。设 {GT_REVIEW_FLAG}=1 后再用 o 命令。"
        if not self.video or not os.path.isfile(self.video):
            return "[提示] 未配置视频路径或文件不存在（init --video 或 review --video）。"
        try:
            os.startfile(self.video)  # noqa: S606 - Windows 默认播放器，仅工具内使用
            return f"[OK] 已用系统默认播放器打开: {self.video}（请手动拖到提示时间点）"
        except Exception as e:  # noqa: BLE001 - 播放器打开失败不致命
            return f"[提示] 打开失败: {e}"

    # -- 导出 ---------------------------------------------------------------
    def export(self, out_prefix: str, reviewer: str = "") -> list:
        """导出三件套（不改 GEMMA 原文件）：
        <prefix>.json              双人对比用全量判定（含每条的 verdict/edited/changelog）
        <prefix>_gt_v2_candidate.json   GT 候选（对齐 GEMMA gt_v1 JSON 结构 + changelog + review_meta）
        <prefix>_校对后.csv        与 GEMMA CSV 表头逐列一致（判定列/改后值列已填，补漏行在末尾）
        """
        out_prefix = os.path.abspath(out_prefix)
        os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
        changelog = []
        for it in self.items:
            rec = {"pass_id": it["pass_id"], "src_index": it["src_index"], "t_s": it["t_s"],
                   "action": it["verdict"], "at": _now(), "reviewer": reviewer}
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
            if it["verdict"] in VERDICTS:
                changelog.append(rec)

        full = {
            "tool": "tools/gt_review v1",
            "reviewer": reviewer,
            "exported_at": _now(),
            "src_meta": self.src_meta,
            "video": self.video,
            "counts": self.counts(),
            "items": self.items,
            "changelog": changelog,
        }
        full_path = out_prefix + ".json"
        with open(full_path, "w", encoding="utf-8") as f:
            json.dump(full, f, ensure_ascii=False, indent=1)

        passes: dict = {}
        for it in self.items:
            if it["verdict"] == "delete":
                continue
            ev = {"t": it["t_s"],
                  "tile": it["edited"].get("tile", it["tile"]) if it["verdict"] == "edit" else it["tile"],
                  "owner": it["edited"].get("owner", it["owner"]) if it["verdict"] == "edit" else it["owner"],
                  "owner_source": it["owner_source"],
                  "conf": it["conf"],
                  "needs_tile": bool(it["needs_tile"]),
                  "needs_owner_check": bool(it["needs_owner_check"])}
            if it["verdict"] == "edit":
                ev["edited_fields"] = sorted(it["edited"].keys())
            passes.setdefault(it["pass_id"], {"events": []})["events"].append(ev)
        cand = {
            "gt_version": "gt_v2_candidate",
            "derived_from": {"gt_version": "gt_v1", "src": self.src_meta["src"],
                             "src_sha256": self.src_meta["src_sha256"]},
            "video": os.path.basename(self.video) if self.video else "",
            "seg": [min(it["t_s"] for it in self.items), max(it["t_s"] for it in self.items)],
            "protocol": "半自动预标+用户校对(gt_review v1)；只标打牌事件(时间,打牌者,牌名)；每事件=一次打牌",
            "review_meta": {"reviewer": reviewer, "reviewed_at": _now(),
                            "tool": "tools/gt_review v1", "counts": self.counts()},
            "passes": passes,
            "changelog": changelog,
        }
        cand_path = out_prefix + "_gt_v2_candidate.json"
        with open(cand_path, "w", encoding="utf-8") as f:
            json.dump(cand, f, ensure_ascii=False, indent=1)

        csv_path = out_prefix + "_校对后.csv"
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(CSV_COLUMNS)
            for it in self.items:
                verdict_raw = VERDICT_CN.get(it["verdict"], "")
                edits_txt = ""
                if it["verdict"] == "edit":
                    edits_txt = ";".join(f"{k}={v}" for k, v in it["edited"].items())
                elif it["verdict"] == "keep" and it.get("src_index") is None:
                    edits_txt = f"owner={it['owner']};tile={it['tile']}"  # 补漏行：把新增值写进改后值列
                w.writerow([it["pass_id"], f"{it['t_s']:g}", it["tile"], it["owner"],
                            it["owner_source"], it["conf"],
                            "Y" if it["needs_tile"] else "",
                            "Y" if it["needs_owner_check"] else "",
                            verdict_raw, edits_txt])
        return [full_path, cand_path, csv_path]


# ---------------------------------------------------------------------------
# CLI 交互循环
# ---------------------------------------------------------------------------

HELP = """命令（单字母回车）:
  k  留（这条是对的）        d  删（这条不是打牌）       e  改（信息错了，填改后值）
  a  补漏（加一条漏掉的打牌） g <序号>  跳到第 n 条
  n / 回车 下一条            b 上一条                  v 重看本条信息
  o 打开视频（需 MAHJONG_GT_REVIEW_TOOL=1）             s 保存     w 看进度统计
  h 帮助                     q 保存并退出
改后值格式: owner=上家;tile=5条（分号分隔，可只改一个，比如只写 owner=上家）"""


def _fmt_item(idx: int, it: dict) -> str:
    marks = []
    if it["needs_tile"]:
        marks.append("待补牌名")
    if it["needs_owner_check"]:
        marks.append("待核归属")
    if it.get("src_index") is None:
        marks.append("补漏新增")
    mark_txt = ("  [" + "+".join(marks) + "]") if marks else ""
    verdict_txt = VERDICT_CN.get(it["verdict"], "未校") if it["verdict"] != "keep" or it.get("src_index") is not None else "留"
    if it["verdict"] == "edit":
        verdict_txt += " " + ";".join(f"{k}={v}" for k, v in it["edited"].items())
    return (f"第{idx + 1}条 [{it['pass_id']}] t={it['t_s']:g}s 牌={it['tile'] or '?'} "
            f"谁打的={it['owner']} (来源={it['owner_source']}, 置信={it['conf']}){mark_txt}"
            f"  当前判定: {verdict_txt}")


def cmd_review(args) -> None:
    work = os.path.abspath(args.work)
    if not os.path.isfile(os.path.join(work, "gt_items.json")):
        raise SystemExit(f"[FAIL] {work} 没有校对进度，先跑 init 导入预标清单。")
    sess = ReviewSession(work, video=args.video or "")
    n = len(sess.items)
    print(f"[OK] 载入 {n} 条（已校 {sess.counts()['keep'] + sess.counts()['delete'] + sess.counts()['edit'] - sess.counts()['added']} 条），"
          f"从第 {sess.cursor + 1} 条继续。{HELP}")
    while True:
        if sess.cursor >= n:
            c = sess.counts()
            print(f"\n[完成] 全部 {n} 条走完: 留{c['keep']} 删{c['delete']} 改{c['edit']} "
                  f"补漏{c['added']} 未决{c['pending']}。q 保存退出后即可 export。")
        idx = min(sess.cursor, n - 1) if n else 0
        it = sess.items[idx]
        print("-" * 60)
        print(_fmt_item(idx, it))
        print(sess.video_hint(it))
        try:
            raw = input(f"[{idx + 1}/{n}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            sess.save()
            print(f"\n[OK] 已保存进度到 {work}，重跑同命令可断点续校。")
            return
        cmd = raw.lower()
        try:
            if cmd in ("", "n"):
                sess.cursor = min(idx + 1, n)
                sess.save()
            elif cmd == "b":
                sess.cursor = max(idx - 1, 0)
                sess.save()
            elif cmd == "k":
                sess.set_verdict(idx, "keep")
                print(f"[OK] 第{idx + 1}条: 留")
                sess.cursor = min(idx + 1, n)
                sess.save()
            elif cmd == "d":
                sess.set_verdict(idx, "delete")
                print(f"[OK] 第{idx + 1}条: 删（导出时不进 GT，变更记录留痕）")
                sess.cursor = min(idx + 1, n)
                sess.save()
            elif cmd == "e":
                val = input("改后值（格式 owner=上家;tile=5条，可只改一个）> ").strip()
                edits = parse_edits(val)
                sess.set_verdict(idx, "edit", edited=edits)
                print(f"[OK] 第{idx + 1}条: 改 -> {edits}")
                sess.cursor = min(idx + 1, n)
                sess.save()
            elif cmd == "a":
                pid = input(f"pass 名（回车=照抄 {it['pass_id']}）> ").strip() or it["pass_id"]
                t_s = float(input("视频时间点秒数（如 87.5）> ").strip())
                tile = input("牌名（如 5条；看不清就写 ?）> ").strip()
                owner = input("谁打的（我/下家/对家/上家；不确定写 ?）> ").strip()
                new_idx = sess.add_item(pid, t_s, tile, owner)
                print(f"[OK] 补漏新增第{new_idx + 1}条: [{pid}] {t_s:g}s {tile or '?'} {owner or '?'}")
            elif cmd == "g":
                sess.cursor = max(0, min(int(raw[1:].strip() or idx + 1) - 1, n - 1))
                sess.save()
            elif cmd == "v":
                pass  # 重新打印本条（循环顶部自动打印）
            elif cmd == "o":
                print(sess.open_video())
            elif cmd == "s":
                sess.save()
                print(f"[OK] 已保存（第 {sess.cursor + 1} 条，断点续校就绪）")
            elif cmd == "w":
                c = sess.counts()
                print(f"进度: 共{c['total']} 留{c['keep']} 删{c['delete']} 改{c['edit']} "
                      f"补漏{c['added']} 未决{c['pending']}")
            elif cmd == "h":
                print(HELP)
            elif cmd == "q":
                sess.save()
                print(f"[OK] 已保存退出。下一步导出: "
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
    if c["pending"] and not args.allow_pending:
        raise SystemExit(f"[FAIL] 还有 {c['pending']} 条未校。先 review 走完，或加 --allow-pending "
                         f"（未校条目按 GEMMA 原预标值进 GT 候选，变更记录里标 action=keep）。")
    for it in sess.items:
        if it["verdict"] is None:
            it["verdict"] = "keep"
            it.setdefault("note", "")
            it["note"] = (it.get("note") or "") + "(allow_pending 按原值保留)"
    paths = sess.export(os.path.abspath(args.out), reviewer=args.reviewer)
    print(f"[OK] 导出 3 个文件（GEMMA 原文件未动）:")
    for p in paths:
        print(f"     {p}")
    print(f"     统计: 共{c['total']} 留{c['keep']} 删{c['delete']} 改{c['edit']} 补漏{c['added']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="GT 校对工具（新3 最小可用版）：只读导入 GEMMA 预标，逐条校对，导出 gt_v2 候选")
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
    p.set_defaults(fn=cmd_review)

    p = sub.add_parser("export", help="导出 gt_v2 候选（JSON+CSV，含变更记录）；GEMMA 原文件不动")
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True, help="输出前缀，如 work_A/export_A（生成 3 个文件）")
    p.add_argument("--reviewer", default="", help="校对人名字（进 review_meta 与 changelog）")
    p.add_argument("--video", default="")
    p.add_argument("--allow-pending", action="store_true", help="未校条目按 GEMMA 原值保留进候选")
    p.set_defaults(fn=cmd_export)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
