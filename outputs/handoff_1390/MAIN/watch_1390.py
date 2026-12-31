# -*- coding: utf-8 -*-
"""主线看门狗：一次性输出 DD/GEMMA/RT 三模型交付状态（r23 轮，交接 1390）。

用法：.venv/Scripts/python.exe -X utf8 outputs/handoff_1390/MAIN/watch_1390.py
供自动审阅任务与主线人工快速判断：哪个模型交付完整（report.md 落盘且 ≥10 分钟
未再变化 = 稳定可审）、哪个还在跑、主线工作区有没有模型改动待审。
"""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(r"D:\ai\majiang_ai")  # r24 修正：原 ROOT=D:\AI-Projects\mahjong_ai_v1 无仓库，看门狗全员假报"未开工"
# r23 第二轮修正：交接目录实际为 handoff_1390/DD|GEMMA|RT；DD 本轮在
# handoff_1380/DD1390 交付。看门狗按候选目录并集判定，避免假"未开工"。
MODELS = (
    ("DD1390", ("handoff_1390/DD", "handoff_1390/DD1390", "handoff_1380/DD1390")),
    ("GEMMA1390", ("handoff_1390/GEMMA", "handoff_1390/GEMMA1390", "handoff_1380/GEMMA1390")),
    ("RT1390", ("handoff_1390/RT", "handoff_1390/RT1390", "handoff_1380/RT1390")),
)


def main() -> None:
    now = time.time()
    out: dict = {"now": time.strftime("%Y-%m-%d %H:%M:%S")}
    for m, cands in MODELS:
        dirs = [ROOT / "outputs" / c for c in cands if (ROOT / "outputs" / c).exists()]
        files = [p for d in dirs for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        info: dict = {"exists": bool(dirs)}
        if dirs:
            info["dirs"] = [str(d.relative_to(ROOT / "outputs")) for d in dirs]
            info["n_files"] = len(files)
            info["reviewed"] = any((d / ".mainline_reviewed").exists() for d in dirs)
            info["report_md"] = any(p.name.lower() == "report.md" for p in files)
            if files:
                latest = max(f.stat().st_mtime for f in files)
                info["latest_mtime"] = time.strftime("%H:%M:%S", time.localtime(latest))
                info["stable_min"] = round((now - latest) / 60.0, 1)
                info["files"] = sorted(p.name for p in files)[:40]
        out[m] = info
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout
    out["head"] = git("log", "--oneline", "-1").strip()
    st = [l for l in git("status", "--short").splitlines() if l.strip()]
    out["tracked_changes"] = [l for l in st if not l.startswith("??")][:40]
    out["untracked_1390"] = [l for l in st if "handoff_13" in l][:20]
    slot = ROOT / "outputs" / "pkg_live" / "_cpu_slot"
    out["cpu_locks"] = sorted(p.name for p in slot.glob("*")) if slot.exists() else []
    out["verdict"] = {}
    for m, _cands in MODELS:
        i = out[m]
        if not i["exists"]:
            v = "未开工"
        elif i.get("reviewed"):
            v = "已审阅入库"
        elif i.get("report_md") and i.get("stable_min", 0) >= 10:
            v = "可审（报告已稳定）"
        else:
            v = "仍在跑/未交付"
        out["verdict"][m] = v
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
