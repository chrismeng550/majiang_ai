# -*- coding: utf-8 -*-
"""flaky 归因隔离脚本（新1 第五轮任务2，只读诊断，不进 pytest）。

复现 tests/test_rule_arch_guards.py::test_cli_outputs_match_pre_split 的
全量态失败：bak/new 两次 build 的 stdout 顺序与内容，落盘逐字节对比。
"""
from __future__ import annotations

import importlib.util
import io
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BAK_COMMIT = "01beb4a912049ce15b4aada227742c7432bff83f"


def load_bak(tmp: Path):
    src = subprocess.check_output(
        ["git", "show", f"{BAK_COMMIT}:mahjong/rule_db.py"], cwd=str(ROOT)
    ).decode("utf-8")
    path = tmp / "rule_db_bak.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("mahjong._rule_db_bak_diag", str(path))
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = str(ROOT / "mahjong" / "rule_db.py")
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    from mahjong import rule_db as rule_db

    with tempfile.TemporaryDirectory(prefix="rule_db_flaky_diag_") as tmp:
        work = Path(tmp)
        bak_db = work / "bak_cli.db"
        new_db = work / "new_cli.db"
        bak = load_bak(work)
        report = []
        for tag, mod, db in (("OLD", bak, bak_db), ("NEW", rule_db, new_db)):
            buf = io.StringIO()
            real = sys.stdout
            sys.stdout = buf
            try:
                rc = mod.main(["--db", str(db), "build"])
            finally:
                sys.stdout = real
            text = buf.getvalue()
            report.append({"tag": tag, "rc": rc, "out": text, "db": str(db)})
        # 三连跑（模拟 CLI 循环里的顺序敏感）
        seq = []
        for tag, mod, db in (("OLD2", bak, bak_db), ("NEW2", rule_db, new_db), ("OLD3", bak, bak_db)):
            buf = io.StringIO()
            real = sys.stdout
            sys.stdout = buf
            try:
                rc = mod.main(["--db", str(db), "build"])
            finally:
                sys.stdout = real
            seq.append({"tag": tag, "rc": rc, "out": buf.getvalue(), "db": str(db)})
        out_path = ROOT / "outputs" / "验收" / "re_flaky_rule_cli_dump.json"
        import json
        io.open(out_path, "w", encoding="utf-8").write(
            json.dumps({"first_pair": report, "sequence": seq}, ensure_ascii=False, indent=1))
        for r in report + seq:
            has_bak = "bak_cli" in r["out"]
            has_new = "new_cli" in r["out"]
            print(f"{r['tag']}: rc={r['rc']} out_n={len(r['out'])} "
                  f"mentions_bak={has_bak} mentions_new={has_new} expect_db={Path(r['db']).name}")
        # 判定：tag 与 mentions 是否匹配（OLD 应提 bak，NEW 应提 new）
        ok = all(
            (r["tag"].startswith("OLD") and "bak_cli" in r["out"]) or
            (r["tag"].startswith("NEW") and "new_cli" in r["out"])
            for r in report + seq
        )
        print("CAPTURE_BINDING:", "OK" if ok else "MISBOUND(输出与调用错位)")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
