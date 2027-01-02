# -*- coding: utf-8 -*-
"""live_arch 挂钟戳确定性探针（新1 第十轮，纯离线只读，零锁零真机）。

机制假设（第九轮静态证据链）：拆前 bak 模块与 mahjong.live 各自独立调用
GameDocument.create_new → created_at/updated_at = _now_iso()（秒粒度本地时区戳）。
两次调用跨秒边界 → 文档 dict 不等。本探针用受控 sleep 强制跨秒，确定性复现并
钉死差异字段名。

防呆：argparse；必须 --yes 才执行；--boundary-sleep 控制 sleep 策略；纯离线无锁。
用法：
    python outputs/验收/re_livearch_clock_probe.py --yes
    python outputs/验收/re_livearch_clock_probe.py --yes --mode doc
"""
from __future__ import annotations

import argparse
import importlib.abc
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # 本脚本位于 outputs/验收/ 下两层
sys.path.insert(0, str(ROOT))
PRE_SPLIT_COMMIT = "01beb4a912049ce15b4aada227742c7432bff83f"


def _pre_split_bak():
    """与 tests/test_live_arch_guards.py::_pre_split_bak 同机制（内存加载拆前 live.py）。"""
    name = "mahjong._live_presplit_bak"
    if name in sys.modules:
        return sys.modules[name]

    class _InMemoryLoader(importlib.abc.Loader):
        def __init__(self, source: str) -> None:
            self._source = source

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            exec(compile(self._source, f"{name}.py", "exec"), module.__dict__)

    src = subprocess.run(
        ["git", "show", f"{PRE_SPLIT_COMMIT}:mahjong/live.py"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout
    spec = importlib.util.spec_from_loader(name, _InMemoryLoader(src))
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _strip_volatile(value, volatile):
    if isinstance(value, dict):
        return {k: _strip_volatile(v, volatile) for k, v in value.items() if k not in volatile}
    if isinstance(value, list):
        return [_strip_volatile(v, volatile) for v in value]
    if isinstance(value, tuple):
        return tuple(_strip_volatile(v, volatile) for v in value)
    return value


def _top_diffs(a, b, path="", out=None):
    out = [] if out is None else out
    if len(out) >= 32:
        return out
    if type(a) is not type(b):
        out.append({"path": path or "<root>", "type": f"{type(a).__name__} vs {type(b).__name__}"})
        return out
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append({"path": f"{path}.{k}" if path else k, "note": "missing_one_side"})
            else:
                _top_diffs(a[k], b[k], f"{path}.{k}" if path else str(k), out)
    elif isinstance(a, (list, tuple)):
        for i, (x, y) in enumerate(zip(a, b)):
            _top_diffs(x, y, f"{path}[{i}]" if path else f"[{i}]", out)
    elif a != b:
        out.append({"path": path or "<root>", "a": repr(a)[:200], "b": repr(b)[:200]})
    return out


def _sleep_to_next_second(pad: float = 0.15) -> None:
    """睡到下一个秒边界之后 pad 秒，保证与此前调用分属不同秒。"""
    time.sleep(1.0 - (time.time() % 1.0) + pad)


def main() -> int:
    ap = argparse.ArgumentParser(description="live_arch 挂钟戳确定性探针（纯离线，需 --yes）")
    ap.add_argument("--yes", action="store_true", help="确认执行（防呆必填）")
    ap.add_argument("--mode", choices=["doc", "sync", "all"], default="all",
                    help="探针面：doc=simulated 文档构造 / sync=build_replay_document sync 模式")
    ap.add_argument("--json-out", default=str(ROOT / "outputs/验收/re_livearch_clock_probe.json"))
    args = ap.parse_args()
    if not args.yes:
        ap.error("防呆：请显式传 --yes 确认执行（纯离线探针，无锁无真机）")

    from mahjong import live
    from mahjong.rules import load_rules

    bak = _pre_split_bak()
    rules = load_rules(ROOT / "config" / "hainan_rules.json")
    results = {}

    # A) simulated 文档构造面：bak/new 各自独立构造，中间强制跨秒
    if args.mode in ("doc", "all"):
        bak_doc = bak.build_simulated_document(rules, 0.0, 60.0, seed=20261217)
        _sleep_to_next_second()
        new_doc = live.build_simulated_document(rules, 0.0, 60.0, seed=20261217)
        raw_diffs = _top_diffs(bak_doc.to_dict(), new_doc.to_dict())
        strip_volatile = _top_diffs(
            _strip_volatile(bak_doc.to_dict(), ("event_id", "created_at", "updated_at")),
            _strip_volatile(new_doc.to_dict(), ("event_id", "created_at", "updated_at")),
        )
        results["doc"] = {
            "raw_equal": bak_doc.to_dict() == new_doc.to_dict(),
            "raw_diffs": raw_diffs,
            "stripped_eventid_equal": _strip_volatile(
                bak_doc.to_dict(), ("event_id",)) == _strip_volatile(new_doc.to_dict(), ("event_id",)),
            "strip_volatile_diffs": strip_volatile,
        }

    # B) replay sync 模式面：同一文档分别喂 bak/new，中间强制跨秒
    if args.mode in ("sync", "all"):
        doc = live.build_simulated_document(rules, 0.0, 60.0, seed=20261217)
        bak_r, bak_mode = bak.build_replay_document(doc, 0.0, 60.0, mode="sync", seed=7, video_name="demo.mp4")
        _sleep_to_next_second()
        new_r, new_mode = live.build_replay_document(doc, 0.0, 60.0, mode="sync", seed=7, video_name="demo.mp4")
        raw_diffs = _top_diffs(bak_r.to_dict(), new_r.to_dict())
        strip_volatile = _top_diffs(
            _strip_volatile(bak_r.to_dict(), ("event_id", "created_at", "updated_at")),
            _strip_volatile(new_r.to_dict(), ("event_id", "created_at", "updated_at")),
        )
        results["sync"] = {
            "mode_equal": bak_mode == new_mode,
            "raw_equal": bak_r.to_dict() == new_r.to_dict(),
            "raw_diffs": raw_diffs,
            "stripped_eventid_equal": _strip_volatile(
                bak_r.to_dict(), ("event_id",)) == _strip_volatile(new_r.to_dict(), ("event_id",)),
            "strip_volatile_diffs": strip_volatile,
        }

    out_path = Path(args.json_out)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=1))
    print(f"[saved] {out_path}")
    hit = any(not r.get("raw_equal", True) for r in results.values())
    print("PROBE:", "HIT（raw 不等，见 raw_diffs 差异字段）" if hit else "MISS（raw 相等，假设未复现）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
