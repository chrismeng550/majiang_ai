# -*- coding: utf-8 -*-
"""faildump 插件 v3（新1 第十轮 live_arch 专项窗专用，只读诊断）。

在 v2 基础上为 live_arch 家族（bak_*/new_* 变量对）增加**字段级 diff 落盘**：
失败时对每对 bak_/new_ 取 to_dict()（无则 repr），递归对比输出差异路径清单。
输出目录可由环境变量 NEW1_FAILDUMP_DIR 指定（循环器按轮传入，免竞态），缺省
outputs/验收/re_livearch_diff.json。rule_arch 家族（out_old/out_new）行为与 v2 一致。
"""
import json
import os
from pathlib import Path

import pytest

_OUT_DIR = os.environ.get("NEW1_FAILDUMP_DIR") or str(Path(__file__).resolve().parent)
OUT = Path(_OUT_DIR) / "re_flaky_locals.json"
OUT_DIFF = Path(_OUT_DIR) / "re_livearch_diff.json"
MAX_DIFF_PATHS = 64
MAX_VALUE_CHARS = 4000


def _to_dict_like(obj):
    if hasattr(obj, "to_dict"):
        try:
            return obj.to_dict()
        except Exception:
            pass
    return None


def _walk_diff(a, b, path, out):
    """递归收集差异路径（值截断），限制条数防爆炸。"""
    if len(out) >= MAX_DIFF_PATHS:
        out.append({"path": path or "<root>", "note": "TRUNCATED_MORE_DIFFS"})
        return
    if type(a) is not type(b):
        out.append({"path": path or "<root>", "type_a": type(a).__name__,
                    "type_b": type(b).__name__,
                    "a": repr(a)[:MAX_VALUE_CHARS], "b": repr(b)[:MAX_VALUE_CHARS]})
        return
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append({"path": f"{path}.{k}" if path else str(k),
                            "note": "missing_in_" + ("a" if k not in a else "b"),
                            "a": repr(a.get(k))[:MAX_VALUE_CHARS],
                            "b": repr(b.get(k))[:MAX_VALUE_CHARS]})
            else:
                _walk_diff(a[k], b[k], f"{path}.{k}" if path else str(k), out)
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            out.append({"path": path or "<root>", "note": f"len {len(a)} vs {len(b)}"})
        for i, (x, y) in enumerate(zip(a, b)):
            _walk_diff(x, y, f"{path}[{i}]" if path else f"[{i}]", out)
            if len(out) >= MAX_DIFF_PATHS:
                return
    else:
        if a != b:
            out.append({"path": path or "<root>",
                        "a": repr(a)[:MAX_VALUE_CHARS], "b": repr(b)[:MAX_VALUE_CHARS]})


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.failed and call.excinfo is not None:
        tb = call.excinfo.tb
        while tb is not None:
            locs = tb.tb_frame.f_locals
            # rule_arch 家族：out_old/out_new（v2 行为不变）
            if "out_old" in locs and "out_new" in locs:
                dump = {}
                for k in ("out_old", "out_new", "argv", "rc_old", "rc_new"):
                    if k in locs:
                        dump[k] = locs[k]
                for k in ("out_old", "out_new"):
                    text = dump.get(k) or ""
                    idx = text.find("db_path")
                    dump[k + "_dbpath_ctx"] = text[max(0, idx - 40): idx + 120] if idx >= 0 else "(no db_path)"
                OUT.write_text(json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")
                break
            # live_arch 家族：bak_*/new_* 对比变量 → 全量序列化 + 字段级 diff
            pairs = [(k, k.replace("bak_", "new_", 1)) for k in locs
                     if k.startswith("bak_") and k.replace("bak_", "new_", 1) in locs]
            if pairs:
                dump = {"test": item.name, "pairs": {}}
                for old_k, new_k in pairs:
                    da, db = _to_dict_like(locs[old_k]), _to_dict_like(locs[new_k])
                    pair_dump = {}
                    if da is not None and db is not None:
                        diffs = []
                        _walk_diff(da, db, "", diffs)
                        pair_dump["field_diffs"] = diffs
                        pair_dump["n_diffs"] = len(diffs)
                    else:
                        pair_dump["repr_fallback"] = True
                    pair_dump["bak_repr"] = repr(locs[old_k])[:MAX_VALUE_CHARS]
                    pair_dump["new_repr"] = repr(locs[new_k])[:MAX_VALUE_CHARS]
                    dump["pairs"][f"{old_k}/{new_k}"] = pair_dump
                OUT_DIFF.write_text(json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")
                break
            tb = tb.tb_next
