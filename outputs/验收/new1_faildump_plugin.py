# -*- coding: utf-8 -*-
"""失败帧 locals dump 插件（新1 第五轮 flaky 归因，-p 加载，只读诊断）。"""
import json
from pathlib import Path

import pytest

OUT = Path(__file__).resolve().parent / "re_flaky_locals.json"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.failed and call.excinfo is not None:
        tb = call.excinfo.tb
        while tb is not None:
            locs = tb.tb_frame.f_locals
            # rule_arch 家族：out_old/out_new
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
            # live_arch 家族：bak_*/new_* 对比变量（bak_doc/new_doc、bak_r/new_r）
            pairs = [(k, k.replace("bak_", "new_", 1)) for k in locs
                     if k.startswith("bak_") and k.replace("bak_", "new_", 1) in locs]
            if pairs:
                dump = {"test": item.name}
                for old_k, new_k in pairs:
                    try:
                        dump[old_k] = repr(locs[old_k])[:4000]
                        dump[new_k] = repr(locs[new_k])[:4000]
                    except Exception as e:
                        dump[old_k] = f"<repr fail {e}>"
                OUT.write_text(json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")
                break
            tb = tb.tb_next
