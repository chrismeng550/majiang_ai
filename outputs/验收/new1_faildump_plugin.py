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
            if "out_old" in locs and "out_new" in locs:
                dump = {}
                for k in ("out_old", "out_new", "argv", "rc_old", "rc_new"):
                    if k in locs:
                        dump[k] = locs[k]
                # 同时记录两个原始 build 输出中 db_path 字段的原始片段
                for k in ("out_old", "out_new"):
                    text = dump.get(k) or ""
                    idx = text.find("db_path")
                    dump[k + "_dbpath_ctx"] = text[max(0, idx - 40): idx + 120] if idx >= 0 else "(no db_path)"
                OUT.write_text(json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")
                break
            tb = tb.tb_next
