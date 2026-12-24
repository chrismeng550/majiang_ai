# -*- coding: utf-8 -*-
"""核对 vision_auto.py 本轮改动前后「默认参数」输出牌名/位置是否完全一致（防默认行为回归）。

原文件来源：若临时备份 model_main_tmp/vision_auto.orig.py 不在，则自动用 `git show HEAD:mahjong/vision_auto.py` 提取到临时文件比对。
输出：outputs/pkg_live/main_default_equiv.json。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIVE))

import eval_dynamic_ab as E
from mahjong.glasses import load_ruleset_config
from mahjong.vision_auto import get_vision_engine
from mahjong.video import VideoFrameReader

OUT = LIVE / "main_default_equiv.json"


def _load_orig():
    import subprocess
    import tempfile
    import mahjong.vision_auto as real_va
    bak = LIVE / "model_main_tmp" / "vision_auto.orig.py"
    tmp_name = None
    if bak.exists():
        path = str(bak)
    else:
        # 临时备份已清理时，直接从 git HEAD 提取基线文件比对（只读 git show，不改工作区）
        src = subprocess.check_output(["git", "show", "HEAD:mahjong/vision_auto.py"], cwd=str(ROOT))
        with tempfile.NamedTemporaryFile("wb", suffix=".py", prefix="va_head_", dir=str(LIVE / "__pycache__"), delete=False) as tf:
            tf.write(src)
            tmp_name = tf.name
        path = tmp_name
    spec = importlib.util.spec_from_file_location("mahjong._vision_auto_orig_check", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        if tmp_name:
            Path(tmp_name).unlink(missing_ok=True)
    # 备份文件位于子目录，模块级 PROJECT_ROOT/MODEL_DIR 等派生路径常量需同步回真实项目根（本轮未改任何既有常量）
    for k, v in vars(real_va).items():
        if k.isupper() and hasattr(mod, k):
            setattr(mod, k, v)
    mod.PROJECT_ROOT = real_va.PROJECT_ROOT
    mod.MODEL_DIR = real_va.MODEL_DIR
    return mod


def _sig(res):
    return {
        "hand_tiles": list(res.get("hand_tiles") or []),
        "table": [(str(r.get("tile")), [round(float(v), 2) for v in r["box"]]) for r in (res.get("table") or [])],
    }


def main():
    from mahjong.vision_auto import GlassesVision, DETECTOR_MODEL, default_classifier_path
    cur = GlassesVision(detector_path=DETECTOR_MODEL, classifier_path=default_classifier_path())
    assert cur.warmup(), cur.load_error
    omod = _load_orig()
    orig = omod.GlassesVision(detector_path=DETECTOR_MODEL, classifier_path=default_classifier_path())
    assert orig.warmup(), orig.load_error
    rules = load_ruleset_config("hainan_mahjong")
    times = [round(41.0 + i * 3.0, 2) for i in range(20)] + [round(281.0 + i * 5.5, 2) for i in range(8)]
    reader = VideoFrameReader(str(E.VIDEO))
    n_checked = n_diff = 0
    diffs = []
    try:
        for t in times:
            fr = reader.read_at(t)
            for kw in ({"fast": False}, {"fast": True}):
                a = _sig(orig.analyze_frame(fr, rules, **kw))
                b = _sig(cur.analyze_frame(fr, rules, **kw))
                n_checked += 1
                if a != b:
                    n_diff += 1
                    diffs.append({"t": t, "kw": kw, "orig_tiles": [x[0] for x in a["table"]], "cur_tiles": [x[0] for x in b["table"]]})
    finally:
        reader.close()
    out = {"n_checked_calls": n_checked, "n_diff": n_diff, "all_identical": n_diff == 0, "diffs": diffs}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
