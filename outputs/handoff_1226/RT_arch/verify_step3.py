# -*- coding: utf-8 -*-
"""RT_arch 步骤三等价性验证。

1) 符号同一性：live_server.X is live_helpers.X（以及它们与备份模块同名函数的 __code__ 逐字节一致）；
2) 网格行为对照：备份(改前)模块 vs 新 live_server，_compute_fast 全网格 + 其余纯函数抽样网格，输出逐项相等；
3) 过滤链顺序：确认 _auto_worker 内 table_history 组装调用顺序未变（从源码正则提取调用次序）。
"""
import ast
import importlib.util
import itertools
import json
import sys
from pathlib import Path

ROOT = Path("D:/AI-Projects/mahjong_ai_v1")
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from mahjong import live_helpers as LH  # noqa: E402
from mahjong import live_server as LS  # noqa: E402

NAMES = [
    "KEYFRAME_ROI", "HAND_V2_MIN_CONF", "HAND_V2_BAND_Y_FRAC", "HAND_V2_BAND_CY_TOL",
    "HAND_V2_BAND_H_RANGE", "HAND_V2_BAND_W_RANGE",
    "_compute_fast", "_desk_small_gray", "_desk_diff", "_parse_box_safe", "_q_float",
    "_filter_hand_band_history", "_drop_stale_occluded_history", "_hand_band_ref", "_filter_hand_rows",
]

# 载入改前备份为新模块（复制为 .py 供源加载器识别；相对导入通过挂在 mahjong 包下解决）
BAK_PATH = ROOT / "outputs/handoff_1226/RT_arch/_bak_live_server_mod.py"
BAK_PATH.write_bytes((ROOT / "outputs/handoff_1226/RT_arch/live_server.py.bak").read_bytes())
spec = importlib.util.spec_from_file_location("mahjong._rtarch_ls_bak", BAK_PATH)
BAK = importlib.util.module_from_spec(spec)
sys.modules["mahjong._rtarch_ls_bak"] = BAK
spec.loader.exec_module(BAK)

out = {"identity": {}, "code_same": {}, "grid": {}, "chain": {}, "errors": []}

for n in NAMES:
    try:
        out["identity"][n] = (getattr(LS, n) is getattr(LH, n))
    except Exception as e:  # noqa: BLE001
        out["identity"][n] = f"ERR {e}"
    try:
        a, b = getattr(BAK, n), getattr(LS, n)
        if callable(a):
            def norm(consts):
                res = []
                for c in consts:
                    if hasattr(c, "co_code"):
                        res.append((type(c).__name__, c.co_code, c.co_names, c.co_varnames))
                    else:
                        res.append(c)
                return res
            out["code_same"][n] = (a.__code__.co_code == b.__code__.co_code
                                   and norm(a.__code__.co_consts) == norm(b.__code__.co_consts)
                                   and a.__code__.co_names == b.__code__.co_names
                                   and a.__code__.co_varnames == b.__code__.co_varnames
                                   and a.__code__.co_flags == b.__code__.co_flags
                                   and a.__doc__ == b.__doc__)
        else:
            out["code_same"][n] = (a == b)
    except Exception as e:  # noqa: BLE001
        out["code_same"][n] = f"ERR {e}"

# —— 网格行为对照 ——
g = []
def cmp(fn_name, *args):
    try:
        va = getattr(BAK, fn_name)(*args)
        ea = None
    except Exception as e:  # noqa: BLE001
        va, ea = None, type(e).__name__
    try:
        vb = getattr(LS, fn_name)(*args)
        eb = None
    except Exception as e:  # noqa: BLE001
        vb, eb = None, type(e).__name__
    if ea or eb:
        same = ea == eb
    elif isinstance(va, np.ndarray):
        same = va.shape == vb.shape and bool((va == vb).all())
    elif isinstance(va, float) and va != va:
        same = vb != vb
    else:
        same = va == vb
    if not same:
        out["errors"].append({"fn": fn_name, "args": repr(args)[:200], "bak": repr(va)[:200], "new": repr(vb)[:200]})
    g.append(same)

# _compute_fast 全网格（None/负/整/小数、chase、bucket_fix、边界等号）
vals_t = [None, 0.0, 0.9, 1.0, 1.1, 1.3, 1.9, 2.0, 2.1, 3.0, 3.05, 41.0, 41.3, 41.85, 42.0]
for chase, ts, tb, rt, afl, bf in itertools.product(
        [0, 1, 2], vals_t, vals_t, vals_t, [0.0, 0.3, 1.1, 1.8], [False, True]):
    cmp("_compute_fast", chase, ts, tb, rt, afl, bf)
out["grid"]["_compute_fast_cases"] = len(g)

# _parse_box_safe / _q_float
g2 = 0
for v in [None, [], [1, 2], ["a", "b", "c", "d"], (0, 0, 10, 10), [5, 5, 5, 5], [2, 1, 1, 3],
          (1.5, 2.5, 10.25, 20.75), "x", {"a": 1}, [0, 0, float("nan"), 5]]:
    cmp("_parse_box_safe", v)
    g2 += 1
for qs in [{}, {"x": []}, {"x": ["5"]}, {"x": ["abc"]}, {"x": ["nan"]}, {"x": ["inf"]}, {"x": ["-inf", "9"]}, {"x": ["0"]}]:
    for k, d in (("x", 1.5), ("y", 2.0)):
        cmp("_q_float", qs, k, d)
        g2 += 1
out["grid"]["_parse_box_safe_plus_q_float_cases"] = g2

# cv2 相关 + 手带相关：构造合成数据
g3 = 0
rng = np.random.default_rng(7)
img1 = (rng.random((120, 160, 3)) * 255).astype("uint8")
img2 = img1.copy()
img3 = (rng.random((120, 160, 3)) * 255).astype("uint8")
s1 = LS._desk_small_gray(img1)
out["grid"]["desk_small_gray_not_none"] = s1 is not None
cmp("_desk_diff", LS._desk_small_gray(img1), LS._desk_small_gray(img2))
cmp("_desk_diff", LS._desk_small_gray(img1), LS._desk_small_gray(img3))
cmp("_desk_diff", None, img1)
cmp("_desk_diff", img1, None)
g3 += 4
out["grid"]["desk_cases"] = g3

def hbox(x, y, w=60.0, h=80.0, tile="1万", conf=0.9, raw=None):
    r = {"box": [x, y, x + w, y + h], "tile": tile, "conf": conf}
    if raw is not None:
        r["tile_raw"] = raw
    return r

hand_rows_sets = [
    [], [hbox(0, 0, tile="?", conf=0.9)],
    [hbox(10, 70, conf=0.2)],
    [hbox(10 * i, 70, tile=f"{i}万", raw=f"{(i+3)%9+1}万") for i in range(14)],
    [hbox(10 * i, 70, tile=f"{i}万") for i in range(14)] + [hbox(105, 72, w=130, h=85, tile="跨框")],
    [hbox(10 * i, 70, tile=f"{i}万") for i in range(2)] + [hbox(20, 20, tile="桌面牌")],
]
g4 = 0
for rows in hand_rows_sets:
    cmp("_hand_band_ref", rows)
    ref0 = LS._hand_band_ref(rows)
    cmp("_filter_hand_rows", rows, None, 1080.0)
    cmp("_filter_hand_rows", rows, ref0, 1080.0)
    cmp("_filter_hand_rows", rows, {"cy": 110.0, "h": 80.0, "w": 60.0}, None)
    g4 += 4
out["grid"]["hand_cases"] = g4

hist = [
    {"tile": "1万", "box": [10, 700, 70, 780], "track_id": 1},
    {"tile": "2万", "box": [200, 705, 260, 785], "track_id": 2},
    {"tile": "5筒", "box": [300, 740, 360, 820], "track_id": 3, "zone": "我"},
    {"tile": "", "box": None, "track_id": 4},
    {"tile": "9条", "box": [400, 690, 460, 770], "track_id": 5},
]
hb = [[0, 690, 120, 830], [180, 690, 300, 830]]
g5 = 0
for fw, fh in ((1920.0, 1080.0), (1280.0, 720.0), (0, 0)):
    cmp("_filter_hand_band_history", hist, hb, fw, fh)
    cmp("_filter_hand_band_history", [], [], 1920, 1080)
    g5 += 2
out["grid"]["band_hist_cases"] = g5

class T:
    def __init__(self, tid, state, misses):
        self.track_id, self.state, self.misses = tid, state, misses
tracks = [T(2, "occluded", 9), T(3, "occluded", 8), T(5, "active", 20)]
g6 = 0
for mm in (8, 3, 0):
    for trs in (tracks, []):
        cmp("_drop_stale_occluded_history", hist, trs, mm)
        g6 += 1
out["grid"]["drop_stale_cases"] = g6

# —— 过滤链顺序（在 table_history 组装区域内检查调用次序） ——
src = Path("D:/AI-Projects/mahjong_ai_v1/mahjong/live_server.py").read_text(encoding="utf-8")
i = src.find("_hist_raw = memory.history_rows(")
region = src[i:i + 2600]
pats = ["_drop_stale_occluded_history(", "filter_dead_history_rows(", "_filter_hand_band_history(",
        "apply_fp_filter(", "_exclude_meldzone_ledger_rows(", 'res["table_history"] =']
pos = [region.find(p) for p in pats]
out["chain"] = {"patterns": pats, "positions": pos,
                "note": "history_rows → drop_stale → dead → hand_band → fp → meldzone → table_history"}
out["chain"]["order_ok"] = all(p >= 0 for p in pos) and pos == sorted(pos)

total = sum(v for v in out["grid"].values() if isinstance(v, int))
out["summary"] = {
    "identity_all_true": all(v is True for v in out["identity"].values()),
    "code_same_all_true": all(v is True for v in out["code_same"].values()),
    "grid_total_cases": total,
    "grid_mismatches": len(out["errors"]),
    "chain_ok": bool(out["chain"].get("order_ok")),
}
(ROOT / "outputs/handoff_1226/RT_arch/equivalence_step3.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print(json.dumps(out["summary"], ensure_ascii=False))
if out["errors"]:
    print("MISMATCH SAMPLES:", json.dumps(out["errors"][:3], ensure_ascii=False)[:600])
    sys.exit(1)
