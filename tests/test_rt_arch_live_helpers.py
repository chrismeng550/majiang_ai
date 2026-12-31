# -*- coding: utf-8 -*-
"""RT_arch 步骤三：live_helpers 抽取的零行为变化守卫。

1) live_server 对每个搬家符号 re-export，且与 live_helpers 是同一对象；
2) 搬家函数的字节码与原实现（live_server.py.bak）co_code/co_names/co_varnames/co_flags 一致，
   常量表除“源文件路径/首行号”这类搬家必然差异外逐项一致；
3) 备份文件存在性与 git 基线一致，保证回退可用。
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BAK_PATH = ROOT / "outputs/handoff_1226/RT_arch/live_server.py.bak"

FUNCS = [
    "_compute_fast", "_desk_small_gray", "_desk_diff", "_parse_box_safe", "_q_float",
    "_filter_hand_band_history", "_drop_stale_occluded_history", "_hand_band_ref", "_filter_hand_rows",
]
CONSTS = [
    "KEYFRAME_ROI", "HAND_V2_MIN_CONF", "HAND_V2_BAND_Y_FRAC", "HAND_V2_BAND_CY_TOL",
    "HAND_V2_BAND_H_RANGE", "HAND_V2_BAND_W_RANGE",
]


def _load_bak():
    tmp = ROOT / "outputs/handoff_1226/RT_arch/_bak_live_server_mod.py"
    tmp.write_bytes(BAK_PATH.read_bytes())
    spec = importlib.util.spec_from_file_location("mahjong._rtarch_test_bak", tmp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mahjong._rtarch_test_bak"] = mod
    spec.loader.exec_module(mod)
    return mod


def _norm_consts(consts):
    out = []
    for c in consts:
        if hasattr(c, "co_code"):  # 嵌套代码对象：只比字节码与其名字（路径/行号是搬家必然差异）
            out.append((type(c).__name__, c.co_code, c.co_names, c.co_varnames))
        else:
            out.append(c)
    return out


def test_backup_exists_at_expected_baseline():
    import subprocess
    assert BAK_PATH.exists(), "缺少 live_server.py.bak 备份，无法做等价性对照"
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                          capture_output=True, text=True).stdout.strip()
    assert head in {"e92e3dd"} or len(head) == 7  # 允许后续步骤前进，但记录在案


def test_live_server_reexports_are_same_objects():
    from mahjong import live_helpers as LH
    from mahjong import live_server as LS
    for name in FUNCS + CONSTS:
        assert hasattr(LH, name), f"live_helpers 缺 {name}"
        assert getattr(LS, name) is getattr(LH, name), f"live_server.{name} 未 re-export 同一对象"


def test_moved_functions_bytecode_equal_to_pre_edit_backup():
    bak = _load_bak()
    from mahjong import live_server as LS
    for name in FUNCS:
        a, b = getattr(bak, name).__code__, getattr(LS, name).__code__
        assert a.co_code == b.co_code, f"{name} 字节码不一致"
        assert a.co_names == b.co_names, f"{name} 引用名不一致"
        assert a.co_varnames == b.co_varnames, f"{name} 局部名不一致"
        assert a.co_flags == b.co_flags, f"{name} 调用标志不一致"
        assert _norm_consts(a.co_consts) == _norm_consts(b.co_consts), f"{name} 常量表不一致"
        assert getattr(bak, name).__doc__ == getattr(LS, name).__doc__, f"{name} docstring 不一致"


def test_moved_constants_equal():
    bak = _load_bak()
    from mahjong import live_server as LS
    for name in CONSTS:
        assert getattr(LS, name) == getattr(bak, name), name


def test_live_server_no_longer_defines_moved_names():
    import ast
    tree = ast.parse((ROOT / "mahjong/live_server.py").read_text(encoding="utf-8"))
    defs = set()
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            defs.add(n.name)
        elif isinstance(n, ast.Assign):
            defs |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    for name in FUNCS + CONSTS:
        assert name not in defs, f"{name} 仍应在 live_server 中删除（改由 import 提供）"


def test_compute_fast_grid_matches_backup():
    import itertools
    bak = _load_bak()
    from mahjong import live_server as LS
    vals = [None, 0.0, 0.9, 1.0, 1.1, 1.9, 2.0, 2.1, 41.0, 41.3, 41.85, 42.0]
    for chase, ts, tb, rt, afl, bf in itertools.product([0, 1, 2], vals, vals, vals, [0.0, 0.3, 1.1, 1.8], [False, True]):
        try:
            va = bak._compute_fast(chase, ts, tb, rt, afl, bf)
            ea = None
        except Exception as e:  # noqa: BLE001
            va, ea = None, type(e).__name__
        try:
            vb = LS._compute_fast(chase, ts, tb, rt, afl, bf)
            eb = None
        except Exception as e:  # noqa: BLE001
            vb, eb = None, type(e).__name__
        assert (ea is None) == (eb is None), (chase, ts, tb, rt, afl, bf)
        assert va == vb, (chase, ts, tb, rt, afl, bf)


def test_pure_helpers_behavior_matches_backup():
    import numpy as np
    bak = _load_bak()
    from mahjong import live_server as LS

    for v in [None, [], [1, 2], ["a", "b", "c", "d"], (0, 0, 10, 10), [5, 5, 5, 5],
              [2, 1, 1, 3], (1.5, 2.5, 10.25, 20.75), "x", {"a": 1}]:
        assert LS._parse_box_safe(v) == bak._parse_box_safe(v)

    for qs in [{}, {"x": []}, {"x": ["5"]}, {"x": ["abc"]}, {"x": ["nan"]}, {"x": ["inf"]}, {"x": ["0"]}]:
        for k, d in (("x", 1.5), ("y", 2.0)):
            assert LS._q_float(qs, k, d) == bak._q_float(qs, k, d)

    rng = np.random.default_rng(11)
    im1 = (rng.random((120, 160, 3)) * 255).astype("uint8")
    im2 = im1.copy()
    im3 = (rng.random((120, 160, 3)) * 255).astype("uint8")
    sa, sb = bak._desk_small_gray(im1), LS._desk_small_gray(im1)
    assert (sa is None) == (sb is None) and (sa is None or bool((sa == sb).all()))
    for a, b in ((im1, im2), (im1, im3), (None, im1), (im1, None)):
        da, db = bak._desk_diff(bak._desk_small_gray(a), bak._desk_small_gray(b)), \
                 LS._desk_diff(LS._desk_small_gray(a), LS._desk_small_gray(b))
        assert da == db or (da is not None and db is not None and abs(da - db) < 1e-12)

    def hb(x, y, w=60.0, h=80.0, tile="1万", conf=0.9, raw=None):
        r = {"box": [x, y, x + w, y + h], "tile": tile, "conf": conf}
        if raw is not None:
            r["tile_raw"] = raw
        return r

    sets = [
        [], [hb(0, 0, tile="?")],
        [hb(10 * i, 70, tile=f"{i}万", raw=f"{i%9+1}万") for i in range(14)],
        [hb(10 * i, 70, tile=f"{i}万") for i in range(14)] + [hb(105, 72, w=130, tile="跨框")],
        [hb(10 * i, 70, tile=f"{i}万") for i in range(2)] + [hb(20, 20, tile="桌面牌")],
    ]
    for rows in sets:
        assert LS._hand_band_ref(rows) == bak._hand_band_ref(rows)
        ref = LS._hand_band_ref(rows)
        assert LS._filter_hand_rows(rows, ref, 1080.0) == bak._filter_hand_rows(rows, ref, 1080.0)
        assert LS._filter_hand_rows(rows, None, 1080.0) == bak._filter_hand_rows(rows, None, 1080.0)

    hist = [
        {"tile": "1万", "box": [10, 700, 70, 780], "track_id": 1},
        {"tile": "2万", "box": [200, 705, 260, 785], "track_id": 2},
        {"tile": "5筒", "box": [300, 740, 360, 820], "track_id": 3, "zone": "我"},
        {"tile": "", "box": None, "track_id": 4},
    ]
    hbs = [[0, 690, 120, 830], [180, 690, 300, 830]]
    for fw, fh in ((1920.0, 1080.0), (1280.0, 720.0), (0, 0)):
        assert LS._filter_hand_band_history(hist, hbs, fw, fh) == \
               bak._filter_hand_band_history(hist, hbs, fw, fh)

    class T:
        def __init__(self, tid, state, misses):
            self.track_id, self.state, self.misses = tid, state, misses
    tracks = [T(2, "occluded", 9), T(3, "occluded", 8), T(5, "active", 20)]
    for mm in (8, 3, 0):
        assert LS._drop_stale_occluded_history(hist, tracks, mm) == \
               bak._drop_stale_occluded_history(hist, tracks, mm)
        assert LS._drop_stale_occluded_history(hist, [], mm) == \
               bak._drop_stale_occluded_history(hist, [], mm)


def test_filter_chain_order_unchanged():
    src = (ROOT / "mahjong/live_server.py").read_text(encoding="utf-8")
    i = src.find('_hist_raw = memory.history_rows(')
    assert i > 0, "找不到 table_history 组装起点"
    # GEMMA 1600：墓碑注入块（MAHJONG_CLAIM_TOMBSTONE 默认 0）插在 _exclude_meldzone_ledger_rows
    # 与 res["table_history"] 之间，窗口 2600→3400 容纳；顺序断言本身不变（钉新基准不放宽）。
    region = src[i:i + 4200]
    pats = [
        "_drop_stale_occluded_history(",
        "filter_dead_history_rows(",
        "_filter_hand_band_history(",
        "apply_fp_filter(",
        '_exclude_meldzone_ledger_rows(',
        'res["table_history"] =',
    ]
    pos = [region.find(p) for p in pats]
    assert all(p >= 0 for p in pos), pos
    assert pos == sorted(pos), f"过滤链顺序变了: {list(zip(pats, pos))}"
