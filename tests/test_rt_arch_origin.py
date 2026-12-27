# -*- coding: utf-8 -*-
"""RT_arch R5 守卫：origin 簇 13 个纯函数搬到 live_origin 的零行为变化。

1) AST 级逐字：live_origin 的 13 个函数体与改前备份（bak_r5）模块级 def 完全一致
   （唯一机械变换 `_LS.` 前缀归一后 unified diff 为空）；
2) 符号身份：live_server.X is live_origin.X 全 True；默认参数值等于 live_server 常量现值；
3) 真实双向 import 顺序（子进程各测一遍）；
4) 行为对拍：同一批固定输入（含空 frames/单帧/非法向量/NaN/除零/畸形 dict）打到
   「bak_r5 旧模块」与「live_origin 新函数」，返回值/异常类型逐条一致；
5) 调用点数量：live_server 里对这 13 个名字的外部引用计数与改前完全一致（调用点零改动）。
"""
import ast
import importlib
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BAK = ROOT / "outputs/handoff_1226/RT_arch/live_server.py.bak_r5"

NAMES = ['_origin_hint_usable', '_origin_v2_enabled', '_origin_calib_enabled', '_side_from_origin_vector',
         '_origin_moving_skin_blobs', '_origin_pick_samples', '_origin_skin_blobs',
         '_estimate_origin_enhanced', '_origin_calib_conf', '_origin_window_frames',
         '_origin_blob_side_prior', '_origin_predict_window', '_estimate_origin_calibrated']


def _load_bak_module():
    tmp = ROOT / "outputs/handoff_1226/RT_arch/_bak_live_server_origin_mod.py"
    tmp.write_bytes(BAK.read_bytes())
    spec = importlib.util.spec_from_file_location("mahjong._rtarch_origin_bak", tmp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _defs(tree):
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NAMES}


def _body_src(node, strip_ls=False):
    src = ast.unparse(ast.Module(body=list(node.body), type_ignores=[]))
    return src.replace("_LS.", "") if strip_ls else src


def test_ast_bodies_identical_vs_bak():
    old = _defs(ast.parse(BAK.read_text(encoding="utf-8")))
    new = _defs(ast.parse((ROOT / "mahjong/live_origin.py").read_text(encoding="utf-8")))
    assert set(old) == set(new) == set(NAMES)
    for nm in NAMES:
        assert _body_src(new[nm], strip_ls=True) == _body_src(old[nm]), nm


def test_identity_and_defaults():
    from mahjong import live_server as LS
    from mahjong import live_origin as LO
    for nm in NAMES:
        assert LO.__dict__[nm] is LS.__dict__[nm], nm
    assert LO._estimate_origin_enhanced.__defaults__[0] == LS.ORIGIN_MIN_AREA_FRAC
    assert LO._origin_predict_window.__defaults__[0] == LS.ORIGIN_MIN_AREA_FRAC
    old = _load_bak_module()
    # 阈值常量一个没动（本步只搬函数）
    for c in ("ORIGIN_MIN_AREA_FRAC", "ORIGIN_LINK_PX", "ORIGIN_CALIB_TABLE", "ORIGIN_B_VETO",
              "ORIGIN_CAPTURE_MIN_CONF", "ORIGIN_CAPTURE_MIN_SAMPLES", "_ORIGIN_SIDE_TO_PLAYER"):
        assert getattr(LS, c) == getattr(old, c), c


def test_import_order_subprocess():
    code_a = ("import sys; sys.path.insert(0, r'%s');"
              "from mahjong import live_server as LS; from mahjong import live_origin as LO;"
              "print(LO._LS is LS and all(LO.__dict__[n] is LS.__dict__[n] for n in %r))" % (str(ROOT), NAMES))
    code_b = ("import sys; sys.path.insert(0, r'%s');"
              "from mahjong import live_origin as LO; import mahjong.live_server as LS;"
              "print(LO._LS is LS and all(LO.__dict__[n] is LS.__dict__[n] for n in %r))" % (str(ROOT), NAMES))
    py = str(ROOT / ".venv/Scripts/python.exe")
    for code in (code_a, code_b):
        r = subprocess.run([py, "-X", "utf8", "-c", code], capture_output=True, text=True, timeout=60)
        assert r.stdout.strip().endswith("True"), (code[:40], r.stdout, r.stderr[-300:])


def _run(f, *a, **k):
    try:
        return ("ok", f(*a, **k))
    except Exception as exc:  # noqa: BLE001
        return ("err", type(exc).__name__)


CASES = [
    ("_side_from_origin_vector", (0, 0, 0.5, 0.5, 100), {}),
    ("_side_from_origin_vector", (0, 0, 0.5, 0.5, 100, 0), {}),
    ("_side_from_origin_vector", (10, 0, 0.5, 0.5, 100), {}),
    ("_side_from_origin_vector", (-10, 0, 0.5, 0.5, 0), {}),
    ("_side_from_origin_vector", (0, 10, 0.5, 0.5, -3), {}),
    ("_side_from_origin_vector", (0, -10, 0.5, 0.5, 100), {}),
    ("_side_from_origin_vector", (3.5, 4, 1.75, 2, 100), {}),
    ("_side_from_origin_vector", (0.03, 0.03, 0.5, 0.5, 1.0), {}),
    ("_side_from_origin_vector", (float("nan"), 1, 0.5, 0.5, 100), {}),
    ("_side_from_origin_vector", ("1e-2", "2e-2", 0.4, 0.6, 100), {}),
    ("_side_from_origin_vector", (None, 1, 0.5, 0.5, 100), {}),
    ("_origin_hint_usable", (None,), {}),
    ("_origin_hint_usable", ("",), {}),
    ("_origin_hint_usable", ({},), {}),
    ("_origin_hint_usable", ({"side": "bottom"},), {}),
    ("_origin_hint_usable", ({"side": "bottom", "confidence": 0.9, "samples": 3},), {}),
    ("_origin_hint_usable", ({"side": "", "confidence": 1.0, "samples": 99},), {}),
    ("_origin_pick_samples", ([],), {}),
    ("_origin_pick_samples", ([[], []],), {}),
    ("_origin_pick_samples", ([[{"conf": 0.9, "t": 0.0}], [{"conf": 0.1, "t": 0.3}]],), {}),
    ("_origin_pick_samples", ([[None], [1, "x"]],), {}),
    ("_origin_window_frames", ([], 0.0, 0.0, 1.0), {}),
    ("_origin_window_frames", ([(2.0, "b"), (1.0, "a"), (5.0, "c")], 1.5, 0.8, 2.2), {}),
    ("_origin_window_frames", ([("x", 1)], 0, 0, 1), {}),
    ("_origin_window_frames", ("notalist", 0, 0, 1), {}),
    ("_origin_calib_conf", (-1.0,), {}),
    ("_origin_calib_conf", (0.0,), {}),
    ("_origin_calib_conf", (0.5,), {}),
    ("_origin_calib_conf", (1.0,), {}),
    ("_origin_calib_conf", (9.0,), {}),
    ("_origin_calib_conf", (float("nan"),), {}),
    ("_origin_blob_side_prior", ({},), {}),
    ("_origin_blob_side_prior", ({"x": 0.5, "y": 0.9, "w": 0.1, "h": 0.1, "area": 0.01},), {}),
    ("_origin_blob_side_prior", ({"side": "left"},), {}),
    ("_origin_blob_side_prior", ({"x": "a", "y": None, "w": 1, "h": 1, "area": -5},), {}),
    ("_origin_moving_skin_blobs", ([], (0.5, 0.5), (0.6, 0.6)), {}),
    ("_origin_moving_skin_blobs", ([(0.0, "not-an-image")], (0.5, 0.5), (0.6, 0.6)), {}),
    ("_origin_skin_blobs", ([], (0.5, 0.5), (0.6, 0.6)), {}),
    ("_origin_skin_blobs", ([(0.0, None)], (0.5, 0.5), (0.6, 0.6)), {}),
    ("_estimate_origin_enhanced", ([], None), {}),
    ("_estimate_origin_enhanced", ([], (0.1, 0.1, 0.2, 0.2)), {}),
    ("_estimate_origin_enhanced", ("bad", None), {}),
    ("_origin_predict_window", ([], None), {}),
    ("_origin_predict_window", ([], (0.1, 0.1, 0.2, 0.2)), {}),
    ("_estimate_origin_calibrated", ([], [], None), {}),
    ("_estimate_origin_calibrated", ([], [], (0.1, 0.1, 0.2, 0.2)), {}),
    ("_estimate_origin_calibrated", (None, [], []), {}),
    ("_origin_v2_enabled", (), {}),      # 同一进程 env 下新旧必须同值
    ("_origin_calib_enabled", (), {}),
]


def test_parity_fixed_inputs():
    from mahjong import live_origin as LO
    old = _load_bak_module()
    checked = set()
    for nm, args, kwargs in CASES:
        checked.add(nm)
        a = _run(getattr(old, nm), *args, **kwargs)
        b = _run(getattr(LO, nm), *args, **kwargs)
        assert a == b, (nm, args, a, b)
    assert checked == set(NAMES), "对拍未覆盖全部 13 个函数: " + str(set(NAMES) - checked)


def test_env_switch_patch_transparent(monkeypatch):
    from mahjong import live_server as LS
    orig = LS._env_flag
    try:
        assert LS._origin_v2_enabled() is not None and LS._origin_calib_enabled() is not None
        LS._env_flag = lambda name, default="1": False
        assert LS._origin_v2_enabled() is False and LS._origin_calib_enabled() is False  # 经 _LS 运行时解析
        LS._env_flag = lambda name, default="1": True
        assert LS._origin_v2_enabled() is True
    finally:
        LS._env_flag = orig


def test_call_sites_counts_unchanged():
    old_tree = ast.parse(BAK.read_text(encoding="utf-8"))
    new_tree = ast.parse((ROOT / "mahjong/live_server.py").read_text(encoding="utf-8"))

    def ext_loads(tree, moved_spans):
        cnt = defaultdict(int)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in NAMES and isinstance(node.ctx, ast.Load):
                if any(s <= node.lineno <= e for s, e in moved_spans):
                    continue  # 被搬 def 内部（含同簇互引）不计
                cnt[node.id] += 1
        return dict(cnt)

    old_spans = [(n.lineno, n.end_lineno) for n in old_tree.body
                 if isinstance(n, ast.FunctionDef) and n.name in NAMES]
    old_cnt = ext_loads(old_tree, old_spans)
    new_cnt = ext_loads(new_tree, [])  # 新文件里这 13 个 def 已不存在
    assert old_cnt == new_cnt, (old_cnt, new_cnt)
    assert sum(new_cnt.values()) >= 10, "调用点太少，计数测试无意义"
