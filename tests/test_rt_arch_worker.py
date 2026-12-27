# -*- coding: utf-8 -*-
"""RT_arch R4 守卫：_auto_worker 阶段函数抽到 live_worker 的零行为变化。

核心证据：
1) `_store_stage`/`_analyze_stage` 函数体与改前备份（bak_r4）里的嵌套 `_store`/`_analyze`
   在 AST 级逐字一致（仅 _env_flag → _LS._env_flag 的运行时解析改法，比对前归一）；
2) live_server 侧只剩薄委托 shim 与阶段调用，`_run`/循环结构未动；
3) `_fast_decision` 与 `_compute_fast` 全参数网格等值，且对 live_server._compute_fast 的
   monkeypatch 保持透明（运行时解析证据）；
4) `_pick_target_and_run_t`/`_store_stage` 语义单测（夹取/回拖/守卫/截断）。
"""
import ast
import itertools
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BAK = ROOT / "outputs/handoff_1226/RT_arch/live_server.py.bak_r4"


def _nested_def(tree_root, name):
    fn = next(n for n in ast.walk(tree_root)
              if isinstance(n, ast.FunctionDef) and n.name == "_auto_worker")
    return next(n for n in ast.walk(fn) if isinstance(n, ast.FunctionDef) and n.name == name)


def _body_src(node):
    body = list(node.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]  # 去 docstring（本轮新增注释不进 AST，天然不参与比对）
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def test_store_analyze_bodies_ast_identical():
    new_tree = ast.parse((ROOT / "mahjong/live_worker.py").read_text(encoding="utf-8"))

    def top_func(name):
        return next(n for n in new_tree.body if isinstance(n, ast.FunctionDef) and n.name == name)

    old_tree = ast.parse(BAK.read_text(encoding="utf-8"))
    old_store = _nested_def(old_tree, "_store")
    old_analyze = _nested_def(old_tree, "_analyze")
    assert _body_src(top_func("_store_stage")) == _body_src(old_store)
    new_an = _body_src(top_func("_analyze_stage")).replace("_LS._env_flag(", "_env_flag(")
    assert new_an == _body_src(old_analyze)


def test_live_server_shims_are_thin():
    tree = ast.parse((ROOT / "mahjong/live_server.py").read_text(encoding="utf-8"))
    store = _nested_def(tree, "_store")
    analyze = _nested_def(tree, "_analyze")
    for node, target in ((store, "live_worker._store_stage"), (analyze, "live_worker._analyze_stage")):
        stmts = [s for s in node.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
        assert len(stmts) == 1 and target in ast.unparse(stmts[0]), node.name
    src = (ROOT / "mahjong/live_server.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_auto_worker")
    assert any(isinstance(n, ast.While) for n in ast.walk(fn)), "线程 while 循环结构必须保留"
    assert "live_worker._fast_decision(chase, last_t_seen, last_bucket, run_t, _afl, _fast_bucket_fix_enabled())" in src
    assert "live_worker._pick_target_and_run_t(record, last_target_t, last_target_advance_wall)" in src
    assert "fast = _compute_fast(" not in src.split("def _auto_worker")[1]  # 主循环直调已换为 _fast_decision
    assert "def _run(frame: Any, t: float, rules: Any, fast: bool, roi: bool = True)" in src  # _run 签名未动


def test_fast_decision_grid_identical_and_patch_transparent():
    from mahjong import live_server as LS
    from mahjong import live_worker as LW
    vals = [None, 0.0, 0.9, 1.0, 1.1, 1.9, 2.0, 2.1, 41.0, 41.3, 41.85, 42.0]
    n = 0

    def call(f, *a):
        try:
            return f(*a)
        except Exception as exc:  # 双侧异常同为 'E'（委托实现必然一致）
            return "E:" + type(exc).__name__
    for chase, lts, lb, rt, afl, bf in itertools.product(
            [0, 1, 2], vals, vals, vals, [0.0, 0.3, 1.1, 1.8], [False, True]):
        lb2 = None if lb is None else int(lb)
        args = (chase, lts, lb2, rt, afl, bf)
        assert call(LW._fast_decision, *args) == call(LS._compute_fast, *args)
        n += 1
    assert n == 3 * 12 * 12 * 12 * 4 * 2  # 全网格 41472 组（含双侧同异常位）
    orig = LS._compute_fast
    try:
        LS._compute_fast = lambda *a: "SENTINEL"
        assert LW._fast_decision(1, None, None, 2.0, 1.0, False) == "SENTINEL"  # 运行时解析=monkeypatch 透明
    finally:
        LS._compute_fast = orig


class _Rec:
    def __init__(self, target_t, start=0.0, end=100.0):
        self.auto_lock = threading.Lock()
        self.auto_result = None
        self.auto_history = []
        self.target_t = target_t
        self.start_time = start
        self.end_time = end


def test_pick_target_clamp_advance_backseek():
    from mahjong import live_worker as LW
    # 夹取上界 end-0.05、下界 start
    r = _Rec(999.0, 0.0, 60.0)
    t, bucket, wall, last, bs = LW._pick_target_and_run_t(r, None, 0.0)
    assert t == 59.95 and bucket == 59 and last == 59.95 and bs is False
    r2 = _Rec(-5.0, 10.0, 60.0)
    t2, *_ = LW._pick_target_and_run_t(r2, None, 0.0)
    assert t2 == 10.0
    # 前进：wall 更新为单调时钟（>0），非传入值
    r3 = _Rec(12.0)
    t3, b3, w3, l3, bs3 = LW._pick_target_and_run_t(r3, 11.0, -1.0)
    assert w3 > 0 and bs3 is False and l3 == 12.0
    # 小步回退（<0.5）：不算回拖，wall 不更新
    r4 = _Rec(10.8)
    t4, b4, w4, l4, bs4 = LW._pick_target_and_run_t(r4, 11.0, -7.0)
    assert bs4 is False and w4 == -7.0 and t4 == 10.8
    # 回拖 >0.5s 且 auto_result 更晚（> t+0.5）：清结果 + back_seek
    r5 = _Rec(20.0)
    r5.auto_result = {"t": 30.0}
    t5, b5, w5, l5, bs5 = LW._pick_target_and_run_t(r5, 30.0, -1.0)
    assert bs5 is True and r5.auto_result is None
    # 回拖但 auto_result 不比 t 晚 0.5s 以上：不清（守卫条件逐字保留）
    r6 = _Rec(20.0)
    r6.auto_result = {"t": 20.3}
    _, _, _, _, bs6 = LW._pick_target_and_run_t(r6, 30.0, -1.0)
    assert bs6 is True and r6.auto_result == {"t": 20.3}


def test_store_stage_semantics():
    from mahjong import live_worker as LW
    r = _Rec(0.0)
    res = {"hand": [1], "hand_tiles": ["1万"], "hand_conf": 0.5}
    LW._store_stage(r, res, 5, True, t=5.316)
    assert r.auto_result["ok"] is True and r.auto_result["t"] == 5.316
    assert r.auto_result["input_t"] == 5.316 and r.auto_result["fast"] is True
    # 更旧 t 不覆盖更新
    LW._store_stage(r, {"t_placeholder": 1}, 4, False, t=4.0)
    assert r.auto_result["bucket"] == 5 and len(r.auto_history) == 1
    # 更新 t 覆盖并追加历史
    LW._store_stage(r, {}, 6, False, t=6.0, input_t=6.35)
    assert r.auto_result["input_t"] == 6.35 and len(r.auto_history) == 2
    for i in range(50):
        LW._store_stage(r, {}, 10, False, t=10.0 + i * 0.01, input_t=None)
    assert len(r.auto_history) == 40  # 40 条环形截断不变


def test_analyze_stage_engine_contract(tmp_path, monkeypatch):
    from mahjong import live_worker as LW

    class Eng:
        def __init__(self, reject=()):
            self.calls = []
            self.reject = set(reject)

        def analyze_frame(self, frame, rules, **kw):
            for k in self.reject:
                if k in kw:
                    raise TypeError(k)
            self.calls.append(kw)
            return {"rows": []}

    rec = _Rec(0.0)

    class Doc:
        @staticmethod
        def effective_rules():
            return {}

    monkeypatch.delenv("MAHJONG_FAST_TABLE_MODE", raising=False)
    e = Eng()
    out = LW._analyze_stage(e, rec, "F", Doc.effective_rules(), True, known_boxes=[[1, 2, 3, 4]],
                            skip_hand=True, hand_boxes_hint=[[5, 6, 7, 8]], roi=False)
    assert out == {"rows": []}
    kw = e.calls[-1]
    assert kw["fast"] is True and kw["known_boxes"] == [[1, 2, 3, 4]] and kw["skip_hand"] is True
    assert kw["hand_boxes_hint"] == [[5, 6, 7, 8]] and kw["roi"] is False
    assert kw["table_detect_mode"] == "wide_once" and kw["cluster_duplicates"] is True
    assert kw["withhold_ghost_white"] is True and kw["debug"] is False
    monkeypatch.setenv("MAHJONG_FAST_TABLE_MODE", "default")
    e2 = Eng()
    LW._analyze_stage(e2, rec, "F", Doc.effective_rules(), True)
    assert "table_detect_mode" not in e2.calls[-1]
    monkeypatch.delenv("MAHJONG_FAST_TABLE_MODE", raising=False)
    # 旧引擎回退链：拒绝 known_boxes → 无 extras 的最小调用（逐字保留的 TypeError 兜底）
    e3 = Eng(reject=("known_boxes",))
    out3 = LW._analyze_stage(e3, rec, "F", Doc.effective_rules(), False, known_boxes=[[0, 0, 1, 1]])
    assert out3 == {"rows": []} and e3.calls[-1] == {"fast": False}
    # roi=True 必须显式传（引擎默认 roi=None 会按 not fast 关闭 fast 帧 ROI —— 原注释语义）
    e4 = Eng()
    LW._analyze_stage(e4, rec, "F", Doc.effective_rules(), False)
    assert e4.calls[-1]["roi"] is True


def test_import_cycle_both_orders():
    import importlib
    lw = importlib.import_module("mahjong.live_worker")
    ls = importlib.import_module("mahjong.live_server")
    assert lw._LS is ls
