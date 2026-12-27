# -*- coding: utf-8 -*-
"""RT_arch R6 守卫：saved_mode 回放簇搬到 live_saved 的零行为变化。

1) AST 逐字：4 个函数体与 bak_r6 完全一致（`_LS.` 归一后）；
2) 符号身份：live_server.X is live_saved.X；真实子进程双向 import 顺序各验一次；
3) 行为对拍：_saved_cutoff / _saved_effective_at / _build_saved_auto 用同一套 fake 数据源
   分别打到「bak_r5 旧模块」与「live_saved 新函数」（两侧各 patch 自己模块的同名槽位），
   返回值/写回/异常语义逐字段一致；_manual_hand_active 边界单测。
4) 调用点计数：live_server 对被搬名字的外部引用与改前一致。
"""
import ast
import importlib
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BAK = ROOT / "outputs/handoff_1226/RT_arch/live_server.py.bak_r6"
NAMES = ['_manual_hand_active', '_saved_cutoff', '_saved_effective_at', '_build_saved_auto']


def _load_bak_module():
    tmp = ROOT / "outputs/handoff_1226/RT_arch/_bak_live_server_saved_mod.py"
    tmp.write_bytes(BAK.read_bytes())
    spec = importlib.util.spec_from_file_location("mahjong._rtarch_saved_bak", tmp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _funcs(tree):
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NAMES}


def _body_src(node):
    return ast.unparse(ast.Module(body=list(node.body), type_ignores=[]))


def test_ast_bodies_identical_vs_bak():
    old = _funcs(ast.parse(BAK.read_text(encoding="utf-8")))
    new = _funcs(ast.parse((ROOT / "mahjong/live_saved.py").read_text(encoding="utf-8")))
    assert set(old) == set(new) == set(NAMES)
    for nm in NAMES:
        assert _body_src(new[nm]).replace("_LS.", "") == _body_src(old[nm]), nm


def test_identity_and_constants():
    from mahjong import live_server as LS
    from mahjong import live_saved as SV
    for nm in NAMES:
        assert SV.__dict__[nm] is LS.__dict__[nm], nm
    old = _load_bak_module()
    assert LS.MANUAL_HAND_WINDOW == old.MANUAL_HAND_WINDOW
    assert LS.SAVED_NEAR_TOL == old.SAVED_NEAR_TOL  # 阈值常量数值零改动（只搬函数）


def test_import_order_subprocess():
    code_a = (
        "import sys; sys.path.insert(0, r'%s');"
        "from mahjong import live_server as LS; from mahjong import live_saved as SV;"
        "print(all(SV.__dict__[n] is LS.__dict__[n] for n in %r))" % (str(ROOT), NAMES))
    code_b = (
        "import sys; sys.path.insert(0, r'%s');"
        "from mahjong import live_saved as SV; import mahjong.live_server as LS;"
        "print(all(SV.__dict__[n] is LS.__dict__[n] for n in %r))" % (str(ROOT), NAMES))
    py = str(ROOT / ".venv/Scripts/python.exe")
    for code in (code_a, code_b):
        r = subprocess.run([py, "-X", "utf8", "-c", code], capture_output=True, text=True, timeout=60)
        assert r.stdout.strip().endswith("True"), (r.stdout, r.stderr[-400:])


class Rec:
    def __init__(self, **kw):
        self.video_path = "fake.mp4"
        self.learning_dir = "ldir"
        self.saved_mode = True
        self.saved_cutoff_ids = (-1, -1)
        self.manual_override = False
        self.manual_override_t = None
        self.own_hand = ["1万"]
        self.__dict__.update(kw)


def test_manual_hand_active_boundaries():
    from mahjong import live_saved as SV
    from mahjong import live_server as LS
    W = LS.MANUAL_HAND_WINDOW
    r = Rec()
    assert SV._manual_hand_active(r, 1.0) is False              # 未开 override
    r2 = Rec(manual_override=True, manual_override_t=None)
    assert SV._manual_hand_active(r2, 999.0) is True            # 旧语义：一直生效
    r3 = Rec(manual_override=True, manual_override_t=10.0)
    assert SV._manual_hand_active(r3, 10.0 + W) is True         # 边界含
    assert SV._manual_hand_active(r3, 10.0 + W + 1e-6) is False
    assert SV._manual_hand_active(r3, "abc") is True            # 非法 t → 保守 True（逐字语义）
    r4 = Rec(manual_override=True, own_hand=[])
    assert SV._manual_hand_active(r4, 1.0) is False             # 空手牌不算生效


def _call(fn, *a, **k):
    try:
        return ("ok", fn(*a, **k))
    except Exception as exc:  # noqa: BLE001
        return ("err", type(exc).__name__)


def test_parity_cutoff_effective_build(monkeypatch):
    # 新侧函数经 `_LS.<name>` 解析 → patch live_server 槽位（monkeypatch 自动回滚，不污染全量后续用例）；
    # 旧侧函数 __globals__ 是其模块自身 dict → patch bak 模块。两侧各 patch 各的。
    from mahjong import live_server as LS
    old = _load_bak_module()

    def _mk(mod, fake_ids, exc_ids=False):
        def ids(vp, learning_dir=None):
            if exc_ids:
                raise RuntimeError("db down")
            return fake_ids
        monkeypatch.setattr(mod, "saved_max_ids", ids, raising=False)

    # ---- _saved_cutoff ----
    def _cutoff_case(mod, first_ids):
        _mk(mod, first_ids)
        rec = Rec()
        got = mod._saved_cutoff(rec)
        again = mod._saved_cutoff(rec)  # 已固化：不再问数据源（结果稳定）
        return got, again, tuple(rec.saved_cutoff_ids)
    assert _cutoff_case(old, (7, 9)) == _cutoff_case(LS, (7, 9))

    def _cutoff_err(mod):
        _mk(mod, None, exc_ids=True)
        rec = Rec()
        return mod._saved_cutoff(rec), tuple(rec.saved_cutoff_ids)
    assert _cutoff_err(old) == _cutoff_err(LS)

    # ---- _saved_effective_at ----
    def _eff_case(mod, info, exc=False, saved_mode=True, preload=True):
        _mk(mod, (5, 5))
        monkeypatch.setattr(mod, "_history_preload_enabled", lambda flag: preload, raising=False)

        def near(vp, t, tol=None, learning_dir=None, event_max_id=None, hand_max_id=None):
            if exc:
                raise RuntimeError("io")
            assert event_max_id == 5 and hand_max_id == 5  # cutoff 透传
            assert abs(t - 2.0) < 1e-9 and tol is not None
            return info
        monkeypatch.setattr(mod, "saved_near", near, raising=False)
        rec = Rec(saved_mode=saved_mode)
        mod._saved_cutoff(rec)
        return _call(mod._saved_effective_at, rec, 2.0)
    cases = [
        ({"any": True, "has_before": True}, False, True, True),   # 该回放
        ({"any": True, "has_before": False}, False, True, True),  # 只有未来记录 → 不回放
        ({"any": False}, False, True, True),
        ({"any": True, "has_before": True}, True, True, True),    # 数据源炸 → False
        ({"any": True, "has_before": True}, False, False, True),  # 用户没开 saved_mode
        ({"any": True, "has_before": True}, False, True, False),  # 主开关关
    ]
    for info, exc, sm, pre in cases:
        assert _eff_case(old, info, exc, sm, pre) == _eff_case(LS, info, exc, sm, pre), (info, exc, sm, pre)

    # ---- _build_saved_auto：同构拼装逐字段一致 ----
    def _build_case(mod, events, snap):
        monkeypatch.setattr(mod, "list_recognition_events",
                            lambda vp, t_max=None, learning_dir=None, max_id=None: events, raising=False)
        monkeypatch.setattr(mod, "latest_hand_snapshot",
                            lambda vp, t_max=None, learning_dir=None, max_id=None: snap, raising=False)
        monkeypatch.setattr(mod, "_video_size_cached", lambda vp: (1920, 1080), raising=False)
        rec = Rec()
        rules = {"turn_order": ("我", "下家", "对家", "上家")}
        return _call(mod._build_saved_auto, rec, 12.34, rules, cutoff=(5, 5))
    ev_full = [
        {"id": 1, "tile": "5万", "player": "我", "t": 1.2, "confidence": 0.9123456,
         "source": "auto", "box": [1, 2, 3, 4], "frame_w": 1920, "frame_h": 1080},
        {"id": 2, "tile": "?", "player": "?", "t": 2.4, "confidence": 0, "source": "origin"},
        {"id": 3, "tile": "3条", "player": "上家", "t": 3.0, "confidence": 0.7, "source": "user"},
        {"id": 4, "tile": "9筒", "player": "对家", "t": 3.6, "confidence": 0.6, "source": "mark",
         "frame_w": 0, "frame_h": 0},
    ]
    snap_full = {"tiles": ["1万", "2万"], "t": 3.1, "conf": 0.88, "melds": [{"k": 1}]}
    for events, snap in (
            ([], None), (ev_full, snap_full), (ev_full, None),
            ([{"id": 0, "player": "下家", "source": "hand"}], snap_full),
    ):
        assert _build_case(old, events, snap) == _build_case(LS, events, snap), (events, snap)


def test_call_sites_counts_unchanged():
    old_tree = ast.parse(BAK.read_text(encoding="utf-8"))
    new_tree = ast.parse((ROOT / "mahjong/live_server.py").read_text(encoding="utf-8"))

    def ext_loads(tree, moved_spans):
        cnt = defaultdict(int)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in NAMES and isinstance(node.ctx, ast.Load):
                if any(s <= node.lineno <= e for s, e in moved_spans):
                    continue
                cnt[node.id] += 1
        return dict(cnt)
    old_spans = [(n.lineno, n.end_lineno) for n in old_tree.body
                 if isinstance(n, ast.FunctionDef) and n.name in NAMES]
    assert ext_loads(old_tree, old_spans) == ext_loads(new_tree, [])
    assert sum(ext_loads(new_tree, []).values()) >= 8

    # live_routes 经 _LS 的引用在回填后可解析（同一对象）
    from mahjong import live_server as LS
    from mahjong import live_saved as SV
    routes_src = (ROOT / "mahjong/live_routes.py").read_text(encoding="utf-8")
    assert "_LS._saved_cutoff" in routes_src and "_LS._manual_hand_active" in routes_src
    assert LS.__dict__["_saved_cutoff"] is SV._saved_cutoff
