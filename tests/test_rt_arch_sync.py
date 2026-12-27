# -*- coding: utf-8 -*-
"""RT_arch R8 守卫：同步簇 7 函数搬到 live_sync 的零行为变化。"""
import ast
import copy
import importlib
import subprocess
import sys
import threading
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BAK = ROOT / "outputs/handoff_1226/RT_arch/live_server.py.bak_r8"
NAMES = ['_ensure_table_memory', '_sync_auto_from_memory', '_sync_marks',
         '_sync_track_events', '_record_diag_frame', '_dense_frames_tail', '_pop_pending_origin']


def _load_bak_module():
    tmp = ROOT / "outputs/handoff_1226/RT_arch/_bak_live_server_sync_mod.py"
    tmp.write_bytes(BAK.read_bytes())
    spec = importlib.util.spec_from_file_location("mahjong._rtarch_sync_bak", tmp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    # bak 以别名加载时，R5-R7 拆分模块的回填只发生在真 live_server 命名空间；
    # 为让 bak 内旧代码路径可按搬运前形态运行，把已拆名字注入 bak（同一批函数对象）。
    for pkg in ("live_origin", "live_saved", "live_correct"):
        m = importlib.import_module("mahjong." + pkg)
        for k, v in vars(m).items():
            if k.startswith("_") and callable(v) and not hasattr(mod, k):
                setattr(mod, k, v)
            elif k in ("table_marks", "discard_conflict"):
                setattr(mod, k, v)
    return mod


def _defs(tree):
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NAMES}


def _body_src(node):
    return ast.unparse(ast.Module(body=list(node.body), type_ignores=[]))


def test_ast_bodies_identical_vs_bak():
    old = _defs(ast.parse(BAK.read_text(encoding="utf-8")))
    new = _defs(ast.parse((ROOT / "mahjong/live_sync.py").read_text(encoding="utf-8")))
    assert set(old) == set(new) == set(NAMES)
    for nm in NAMES:
        assert _body_src(new[nm]).replace("_LS.", "") == _body_src(old[nm]), nm


def test_identity_and_constants():
    from mahjong import live_server as LS
    from mahjong import live_sync as SY
    for nm in NAMES:
        assert SY.__dict__[nm] is LS.__dict__[nm], nm
    old = _load_bak_module()
    assert LS.PENDING_ORIGIN_TTL == old.PENDING_ORIGIN_TTL
    assert LS.UNKNOWN_ZONE == old.UNKNOWN_ZONE


def test_import_order_subprocess():
    code_a = ("import sys; sys.path.insert(0, r'%s');"
              "from mahjong import live_server as LS; from mahjong import live_sync as SY;"
              "print(all(SY.__dict__[n] is LS.__dict__[n] for n in %r))" % (str(ROOT), NAMES))
    code_b = ("import sys; sys.path.insert(0, r'%s');"
              "from mahjong import live_sync as SY; import mahjong.live_server as LS;"
              "print(all(SY.__dict__[n] is LS.__dict__[n] for n in %r))" % (str(ROOT), NAMES))
    py = str(ROOT / ".venv/Scripts/python.exe")
    for code in (code_a, code_b):
        r = subprocess.run([py, "-X", "utf8", "-c", code], capture_output=True, text=True, timeout=60)
        assert r.stdout.strip().endswith("True"), (r.stdout, r.stderr[-400:])


class Doc:
    def __init__(self, rules=None, setup=None, events=()):
        self._rules = rules or {"turn_order": ("我", "下家", "对家", "上家")}
        self.setup = setup or {}
        self.events = list(events)

    def effective_rules(self):
        return dict(self._rules)


class Spec:
    tiles = ("1万", "2万")
    copies = {"1万": 4, "2万": 4}


class Mem:
    def __init__(self, rows=None, sync_ret=True, raises=False):
        self._rows = rows or []
        self.sync_ret = sync_ret
        self.raises = raises
        self.fixes = [{"f": i} for i in range(7)]
        self.melds = [{"m": i} for i in range(9)]
        self.bound = []
        self.sync_calls = []

    def rows(self):
        if self.raises:
            raise RuntimeError("mem down")
        return self._rows

    def summary(self):
        return {"last_player": "我", "next_player": "下家", "turn_certain": True, "conflict": 0,
                "collision": 0, "moving": 0, "pending_association": 0, "owner_unknown": 0,
                "pending_decision": 2, "deal_seen": True, "events_bound": 3}

    def sync_marks(self, marks):
        self.sync_calls.append(tuple(marks))
        return self.sync_ret

    def bind_event(self, tid, eid, tile, player, t):
        self.bound.append((tid, eid, tile, player, round(float(t), 3)))


class Rec:
    def __init__(self, rows=None, auto=None, events=(), **kw):
        self.auto_lock = threading.Lock()
        self.auto_result = auto if auto is not None else {}
        self.auto_ignore = False
        self.video_path = "v.mp4"
        self.learning_dir = "ld"
        self.doc = Doc(events=events)
        self.table_memory = Mem(rows=rows) if rows is not None else kw.pop("table_memory", None)
        self.__dict__.update(kw)


class TR:
    """捕获 TableMemory 构造参数。"""
    last = None

    def __init__(self, *a, **kw):
        TR.last = (a, kw)
        self.reused = object()


def _scalar(kw):
    return {k: v for k, v in kw.items() if not callable(v)}


def _callables(kw):
    return sorted(k for k, v in kw.items() if callable(v))


def test_ensure_table_memory_parity(monkeypatch):
    from mahjong import live_server as LS
    old = _load_bak_module()

    def run(mod):
        monkeypatch.setattr(mod, "TableMemory", TR, raising=True)
        monkeypatch.setattr(mod, "get_tile_spec", lambda rules: Spec, raising=True)
        monkeypatch.setattr(mod, "_video_size_cached", lambda vp: (1920, 1080), raising=True)
        monkeypatch.setattr(mod, "meld_zone_of_box", lambda b, w, h: "zoneX", raising=True)
        monkeypatch.setattr(mod, "lookup_track_fix", lambda *a, **k: None, raising=True)
        rec = Rec(rows=[], table_memory=None)
        m1 = mod._ensure_table_memory(rec)
        snap = copy.deepcopy(_scalar(TR.last[1]))
        callables = _callables(TR.last[1])
        m2 = mod._ensure_table_memory(rec)  # 缓存复用：第二次不再构造（TR.last 不变）
        mz = TR.last[1].get("meld_zone_lookup")
        probe = mz([10, 10, 20, 20]) if callable(mz) else None
        return {
            "args": TR.last[0], "scalar": snap, "callables": callables,
            "reused": m1 is m2 and m1.__class__ is TR, "probe": probe,
            "flags": (rec.live_turn_recovery, rec.live_tracking),
        }

    a, b = run(old), run(LS)
    assert a["args"] == b["args"] and a["scalar"] == b["scalar"]
    assert a["callables"] == b["callables"]
    assert a["flags"] == b["flags"] and a["reused"] == b["reused"]


def test_sync_marks_and_auto_parity(monkeypatch):
    from mahjong import live_server as LS
    old = _load_bak_module()
    rows = [{"track_id": 1, "tile": "5万", "zone": "我", "tentative": False},
            {"track_id": 2, "tile": "?", "zone": ""},
            {"track_id": 3, "tile": "3条", "zone": "", "tentative": True},
            {"track_id": 4, "tile": "9筒", "zone": "下家"}]

    def run(mod, sync_ret, raises):
        rec = Rec(auto={"x": 1})
        mem = Mem(rows=copy.deepcopy(rows), sync_ret=sync_ret, raises=raises)
        rec.table_memory = mem
        events = [type("E", (), {"action": "discard", "confirmed": True, "player": "我",
                                 "tile": "5万", "event_id": "e1", "timestamp": 1.5})()]
        rec.doc = Doc(events=events)
        mod._sync_marks(rec)
        marks = rec.marks
        rec2 = Rec(auto={"y": 2})
        rec2.table_memory = mem
        mod._sync_auto_from_memory(rec2)
        return marks, mem.sync_calls, copy.deepcopy(rec2.auto_result)
    for sync_ret in (True, False):
        for raises in (False, True):
            assert run(old, sync_ret, raises) == run(LS, sync_ret, raises), (sync_ret, raises)


def _tracked_rows():
    return [
        {"track_id": 1, "tentative": True},
        {"track_id": 2, "predeal": True},
        {"track_id": 3, "meld": True},
        {"track_id": 4, "claimed": True},
        {"track_id": 5, "tile": "?"},
        {"track_id": 6, "tile": "5万", "confirmed": False},
        {"track_id": 7, "tile": "5万", "confirmed": True, "event_id": 99},
        {"track_id": 8, "tile": "5万", "confirmed": True, "marked": True, "zone": "我",
         "zone_source": "hand", "ev_hand": True, "locked": True},
        {"track_id": 9, "tile": "5万", "confirmed": True, "zone": "我", "zone_source": "turn",
         "ev_origin": True, "locked": True},          # owner_unverified（zone_source 不可信）
        {"track_id": 10, "tile": "5万", "confirmed": True, "zone": "我", "zone_source": "hand",
         "collision": True, "locked": True},           # collision
        {"track_id": 11, "tile": "5万", "confirmed": True, "zone": "我", "zone_source": "origin",
         "ev_hand": True, "locked": True, "first_t": 12.34},   # 成功
        {"track_id": 12, "tile": "3条", "confirmed": True, "zone": "下家", "zone_source": "mark",
         "ev_user": False, "user": True, "locked": True, "first_t": 12.4},  # 成功（另一事件）
        {"track_id": 13, "tile": "9万", "confirmed": True, "zone": "对家", "zone_source": "user",
         "user_fixed": True, "locked": False},          # label_not_locked
    ]


def test_sync_track_events_parity(monkeypatch):
    from mahjong import live_server as LS
    old = _load_bak_module()

    def run(mod, saved_ids_seq):
        it = iter(saved_ids_seq)
        saved = []

        def srr(vp, rows, frame_size=None, learning_dir=None):
            saved.append(tuple(r["track_id"] for r in rows))
            return next(it, [])
        monkeypatch.setattr(mod, "save_recognition_rows", srr, raising=True)
        mem = Mem(rows=[{"track_id": 90, "event_id": 7}])
        rec = Rec()
        tracked = _tracked_rows()
        saved_keys = {(12.3, "5万", "我")}
        diag = {}
        n = mod._sync_track_events(rec, mem, tracked, 13.0, 1920, 1080, saved_keys, diag)
        return n, saved, mem.bound, sorted(saved_keys), diag, tracked
    assert run(old, [[41], [42]]) == run(LS, [[41], [42]])
    assert run(old, [[]]) == run(LS, [[]])          # save_failed 路径


def test_record_diag_frame_parity(monkeypatch):
    from mahjong import live_server as LS
    old = _load_bak_module()

    class R:
        def __init__(self):
            self.calls = []

        def log_frame(self, t, w, h, tracked, **kw):
            self.calls.append((t, w, h, [r.get("track_id") for r in tracked], sorted(kw)))
            return {"frame": len(self.calls)}

    def run(mod, with_recorder):
        rec = Rec()
        if with_recorder:
            rec.diag_recorder = R()
        res = {"fast": True, "n_dets": 4, "hand_tiles": ["1万"], "hand_locked": False,
               "table_rejected": {"a": 1}, "table_by_zone": {"我": ["5万"]}, "det_diag": [{"d": 1}]}
        out = mod._record_diag_frame(rec, Mem(rows=[]), res, _tracked_rows()[:2], 3.2, 1920, 1080,
                                     {"created": []})
        return out, getattr(rec, "diag_recorder", None) and rec.diag_recorder.calls
    assert run(old, False) == run(LS, False)
    assert run(old, True) == run(LS, True)


def test_tail_and_pending_parity(monkeypatch):
    from mahjong import live_server as LS
    old = _load_bak_module()

    def run(mod):
        out = []
        for frames in ([], [(1.0, "a")], [(0.0, "a"), (0.3, "b"), (0.6, "c"), (2.0, "d")],
                       [(0.0, "a"), (0.45, "b")], [(0.0, "a"), (0.46, "b")], "bad", None,
                       [(0.0, "a"), ("x", "b")]):
            out.append(_call(mod._dense_frames_tail, frames))
        pend = lambda: [  # noqa: E731
            {"t": 0.0, "box": [98, 98, 102, 102]},          # 命中
            {"t": 0.0, "box": [0, 0, 4, 4]},                # 距离>half 落选
            {"t": -1000.0, "box": [99, 99, 101, 101]},      # TTL 过期
            {"box": [99, 99, 101, 101]},                    # 缺 t 按 0 处理（对拍两侧同语义即可）
            {"t": "bad", "box": [1, 1, 2, 2]},              # 坏 t 跳过
        ]
        out.append(_call(mod._pop_pending_origin, [], [0, 0, 1, 1], 1.0))
        p = pend()
        r1 = mod._pop_pending_origin(p, [95, 95, 105, 105], 10.0)
        r2 = mod._pop_pending_origin(p, [95, 95, 105, 105], 10.0)
        r3 = _call(mod._pop_pending_origin, p, "bad", 0.0)
        r4 = _call(mod._pop_pending_origin, p, None, 0.0)
        out += [("ok", r1), ("ok", r2), r3, r4, ("left", len(p))]
        return out

    def _call(fn, *a):
        try:
            return ("ok", fn(*a))
        except Exception as exc:  # noqa: BLE001
            return ("err", type(exc).__name__)
    assert run(old) == run(LS)


def test_call_sites_counts_unchanged():
    old_tree = ast.parse(BAK.read_text(encoding="utf-8"))
    new_tree = ast.parse((ROOT / "mahjong/live_server.py").read_text(encoding="utf-8"))

    def ext_loads(tree, moved_spans):
        cnt = defaultdict(int)
        # 函数体内引用；裸 Name 与 `_LS.X` Attribute 同权（后续轮次跨文件/跨 _LS 形态不失真）
        for fn in [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]:
            for node in ast.walk(fn):
                tgt = None
                if isinstance(node, ast.Name) and node.id in NAMES and isinstance(node.ctx, ast.Load):
                    tgt = node.id
                elif isinstance(node, ast.Attribute) and node.attr in NAMES \
                        and isinstance(node.ctx, ast.Load):
                    tgt = node.attr
                if tgt is None:
                    continue
                if any(s <= node.lineno <= e for s, e in moved_spans):
                    continue
                cnt[tgt] += 1
        return dict(cnt)
    old_spans = [(n.lineno, n.end_lineno) for n in old_tree.body
                 if isinstance(n, ast.FunctionDef) and n.name in NAMES]
    new_counts = ext_loads(new_tree, [])
    for aux in ("live_sync", "live_correct", "live_saved", "live_origin"):
        p = ROOT / "mahjong" / f"{aux}.py"
        if p.exists():
            for k, v in ext_loads(ast.parse(p.read_text(encoding="utf-8")), []).items():
                new_counts[k] = new_counts.get(k, 0) + v
    old_cnt = ext_loads(old_tree, old_spans)
    # 只防“调用点丢失”（并行同事可合法新增）
    assert all(new_counts.get(k, 0) >= v for k, v in old_cnt.items()), (old_cnt, new_counts)
    assert sum(new_counts.values()) >= 3
    routes_src = (ROOT / "mahjong/live_routes.py").read_text(encoding="utf-8")
    for ref in ("_LS._ensure_table_memory", "_LS._sync_auto_from_memory", "_LS._sync_marks"):
        assert ref in routes_src, ref
