# -*- coding: utf-8 -*-
"""RT_arch R7 守卫：纠正/表格行修补簇 8 函数搬到 live_correct 的零行为变化。"""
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

BAK = ROOT / "outputs/handoff_1226/RT_arch/live_server.py.bak_r7"
NAMES = ['_boxes_near', '_collapse_overlapping_table_rows', '_exclude_meldzone_ledger_rows',
         '_find_track_for_correction', '_patch_auto_rows_for_correction', '_find_track_for_item',
         'table_marks', 'discard_conflict']


def _load_bak_module():
    tmp = ROOT / "outputs/handoff_1226/RT_arch/_bak_live_server_correct_mod.py"
    tmp.write_bytes(BAK.read_bytes())
    spec = importlib.util.spec_from_file_location("mahjong._rtarch_correct_bak", tmp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _defs(tree):
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NAMES}


def _body_src(node):
    return ast.unparse(ast.Module(body=list(node.body), type_ignores=[]))


def test_ast_bodies_identical_vs_bak():
    old = _defs(ast.parse(BAK.read_text(encoding="utf-8")))
    new = _defs(ast.parse((ROOT / "mahjong/live_correct.py").read_text(encoding="utf-8")))
    assert set(old) == set(new) == set(NAMES)
    for nm in NAMES:
        assert _body_src(new[nm]).replace("_LS.", "") == _body_src(old[nm]), nm


def test_identity_and_constants():
    from mahjong import live_server as LS
    from mahjong import live_correct as LC
    for nm in NAMES:
        assert LC.__dict__[nm] is LS.__dict__[nm], nm
    old = _load_bak_module()
    assert LS.UNKNOWN_ZONE == old.UNKNOWN_ZONE
    assert LS.MELD_ACTIONS == old.MELD_ACTIONS


def test_import_order_subprocess():
    code_a = (
        "import sys; sys.path.insert(0, r'%s');"
        "from mahjong import live_server as LS; from mahjong import live_correct as LC;"
        "print(all(LC.__dict__[n] is LS.__dict__[n] for n in %r))" % (str(ROOT), NAMES))
    code_b = (
        "import sys; sys.path.insert(0, r'%s');"
        "from mahjong import live_correct as LC; import mahjong.live_server as LS;"
        "print(all(LC.__dict__[n] is LS.__dict__[n] for n in %r))" % (str(ROOT), NAMES))
    py = str(ROOT / ".venv/Scripts/python.exe")
    for code in (code_a, code_b):
        # 全量并行时子进程 import 大模块可能被挤占超时（断言本身不放宽：仍必须 True）
        r = None
        for _attempt in range(3):
            try:
                r = subprocess.run([py, "-X", "utf8", "-c", code], capture_output=True, text=True, timeout=120)
                break
            except subprocess.TimeoutExpired:
                continue
        assert r is not None, "subprocess 连续 3 次超时"
        assert r.stdout.strip().endswith("True"), (r.stdout, r.stderr[-400:])


class Mem:
    def __init__(self, rows):
        self._rows = rows

    def rows(self):
        return self._rows


class Doc:
    def __init__(self, events):
        self.events = events


class Ev:
    def __init__(self, action="discard", player="我", tile="5万", ts=1.0, confirmed=True,
                 event_id="e1", seq=1):
        self.action, self.player, self.tile = action, player, tile
        self.timestamp, self.confirmed, self.event_id, self.seq = ts, confirmed, event_id, seq


class Rec:
    def __init__(self, auto, doc_events=()):
        self.auto_lock = threading.Lock()
        self.auto_result = auto
        self.doc = Doc(list(doc_events))


def _call(fn, *a, **k):
    try:
        return ("ok", fn(*a, **k))
    except Exception as exc:  # noqa: BLE001
        return ("err", type(exc).__name__)


def _parity(mod, spec):
    """spec: [(name, args_factory, kwargs)] → 每例独立 fresh 输入，防上一例变异污染。"""
    out = []
    for nm, factory, kwargs in spec:
        args = factory()
        out.append((nm, _call(getattr(mod, nm), *args, **kwargs)))
    return out


PARITY = [
    ("_boxes_near", lambda: ([0, 0, 10, 10], [2, 2, 12, 12]), {}),
    ("_boxes_near", lambda: ([0, 0, 10, 10], [9, 9, 19, 19]), {}),
    ("_boxes_near", lambda: ([0, 0, 10, 10], [50, 50, 60, 60]), {}),
    ("_boxes_near", lambda: (None, [0, 0, 1, 1]), {}),
    ("_boxes_near", lambda: ("x", [0, 0, 1, 1]), {}),
    ("_boxes_near", lambda: ([], []), {}),
    ("_boxes_near", lambda: ([5, 5, 5, 5], [0, 0, 10, 10]), {}),
    ("_collapse_overlapping_table_rows", lambda: ([],), {}),
    ("_collapse_overlapping_table_rows", lambda: ([{"box": [0, 0, 10, 10], "conf": 0.9}],), {}),
    ("_collapse_overlapping_table_rows", lambda: ([
        {"box": [0, 0, 10, 10], "conf": 0.9, "tile": "A"},
        {"box": [0, 0, 10, 10], "conf": 0.5, "tile": "B"},
    ],), {}),
    ("_collapse_overlapping_table_rows", lambda: ([
        {"box": [0, 0, 10, 10], "conf": 0.5, "user_fixed": True},
        {"box": [0, 0, 10, 10], "conf": 0.9, "tile": "hi"},
    ],), {}),
    ("_collapse_overlapping_table_rows", lambda: ([
        {"box": [0, 0, 100, 100], "conf": 0.9},
        {"box": [30, 0, 130, 100], "conf": 0.8},   # 交集 70% < 85% 不合并
    ],), {}),
    ("_collapse_overlapping_table_rows", lambda: ("notalist",), {}),
    ("_collapse_overlapping_table_rows", lambda: ([None, {"box": [0, 0, 2, 2]}],), {}),
    ("_exclude_meldzone_ledger_rows", lambda: (None, 1920, 1080), {}),
    ("_exclude_meldzone_ledger_rows", lambda: ([
        {"box": [10, 10, 20, 20]},                      # 带内 → 剔除
        {"box": [900, 900, 920, 920]},                  # 带外 → 保留
        {"box": [10, 10, 20, 20], "user": True},        # 用户 → 保留
        {"box": [10, 10, 20, 20], "marked": True},      # 标记 → 保留
        {"box": [10, 10, 20, 20], "meld": True},        # 副露 → 剔除
        {"box": [10, 10, 20, 20], "source": "user"},    # source=user → 保留
        {"box": None},                                  # 无框 → _mz(None) 视 fake 而定
    ], 1920, 1080), {}),
    ("_find_track_for_correction", lambda: (None, [0, 0, 10, 10]), {}),
    ("_find_track_for_correction", lambda: (Mem([]), [0, 0, 10, 10]), {}),
    ("_find_track_for_correction", lambda: (Mem([{"box": [0, 0, 10, 10], "tile": "5万"}]), [1, 1, 11, 11], "5万", 2.0), {}),
    ("_find_track_for_correction", lambda: (Mem([
        {"box": [0, 0, 10, 10], "tile": "5万"},
        {"box": [2, 2, 12, 12], "tile": "5万"},          # 距离差 <0.45 → 双候选拒判
    ]), [1, 1, 11, 11], "5万", 2.0), {}),
    ("_find_track_for_correction", lambda: (Mem([
        {"box": [0, 0, 10, 10], "tile": "5万", "hidden": True},
    ]), [1, 1, 11, 11], "5万", 2.0), {}),
    ("_find_track_for_correction", lambda: (Mem([
        {"box": [0, 0, 10, 10], "tile": "5万", "first_t": 100.0},
    ]), [1, 1, 11, 11], "5万", 2.0), {}),                 # max_age 外
    ("_find_track_for_correction", lambda: (Mem([]), "bad", "", 0.0), {}),
    ("_find_track_for_correction", lambda: (Mem([{"box": [0, 0, 10, 10], "tile": "x"}]), [0, 0, 10, 10]), {}),
    ("_find_track_for_item", lambda: (None, [0, 0, 1, 1]), {}),
    ("_find_track_for_item", lambda: (Mem([]), [0, 0, 10, 10]), {}),
    ("_find_track_for_item", lambda: (Mem([
        {"box": [0, 0, 10, 10], "tile": "5万", "zone": "我"},
        {"box": [4, 4, 14, 14], "tile": "9筒", "zone": "下家"},
    ]), [2, 2, 12, 12], "9筒", "下家"), {}),              # tile/zone 加成
    ("_find_track_for_item", lambda: (Mem([{"box": [0, 0, 10, 10]}]), [500, 500, 510, 510]), {}),
    ("_find_track_for_item", lambda: (Mem([{"tile": "x"}]), [0, 0, 10, 10]), {}),
    ("table_marks", lambda: (Rec({"table": []}, [
        Ev(), Ev(action="meld", event_id="e2"), Ev(confirmed=False, event_id="e3"),
        Ev(player="", event_id="e4"), Ev(tile="", event_id="e5"),
    ]),), {}),
    ("table_marks", lambda: (Rec(None, []),), {}),
    ("discard_conflict", lambda: ([], "我", "5万", 3.0), {}),
    ("discard_conflict", lambda: (
        [Ev(ts=2.5, event_id="a")], "我", "5万", 3.0), {}),                # duplicate（间隔<1s）
    ("discard_conflict", lambda: (
        [Ev(ts=1.0, event_id="a")], "我", "5万", 5.0), {}),                # 隔 4s 非重复
    ("discard_conflict", lambda: (
        [Ev(ts=1.0, event_id="a"), Ev(ts=2.0, tile="3条", event_id="b")], "我", "7万", 2.4), {}),
    ("discard_conflict", lambda: (
        [Ev(ts=1.0, player="我", event_id="a"),
         Ev(ts=1.5, player="下家", tile="3条", event_id="b"),
         Ev(ts=2.0, player="我", tile="9万", event_id="c")], "我", "7万", 2.5), {}),
    ("discard_conflict", lambda: (
        [Ev(ts=1.0, event_id="a"), Ev(ts=1.8, tile="9万", event_id="c"),
         Ev(ts=2.0, action="碰", player="我", tile="", event_id="m")], "我", "7万", 2.2), {}),
    ("discard_conflict", lambda: (
        [Ev(ts=1.0, confirmed=False, event_id="a")], "我", "5万", 1.2), {}),
]


def _row_factory():
    return None


def test_parity_fixed_inputs(monkeypatch):
    from mahjong import live_correct as LC
    from mahjong import live_server as LS
    import mahjong.table_regions as TR
    old = _load_bak_module()

    def fake_mz(box, w, h):
        return bool(box) and len(box) >= 4 and float(box[0]) < 100.0
    monkeypatch.setattr(TR, "meld_zone_of_box", fake_mz)          # 两侧延迟 import 同源生效
    for mod in (old, LS):                                         # 新侧函数经 _LS 解析 → patch LS
        monkeypatch.setattr(mod, "tile_distance",
                            lambda a, b: abs((a[0] + a[2] - b[0] - b[2]) / 2.0) / 30.0
                            + abs((a[1] + a[3] - b[1] - b[3]) / 2.0) / 30.0, raising=False)
        monkeypatch.setattr(mod, "MELD_ACTIONS", ("吃", "碰", "杠"), raising=False)
    assert _parity(old, PARITY) == _parity(LS, PARITY)


def test_patch_auto_rows_state_parity(monkeypatch):
    """_patch_auto_rows_for_correction 会就地变异 auto dict：两侧用等值 fresh 副本对比终态。"""
    from mahjong import live_server as LS
    old = _load_bak_module()
    base = {
        "table": [
            {"box": [0, 0, 10, 10], "tile": "5万", "zone": "我", "tentative": False},
            {"box": [100, 100, 110, 110], "tile": "?", "zone": ""},
            "非dict行原样保留",
        ],
        "table_tracks": [{"box": [0, 0, 10, 10], "tile": "5万"}],
        "table_by_zone": {"我": ["旧"]},
    }
    for kwargs in (
            dict(box=[1, 1, 11, 11], pred="9筒", tile="7万", zone="下家", set_zone=True, hide=False, correction_id=42),
            dict(box=[1, 1, 11, 11], pred="9筒", tile="", zone="", set_zone=False, hide=True, correction_id=None),
            dict(box=None, pred="5万", tile="8万", zone="", set_zone=False, hide=False, correction_id=None),
            dict(box=[700, 700, 710, 710], pred="", tile="8万", zone="", set_zone=False, hide=False, correction_id=None),
    ):
        rec_a = Rec(copy.deepcopy(base), [])
        rec_b = Rec(copy.deepcopy(base), [])
        ra = LS._patch_auto_rows_for_correction(
            rec_a, kwargs["box"], kwargs["pred"], kwargs["tile"], kwargs["zone"],
            kwargs["set_zone"], kwargs["hide"], kwargs["correction_id"])
        rb = old._patch_auto_rows_for_correction(
            rec_b, kwargs["box"], kwargs["pred"], kwargs["tile"], kwargs["zone"],
            kwargs["set_zone"], kwargs["hide"], kwargs["correction_id"])
        assert ra == rb, kwargs
        assert rec_a.auto_result == rec_b.auto_result, kwargs
    # auto_result 非 dict → False（两侧一致）
    assert LS._patch_auto_rows_for_correction(Rec(None, []), None, "", "x", "", False, False, None) \
        == old._patch_auto_rows_for_correction(Rec(None, []), None, "", "x", "", False, False, None)


def test_env_constants_patch_transparent(monkeypatch):
    from mahjong import live_server as LS
    orig = LS.MELD_ACTIONS
    # 序列：我 1.0 出牌 → 我 1.8 再出牌 → 2.0 标记“碰” → 2.2 再记我出牌。
    # MELD_ACTIONS 含“碰”时中间有吃碰 → None；清空后 → turn_violation（运行时解析证据）。
    evs = [Ev(ts=1.0, event_id="a"), Ev(ts=1.8, tile="9万", event_id="c"),
           Ev(ts=2.0, action="碰", tile="", event_id="m")]
    try:
        LS.MELD_ACTIONS = ("吃", "碰", "杠")
        r1 = LS.discard_conflict(list(evs), "我", "7万", 2.2)
        LS.MELD_ACTIONS = ()
        r2 = LS.discard_conflict(list(evs), "我", "7万", 2.2)
        assert r1 is None and r2 and r2[0] == "turn_violation"   # 运行时解析 = monkeypatch 透明
    finally:
        LS.MELD_ACTIONS = orig


def test_call_sites_counts_unchanged():
    old_tree = ast.parse(BAK.read_text(encoding="utf-8"))
    new_tree = ast.parse((ROOT / "mahjong/live_server.py").read_text(encoding="utf-8"))

    def ext_loads(tree, moved_spans):
        cnt = defaultdict(int)
        # 只统计函数体内部引用（顶层回填语句 `_LS.X = X` 的右值不算调用点）；
        # 搬运后名字以 `_LS.X`（Attribute）出现，与裸 Name 同权计数。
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
    # R8 起同步簇住 live_sync（其函数体内也引用本簇名字，如 _sync_marks→table_marks）：并入计数域。
    # 不变式=调用点不丢失（并行同事可能合法新增调用点，故只防“减少”——减少即 R 系列装配吞了调用点）。
    sy_path = ROOT / "mahjong/live_sync.py"
    new_counts = ext_loads(new_tree, [])
    if sy_path.exists():
        sy_tree = ast.parse(sy_path.read_text(encoding="utf-8"))
        for k, v in ext_loads(sy_tree, []).items():
            new_counts[k] = new_counts.get(k, 0) + v
    old_cnt = ext_loads(old_tree, old_spans)
    assert all(new_counts.get(k, 0) >= v for k, v in old_cnt.items()), (old_cnt, new_counts)
    assert sum(new_counts.values()) >= 3
    routes_src = (ROOT / "mahjong/live_routes.py").read_text(encoding="utf-8")
    for ref in ("_LS.discard_conflict", "_LS._find_track_for_item",
                "_LS._find_track_for_correction", "_LS._patch_auto_rows_for_correction"):
        assert ref in routes_src, ref
    from mahjong import live_correct as LC
    assert LC._LS.__dict__["table_marks"] is LC.table_marks
