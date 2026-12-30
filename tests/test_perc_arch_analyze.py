"""PERC_arch 第七步：analyze_frame 阶段拆分的顺序、逐字与红线护栏。"""
from __future__ import annotations

import ast
import os
from pathlib import Path

from mahjong import vision_auto as va
from mahjong import vision_analyze as van
from mahjong import vision_backend as vb

ROOT = Path(__file__).resolve().parents[1]
STAGE_METHODS = (
    "_stage_hand_rows", "_stage_table_dets", "_stage_table_filter",
    "_stage_table_refine", "_stage_table_finalize", "_assemble_result",
)
ALL_MOVED = STAGE_METHODS + ("_det_box_split",)
STAGE_ORDER = [
    "_stage_hand_rows", "_stage_table_dets", "_stage_table_filter",
    "_stage_table_refine", "_stage_table_finalize", "_assemble_result",
]


def test_mixin_mro_identity_and_call_order():
    assert [c.__name__ for c in va.GlassesVision.__mro__] == [
        "GlassesVision", "GlassesVisionClassifyMixin", "GlassesVisionDetectMixin",
        "GlassesVisionHandMixin", "GlassesVisionBackendMixin", "GlassesVisionAnalyzeMixin",
        "object",
    ]
    for name in ALL_MOVED:
        got = getattr(va.GlassesVision, name)
        assert got is getattr(van.GlassesVisionAnalyzeMixin, name)
        assert name in van.GlassesVisionAnalyzeMixin.__dict__
    assert "analyze_frame" in va.GlassesVision.__dict__
    assert "analyze_frame" not in van.GlassesVisionAnalyzeMixin.__dict__
    src = (ROOT / "mahjong/vision_auto.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVision")
    af = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "analyze_frame")
    calls = [n.func.attr for n in ast.walk(af)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "self"
             and n.func.attr in STAGE_METHODS]
    assert calls == STAGE_ORDER


def test_stage_bodies_ast_verbatim_against_backup():
    bak = ROOT / "outputs/handoff_1226/PERC_arch/vision_auto.py.bak_before_analyze"
    assert bak.exists(), bak
    bak_text = bak.read_text(encoding="utf-8")
    bt = ast.parse(bak_text)
    bcls = next(n for n in bt.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVision")
    baf = next(n for n in bcls.body if isinstance(n, ast.FunctionDef) and n.name == "analyze_frame")
    bds = next(n for n in bcls.body if isinstance(n, ast.FunctionDef) and n.name == "_det_box_split")
    nt = ast.parse((ROOT / "mahjong/vision_analyze.py").read_text(encoding="utf-8"))
    mcls = next(n for n in nt.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVisionAnalyzeMixin")
    nm = {n.name: n for n in mcls.body if isinstance(n, ast.FunctionDef)}
    assert set(nm) == set(ALL_MOVED)
    # 入口设置（docstring + 534-549）逐字未变
    ncls = next(n for n in ast.parse((ROOT / "mahjong/vision_auto.py").read_text(encoding="utf-8")).body
                if isinstance(n, ast.ClassDef) and n.name == "GlassesVision")
    naf = next(n for n in ncls.body if isinstance(n, ast.FunctionDef) and n.name == "analyze_frame")
    orig_setup = [s for s in baf.body if s.lineno <= 549]
    new_setup = naf.body[:len(orig_setup)]
    assert len(orig_setup) == len(new_setup)
    for a, b in zip(orig_setup, new_setup):
        assert ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
    # 各阶段方法体（去掉末尾 return 交接语句）与原连续块逐语句 AST 相等
    ranges = {
        "_stage_hand_rows": (551, 639),
        "_stage_table_dets": (647, 746),
        "_stage_table_filter": (747, 850),
        "_stage_table_refine": (851, 891),
        "_stage_table_finalize": (892, 984),
        "_assemble_result": (986, 1007),
    }
    # 守卫白名单（RT 十六轮，参照 test_server_arch_guards._DEFAULT_OFF_HOOKS 机制）：
    # _stage_table_refine 允许显式新增的默认关高置信免复核块（mahjong/refine_gates.py，
    # MAHJONG_REFINE_SKIP_HIGHCONF 默认 0）；剔除该块后其余语句必须与拆前逐字一致。
    # 白名单变更待主线复核：outputs/handoff_1390/RT/report.md §守卫白名单。
    _DEFAULT_OFF_HOOKS = ("MAHJONG_REFINE_SKIP_HIGHCONF", "_refine_highconf_filter")

    def strip_default_off_hooks(fn_node: ast.FunctionDef) -> ast.FunctionDef:
        c = ast.parse(ast.unparse(fn_node)).body[0]
        # C1 块位于 `if not fast or debug:` 体内（非方法体顶层），在该层剔除
        for stmt in c.body:
            if isinstance(stmt, ast.If):
                stmt.body = [
                    s for s in stmt.body
                    if not (isinstance(s, ast.If) and any(h in ast.unparse(s) for h in _DEFAULT_OFF_HOOKS))
                ]
        return c

    for name, (a, b) in ranges.items():
        expected = [s for s in baf.body if s.lineno >= a and s.end_lineno <= b]
        got = nm[name].body[:-1]
        if name == "_stage_table_refine":
            got_fn = strip_default_off_hooks(nm[name])
            got = got_fn.body[:-1]
        assert len(got) == len(expected), name
        for g, e in zip(got, expected):
            assert ast.dump(g, include_attributes=False) == ast.dump(e, include_attributes=False), name
    assert ast.dump(nm["_det_box_split"], include_attributes=False) == ast.dump(bds, include_attributes=False)


def test_leaf_module_has_no_back_reference_to_vision_auto():
    vc = __import__("mahjong.vision_common", fromlist=["*"])
    src = (ROOT / "mahjong/vision_analyze.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    back_refs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == "mahjong.vision_auto":
                back_refs.append([a.name for a in node.names])
        if isinstance(node, ast.Import):
            assert all(a.name != "mahjong.vision_auto" for a in node.names), node.lineno
    # 仅允许已声明的 3 个代理（2 个动态代理由主模块赋值，1 个常量直引）
    assert back_refs == [["TABLE_CLS_ROTATIONS"]]
    assert "setattr(" not in src
    # 共享常量/纯函数走 vision_common 正规 import，符号身份一致
    assert van._meld_roi_boxes is va._meld_roi_boxes is vc._meld_roi_boxes
    assert van.TABLE_NMS_IOU is va.TABLE_NMS_IOU is vc.TABLE_NMS_IOU
    assert van._iou is va._iou is vc._iou
    # 两个需兼容主模块 monkeypatch 的名字以主模块代理注入
    assert van._fast_new_cls_enabled() == va._fast_new_cls_enabled()
    assert van.classify_visibility(None, {"box": [0, 0, 10, 10]}) == va.classify_visibility(None, {"box": [0, 0, 10, 10]})


def test_providers_and_singleton_red_line_unchanged():
    import onnxruntime as ort

    monkeypatch_env = os.environ.get("MAHJONG_ORT_EP")
    try:
        os.environ.pop("MAHJONG_ORT_EP", None)
        providers = va._ort_providers()
        assert providers == vb._ort_providers()
        assert not any("Dml" in p or "DirectML" in p for p in providers)
        if "CUDAExecutionProvider" in ort.get_available_providers():
            assert providers[0] == "CUDAExecutionProvider"
        os.environ["MAHJONG_ORT_EP"] = "cpu"
        assert va._ort_providers() == ["CPUExecutionProvider"]
    finally:
        if monkeypatch_env is None:
            os.environ.pop("MAHJONG_ORT_EP", None)
        else:
            os.environ["MAHJONG_ORT_EP"] = monkeypatch_env
    assert va.get_vision_engine() is vb.get_vision_engine()
