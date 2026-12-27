# -*- coding: utf-8 -*-
"""VIEW_arch V3：手牌展示纯函数 AST 审计 + build_glasses_view / order_own_hand_for_display 等价哈希。"""
from __future__ import annotations

import ast
import builtins
import hashlib
import importlib.machinery
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs/handoff_1226/VIEW_arch"))

import equiv_rivers as ER  # noqa: E402
from mahjong.glasses import load_ruleset_config  # noqa: E402

TARGET = "order_own_hand_for_display"
EXTERNAL = {"Any", "Mapping", "Optional", "Sequence"}


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_view_module(backup: bool):
    if not backup:
        import mahjong.glasses as mod
        return mod
    p = ROOT / "outputs/handoff_1226/VIEW_arch/glasses.py.before_viewarch4"
    loader = importlib.machinery.SourceFileLoader("mahjong._glasses_before_v3", str(p))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    loader.exec_module(mod)
    return mod


def ast_audit() -> dict:
    src = (ROOT / "mahjong/glasses.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    lines = src.splitlines()
    found = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == TARGET:
            local = {a.arg for a in node.args.args + node.args.kwonlyargs}
            for n in ast.walk(node):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    local.add(n.id)
                elif isinstance(n, ast.arg):
                    local.add(n.arg)
                elif isinstance(n, ast.comprehension):
                    for t in ast.walk(n.target):
                        if isinstance(t, ast.Name):
                            local.add(t.id)
            loads = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            ext = sorted(x for x in loads - local - set(dir(builtins)) - EXTERNAL)
            found[node.name] = {
                "lineno": node.lineno, "end_lineno": node.end_lineno,
                "source_sha256": sha("\n".join(lines[node.lineno - 1:node.end_lineno])),
                "unmoved_glasses_free_names": ext,
            }
    refs = {}
    for base in (ROOT / "mahjong", ROOT / "tests"):
        for p in sorted(base.glob("*.py")):
            txt = p.read_text(encoding="utf-8", errors="replace")
            if TARGET in txt:
                refs[str(p.relative_to(ROOT))] = txt.count(TARGET)
    return {"targets": found, "external_refs": refs}


def main(backup: bool = False) -> dict:
    V = load_view_module(backup)
    jsha = ER.jsha
    views = {}
    doc, sess, meta, t, auto = ER.fixtures()
    analysis = sess.analysis_at(t)
    own_hand = ["1筒", "2筒", "5筒", "5筒", "2万", "2万", "4万", "7万", "8万", "8万", "5条", "白板", "发财"]
    for name, owner in (("A_owner_off_own_hand", False), ("B_owner_on_own_hand", True)):
        views[name] = jsha(V.build_glasses_view(doc, doc.effective_rules(), analysis, own_hand, t, meta,
                                               auto_result=auto, owner_enabled=owner))
    empty_doc = doc.__class__.create_new(load_ruleset_config("hainan_mahjong"))
    empty_sess = ER.LiveAnalysisSession(empty_doc, 0.0, 90.0, mode=ER.SYNC_MODE, video_name="麻将素材1.mp4")
    views["C_waiting"] = jsha(V.build_glasses_view(empty_doc, empty_doc.effective_rules(),
                                                  empty_sess.analysis_at(0.0), [], 0.0, meta))
    # order_own_hand_for_display 多组冒烟
    rows = [{"tile": "5条", "box": [600, 700, 640, 850]},
            {"tile": "1筒", "box": [100, 700, 140, 850]},
            {"tile": "5筒", "box": [200, 700, 240, 850]},
            {"tile": "红中", "box": [300, 700, 340, 850]}]
    cases = [
        (own_hand, auto["hand"], []),
        (own_hand, rows, []),
        (own_hand, rows, list(reversed(own_hand))),
        (own_hand, [], list(reversed(own_hand))),
        (own_hand, rows[:2], own_hand),
        ([], [], []),
    ]
    views["order_own_hand_for_display_smoke"] = jsha([V.order_own_hand_for_display(*c) for c in cases])
    return {"ast_audit": ast_audit(), "sha256": views}


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "result"
    backup = "--backup" in sys.argv
    res = main(backup=backup)
    out = ROOT / "outputs/handoff_1226/VIEW_arch" / f"equiv_hand_{tag}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
