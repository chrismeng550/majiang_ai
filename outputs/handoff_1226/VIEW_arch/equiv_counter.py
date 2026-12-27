# -*- coding: utf-8 -*-
"""VIEW_arch V2：记牌器/统计纯函数 AST 审计 + build_glasses_view/各函数等价哈希。"""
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
from mahjong.events import Event  # noqa: E402
from mahjong.glasses import load_ruleset_config  # noqa: E402

TARGETS = (
    "compute_tile_counter", "group_tile_counter", "_suit_group", "_hand_counts",
    "hainan_hand_facts", "qiqihar_ting_checks", "find_mark_issues", "marks_before_deal",
)
CONSTS = ("GROUP_ORDER", "VISIBLE_ACTIONS", "MELD_ACTIONS")
EXTERNAL = {"Any", "Mapping", "Optional", "Sequence", "Counter", "Event",
            "get_tile_spec", "tile_rank", "tile_suit", "GROUP_ORDER", "VISIBLE_ACTIONS", "MELD_ACTIONS"}


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_view_module(backup: bool):
    if not backup:
        import mahjong.glasses as mod
        return mod
    p = ROOT / "outputs/handoff_1226/VIEW_arch/glasses.py.before_viewarch3"
    loader = importlib.machinery.SourceFileLoader("mahjong._glasses_before_v2", str(p))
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
        if isinstance(node, ast.FunctionDef) and node.name in TARGETS:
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
                elif isinstance(n, ast.ExceptHandler) and n.name:
                    local.add(n.name)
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
            hits = [t for t in TARGETS + CONSTS if t in txt]
            if hits:
                refs[str(p.relative_to(ROOT))] = hits
    return {"targets": found, "external_refs": refs}


def main(backup: bool = False) -> dict:
    V = load_view_module(backup)
    jsha = ER.jsha
    views = {}
    # 与 V1 完全相同的固定事件/auto_result 三场景
    doc, sess, meta, t, auto = ER.fixtures()
    analysis = sess.analysis_at(t)
    for name, owner in (("A_owner_off", False), ("B_owner_on", True)):
        views[name] = jsha(V.build_glasses_view(doc, doc.effective_rules(), analysis, [], t, meta,
                                               auto_result=auto, owner_enabled=owner))
    empty_doc = doc.__class__.create_new(load_ruleset_config("hainan_mahjong"))
    empty_sess = ER.LiveAnalysisSession(empty_doc, 0.0, 90.0, mode=ER.SYNC_MODE, video_name="麻将素材1.mp4")
    views["C_waiting"] = jsha(V.build_glasses_view(empty_doc, empty_doc.effective_rules(),
                                                  empty_sess.analysis_at(0.0), [], 0.0, meta))
    # 8 个函数单独冒烟
    rules = load_ruleset_config("hainan_mahjong")
    events = [
        Event(timestamp=1.0, player="我", action="discard", tile="5万", seq=1),
        Event(timestamp=2.0, player="上家", action="discard", tile="5万", seq=2),
        Event(timestamp=2.5, player="上家", action="discard", tile="5万", seq=3),
        Event(timestamp=3.0, player="下家", action="peng", tile="发财", tiles=["发财", "发财", "发财"], seq=4),
    ]
    hand = ["1万", "1万", "2万", "3万", "4筒", "5筒", "6筒", "7条", "8条", "9条", "东风", "东风", "红中"]
    counter = V.compute_tile_counter(rules, events, own_hand=hand, extra_visible=["北风"])
    views["compute_tile_counter"] = jsha(counter)
    views["group_tile_counter"] = jsha(V.group_tile_counter(counter))
    views["_suit_group"] = jsha([V._suit_group(x) for x in ("1万", "2筒", "3条", "东", "红中", "春")])
    views["_hand_counts"] = jsha(V._hand_counts(hand))
    views["hainan_hand_facts"] = jsha(V.hainan_hand_facts(hand))
    views["qiqihar_ting_checks"] = jsha(V.qiqihar_ting_checks(hand, [{"type": "peng", "tiles": ["发财"] * 3}]))
    views["find_mark_issues"] = jsha(V.find_mark_issues(events))
    views["marks_before_deal"] = jsha([e.timestamp for e in V.marks_before_deal(doc.events, {"deal_t": 30.0, "predeal_sticky": 6.0}, 0.0)])
    return {"ast_audit": ast_audit(), "sha256": views}


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "result"
    backup = "--backup" in sys.argv
    res = main(backup=backup)
    out = ROOT / "outputs/handoff_1226/VIEW_arch" / f"equiv_counter_{tag}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
