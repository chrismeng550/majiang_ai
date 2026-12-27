# -*- coding: utf-8 -*-
"""VIEW_arch V1：AST 依赖审计 + build_glasses_view/build_rivers 输出等价哈希。"""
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

from mahjong.events import Event  # noqa: E402
from mahjong.game_io import GameDocument  # noqa: E402
from mahjong.glasses import load_ruleset_config  # noqa: E402
from mahjong.live import SYNC_MODE, LiveAnalysisSession  # noqa: E402

TARGETS = ("build_rivers", "_turn_notes", "_turn_for_view", "_latest_event_for_view")


def load_view_module(backup: bool):
    """--backup 时加载移动前的 glasses.py 备份，否则加载当前 mahjong.glasses。"""
    if not backup:
        import mahjong.glasses as mod
        return mod
    p = ROOT / "outputs/handoff_1226/VIEW_arch/glasses.py.before_viewarch2"
    loader = importlib.machinery.SourceFileLoader("mahjong._glasses_before_v1", str(p))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    loader.exec_module(mod)
    return mod


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _norm_uuid(obj):
    """Event.event_id 每次构造随机生成，仅归一化这两个 UUID 字段，其余字段全部参与哈希。"""
    if isinstance(obj, dict):
        return {k: ("<UUID>" if k in ("event_id", "prev_event_id") else _norm_uuid(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_norm_uuid(x) for x in obj]
    return obj


def jsha(obj) -> str:
    return sha(json.dumps(_norm_uuid(obj), ensure_ascii=False, sort_keys=True, default=str))


def ast_audit() -> dict:
    src = (ROOT / "mahjong/glasses.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    lines = src.splitlines()
    found = {}
    all_names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in TARGETS:
            body_names = {
                n.id for n in ast.walk(node)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            }
            # 过滤本函数内局部变量与内置名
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
            ext = sorted(x for x in body_names - local - set(dir(builtins)) if x not in ("Mapping", "Sequence", "Any", "Optional", "Event", "PLAYERS", "Counter", "os", "Path"))
            found[node.name] = {
                "lineno": node.lineno, "end_lineno": node.end_lineno,
                "source_sha256": sha("\n".join(lines[node.lineno - 1:node.end_lineno])),
                "free_names_after_locals": ext,
                "all_load_names": sorted(body_names),
            }
            all_names |= body_names
    refs = {}
    for base in (ROOT / "mahjong", ROOT / "tests"):
        for p in sorted(base.glob("*.py")):
            txt = p.read_text(encoding="utf-8", errors="replace")
            hits = [t for t in TARGETS if t in txt]
            if hits:
                refs[str(p.relative_to(ROOT))] = hits
    return {"targets": found, "external_refs": refs}


def fixtures():
    cfg = load_ruleset_config("hainan_mahjong")
    doc = GameDocument.create_new(cfg)
    doc.add_event(Event(timestamp=12.0, player="上家", action="discard", tile="西风", seq=1))
    doc.add_event(Event(timestamp=63.499, player="上家", action="discard", tile="北风", seq=2))
    doc.add_event(Event(timestamp=64.0, player="下家", action="peng", tile="发财", tiles=["发财", "发财", "发财"], seq=3))
    sess = LiveAnalysisSession(doc, 0.0, 90.0, mode=SYNC_MODE, video_name="麻将素材1.mp4")
    meta = {
        "session_id": "view_arch_v1", "video_name": "麻将素材1.mp4",
        "start_time": 0.0, "end_time": 90.0, "mode": SYNC_MODE, "is_simulated": False,
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136,
                 "tile_set": "basic_136", "tiles": list(cfg.get("tiles") or [])},
    }
    t = 66.9
    auto = {
        "ok": True, "t": t, "status": "running", "n_dets": 8,
        "hand_tiles": ["1筒", "2筒", "5筒", "5筒", "2万", "2万", "4万", "7万", "8万", "8万", "5条", "白板", "发财"],
        "hand": [{"tile": x, "box": [100 + 40 * i, 700, 135 + 40 * i, 850], "conf": 0.98}
                 for i, x in enumerate(["1筒", "2筒", "5筒", "5筒", "2万", "2万", "4万", "7万", "8万", "8万", "5条", "白板", "发财"])],
        "hand_conf": 0.98, "hand_locked": False,
        "table": [
            {"tile": "西风", "zone": "上家", "zone_source": "turn", "zone_uncertain": False,
             "ev_turn": True, "first_t": 65.0, "track_id": 11, "seq": 11, "conf": 0.9, "box": [10, 10, 50, 50]},
            {"tile": "北风", "zone": "上家", "zone_source": "mark", "zone_uncertain": False,
             "ev_hand": True, "first_t": 63.5, "track_id": 12, "seq": 12, "marked": True, "mark_key": "18",
             "conf": 0.95, "box": [60, 10, 100, 50]},
        ],
        "table_history": [
            {"tile": "西风", "zone": "上家", "zone_source": "turn", "zone_uncertain": False,
             "ev_turn": True, "first_t": 65.0, "track_id": 11, "seq": 11, "confirmed": True, "box": [10, 10, 50, 50]},
            {"tile": "北风", "zone": "上家", "zone_source": "mark", "zone_uncertain": False,
             "ev_hand": True, "first_t": 63.5, "track_id": 12, "seq": 12, "marked": True, "mark_key": "18",
             "confirmed": True, "box": [60, 10, 100, 50]},
            {"tile": "1条", "zone": "", "zone_source": "det", "zone_uncertain": True,
             "ev_origin": True, "first_t": 66.0, "track_id": 13, "seq": 13, "confirmed": True,
             "box": [110, 10, 150, 50]},
            {"tile": "发财", "zone": "下家", "zone_source": "user", "zone_uncertain": False,
             "user_fixed": True, "first_t": 64.0, "track_id": 14, "seq": 14, "confirmed": True,
             "meld": True, "box": [160, 10, 200, 50]},
        ],
        "melds": [{"action": "peng", "player": "下家", "tiles": ["发财", "发财", "发财"], "t": 64.0}],
        "turn": {
            "turn_certain": True, "next_player": "对家", "last_player": "上家", "tracks": 4,
            "last_placed": {"player": "上家", "tile": "西风", "t": 65.0, "source": "turn", "certain": True},
            "conflict": 1, "collision": 1, "pending_association": 1, "moving": 1, "owner_unknown": 1,
        },
        "table_rejected": {"oversize": 1, "back": 2, "face": 0, "hand": 3},
        "stale_gone": 1,
    }
    return doc, sess, meta, t, auto


def main(backup: bool = False) -> dict:
    V = load_view_module(backup)
    build_glasses_view, build_rivers = V.build_glasses_view, V.build_rivers
    _turn_notes, _turn_for_view = V._turn_notes, V._turn_for_view
    _latest_event_for_view = V._latest_event_for_view
    doc, sess, meta, t, auto = fixtures()
    analysis = sess.analysis_at(t)
    views = {}
    for name, owner in (("A_owner_off", False), ("B_owner_on", True)):
        views[name] = jsha(build_glasses_view(doc, doc.effective_rules(), analysis, [], t, meta,
                                             auto_result=auto, owner_enabled=owner))
    empty_doc = GameDocument.create_new(load_ruleset_config("hainan_mahjong"))
    empty_sess = LiveAnalysisSession(empty_doc, 0.0, 90.0, mode=SYNC_MODE, video_name="麻将素材1.mp4")
    views["C_waiting"] = jsha(build_glasses_view(empty_doc, empty_doc.effective_rules(),
                                                 empty_sess.analysis_at(0.0), [], 0.0, meta))
    events = [Event(timestamp=2.0, player="我", action="discard", tile="5万", seq=3),
              Event(timestamp=1.0, player="我", action="discard", tile="1筒", seq=1)]
    auto_rows = [{
        "tile": "7筒", "zone": "我", "zone_source": "origin", "zone_uncertain": False,
        "ev_origin": True, "first_t": 1.5, "track_id": 9, "seq": 2,
    }, {
        "tile": "西风", "zone": "下家", "zone_source": "turn", "zone_uncertain": False,
        "first_t": 3.0, "track_id": 10, "seq": 10,
    }]
    rivers, pending = build_rivers(events, auto_rows)
    views["build_rivers_smoke"] = jsha({"rivers": rivers, "pending": pending})
    views["_turn_notes_smoke"] = jsha(_turn_notes(auto["turn"], pending))
    views["_turn_for_view_smoke"] = jsha(_turn_for_view(auto["turn"], False))
    views["_latest_event_for_view_smoke"] = jsha(_latest_event_for_view(analysis.get("latest_event"), False))
    return {"ast_audit": ast_audit(), "sha256": views}


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "result"
    backup = "--backup" in sys.argv
    res = main(backup=backup)
    out = ROOT / "outputs/handoff_1226/VIEW_arch" / f"equiv_rivers_{tag}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
