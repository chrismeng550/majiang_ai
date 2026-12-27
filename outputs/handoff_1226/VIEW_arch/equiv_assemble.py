# -*- coding: utf-8 -*-
"""VIEW_arch V4：build_glasses_view 分段抽离的多场景输出 dict 等价哈希。

仅归一化每次构造随机的 Event.event_id / prev_event_id；JSON 用 sort_keys=True（键序无关）。
--backup 时加载 outputs/handoff_1226/VIEW_arch/glasses.py.before_viewarch5。
"""
from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(r"D:\AI-Projects\mahjong_ai_v1")
sys.path.insert(0, str(ROOT))

from mahjong.events import Event  # noqa: E402
from mahjong.game_io import GameDocument  # noqa: E402
from mahjong.glasses import load_ruleset_config  # noqa: E402
from mahjong.live import SYNC_MODE, LiveAnalysisSession  # noqa: E402


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _norm_uuid(obj):
    if isinstance(obj, dict):
        return {k: ("<UUID>" if k in ("event_id", "prev_event_id") else _norm_uuid(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_norm_uuid(x) for x in obj]
    return obj


def jsha(obj) -> str:
    return sha(json.dumps(_norm_uuid(obj), ensure_ascii=False, sort_keys=True, default=str))


def load_view_module(backup: bool):
    if not backup:
        import mahjong.glasses as mod
        return mod
    p = ROOT / "outputs/handoff_1226/VIEW_arch/glasses.py.before_viewarch5"
    loader = importlib.machinery.SourceFileLoader("mahjong._glasses_before_v4", str(p))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    loader.exec_module(mod)
    return mod


def _meta(rule_id="hainan_mahjong", name="海南麻将", tile_count=136):
    return {
        "session_id": "view_arch_v4", "video_name": "麻将素材1.mp4",
        "start_time": 0.0, "end_time": 90.0, "mode": SYNC_MODE, "is_simulated": False,
        "rule": {"id": rule_id, "name": name, "tile_count": tile_count,
                 "tile_set": "basic_136", "tiles": []},
    }


def _doc_and_sess(rule_id="hainan_mahjong"):
    cfg = load_ruleset_config(rule_id)
    doc = GameDocument.create_new(cfg)
    doc.add_event(Event(timestamp=12.0, player="上家", action="discard", tile="西风", seq=1))
    doc.add_event(Event(timestamp=63.499, player="上家", action="discard", tile="北风", seq=2))
    doc.add_event(Event(timestamp=63.6, player="上家", action="discard", tile="北风", seq=3))
    doc.add_event(Event(timestamp=64.0, player="下家", action="peng", tile="发财",
                        tiles=["发财", "发财", "发财"], seq=4))
    sess = LiveAnalysisSession(doc, 0.0, 90.0, mode=SYNC_MODE, video_name="麻将素材1.mp4")
    return doc, sess


def _auto_full():
    return {
        "ok": True, "t": 66.9, "status": "running", "n_dets": 8, "frame_w": 1920, "frame_h": 1080,
        "stale_s": 2.1, "fresh": False, "fast": False, "hand_conf": 0.96, "hand_from_t": 66.5,
        "hand_locked": True, "hand_lock_t": 66.0, "saved": True, "saved_count": 12,
        "saved_unknown": 3, "saved_mode_enabled": True, "hand_from_realtime": True,
        "user_corrections": 2, "learned_applied": 1, "learning_total": 5,
        "learning_samples": 6, "learned_annotation": 2, "annotations_total": 7,
        "warming": False, "auto_ignore": True,
        "legacy_learning": {"corrections": 1, "marks": 1},
        "saved_summary": {"events": 12},
        "auto_fixes": [{"from": "西风", "to": "北风", "reason": "规则校验"}],
        "hand_tiles": ["1筒", "2筒", "5筒", "5筒", "2万", "2万", "4万", "7万", "8万", "8万", "5条", "白板", "发财"],
        "hand": [{"tile": x, "box": [100 + 40 * i, 700, 135 + 40 * i, 850], "conf": 0.98}
                 for i, x in enumerate(["1筒", "2筒", "5筒", "5筒", "2万", "2万", "4万", "7万", "8万", "8万", "5条", "白板", "发财"])],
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
        "melds": [{"action": "peng", "player": "下家", "from_player": "上家", "tiles": ["发财", "发财", "发财"],
                   "t": 64.0, "uncertain": False, "track_ids": [14], "from_track_id": 12}],
        "region": {"locked": True, "method": "auto", "reference_t": 0.0},
        "turn": {
            "turn_certain": True, "next_player": "对家", "last_player": "上家", "tracks": 4,
            "last_placed": {"player": "上家", "tile": "西风", "t": 65.0, "source": "turn", "certain": True},
            "conflict": 1, "collision": 1, "pending_association": 1, "moving": 1, "owner_unknown": 1,
            "auto_ignored": 2, "predeal": 2, "hand_seen": True, "hidden_restored": 1,
            "deal_t": 30.0, "predeal_sticky": 6.0,
        },
        "table_rejected": {"oversize": 1, "back": 2, "face": 0, "hand": 3},
    }


def scenarios():
    doc, sess = _doc_and_sess()
    meta = _meta()
    t = 66.9
    analysis = sess.analysis_at(t)
    auto = _auto_full()
    own = list(auto["hand_tiles"])
    out = [
        ("S1_waiting_owner_on", doc, doc.effective_rules(), LiveAnalysisSession(GameDocument.create_new(load_ruleset_config("hainan_mahjong")), 0.0, 90.0, mode=SYNC_MODE, video_name="麻将素材1.mp4").analysis_at(0.0), [], 0.0, meta, None, True),
        ("S2_auto_owner_off", doc, doc.effective_rules(), analysis, own, t, meta, auto, False),
        ("S3_auto_owner_on", doc, doc.effective_rules(), analysis, own, t, meta, auto, True),
        ("S4_manual_owner_on", doc, doc.effective_rules(), analysis, ["1万", "2万", "3万"], t, meta, None, True),
        ("S5_no_table_history", doc, doc.effective_rules(), analysis, own, t, meta, {k: v for k, v in auto.items() if k != "table_history"}, False),
        ("S6_empty_history_key", doc, doc.effective_rules(), analysis, own, t, meta, {**auto, "table_history": []}, False),
    ]
    qdoc, qsess = _doc_and_sess("qiqihar_mahjong")
    qmeta = _meta("qiqihar_mahjong", "齐齐哈尔麻将", 112)
    out.append(("S7_qiqihar", qdoc, qdoc.effective_rules(), qsess.analysis_at(12.0),
                ["1万", "1万", "2万", "3万", "4筒", "5筒", "6筒", "7条", "8条", "9条", "红中", "红中", "1条"],
                12.0, qmeta, {**auto, "hand_tiles": [], "hand": [], "t": 12.0}, True))
    # 环境分支场景
    env_cases = [
        ("S8_unowned_seq0", {"MAHJONG_UNOWNED_SEQ_ORDER": "0"}),
        ("S9_no_empty_fb0", {"MAHJONG_RIVER_SRC_NO_EMPTY_FALLBACK": "0"}),
        ("S10_exclude_marked0", {"MAHJONG_UNOWNED_INCLUDE_MARKED": "0"}),
    ]
    return out, env_cases, (doc, doc.effective_rules(), analysis, own, t, meta, auto, False)


def main(backup: bool = False) -> dict:
    V = load_view_module(backup)
    scenarios_list, env_cases, base_args = scenarios()
    out = {}
    for name, *args in scenarios_list:
        out[name] = jsha(V.build_glasses_view(*args))
    for name, env in env_cases:
        saved = {k: os.environ.get(k) for k in env}
        try:
            os.environ.update(env)
            out[name] = jsha(V.build_glasses_view(*base_args))
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return out


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "result"
    backup = "--backup" in sys.argv
    res = main(backup=backup)
    p = ROOT / "outputs/handoff_1226/VIEW_arch" / f"equiv_assemble_{tag}.json"
    p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
