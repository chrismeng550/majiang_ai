"""PERC_arch P1 门控搬移前后等价性探针（只读）。

用法：
    .venv/Scripts/python.exe -X utf8 outputs/handoff_1226/PERC_arch/gates_probe.py <out.json>
"""
from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from mahjong import vision_auto as va

GATES = [
    "is_ghost_white_row", "withhold_ghost_white_rows", "_tile_gate_enabled",
    "_apply_tile_gate", "_white_fix_enabled", "_white_fixture_reject",
    "_hand_back_gate_enabled", "_hand_back_reject", "_fast_wind_full_enabled",
    "_partition_fast_rows", "_split_merged_enabled", "_roi_redetect_enabled",
    "_roi_redetect_cfg", "_roi_redetect_subboxes", "_perc_fast1_gate",
    "_perc_fast1_accept", "_perc_rot4_gate", "_perc_rot4_needed",
    "_fast_new_cls_enabled", "_meld_roi_enabled",
]
ENV_CASES = [
    {},
    {"MAHJONG_TILE_GATE": "1", "MAHJONG_WHITE_FIX": "0", "MAHJONG_HAND_BACK_GATE": "0",
     "MAHJONG_HAND_BACK_GREEN": "0.3", "MAHJONG_FAST_WIND_FULL": "1",
     "MAHJONG_SPLIT_MERGED": "1", "MAHJONG_ROI_REDETECT": "1",
     "MAHJONG_ROI_REDETECT_SCALE": "2.0", "MAHJONG_ROI_REDETECT_CONF": "0.45",
     "MAHJONG_ROI_REDETECT_MIN_DETS": "4", "MAHJONG_ROI_REDETECT_PARTS": "3",
     "MAHJONG_PERC_FAST1_GATE": "1", "MAHJONG_PERC_ROT4_GATE": "1",
     "MAHJONG_FAST_NEW_CLS": "0", "MAHJONG_MELD_ROI": "0",
     "MAHJONG_WHITE_FIX_DET": "0.35", "MAHJONG_WHITE_FIX_FACE": "0.55"},
    {"MAHJONG_ROI_REDETECT_SCALE": "bad", "MAHJONG_WHITE_FIX_DET": "bad",
     "MAHJONG_HAND_BACK_GREEN": "bad"},
]


def _round(obj):
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {str(k): _round(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v) for v in obj]
    if isinstance(obj, (bool, int, str)) or obj is None:
        return obj
    return repr(obj)


def main(out_path: str) -> None:
    out = {"providers": va._ort_providers()}

    # 固定输入：幽灵白板、白色固定物抑制
    ghost_rows = [
        {"tile": "白板", "det_conf": 0.31, "sharpness": 140.0, "box": [10, 10, 60, 60], "class_top3": [{"tile": "白板", "p": 0.9}]},
        {"tile": "白板", "det_conf": 0.55, "sharpness": 140.0, "box": [20, 20, 70, 70]},
        {"tile": "白板", "det_conf": 0.31, "sharpness": 210.0, "box": [30, 30, 80, 80]},
        {"tile": "5万", "det_conf": 0.20, "sharpness": 20.0, "box": [40, 40, 90, 90]},
    ]
    white_rows = [
        {"tile": "白板", "det_conf": 0.18, "face_score": 0.30},
        {"tile": "白板", "det_conf": 0.18, "face_score": 0.88},
        {"tile": "白板", "det_conf": 0.70, "face_score": 0.30},
        {"tile": "5万", "det_conf": 0.18, "face_score": 0.30},
        {"tile": "?", "cls_tile": "白板", "det_conf": 0.12, "face_score": 0.29},
    ]
    fast_rows = [
        {"det_tile": "东风", "tile": "东风", "conf": 0.4},
        {"det_tile": "西风", "tile": "西风", "conf": 0.5},
        {"det_tile": "5万", "tile": "5万", "conf": 0.6},
        {"tile": "北风", "conf": 0.7},
    ]
    frame = np.full((120, 160, 3), (200, 200, 200), dtype=np.uint8)
    frame[10:60, 10:60] = (30, 190, 40)
    hand_rows = [{"box": [10, 10, 60, 60], "tile": "白板"}, {"box": [80, 80, 140, 110], "tile": "5万"}]
    probs = [np.array([0.05] * 34, dtype=np.float32) for _ in range(4)]
    for p, idx in zip(probs, (3, 4, 5, 0)):
        p[idx] = 0.90
    allowed = set(va.CLS_ORDER)

    base = os.environ.copy()
    out["cases"] = []
    for ci, env in enumerate(ENV_CASES):
        for k in list(os.environ):
            if k.startswith("MAHJONG_") and k not in env:
                del os.environ[k]
        os.environ.update(env)
        rows_a = [dict(r) for r in ghost_rows]
        n_ghost = va.withhold_ghost_white_rows(rows_a)
        kept_white, rej_white = va._white_fixture_reject([dict(r) for r in white_rows])
        wind, other = va._partition_fast_rows([dict(r) for r in fast_rows], True)
        wind_off, other_off = va._partition_fast_rows([dict(r) for r in fast_rows], False)
        kept_hand, rej_hand = va._hand_back_reject(frame, [dict(r) for r in hand_rows])
        out["cases"].append({
            "case": ci, "env": env,
            "is_ghost_white_row": [va.is_ghost_white_row(r) for r in ghost_rows],
            "withhold_ghost_white_rows": [n_ghost, _round(rows_a)],
            "_tile_gate_enabled": va._tile_gate_enabled(),
            "_apply_tile_gate": _round(va._apply_tile_gate([dict(r) for r in fast_rows])),
            "_white_fix_enabled": va._white_fix_enabled(),
            "_white_fixture_reject": [rej_white, _round(kept_white)],
            "_hand_back_gate_enabled": va._hand_back_gate_enabled(),
            "_hand_back_reject": [rej_hand, _round(kept_hand)],
            "_fast_wind_full_enabled": va._fast_wind_full_enabled(),
            "_partition_fast_rows": [[r["tile"] for r in wind], [r["tile"] for r in other],
                                     [r["tile"] for r in wind_off], [r["tile"] for r in other_off]],
            "_split_merged_enabled": va._split_merged_enabled(),
            "_roi_redetect_enabled": va._roi_redetect_enabled(),
            "_roi_redetect_cfg": va._roi_redetect_cfg(),
            "_roi_redetect_subboxes": va._roi_redetect_subboxes((100, 200, 900, 600), 3),
            "_perc_fast1_gate": va._perc_fast1_gate(),
            "_perc_fast1_accept": [va._perc_fast1_accept("5万", "5万", c) for c in (0.5, 0.85, 0.95)],
            "_perc_rot4_gate": va._perc_rot4_gate(),
            "_perc_rot4_needed": va._perc_rot4_needed({"conf": 0.4}, probs, allowed),
            "_fast_new_cls_enabled": va._fast_new_cls_enabled(),
            "_meld_roi_enabled": va._meld_roi_enabled(),
        })
    os.environ.clear()
    os.environ.update(base)

    # analyze_frame 内门控调用顺序（AST 静态取证）
    src = (ROOT / "mahjong/vision_auto.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVision")
    af = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "analyze_frame")
    seq = [n.func.id for n in ast.walk(af) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in GATES]
    out["analyze_frame_gate_call_order"] = seq
    out["consts"] = _round({
        k: getattr(va, k) for k in ("TABLE_GHOST_WHITE_DET_CONF", "TABLE_GHOST_WHITE_SHARPNESS", "_WIND_TILES")
    })

    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print("WROTE", out_path, "bytes=", Path(out_path).stat().st_size, "gates_in_analyze_frame=", len(seq))


if __name__ == "__main__":
    main(sys.argv[1])
