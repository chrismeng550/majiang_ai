"""PERC_arch：vision_auto 改为从 vision_common 正规 import，移除运行期注入循环（仅运行一次）。"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
p = ROOT / "mahjong/vision_auto.py"
bak = (ROOT / "outputs/handoff_1226/PERC_arch/vision_auto.py.bak_before_common").read_text(encoding="utf-8")
assert p.read_text(encoding="utf-8") == bak
lines = bak.splitlines()
t = ast.parse(bak)
bt = {n.name: n for n in t.body if isinstance(n, ast.FunctionDef)}

REEXPORT = '''# PERC_arch 第八步：纯常量/纯函数从 vision_common 单一来源引入并 re-export
from mahjong.vision_common import (  # noqa: F401
    HAND_BAND_OVERLAP,
    HAND_CLS_MIN,
    HAND_TTA_CONF,
    HAND_ZONE_Y,
    TABLE_FACE_MIN,
    TABLE_MAX_AREA_FRAC,
    TABLE_MIN_CONF,
    TABLE_NMS_IOU,
    TABLE_SAME_LABEL_IOU,
    CLS_ORDER,
    _CLASS_TO_TILE,
    _box_in_known,
    _crop_quality,
    _dedupe_rows,
    _hand_band_overlap,
    _in_hand_band,
    _iou,
    _looks_like_tile_back,
    _meld_roi_boxes,
    _table_roi_box,
    _wide_table_roi_box,
    class_to_tile,
    tile_face_fraction,
    zone_of_box,
)'''.splitlines()

# 删除已下沉到 vision_common 的定义行/函数体
const_lines = {95, 98, 99, 100, 112, 113, 114, 115}
for i, l in enumerate(lines, 1):
    if l.startswith("_CLASS_TO_TILE: dict[str, str] = {}"):
        const_lines.update(range(i, i + 14))
assert lines[150].startswith("_CLASS_TO_TILE: dict"), lines[150]
assert lines[166].startswith("CLS_ORDER = ("), lines[166]
const_lines.update(range(167, 173))
func_ranges = [
    (bt["class_to_tile"].lineno, bt["class_to_tile"].end_lineno),
    (bt["zone_of_box"].lineno, bt["zone_of_box"].end_lineno),
    (bt["_meld_roi_boxes"].lineno, bt["_meld_roi_boxes"].end_lineno),
]
drop = set(const_lines)
for a, b in func_ranges:
    drop.update(range(a, b + 1))
# 删除运行期注入循环（629-643），保留 2 个动态代理
assert lines[628].strip() == "for _name in ("
assert lines[642].strip() == "setattr(_vision_analyze, _name, globals()[_name])"
drop.update(range(627, 644))

new = []
for i, l in enumerate(lines, 1):
    if l.startswith("from mahjong.table_regions import MELD_ZONES"):
        new.append(l)
        new.extend(REEXPORT)
        continue
    if l.startswith("# 阶段 Mixin 所需共享常量/辅助由主模块注入"):
        new.append("# 仅保留 2 个已声明的主模块动态代理（兼容 monkeypatch），其余依赖走 vision_common/vision_gates 正规 import")
        new.append("from mahjong import vision_analyze as _vision_analyze")
        continue
    if i in drop:
        continue
    new.append(l)

out = "\n".join(new).rstrip("\n") + "\n"
p.write_text(out, encoding="utf-8")
nt = ast.parse(out)
btops = {n.name: ast.dump(n, include_attributes=False) for n in t.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
ntops = {n.name: ast.dump(n, include_attributes=False) for n in nt.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
moved = {"class_to_tile", "zone_of_box", "_meld_roi_boxes"}
assert set(btops) - set(ntops) == moved, set(btops) - set(ntops)
assert not (set(ntops) - set(btops)), set(ntops) - set(btops)
for k in set(btops) & set(ntops):
    if k == "GlassesVision":
        continue
    assert btops[k] == ntops[k], k
print("SPLICE OK: vision_auto.py lines", len(lines), "->", len(out.splitlines()))
