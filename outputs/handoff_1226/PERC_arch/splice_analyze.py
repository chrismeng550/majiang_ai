"""PERC_arch：把 vision_auto.analyze_frame 替换为按序阶段调用（仅运行一次）。"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
p = ROOT / "mahjong/vision_auto.py"
bak = (ROOT / "outputs/handoff_1226/PERC_arch/vision_auto.py.bak_before_analyze").read_text(encoding="utf-8")
assert p.read_text(encoding="utf-8") == bak
lines = bak.splitlines()
bt = ast.parse(bak)
cls = next(n for n in bt.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVision")
af = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "analyze_frame")
ds = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_det_box_split")

REPLACEMENT = '''        hand_rows, hand_tiles, repaired, band_src, rescued_ids = self._stage_hand_rows(
            frame, dets, allowed, skip_hand, hand_boxes_hint,
        )

        # 2) 桌面可见牌（手牌区域之外）：整帧候选 + 中央区域局部放大候选 → 非牌面过滤 → 去重 → 分类复核
        table_rows: list[dict[str, Any]] = []
        rejected = {"oversize": 0, "back": 0, "face": 0, "hand": 0}
        debug_dets: dict[int, dict[str, str]] = {}   # 仅诊断模式：det_id → 处理结果
        # 本家手牌在画面里实际占的横带：手拿高/拿低时界线上移，手牌会被当成桌面牌
        hand_band = _hand_band(band_src)
        table_dets = self._stage_table_dets(
            frame, dets, allowed, h, w, hand_band, fast, roi, wide_once, roi_only,
        )
        table_rows = self._stage_table_filter(
            frame, table_dets, dets, rescued_ids, wide_once, roi_only, skip_hand, debug,
            h, w, band_src, hand_band, rejected, debug_dets,
        )
        self._stage_table_refine(
            frame, table_rows, allowed, known_boxes, debug, fast, cluster_duplicates,
            cls_cascade, use_perspective_crop,
        )
        table_rows, table_withheld, by_zone, det_diag = self._stage_table_finalize(
            frame, table_rows, allowed, table_dets, rejected, debug_dets, debug,
            withhold_plain_white, withhold_ghost_white, strict_readability,
        )
        return self._assemble_result(
            hand_rows, hand_tiles, repaired, skip_hand, table_rows, by_zone, dets,
            rejected, w, h, strict_readability, debug, table_withheld, det_diag,
        )'''.splitlines()

drop = set(range(551, 1008)) | set(range(ds.lineno, ds.end_lineno + 1))
assert lines[550].strip().startswith("# 1) 本家手牌")
assert lines[1006].strip() == "return out"
assert lines[cls.lineno - 1].endswith("GlassesVisionBackendMixin):")
import_line = "from mahjong.vision_analyze import GlassesVisionAnalyzeMixin"

new = []
for i, l in enumerate(lines, 1):
    if l.startswith("from mahjong.vision_backend import "):
        pass
    if i == 550:  # 紧接 534-549 入口设置之后
        new.extend(REPLACEMENT)
    if i in drop:
        continue
    if l.startswith("    reset_vision_engine,"):
        new.append(l)
        new.append(import_line)
        continue
    if i == cls.lineno:
        new.append(l[:-2] + ", GlassesVisionAnalyzeMixin):")
        continue
    new.append(l)

out = "\n".join(new).rstrip("\n") + "\n"
p.write_text(out, encoding="utf-8")
nt = ast.parse(out)
ncls = next(n for n in nt.body if isinstance(n, ast.ClassDef) and n.name == "GlassesVision")
naf = next(n for n in ncls.body if isinstance(n, ast.FunctionDef) and n.name == "analyze_frame")
bm = {n.name: ast.dump(n, include_attributes=False) for n in cls.body if isinstance(n, ast.FunctionDef)}
nm = {n.name: ast.dump(n, include_attributes=False) for n in ncls.body if isinstance(n, ast.FunctionDef)}
assert set(nm) == set(bm) - {"_det_box_split"}, set(bm) ^ set(nm)
for k in set(nm) - {"analyze_frame"}:
    assert bm[k] == nm[k], k
# 入口设置逐字未变（docstring + 534-549）
orig_setup = [s for s in af.body if s.lineno <= 549]
new_setup = [s for s in naf.body if s.lineno < 550]
assert len(orig_setup) == len(new_setup), (len(orig_setup), len(new_setup))
for a, b in zip(orig_setup, new_setup):
    assert ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
print("SPLICE OK: vision_auto.py lines", len(lines), "->", len(out.splitlines()),
      "analyze_frame lines", af.end_lineno - af.lineno + 1, "->", naf.end_lineno - naf.lineno + 1)
