# -*- coding: utf-8 -*-
"""一次性补丁脚本（按行操作，避免多行锚点转义问题）：落地 vision_auto / live_server 的实时修复改动。"""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def apply_vision() -> None:
    p = ROOT / "mahjong" / "vision_auto.py"
    s = p.read_text(encoding="utf-8")
    if "_fast_new_cls_enabled" in s:
        print("vision_auto 已含改动，跳过")
        return
    lines = s.split("\n")

    def find_line(sub: str, start: int = 0, end: int | None = None) -> int:
        e = len(lines) if end is None else end
        for i in range(start, e):
            if sub in lines[i]:
                return i
        raise RuntimeError(f"找不到行: {sub}")

    # 1) _refine_table_rows 边界
    i_def = find_line("def _refine_table_rows(")
    # 签名：在 cluster_duplicates: bool = False, 行后插入 rotations 参数
    i_cd = find_line("cluster_duplicates: bool = False,", i_def, i_def + 8)
    lines.insert(i_cd + 1, "        rotations: Optional[Sequence[int]] = None,")

    # 2) if not rows: 后插入 rotations 解析
    i_nr = find_line("if not rows:", i_def, i_def + 40)
    # 下一行是 return
    assert lines[i_nr + 1].strip() == "return", lines[i_nr + 1]
    lines.insert(i_nr + 2, "        rotations = tuple(rotations) if rotations is not None else TABLE_CLS_ROTATIONS")

    # 3) 递归调用传 rotations
    i_rep = find_line("frame, [rows[i] for i in reps]", i_def, i_def + 80)
    lines.insert(i_rep + 1, "                    rotations=rotations,")

    # 4) _table_crop_tensors 用局部 rotations
    i_ts = find_line("ts = self._table_crop_tensors(frame, row, rotations=TABLE_CLS_ROTATIONS)", i_def, i_def + 150)
    lines[i_ts] = lines[i_ts].replace("rotations=TABLE_CLS_ROTATIONS", "rotations=rotations")

    # 5) 单方向分支：在 counts = Counter(tile for tile, _, _ in preds) 前插入
    i_cnt = find_line("counts = Counter(tile for tile, _, _ in preds)", i_def, i_def + 200)
    blk = [
        "            if len(preds) == 1 and len(rotations) == 1 and not classify_only and not debug:",
        "                # 单方向快速复核（fast 帧新牌专用）：置信度门槛把关，不够就保留检测标签",
        "                det_c = float(row.get('det_conf') if row.get('det_conf') is not None else (row.get('conf') or 0.0))",
        "                tr1 = det_c >= TABLE_TRUST_CONF",
        "                tile1, conf1, probs1 = preds[0]",
        "                if conf1 >= (TABLE_CLS_STRONG if tr1 else TABLE_CLS_ACCEPT):",
        "                    cal_t, _ = _calibrate_tile_label(tile1, conf1, probs1, _TILE_CLASSES)",
        "                    row['tile'] = cal_t",
        "                    row['conf'] = round(float(conf1), 3)",
        "                    row['cls_source'] = 'cls_fast1'",
        "                continue",
    ]
    lines[i_cnt:i_cnt] = blk

    # 6) analyze_frame 的 elif 分支
    i_todo = find_line("frame, todo, allowed, debug=debug, cluster_duplicates=bool(cluster_duplicates),")
    # 下一行是 )
    j_close = i_todo + 1
    assert lines[j_close].strip() == ")", lines[j_close]
    elif_blk = [
        "        elif _fast_new_cls_enabled() and table_rows:",
        "            # fast 追赶帧：已锁定牌跳过分类，但新出现的牌仍做一次单方向分类复核（比检测标签准得多），",
        "            # 避免 fast 帧新牌只用检测标签导致牌名错后锁错。MAHJONG_FAST_NEW_CLS=0 回退旧行为。",
        "            known_fast = [list(b[:4]) for b in (known_boxes or ()) if b is not None and len(b) >= 4]",
        "            todo_fast = ([r for r in table_rows if not _box_in_known(r['box'], known_fast)]",
        "                         if known_fast else list(table_rows))",
        "            if todo_fast:",
        "                self._refine_table_rows(",
        "                    frame, todo_fast, allowed, debug=False,",
        "                    cluster_duplicates=bool(cluster_duplicates), rotations=(0,),",
        "                )",
    ]
    lines[j_close + 1:j_close + 1] = elif_blk

    # 7) helper 函数：插在 def _meld_roi_enabled 前
    i_meld = find_line("def _meld_roi_enabled() -> bool:")
    lines[i_meld:i_meld] = [
        "def _fast_new_cls_enabled() -> bool:",
        "    return str(os.environ.get('MAHJONG_FAST_NEW_CLS', '1')).strip().lower() not in ('0', 'false', 'off', 'no', '')",
        "",
        "",
    ]

    p.write_text("\n".join(lines), encoding="utf-8")
    print("vision_auto 补丁已写入，行数:", len(lines))


def apply_live_known() -> None:
    p = ROOT / "mahjong" / "live_server.py"
    s = p.read_text(encoding="utf-8")
    if "fast 帧也传已锁定框" in s:
        print("live_server known 已含改动，跳过")
        return
    lines = s.split("\n")
    # 定位 `if not fast:` 后跟 recheck_ids 的块
    for i, ln in enumerate(lines):
        if ln.strip() == "if not fast:" and "recheck_ids = []" in lines[i + 2] and "known = memory.locked_boxes(motion, exclude_ids=recheck_ids)" in "\n".join(lines[i:i + 10]):
            # 把 `if not fast:` 替换为 `with contextlib.suppress(Exception):` 缩进块整体重排
            end = next(k for k in range(i, i + 12) if lines[k].strip().endswith("known = memory.locked_boxes(motion, exclude_ids=recheck_ids)"))
            new_block = [
                "        with contextlib.suppress(Exception):",
                "            if not fast:",
                "                recheck_ids = []",
                "                budget = _lock_recheck_budget()",
                "                if memory is not None and budget > 0:",
                "                    recheck_ids = memory.pick_recheck_ids(t, budget)",
                "                known = memory.locked_boxes(motion, exclude_ids=recheck_ids)",
                "            else:",
                "                # fast 帧也传已锁定框：新牌做单方向分类复核时跳过这些位置（MAHJONG_FAST_NEW_CLS=0 时不影响结果）",
                "                known = memory.locked_boxes(motion)",
            ]
            lines[i:end + 1] = new_block
            p.write_text("\n".join(lines), encoding="utf-8")
            print("live_server known 补丁已写入")
            return
    raise RuntimeError("找不到 known 块")


if __name__ == "__main__":
    apply_vision()
    apply_live_known()
    import ast
    for f in ("mahjong/vision_auto.py", "mahjong/live_server.py", "mahjong/table_memory.py"):
        ast.parse((ROOT / f).read_text(encoding="utf-8"), filename=f)
    print("AST 语法校验通过")
