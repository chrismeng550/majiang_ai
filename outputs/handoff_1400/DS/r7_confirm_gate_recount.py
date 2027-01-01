# -*- coding: utf-8 -*-
"""R7#1：影子 settled 判定对齐 DD confirmed 状态机（2帧一致门）判据段复算。

口径（DS R7 派工单任务 1）：
- 对齐门 = MAHJONG_SHADOW_CONFIRM_GATE=1：confirmed_rows() 视图内 discard 行要求
  证据链 confirmed_names >= 2（DD lock_min_hits=2 的"2 帧一致"）。默认关=视图
  逐字节等价（R5/R6 基线可复现）。
- 清晰度门（DD quality_weighting，min_sharpness=40）：影子输入面 12 字段无
  sharpness/quality——质量门作用在 TableMemory.update 输入侧，tracked_rows 的
  confirmed 标志即质量门产物（模糊帧不投票→confirmed=False→confirmed_names 不计）。
  故"≥2 帧确认"已含"2 帧各自过清晰度门"，影子侧不重复加门（如实声明，非缺陷）。
- 数据源：reconcile_1740.build_obs 同一重放序列（DD 生产链逐帧喂影子），段尾
  flush_open + confirmed_rows()。旧口径（关）对照 = R6 r6_confirmed_rows_count
  的 Qwen 生产链表重算（100-145 discard=78+unknown=1=79）。
- 留出段纪律：280_320 封存（assert 拒载）。
运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1400/DS/r7_confirm_gate_recount.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]   # DS/ -> handoff_1400/ -> outputs/ -> 项目根
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "handoff_1610" / "DD"))
sys.path.insert(0, str(HERE))

import reconcile_1720 as R  # noqa: E402  （缓存名册/影子装载/留出段守卫）
import reconcile_1740 as R74  # noqa: E402  （build_obs：DD 生产链重放+影子同证据面）

GATE_ENV = "MAHJONG_SHADOW_CONFIRM_GATE"
SEG = "dense_100_145"
OUT = HERE / "r7_confirm_gate_recount.json"


def main() -> None:
    path = R.CACHES[SEG]
    assert "280_320" not in path.name, "留出段 280-320 封存"

    # ---- 旧口径（默认关）基线：R6 生产链表重算数字（同段） ----
    r6 = json.loads((HERE / "r6_confirmed_rows_count.json").read_text(encoding="utf-8"))
    r6_seg = next(s for s in r6["qwen_dump_recount"] if s["seg"] == "100-145")

    # ---- 新口径（开=1）：DD 生产链重放，confirmed_rows() 内部门生效 ----
    os.environ[GATE_ENV] = "1"
    try:
        data = R74.build_obs(path)
    finally:
        os.environ.pop(GATE_ENV, None)
    confirmed_gate = data["confirmed"]

    # ---- 对照组（关=0）：同一 build_obs 再跑一遍旧口径（同重放序列基线） ----
    data_off = R74.build_obs(path)
    confirmed_off = data_off["confirmed"]

    def facet(confirmed: list[dict]) -> dict:
        by_kind = Counter(r.get("kind") for r in confirmed)
        return {"discard": by_kind.get("discard", 0), "unknown": by_kind.get("unknown", 0),
                "total": len(confirmed)}

    on_view = facet(confirmed_gate)
    off_view = facet(confirmed_off)

    # DD obs_river（判据 2 的 DD 侧分母，两次重放应一致）
    obs_river_on = sum(1 for r in data["obs"] if r["kind"] == "obs_river")
    obs_river_off = sum(1 for r in data_off["obs"] if r["kind"] == "obs_river")
    assert obs_river_on == obs_river_off, "两次重放 DD 侧不一致"

    c2_dd = obs_river_on
    c2_tol = max(5, round(0.05 * max(c2_dd, on_view["discard"])))

    def verdict(delta: int, tol: int) -> str:
        return "PASS" if abs(delta) <= tol else "FAIL"

    out = {
        "seg": SEG,
        "n_frames": data["n_frames"],
        "dd_obs_river": c2_dd,
        "baseline_off": {
            **off_view,
            "r6_qwen_dump_recount": {"discard": r6_seg["by_kind"].get("discard", 0),
                                     "unknown": r6_seg["by_kind"].get("unknown", 0),
                                     "total": r6_seg["n_confirmed"]},
            "note": "关=旧口径：build_obs 重放视图数字与 R6 Qwen 生产链表重算应为同量级"
                    "（dump 无 confirmed_names 字段者以 candidates 回查，口径一致）",
        },
        "gate_on": {**on_view,
                    "gate": "MAHJONG_SHADOW_CONFIRM_GATE=1 confirm_min_hits=2",
                    "sharpness_note": "清晰度门由输入面 confirmed 标志承载（TableMemory "
                                      "quality_weighting 模糊帧不投票），影子侧不重复加门",
                    },
        "delta_change": {
            "off": {"c2_delta": c2_dd - off_view["discard"],
                    "verdict": verdict(c2_dd - off_view["discard"], c2_tol)},
            "on": {"c2_delta": c2_dd - on_view["discard"],
                   "verdict": verdict(c2_dd - on_view["discard"], c2_tol),
                   "tol": c2_tol},
        },
        "attribution": {
            "note": "门只收窄视图不补真值：Δ 缩小量=被门剔除的单帧确认行数；若 DD obs_river "
                    "含影子侧因碰撞重组/换轨已废弃轨迹的对应行（R6 归因：双口径真值），"
                    "门开启后 Δ 仍可能 FAIL——如实出数不调口径。",
            "row_level_join": row_join(confirmed_gate, data["obs"]),
        },
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("落盘:", OUT)


def row_join(confirmed_gate: list[dict], obs: list[dict]) -> dict:
    """行级 (tile, ±0.5s) 双向 join：计数 Δ≈0 不等于行级对齐，覆盖率佐证门质量。"""
    dd_pts = [(str(r["tile"]), float(r["t"])) for r in obs]
    sh_pts = [(str(r.get("tile") or ""), float(r.get("first_t") or 0)) for r in confirmed_gate
              if r.get("kind") == "discard"]
    sh_matched = sum(1 for t, tt in sh_pts
                     if any(t == dt and abs(tt - dt_t) <= 0.5 for dt, dt_t in dd_pts))
    dd_matched = sum(1 for t, tt in dd_pts
                     if any(t == st and abs(tt - st_t) <= 0.5 for st, st_t in sh_pts))
    return {
        "shadow_discard_matched": sh_matched,
        "shadow_discard_total": len(sh_pts),
        "coverage_confirmed_to_obs": round(sh_matched / max(1, len(sh_pts)), 4),
        "dd_obs_matched": dd_matched,
        "dd_obs_total": len(dd_pts),
        "coverage_obs_to_confirmed": round(dd_matched / max(1, len(dd_pts)), 4),
        "note": "门后行级覆盖率：两率与判据 2 Δ 并列展示不参与 PASS/FAIL（甲-2 裁决沿用）",
    }


if __name__ == "__main__":
    main()
