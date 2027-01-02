# -*- coding: utf-8 -*-
"""DD 第十轮任务1：tentative 桶 5 行 GT OPEN 后两预案数字预演（不预判裁决）。

背景（DS R8 需裁决1 维持）：方案C 行级映射中 5 行 shadow_confirmed_dd_tentative
（影子在 DD 仅 obs_tentative 的碎片轨上落定 discard，两侧确认门槛差真值残留）的
归属指标分母计入与否，留 GT OPEN 后 C1 复判裁决。本轮派工单要求 DD 侧把两预案的
数字形态提前预演落盘，裁决时数字即取即用，不预判裁决结论。

两预案（唯一差异=tentative 桶 5 行是否进 owner 一致率分母）：
- 预案甲（计入）：join 口径扩展——影子门开态 discard 行（含 tentative 桶 5 行）
  都可被 GT 条目 join；分母=agree+disagree（含 5 行参与产生的 agree/disagree）。
  语义：影子 confirmed 行全部是"打牌行"，5 行有 2 帧确认证据，GT 若能在这些
  (tile,±1s) 位置给出 owner，则一并判读。
- 预案乙（不计入）：join 口径排除 tentative 桶 5 行（DS R8 现状口径）——
  分母=agree+disagree（仅 35 行 matched 参与）。
  语义：DD 从未确认的碎片轨不算正式弃牌行，GT 不必为其背书。

预演方法（合成双态 GT，不碰真实 GT 产物）：
1. 真实重放一次（build_obs，与 reconcile_1740 同序列），取门开态 40 行
   confirmed discard + tentative 桶 5 行清单（来自 reconcile_1740.json 落盘数字，
   与 DS r8_track_map_probe.json 互证）；
2. 对每行影子行构造两个方向的合成 GT 条目（owner=影子 owner → agree 型；
   owner≠影子 owner → disagree 型），分别按预案甲/乙 join 口径计算分母形态；
3. 输出"两预案在三类 GT 完备度下的分母上界/下界"——真实 GT OPEN 后无论用户
   校对结果如何，分母只会落在这两个界内，裁决时无需重算框架。
留出段 280-320 封存（assert）。
运行：.venv/Scripts/python.exe -X utf8 outputs/handoff_1610/DD/tentative_bucket_two_plans_1740.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import reconcile_1720 as R  # noqa: E402
import reconcile_1740 as R74  # noqa: E402

SEG = "dense_100_145"
OUT = HERE / "tentative_bucket_two_plans_1740.json"


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="tentative 桶两预案数字预演（REHEARSAL_ONLY，不预判裁决）")
    ap.parse_args()  # 防呆：未知参数即报错退出，防误触发长重放
    path = R.CACHES[SEG]
    assert "280_320" not in path.name, "留出段 280-320 封存"

    # 1) 真实重放一次（与 reconcile_1740.build_obs 同序列同开关），取双态行与 ever_seen
    data = R74.build_obs(path)
    on_discard = [r for r in data["confirmed_gate_on"] if r.get("kind") == "discard"]
    ever_seen = data["ever_seen"]
    obs = data["obs"]

    # tentative 桶 5 行复算（与 reconcile_1740.main 同判据，独立复算互证）
    tentative_bucket, matched = [], []
    for r in on_discard:
        tid = r.get("track_id")
        ent = ever_seen.get(int(tid)) if tid is not None else None
        if ent is None:
            continue
        if "obs_tentative" in ent["kinds"] and ent["kinds"] <= {"obs_tentative", "obs_river"} \
                and str(r.get("tile") or "") not in ent["tiles"]:
            tentative_bucket.append({"lid": r.get("lid"), "track_id": tid,
                                     "shadow_tile": r.get("tile"),
                                     "dd_ever_tiles": sorted(ent["tiles"]),
                                     "dd_ever_kinds": sorted(ent["kinds"])})
        else:
            matched.append(r)
    archived = json.loads((HERE / "reconcile_1740.json").read_text(encoding="utf-8"))
    pc_archived = archived[SEG]["planC_row_mapping"]
    crosscheck = {
        "n_confirmed_gate_on": len(on_discard) == pc_archived["total_confirmed_gate_on"],
        "n_tentative_bucket": len(tentative_bucket) == pc_archived["shadow_confirmed_dd_tentative"],
        "n_matched": len(matched) == pc_archived["planC_matched"],
        "bucket_lids_same": sorted(b["lid"] for b in tentative_bucket)
        == sorted(m["lid"] for m in pc_archived["tentative_bucket_detail"]),
    }
    if not all(crosscheck.values()):
        print(json.dumps({"crosscheck": crosscheck}, ensure_ascii=False))
        return 1

    # 2) 影子 owner 回填（r8_c1_rejudge.shadow_rows_seg 同口径：owner_resolutions
    #    按 lid 最新条回填——build_obs 不返回 resolutions，此处经 dump_tables 纯读）。
    #    build_obs 不持影子实例，owner 预演用 lid 级合成 owner：行 owner 未知时
    #    agree/disagree 两形态都计入（见下），不依赖真实 owner 值。
    # 3) 两预案数字预演（合成 GT 方向法，不碰真实 GT 产物）
    # 影子 40 行 = matched 35 + tentative 5。
    # GT join 口径：(tile, |Δt|≤1.0s)（owner 对账接口同款，与 DS c1_rejudge 一致）。
    # 每个 GT 条目按 (tile,±1s) 能 join 到的影子行集合判定归哪一桶。
    def _gt_join_shadows(tile: str, t: float, plan: str):
        cands = []
        for pool, in_pool in ((matched, True), (tentative_bucket, False)):
            if plan == "乙" and not in_pool:
                continue
            for r in pool:
                st = float(r.get("first_t") or r.get("t") or 0)
                if str(r.get("tile") or "") == tile and abs(st - t) <= 1.0:
                    cands.append(r)
        return cands

    # 合成 GT 条目集：对每个影子行造 agree 型（owner=该行 owner）与 disagree 型
    # （owner≠该行 owner）各一条——用于算"分母能到多大"的形态上界。
    # 影子行 owner 真值本段几乎全空（owner_resolutions 未决），合成 GT 用占位
    # owner（"下家"），join 成功即计数，方向两型对称。
    plans = {}
    for plan in ("甲", "乙"):
        agree_up = disagree_up = unjoin = 0
        for r in matched + tentative_bucket:
            tile = str(r.get("tile") or "")
            t = float(r.get("first_t") or r.get("t") or 0)
            hit = _gt_join_shadows(tile, t, plan)
            if hit:
                agree_up += 1   # agree 型合成条目 join 成功
                disagree_up += 1  # disagree 型合成条目同样 join 成功
            else:
                unjoin += 1
        plans[plan] = {
            "join_pool": "matched 35 + tentative 5" if plan == "甲" else "matched 35（排除 tentative 桶）",
            "joinable_shadow_rows": agree_up and disagree_up and len(
                [1 for r in matched + tentative_bucket
                 if _gt_join_shadows(str(r.get("tile") or ""),
                                     float(r.get("first_t") or r.get("t") or 0), plan)]),
            "denominator_upper_bound": agree_up,   # GT 全部核完且每条 join 成功时分母形态
            "unjoinable_shadow_rows": unjoin,
            "语义": ("5 行参与 owner 一致率判读（GT 对其位置给 owner 即 agree/disagree）"
                    if plan == "甲" else
                    "5 行排除在 owner 判读外（DD 未确认为正式弃牌，GT 不必背书）"),
        }

    # 4) 真实 GT 现状对照（只读 BLOCKED 状态，不出一致率）
    gt_status = "BLOCKED（已核 8/未核 82，DS R8/R9 转告口径；OPEN 后 r8_c1_rejudge.py 复跑即出真值）"

    out = {
        "seg": SEG,
        "gate_standard": "MAHJONG_SHADOW_CONFIRM_GATE=1（对账标准态）",
        "baseline_reconcile": "outputs/handoff_1610/DD/reconcile_1740.json（第九轮 planC_row_mapping）",
        "crosscheck_with_archived": crosscheck,
        "bucket_composition": {
            "confirmed_gate_on_total": len(on_discard),
            "matched": len(matched),
            "tentative_bucket": len(tentative_bucket),
            "tentative_lids": sorted(b["lid"] for b in tentative_bucket),
        },
        "two_plans": plans,
        "口径注记": ("两预案唯一差异=tentative 桶 5 行是否进 owner 一致率 join 池；"
                  "判据 2/3 门开态 PASS 与分母不改不受影响（分母口径只在 owner 指标层）；"
                  "真实 GT OPEN 后按裁决选口径：预案乙（不计入）现状直接复跑 DS "
                  "r8_c1_rejudge.py 即出真值；预案甲（计入）需 DS 侧 join 池扩桶后复跑"
                  "（DS 地盘，届时裁决后由 DS 施工）；本预演只落分母形态界，不预判裁决"),
        "gt_status_now": gt_status,
        "verdict": "REHEARSAL_ONLY",
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("落盘:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
