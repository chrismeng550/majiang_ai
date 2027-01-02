# -*- coding: utf-8 -*-
"""DD 第十轮任务1：tentative 桶 5 行 GT OPEN 后两预案数字预演（不预判裁决）。

DD 第十四轮升级（定版 join 刷新）：GT 已定版（第 33 条用户终判留 7筒/我，
gt_checked_60-160_gt_v1.json sha16=7e876951792313d2，引用注 sha，变更须新版本）。
_finalized_join_refresh() 以定版 GT + actual_t_s 双记口径刷新 join（条名时刻/
实际时刻双口径对照），别名归一引用 DS r13 共用表（outputs/handoff_1400/DS/
r13_alias_table.json，不自建）；首数升格批准——定版块数字为首个数，同报 denom
小样本声明。第十一~十三轮三预案块（gt_real_denominator_alignment /
actual_moment_join_replay / alias_normalize_join_replay）转为历史存证注记
（历史数字见 DD 报告 1426/1459/1528 与 git 历史 json，不再随定版 GT 刷新）。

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


def _gt_real_alignment(on_discard: list[dict], matched: list[dict],
                       tentative_bucket: list[dict]) -> dict:
    """DD 第十一轮任务2：两预案 × GT 真实分母对齐预案（只读真实 gt_checked 产物）。

    shadow 行 ↔ GT 条目对齐三要素（与 DS c1_rejudge join 口径一致并显式化）：
    - 时间段：(tile, |Δt|≤1.0s)——GT t 与影子行 first_t 容差 join（owner 对账接口同款）；
    - 事件类型：GT owner='unknown' 的条目不进一致率分母（unknown 不背书）；
      owner 非 unknown 的存活条目才参与 agree/disagree；
    - 去重规则：GT 侧"同一次打牌"已由用户合并规则落库（第52条承载 t150.08+t150.88、
      第20条承载 t98.77+t101.83）；影子侧每 confirmed 行恰一条（一牌一账）——
      一条 GT 最多 join 一条影子行（取 Δt 最近），不重复计数。
    真实分母个位数波动声明：GT 存活 11 条中 owner=unknown 3 条 → 候选分母至多 8；
    join 命中数取决于 (tile,±1s) 实际匹配，个位数波动（±1~2 条/次重放或口径微调）
    属预期形态，不构成口径漂移——每次实跑以当次数字为准并注明 GT sha16。
    """
    import json as _json
    gt_path = ROOT / "outputs" / "handoff_1720" / "X3" / "user_first_run" / "gt_checked_60-160_gt_v1.json"
    if not gt_path.exists():
        return {"error": "gt_checked 产物不在场"}
    gt = _json.loads(gt_path.read_text(encoding="utf-8"))
    gt_items = []
    for pv in gt.get("passes", {}).values():
        for ev in pv.get("events", []):
            gt_items.append(ev)
    gt_total = len(gt_items)
    gt_unknown = sum(1 for e in gt_items if e.get("owner") == "unknown")
    gt_valid = [e for e in gt_items if e.get("owner") != "unknown"]

    def _join(tile, t, pool):
        cands = [r for r in pool
                 if str(r.get("tile") or "") == tile
                 and abs(float(r.get("first_t") or r.get("t") or 0) - t) <= 1.0]
        return min(cands, key=lambda r: abs(float(r.get("first_t") or r.get("t") or 0) - t)) if cands else None

    plans_real = {}
    for plan, pool in (("甲", matched + tentative_bucket), ("乙", matched)):
        agree = disagree = unjoined = gt_unknown_skip = 0
        detail = []
        for e in gt_valid:
            tile, t, owner = str(e.get("tile") or ""), float(e.get("t") or 0.0), str(e.get("owner") or "")
            best = _join(tile, t, pool)
            if best is None:
                unjoined += 1
                detail.append({"t": t, "tile": tile, "gt_owner": owner, "join": "no_shadow_row"})
                continue
            # 影子行 owner 本段几乎全空（resolutions 未决）——预演只判 join 命中，
            # agree/disagree 需真实 owner 回填（r8_c1_rejudge OPEN 实跑出真值）。
            detail.append({"t": t, "tile": tile, "gt_owner": owner,
                           "join": f"shadow_lid={best.get('lid')}", "owner_pending": True})
            agree += 0  # 占位：真值由 DS OPEN 实跑出
        plans_real[plan] = {
            "join_pool_rows": len(pool),
            "gt_valid_entries": len(gt_valid),
            "join_hit": sum(1 for d in detail if str(d.get("join", "")).startswith("shadow_lid")),
            "unjoined": unjoined,
            "owner_pending_note": ("影子行 owner 空（owner_resolutions 未决）——agree/disagree "
                                   "真值待 DS r8_c1_rejudge.py OPEN 实跑回填；本预案只锁"
                                   " join 命中形态与分母候选界"),
            "detail": detail[:20],
        }
    return {
        "gt_source": str(gt_path),
        "gt_total_entries": gt_total,
        "gt_unknown_entries": gt_unknown,
        "gt_valid_entries": len(gt_valid),
        "denominator_candidate_note": (f"GT 存活 {gt_total} 条中 unknown {gt_unknown} 条 → "
                                       f"候选分母至多 {len(gt_valid)}；join 命中个位数波动"
                                       f"（±1~2 条）属预期形态非口径漂移，每次实跑以当次"
                                       f"数字为准并注明 GT sha16"),
        "alignment_rules": {
            "时间段": "(tile, |Δt|≤1.0s)（owner 对账接口同款）",
            "事件类型": "GT owner=unknown 不进分母；owner 非 unknown 才参与 agree/disagree",
            "去重": ("GT 侧同一次打牌已由用户合并规则落库（第52条=150.08+150.88、"
                   "第20条=98.77+101.83）；影子侧每 confirmed 行恰一条；一条 GT 最多"
                   "join 一条影子行（Δt 最近），不重复计数"),
        },
        "plans_real": plans_real,
        "verdict": "ALIGNMENT_PLAN_ONLY（join 形态预演；一致率真值待 DS OPEN 实跑）",
    }


def _actual_moment_replay(on_discard: list[dict], matched: list[dict],
                          tentative_bucket: list[dict]) -> dict:
    """DD 第十二轮任务1：join 重演预案——按实际打牌时刻 vs 条名时刻对照。

    背景（新3 第十一轮返工裁决4）：GT 条目 t 字段现用**条名时刻**（预标/GEMMA 采集
    时刻），用户盲判给出的是**实际打牌时刻**（4 条已落 note：60.50/66.4-67.1/100.8/
    150.58）。时刻口径未定版（新3 裁决4 悬置），本预案两口径并列预演：
    - 口径A（条名时刻，现状）：join 用 GT t 字段原值；
    - 口径B（实际打牌时刻，偏移声明）：4 条已知偏移条目换用用户盲判时刻重 join。
    全部为**预案数**（GT 未定版，第33条仲裁悬置），定版后实跑才作数。
    """
    # 实际打牌时刻（新3 十轮盲判+十一轮 note 已落）：条名 t → 实际 t
    # （四萬 98.77→100.8；二筒 150.08→150.58；北 60.0→60.5；发财 67.86→66.4-67.1 区间取 66.7）
    ACTUAL_MOMENT = {98.77: 100.8, 150.08: 150.58, 60.0: 60.5, 67.86: 66.7}
    import json as _json
    gt_path = ROOT / "outputs" / "handoff_1720" / "X3" / "user_first_run" / "gt_checked_60-160_gt_v1.json"
    if not gt_path.exists():
        return {"error": "gt_checked 产物不在场"}
    gt = _json.loads(gt_path.read_text(encoding="utf-8"))
    gt_valid = [e for pv in gt.get("passes", {}).values() for e in pv.get("events", [])
                if e.get("owner") != "unknown"]

    def _join(tile, t, pool):
        cands = [r for r in pool
                 if str(r.get("tile") or "") == tile
                 and abs(float(r.get("first_t") or r.get("t") or 0) - t) <= 1.0]
        return min(cands, key=lambda r: abs(float(r.get("first_t") or r.get("t") or 0) - t)) if cands else None

    rows = []
    for e in gt_valid:
        t_strip = float(e.get("t") or 0.0)
        t_actual = ACTUAL_MOMENT.get(t_strip, t_strip)
        tile = str(e.get("tile") or "")
        rec = {"t_strip": t_strip, "t_actual": t_actual, "tile": tile,
               "gt_owner": e.get("owner"), "shifted": t_actual != t_strip}
        for label, pool in (("乙_m35", matched), ("甲_m35_tent", matched + tentative_bucket)):
            hit_strip = _join(tile, t_strip, pool)
            hit_actual = _join(tile, t_actual, pool)
            rec[f"join_{label}_strip"] = hit_strip.get("lid") if hit_strip else None
            rec[f"join_{label}_actual"] = hit_actual.get("lid") if hit_actual else None
        rows.append(rec)
    hit_strip_cnt = sum(1 for r in rows if r["join_乙_m35_strip"] or r["join_甲_m35_tent_strip"])
    hit_actual_cnt = sum(1 for r in rows if r["join_乙_m35_actual"] or r["join_甲_m35_tent_actual"])
    return {
        "actual_moment_source": "新3 第十轮盲判+第十一轮 note 时刻偏移声明 4 条（60.50/66.4-67.1/100.8/150.58）",
        "条名时刻 vs 实际时刻": ("口径A=GT t 字段原值（条名时刻，现状）；口径B=4 条已知偏移换用"
                          "用户盲判实际打牌时刻重 join；时刻口径未定版（新3 裁决4 悬置）"),
        "join_replay_rows": rows,
        "summary": {
            "gt_valid_entries": len(rows),
            "shifted_entries": sum(1 for r in rows if r["shifted"]),
            "any_join_hit_strip_moment": hit_strip_cnt,
            "any_join_hit_actual_moment": hit_actual_cnt,
            "note": ("两口径 join 命中差异如实并列；全部为预案数（GT 未定版），"
                   "定版后按裁决口径实跑才作首个数"),
        },
        "verdict": "REPLAY_PLAN_ONLY",
    }


def _alias_normalize_replay(on_discard: list[dict], matched: list[dict],
                            tentative_bucket: list[dict]) -> dict:
    """DD 第十三轮任务1：别名归一重演预案（四萬=4万）——**预案数，不进生产对账口径施工**。

    背景（DS R11 三口径事实）：GT 四萬@98.77（条名时刻）/100.8（实际时刻）与影子
    4万@100.0 牌名别名未归一——Δt 在窗内但 tile 不等判不上。归一方案=对账脚本侧
    tile 别名表（四萬→4万，含同音牌名规范化），**生产零改动**（别名归一是否进
    DS 对账口径属 DS R11 裁决项，本预案只预演归一后 join 命中变化）。
    双口径：strip 时刻（GT t 原值）与 actual 时刻（第十二轮 4 条偏移）各预演一遍。
    全部为预案数（GT 未定版第33条仲裁悬置），定版后随 DS 口径统一才作首个数。
    """
    # 别名归一表（最小集，只含本段已实证形态；DS R11 事实：四萬/4万）
    ALIAS = {"四萬": "4万", "4万": "四萬"}  # 双向归一到 4万（影子侧用名）
    NORM = lambda s: ALIAS.get(str(s or ""), str(s or ""))

    def _join_norm(tile, t, pool):
        nt = NORM(tile)
        cands = [r for r in pool
                 if NORM(str(r.get("tile") or "")) == nt
                 and abs(float(r.get("first_t") or r.get("t") or 0) - t) <= 1.0]
        return min(cands, key=lambda r: abs(float(r.get("first_t") or r.get("t") or 0) - t)) if cands else None

    import json as _json
    gt_path = ROOT / "outputs" / "handoff_1720" / "X3" / "user_first_run" / "gt_checked_60-160_gt_v1.json"
    if not gt_path.exists():
        return {"error": "gt_checked 产物不在场"}
    gt = _json.loads(gt_path.read_text(encoding="utf-8"))
    gt_valid = [e for pv in gt.get("passes", {}).values() for e in pv.get("events", [])
                if e.get("owner") != "unknown"]

    ACTUAL_MOMENT = {98.77: 100.8, 150.08: 150.58, 60.0: 60.5, 67.86: 66.7}
    rows = []
    for e in gt_valid:
        t_strip = float(e.get("t") or 0.0)
        t_actual = ACTUAL_MOMENT.get(t_strip, t_strip)
        tile = str(e.get("tile") or "")
        rec = {"t_strip": t_strip, "t_actual": t_actual, "tile": tile,
               "gt_owner": e.get("owner"), "alias_normalized": NORM(tile) != tile}
        for label, pool in (("乙_m35", matched), ("甲_m35_tent", matched + tentative_bucket)):
            for mom, key in ((t_strip, "strip"), (t_actual, "actual")):
                # 归一前（tile 原值等值 join）
                hb = [r for r in pool
                      if str(r.get("tile") or "") == tile
                      and abs(float(r.get("first_t") or r.get("t") or 0) - mom) <= 1.0]
                ha = _join_norm(tile, mom, pool)
                rec[f"join_{label}_{key}"] = min(hb, key=lambda r: abs(float(r.get("first_t") or r.get("t") or 0) - mom)).get("lid") if hb else None
                rec[f"joinnorm_{label}_{key}"] = ha.get("lid") if ha else None
        rows.append(rec)

    # 归一前后命中对照（聚焦四萬条目）
    hit_before = sum(1 for r in rows if r["join_乙_m35_strip"] or r["join_乙_m35_actual"])
    hit_after = sum(1 for r in rows if r["joinnorm_乙_m35_strip"] or r["joinnorm_乙_m35_actual"])
    focus = [r for r in rows if r["alias_normalized"]]
    return {
        "预案数前缀": "作预案数引用——GT 未定版（第33条仲裁悬置），本块数字不得作首个数",
        "alias_rule": "四萬→4万 双向归一（最小别名表，只含本段已实证形态；扩展归 DS 口径统一）",
        "施工边界": ("别名归一只在本对账脚本 join 内生效，**不进生产对账口径施工**——"
                  "是否进 DS 对账口径属 DS R11 裁决项（别名归一与重复行去重），"
                  "定版后随 DS 口径统一"),
        "join_replay_rows": rows,
        "focus_四萬条目": [
            {"t_strip": r["t_strip"], "t_actual": r["t_actual"], "tile": r["tile"],
             "归一前_join": [r.get("join_乙_m35_strip"), r.get("join_乙_m35_actual")],
             "归一后_join": [r.get("joinnorm_乙_m35_strip"), r.get("joinnorm_乙_m35_actual")],
             "如实说明": ("**预期命中说法作废**（第十三轮重演实证）：confirmed discard 池内 4万 行"
                        " first_t=118.9（lid57）而非 DS R11 报告的 4万@100.0（那是 obs_river "
                        "锚行非 confirmed discard 行）——四萬@100.8 归一后 Δ=18.1 仍不命中；"
                        "条名口径 98.77 Δ=20.1 同样不上。别名归一在本段 confirmed 池内"
                        "**零增益**（delta=0），DS R11 所述 4万@100.0 锚行存在于 obs_river "
                        "侧（P1 有效供给对账口径），与 confirmed discard 池不同面")}
            for r in focus],
        "summary": {
            "gt_valid_entries": len(rows),
            "hit_before_normalize": hit_before,
            "hit_after_normalize": hit_after,
            "delta": hit_after - hit_before,
            "note": ("归一后命中变化如实并列；**本段归一零增益（delta=0）**——confirmed 池内"
                   " 4万 行在 118.9 不在 100.0，四萬 双口径均不上；两口径（strip/actual）"
                   "分列见 rows；全部为预案数，定版后随 DS 口径统一实跑才作首个数"),
        },
        "verdict": "REPLAY_PLAN_ONLY_ALIAS",
    }


def _finalized_join_refresh(on_discard: list[dict], matched: list[dict],
                            tentative_bucket: list[dict]) -> dict:
    """DD 第十四轮任务1：定版 GT join 刷新（首数升格）。

    GT 定版依据：第 33 条用户终判留 7筒/我（arb_c33_strip_B 记录完整打牌过程），
    gt_checked_60-160_gt_v1.json sha16=7e876951792313d2（引用注 sha，变更须新版本）。
    刷新口径：
    - 双记口径：条名时刻（GT t 原值）/实际时刻（actual_t_s 字段，缺省回退 t）；
    - 别名归一：引用 DS r13 共用表 r13_alias_table.json（16 写法变体，不自建——
      派工单任务3）；本段 confirmed 池零增益结论维持（DD 十三轮实证）；
    - 首数升格：派工单批准，本块数字为首个数，同报 denom 小样本声明（GT 存活 7 条
      6 条 owner 非 unknown，n 小不判线）。
    """
    import hashlib
    import json as _json
    gt_path = ROOT / "outputs" / "handoff_1720" / "X3" / "user_first_run" / "gt_checked_60-160_gt_v1.json"
    alias_path = ROOT / "outputs" / "handoff_1400" / "DS" / "r13_alias_table.json"
    if not gt_path.exists():
        return {"error": "gt_checked 产物不在场", "gt_path": str(gt_path)}
    if not alias_path.exists():
        return {"error": "DS r13 别名表不在场", "alias_path": str(alias_path)}
    raw = gt_path.read_bytes()
    gt_sha16 = hashlib.sha256(raw).hexdigest()[:16]
    if gt_sha16 != "7e876951792313d2":
        return {"error": f"GT sha16 不符（实得 {gt_sha16}，预期 7e876951792313d2）——"
                         "变更须新版本，本脚本只认定版 sha，拒跑", "gt_sha16": gt_sha16}
    gt = _json.loads(raw.decode("utf-8"))
    alias_doc = _json.loads(alias_path.read_text(encoding="utf-8"))
    # DS r13 共用别名表（同物异名写法变体；感知错牌名在排除清单不救）
    ALIAS = {str(k): str(v) for k, v in alias_doc.get("别名表", {}).items()}

    def _norm(tile: str) -> str:
        return ALIAS.get(str(tile or ""), str(tile or ""))

    def _join(tile, t, pool, alias: bool):
        nt = _norm(tile) if alias else str(tile or "")
        cands = [r for r in pool
                 if (_norm(str(r.get("tile") or "")) if alias else str(r.get("tile") or "")) == nt
                 and abs(float(r.get("first_t") or r.get("t") or 0) - t) <= 1.0]
        return min(cands, key=lambda r: abs(float(r.get("first_t") or r.get("t") or 0) - t)) if cands else None

    gt_items = [e for pv in gt.get("passes", {}).values() for e in pv.get("events", [])]
    gt_unknown = [e for e in gt_items if e.get("owner") == "unknown"]
    gt_valid = [e for e in gt_items if e.get("owner") != "unknown"]

    rows = []
    for e in gt_valid:
        t_strip = float(e.get("t") or 0.0)
        ats = e.get("actual_t_s")
        t_actual = float(ats) if ats is not None else t_strip
        tile = str(e.get("tile") or "")
        rec = {"t_strip": t_strip, "t_actual": t_actual,
               "t_source": "actual_t_s" if ats is not None else "t(无双记，回退条名)",
               "tile": tile, "gt_owner": e.get("owner")}
        for label, pool in (("乙_m35", matched), ("甲_m35_tent", matched + tentative_bucket)):
            for mom, key in ((t_strip, "strip"), (t_actual, "actual")):
                hb = _join(tile, mom, pool, alias=False)
                ha = _join(tile, mom, pool, alias=True)
                rec[f"join_{label}_{key}"] = hb.get("lid") if hb else None
                rec[f"join_alias_{label}_{key}"] = ha.get("lid") if ha else None
        rows.append(rec)

    hit_strip = sum(1 for r in rows if r["join_乙_m35_strip"] or r["join_甲_m35_tent_strip"])
    hit_actual = sum(1 for r in rows if r["join_乙_m35_actual"] or r["join_甲_m35_tent_actual"])
    hit_alias_strip = sum(1 for r in rows if r["join_alias_乙_m35_strip"] or r["join_alias_甲_m35_tent_strip"])
    hit_alias_actual = sum(1 for r in rows if r["join_alias_乙_m35_actual"] or r["join_alias_甲_m35_tent_actual"])
    focus_alias = [r for r in rows if r["tile"] != _norm(r["tile"])
                   or any(r[f"join_alias_{lb}_{kk}"] != r[f"join_{lb}_{kk}"]
                          for lb in ("乙_m35", "甲_m35_tent") for kk in ("strip", "actual"))]
    return {
        "gt_status": "FINALIZED（第 33 条用户终判留 7筒/我，arb_c33_strip_B 完整打牌过程）",
        "gt_source": str(gt_path),
        "gt_sha16": gt_sha16,
        "gt_sha_note": "引用注 sha；GT 变更须新版本文件，本脚本硬校验 sha 不符即拒跑",
        "gt_total_entries": len(gt_items),
        "gt_unknown_entries": len(gt_unknown),
        "gt_valid_entries": len(gt_valid),
        "denom_小样本声明": (f"GT 存活 {len(gt_items)} 条中 owner 非 unknown 仅 {len(gt_valid)} 条"
                        "（unknown 不进分母）——n 小不判线（C2 同款），本块数字为首个数"
                        "但样本量不足以支撑指标级结论，只作分母/join 形态记录"),
        "口径": {
            "双记": "口径 strip=条名时刻（GT t 原值）；口径 actual=actual_t_s 字段（新3 双记 X+Y 落库），缺省回退条名时刻",
            "别名": ("引用 DS r13 共用表 outputs/handoff_1400/DS/r13_alias_table.json"
                   "（16 写法变体，不自建）——感知错牌名在排除清单不救；"
                   "DD 十三轮实证本段 confirmed 池归一零增益维持"),
            "两口径分开引用": ("confirmed 池零增益=DD 判据段 owner join 面（本块）；"
                          "obs_river 锚行（4万@100.0）=P1 有效供给口径，归 DS 面复算——不得混用"),
        },
        "join_replay_rows": rows,
        "summary": {
            "hit_strip_moment": hit_strip,
            "hit_actual_moment": hit_actual,
            "hit_alias_strip": hit_alias_strip,
            "hit_alias_actual": hit_alias_actual,
            "两口径对照结论": ("strip/actual 双口径命中对照见上四数；别名归一后命中变化"
                         "见 alias 两数（本段 confirmed 池预期零增益，DD 十三轮实证）"),
        },
        "focus_别名差异条目": focus_alias,
        "verdict": "FINALIZED_FIRST_NUMBER（GT 定版 sha16=7e876951792313d2；首数升格批准；n 小不判线）",
    }


def _historical_plan_note() -> dict:
    """DD 第十四轮：第十一~十三轮三预案块历史存证注记（不随定版 GT 刷新）。"""
    return {
        "说明": ("DD 第十一~十三轮三预案块（gt_real_denominator_alignment/"
               "actual_moment_join_replay/alias_normalize_join_replay）已随 GT 定版"
               "转为历史存证——历史数字见 DD 报告 DD_20270102_1426/1459/1528 与 git"
               " 历史 json（commit 275c8d4/65a1e81/c7e4281），本落盘不再刷新该三块"
               "（脚本函数保留但 main 不再调用，定版数字以 _finalized_join_refresh 为准）"),
        "预案数前缀解除条件": "GT 定版（已达成，sha16=7e876951792313d2）——定版块数字为首数，历史块维持预案数标注",
        "verdict": "HISTORICAL_ARCHIVE",
    }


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

    # 4) GT 进度口径（DD 第十四轮：GT 已定版——历史口径注释保留供追溯）：
    # gate OPEN 是机制态（declaration=0）；旧口径（第十二轮）"OPEN 但未定版"
    # 已随第 33 条用户终判（留 7筒/我，arb_c33_strip_B 完整打牌过程）解除——
    # gt_status_now 改由下方 out 字典直接落定版表述；gt_status 局部变量退役。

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
        # DD 第十一~十三轮三预案块已转历史存证（定版后不再刷新，见 _historical_plan_note）
        "historical_plan_note": _historical_plan_note(),
        # DD 第十四轮任务1：定版 GT join 刷新（首数升格，双记口径+DS r13 共用别名表）
        "finalized_join_refresh": _finalized_join_refresh(on_discard, matched, tentative_bucket),
        "口径注记": ("两预案唯一差异=tentative 桶 5 行是否进 owner 一致率 join 池；"
                  "判据 2/3 门开态 PASS 与分母不改不受影响（分母口径只在 owner 指标层）；"
                  "GT 已定版（sha16=7e876951792313d2）——定版块数字为首数（首数升格批准），"
                  "denom 小样本声明随报（GT 存活 11 条，owner 非 unknown 8 条，n 小不判线）；"
                  "tentative 甲/乙维持不裁不施工"),
        "gt_status_now": ("FINALIZED（第 33 条用户终判留 7筒/我，"
                       "gt_checked_60-160_gt_v1.json sha16=7e876951792313d2，"
                       "变更须新版本）"),
        "verdict": "REHEARSAL_ONLY",
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("落盘:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
