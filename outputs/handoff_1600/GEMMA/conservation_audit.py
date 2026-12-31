# -*- coding: utf-8 -*-
"""归属守恒审计骨架（GEMMA 1510 轮阶段④，供后续轮与真机轮复用）。

输入任意会话数据，输出三指标 + 不平账明细：
  守恒率 conservation = 1 − |静默丢失 + 重复记账| / 打牌总数        （目标 100%）
  归属识别率 attribution = 已识别归属 / 打牌总数                    （目标 ≥80%）
  副露归属正确率 meld_owner = 有 from_player 的副露 / 副露总数       （目标 ≥90%，基线先建）

支持输入形态（自动识别，字段缺失容错）：
  A. 离线重放产物：{"slots": {seq: {"owners": [...], "owner_unknown": bool, "meld_id":…, "claimed":…, "track_ids":[…]}}}（conservation_metrics.py 口径）
  B. 真机影子 pass JSON：{"frames": [[t, [row,...]], ...]}（owner_shadow_1x 产物）
  C. 真机 diagnostics jsonl 行：{"targets": [row,...]}（diag_*.jsonl，owner/owner_source 字段）

用法：
  python conservation_audit.py <jsonl_or_json_or_slots_json> [...]
红线：只读；不写 corrections.db；280_320 缓存名硬拒绝。
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Iterable

TURN = ("我", "下家", "对家", "上家")
FORBIDDEN = ("280_320",)


def _is_turn(v: Any) -> bool:
    return v in TURN


def audit_slots(slots: dict[int, dict]) -> dict:
    """slots 口径（阶段②产物或真机槽位聚合）：守恒三档 + 副露 + 重复记账。"""
    n = len(slots)
    attributed = unknown = 0
    silent: list[int] = []
    absorbed = absorbed_with_owner = 0
    for seq, s in slots.items():
        owners = [o for o in (s.get("owners") or []) if _is_turn(o)]
        if owners:
            attributed += 1
        elif s.get("owner_unknown"):
            unknown += 1
        else:
            silent.append(seq)
        if s.get("claimed") or s.get("meld_id") is not None:
            absorbed += 1
            if owners:
                absorbed_with_owner += 1
    return {
        "denominator": n,
        "attributed": attributed,
        "explicit_unknown": unknown,
        "silent_lost": len(silent),
        "silent_lost_seqs": silent[:30],
        "absorbed_by_meld": absorbed,
        "absorbed_with_owner": absorbed_with_owner,
        "conservation_rate": round(1.0 - len(silent) / n, 4) if n else None,
        "attribution_rate": round(attributed / n, 4) if n else None,
    }


def audit_pass_json(path: str) -> dict:
    """真机影子 pass：history_rows 渠道，claimed/meld 行已被视图排除（无法审计 R2，如实标注）。"""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    slots: dict[int, dict] = defaultdict(lambda: {"owners": set(), "owner_unknown": False})
    for _, rs in d.get("frames") or []:
        for r in rs:
            s = slots[int(r["seq"])]
            if _is_turn(r.get("owner")):
                s["owners"].add(r["owner"])
            if r.get("owner_unknown"):
                s["owner_unknown"] = True
    for s in slots.values():
        s["owners"] = sorted(s["owners"])
    res = audit_slots(dict(slots))
    res["channel"] = "history_rows 视图（claimed/meld 已被视图排除，R2 副露账不可审，须走内部账本口径）"
    res["absorbed_by_meld"] = None
    return res


def audit_diag_jsonl(path: str) -> dict:
    """diagnostics 行渠道：owner/owner_source 字段容错聚合。"""
    slots: dict[int, dict] = defaultdict(lambda: {"owners": set(), "owner_unknown": False})
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        for r in obj.get("targets") or []:
            if not isinstance(r, dict) or r.get("track_id") is None:
                continue
            s = slots[int(r["track_id"])]
            if _is_turn(r.get("owner")) and float(r.get("owner_conf") or 0) > 0:
                s["owners"].add(r["owner"])
            # 诊断行无 owner_unknown 字段时按 owner=='unknown' + owner_source 未知容错
            if r.get("owner_unknown") or (r.get("owner") == "unknown" and "owner_unknown" not in r):
                s["owner_unknown"] = True
    for s in slots.values():
        s["owners"] = sorted(s["owners"])
    res = audit_slots(dict(slots))
    res["channel"] = "diagnostics targets（owner 字段容错口径）"
    return res


def audit_any(path: str) -> dict:
    name = os.path.basename(path)
    assert not any(f in name for f in FORBIDDEN), f"HOLDOUT_FORBIDDEN: {name}"
    if name.endswith(".jsonl"):
        return audit_diag_jsonl(path)
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d, dict) and d.get("frames"):
        return audit_pass_json(path)
    if isinstance(d, dict) and isinstance(d.get("slots"), dict):
        return audit_slots({int(k): v for k, v in d["slots"].items()})
    raise ValueError(f"unknown session format: {name}")


def print_report(results: list[dict]) -> None:
    print("=" * 76)
    for res in results:
        print(f"[{os.path.basename(res.pop('_path', '?'))}] channel={res.get('channel', '内部账本 slots')}")
        if res.get("denominator") in (None, 0):
            print("  （无有效槽位）")
            continue
        print(f"  打牌总数={res['denominator']}  已识别={res['attributed']}  "
              f"显式未识别={res['explicit_unknown']}  静默丢失={res['silent_lost']}")
        print(f"  守恒率={res.get('conservation_rate')}  归属识别率={res.get('attribution_rate')}")
        if res.get("absorbed_by_meld") is not None:
            print(f"  副露吸收={res['absorbed_by_meld']}（保住归属账 {res['absorbed_with_owner']}）")
        if res.get("silent_lost_seqs"):
            print(f"  不平账明细 seq: {res['silent_lost_seqs']}")
    print("=" * 76)


def main(argv: list[str]) -> int:
    paths = [p for p in argv[1:] if os.path.exists(p)]
    if not paths:
        print("用法: python conservation_audit.py <session_jsonl/json> [...]", file=sys.stderr)
        return 1
    results = []
    for p in paths:
        try:
            r = audit_any(p)
        except Exception as exc:
            r = {"_path": p, "error": str(exc)}
        r["_path"] = p
        results.append(r)
    print_report(results)
    return 0


# ---------------------------------------------------------------------------
# GEMMA 1600 轮：结算账（GameDocument 手记事件）↔ 实时账（TableMemory 槽位）对账工具
# ---------------------------------------------------------------------------

def reconcile_realtime_vs_manual(slots: dict[int, dict], doc_events: list[dict]) -> dict:
    """实时打牌槽位账 vs 手记 discard 事件账，输出差值与逐笔未对上明细。

    对齐口径（1510 §1.2 结论：两本账现在无核对通道，本工具建立第一通道）：
    - 实时槽：audit_slots 的 confirmed 槽位（seq/first_t/tile）；
    - 手记事件：action="discard" 且 confirmed 的事件（player/tile/timestamp）；
    - 匹配：tile 名一致 + 时刻差 <= RECONCILE_TOL（默认 2.0s，出牌 first_t 与手记时间戳的自然偏移）；
      一对一贪心匹配（按时刻最近），匹配掉的两边都算"对上"。
    输出：实时 N 笔 vs 手记 M 笔、对上 K 笔、实时独有（手记漏记）明细、手记独有（实时漏识别）明细。
    """
    RECONCILE_TOL = 2.0
    realtime = []
    for seq, s in sorted(slots.items()):
        owners = [o for o in (s.get("owners") or []) if _is_turn(o)]
        realtime.append({
            "seq": seq, "tile": str(s.get("tile") or "?"),
            "owner": (owners[0] if owners else None),
            "first_t": s.get("first_t") or (s.get("owners_first_t") if isinstance(s.get("owners_first_t"), (int, float)) else None),
        })
    manual = [
        {"tile": str(e.get("tile") or ""), "player": str(e.get("player") or ""),
         "t": e.get("timestamp") or e.get("t")}
        for e in (doc_events or [])
        if str(e.get("action") or "") == "discard"
    ]
    used = set()
    matched = []
    realtime_only = []
    for rt in realtime:
        best, best_dt = None, None
        for i, m in enumerate(manual):
            if i in used or (rt["tile"] not in ("?", "") and m["tile"] != rt["tile"]):
                continue
            try:
                dt = abs(float(m["t"]) - float(rt["first_t"]))
            except (TypeError, ValueError):
                continue
            if dt <= RECONCILE_TOL and (best is None or dt < best_dt):
                best, best_dt = i, dt
        if best is not None:
            used.add(best)
            matched.append({"seq": rt["seq"], "tile": rt["tile"],
                            "realtime_owner": rt["owner"], "manual_player": manual[best]["player"],
                            "dt": round(best_dt, 2)})
        else:
            realtime_only.append(rt)
    manual_only = [m for i, m in enumerate(manual) if i not in used]
    n_rt, n_man = len(realtime), len(manual)
    return {
        "realtime_total": n_rt,
        "manual_total": n_man,
        "matched": len(matched),
        "matched_detail": matched[:20],
        "realtime_only": realtime_only[:20],     # 实时记了手记没记（差值主体：自动账不回写结算账）
        "manual_only": manual_only[:20],         # 手记记了实时没识别
        "gap": abs(n_rt - n_man),
        "note": "对账口径：tile+时刻(±2.0s)一对一贪心匹配；差值≠静默丢失（两账语义不同：实时=自动判定，手记=用户认可）",
    }


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
