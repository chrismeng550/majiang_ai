# -*- coding: utf-8 -*-
"""owner 归属显示数据层 v1（Qwen 第十五轮 20270102，影子转显示）。

接口冻结文档（先于实现落盘，实现逐字段匹配）：
``outputs/handoff_1810/QWEN/owner归属显示接口冻结_v1.md``

定位与纪律：
- 数据唯一来源 = 事件层影子五表（只读快照），**不回写任何生产结构、不参与任何判定**；
- 两级显示 settled / provisional / unresolved，映射规则冻结于 §3.3，不引入新求解；
- 开关 ``MAHJONG_OWNER_DISPLAY`` 默认 0：关时 ``res``/``view`` 键集合与内容逐字节不变
  （连 ``owner_display_inputs`` / ``owner_display_v1`` 键都不出现）；开时纯增量；
- ``owner_enabled=False`` 时不产（与既有"归属关闭裁掉归属语义"条款一致）；
- 严格因果：``first_t > t_view`` 的行不回显（禁未来帧泄漏）；
- 跨表行身份 = 内容键 ``row_key = "{tile}@{first_t 3位}"``（R11 教训：lid 跨表/跨趟漂移）。

消费链：live_server._auto_worker 默认关 If 块 → ``res["owner_display_inputs"]``（紧凑快照）
→ glasses.build_glasses_view → ``view["owner_display_v1"]`` + notes 尾部 1 行摘要。
"""
from __future__ import annotations

from typing import Any, Mapping

OWNER_DISPLAY_ENV = "MAHJONG_OWNER_DISPLAY"
DISPLAY_LIMIT = 8          # shown_rows 尾部上限（接口冻结 §3.1）
DISPLAY_VERSION = "owner_display_v1"

# resolution.source → (tier, 标签)（接口冻结 §3.3，映射即显示，不重新求解）
_SOURCE_MAP: dict[str, tuple[str, str]] = {
    "hand_anchor": ("settled", "手锚(硬)"),
    "meld_relay": ("settled", "副露接力"),
    "hand_internal": ("provisional", "手牌差分(软)"),
    "hand_anchor_f8_expired": ("provisional", "手锚F8超时(降权)"),
    "rotation": ("provisional", "轮转推断"),
    "rotation_bwd": ("provisional", "轮转推断(反)"),
    "unresolved": ("unresolved", "未决"),
    "meld_owner_unknown": ("unresolved", "未决"),
}


def tier_of(source: str, confidence: float) -> tuple[str, str]:
    """冻结映射：已知 source 走表；未知 source 一律保留原串（conf<0.5 归 unresolved）。"""
    src = str(source or "")
    if src in _SOURCE_MAP:
        return _SOURCE_MAP[src]
    return ("provisional" if float(confidence) >= 0.5 else "unresolved", src or "未决")


def _row_dict(lid: int, kind: str, tile: str, first_t: float,
              owner: str, owner_source: str, confidence: float,
              contradiction: Any) -> dict[str, Any]:
    ft = round(float(first_t), 3)
    return {
        "lid": int(lid), "kind": str(kind or ""), "tile": str(tile or ""),
        "first_t": ft,
        "owner": str(owner or ""), "owner_source": str(owner_source or ""),
        "confidence": round(float(confidence), 2), "contradiction": bool(contradiction or ""),
    }


def snapshot_for_display(hook: Any) -> dict[str, Any] | None:
    """worker 侧紧凑快照：EventShadowHook → {"rows":[...], "shadow_frames":int}。

    只读五表内存对象（不 dump、不拷贝 candidates/observations），O(行数+resolution 数)。
    影子不存在/异常由调用方 suppress。空 rows 也返回快照（诚实：影子还没落行）。
    """
    shadow = getattr(hook, "shadow", None)
    if shadow is None:
        return None
    latest: dict[int, Any] = {}
    for r in shadow.owner_resolutions:
        latest[int(r.lid)] = r
    superseded = {int(l.left[1]) for l in shadow.links
                  if l.kind == "rename_supersedes" and l.left[0] == "ledger"}
    rows: list[dict[str, Any]] = []
    for row in shadow.rows:
        if int(row.lid) in superseded:
            continue
        res = latest.get(int(row.lid))
        rows.append(_row_dict(
            row.lid, row.kind, row.tile, row.first_t,
            (res.owner if res is not None else ""),
            (res.source if res is not None else ""),
            (res.confidence if res is not None else 0.0),
            (res.contradiction if res is not None else ""),
        ))
    return {"rows": rows, "shadow_frames": int(getattr(hook, "_frames", 0) or 0)}


def inputs_from_tables(tables: Mapping[str, Any]) -> dict[str, Any]:
    """离线口径：dump_tables()（dict 五表）→ 与 snapshot_for_display 同构输入。"""
    latest: dict[int, Mapping[str, Any]] = {}
    for r in tables.get("owner_resolutions") or []:
        latest[int(r["lid"])] = r
    superseded: set[int] = set()
    for l in tables.get("track_links") or []:
        left = l.get("left") or [None, None]
        if l.get("kind") == "rename_supersedes" and left[0] == "ledger":
            superseded.add(int(left[1]))
    rows: list[dict[str, Any]] = []
    for row in tables.get("ledger_rows") or []:
        lid = int(row["lid"])
        if lid in superseded:
            continue
        res = latest.get(lid) or {}
        rows.append(_row_dict(
            lid, row.get("kind"), row.get("tile"), row.get("first_t") or 0.0,
            res.get("owner"), res.get("source"), res.get("confidence") or 0.0,
            res.get("contradiction"),
        ))
    return {"rows": rows, "shadow_frames": -1}   # 离线无帧计数


def _note_text(tile: str, first_t: float, tier: str, owner: str,
               label: str, confidence: float) -> str:
    if tier == "settled":
        return f"影子·已定 {tile} @{first_t:.2f}s → {owner}（{label}）"
    if tier == "provisional":
        return f"影子·推断 {tile} @{first_t:.2f}s ~ {owner}（{label} 置信{confidence:.2f}）"
    return f"影子·未决 {tile} @{first_t:.2f}s"


def build_owner_display(inputs: Mapping[str, Any], *, t_view: float,
                        limit: int = DISPLAY_LIMIT) -> dict[str, Any] | None:
    """快照 → view["owner_display_v1"]（schema 冻结 §3.1/§3.2）。

    严格因果：first_t > t_view 的行剔除（禁未来帧）。superseded 已在快照层排除。
    inputs 缺失/无 rows 时仍产顶层（total_rows=0，诚实显示"还没落行"）；
    inputs 为 None 时返回 None（调用方不增键）。
    """
    if inputs is None:
        return None
    kept: list[dict[str, Any]] = []
    for r in inputs.get("rows") or []:
        try:
            ft = float(r.get("first_t") or 0.0)
        except (TypeError, ValueError):
            continue
        if ft > float(t_view) + 1e-9:      # 因果门：显示不回显未来行
            continue
        tier, label = tier_of(r.get("owner_source"), r.get("confidence") or 0.0)
        conf = float(r.get("confidence") or 0.0)
        owner = str(r.get("owner") or "")
        kept.append({
            "row_key": f"{r.get('tile')}@{ft}",
            "lid": int(r.get("lid") or 0),
            "kind": str(r.get("kind") or ""),
            "tile": str(r.get("tile") or ""),
            "first_t": ft,
            "tier": tier,
            "owner": owner,
            "owner_source": label,
            "confidence": round(conf, 2),
            "contradiction": bool(r.get("contradiction")),
            "note_text": _note_text(str(r.get("tile") or "?"), ft, tier,
                                    owner or "未决", label, conf),
        })
    counts = {"settled": 0, "provisional": 0, "unresolved": 0}
    contra = 0
    for r in kept:
        counts[r["tier"]] += 1
        if r["contradiction"]:
            contra += 1
    kept.sort(key=lambda x: (x["first_t"], x["lid"]))
    shown = kept[-max(1, int(limit)):] if kept else []
    total = len(kept)
    summary_note = (
        f"影子归属显示（显示层，不改生产判定）：已定{counts['settled']}行·"
        f"推断{counts['provisional']}行·未决{counts['unresolved']}行·冲突{contra}行；"
        f"列尾{len(shown)}/{total}行（{DISPLAY_VERSION}）"
    )
    return {
        "version": DISPLAY_VERSION,
        "source": "event_shadow",
        "tier_counts": counts,
        "contradiction_count": contra,
        "total_rows": total,
        "shown_rows": shown,
        "truncated": total > len(shown),
        "shadow_frames": int(inputs.get("shadow_frames", -1)),
        "summary_note": summary_note,
    }
