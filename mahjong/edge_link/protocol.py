# -*- coding: utf-8 -*-
"""端边 HUD 协议：行归一化、增量/全量消息构造、服务端版本增量缓存与合并。"""
from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

PROTOCOL_VERSION = 1


def normalize_row(row: Mapping[str, Any]) -> dict:
    """把账本或 TableMemory 的行归一成端边协议统一结构；浅拷贝新 dict，绝不修改原对象。"""
    b = row.get("box") or [0.0, 0.0, 0.0, 0.0]
    box = [float(b[i]) if i < len(b) else 0.0 for i in range(4)]
    tid = int(row.get("track_id") if row.get("track_id") is not None else (row.get("ledger_id") or 0))
    lid = int(row.get("ledger_id") if row.get("ledger_id") is not None else tid)
    status = str(row.get("status") or ("CLAIMED_MELD" if row.get("claimed") or row.get("meld") else "DEAD"))
    if status not in ("DEAD", "CLAIMED_MELD", "UNKNOWN"):
        status = "UNKNOWN"
    confirmed_t = float(row.get("confirmed_t") if row.get("confirmed_t") is not None else (row.get("t") or 0.0))
    t_val = float(row.get("t") if row.get("t") is not None else confirmed_t)
    first_t = float(row.get("first_t") if row.get("first_t") is not None else t_val)
    return {
        "ledger_id": lid,
        "track_id": tid,
        "tile": str(row.get("tile") or ""),
        "box": box,
        "seq": int(row.get("seq") or 0),
        "first_t": round(first_t, 4),
        "confirmed_t": round(confirmed_t, 4),
        "t": round(t_val, 4),
        "status": status,
        "claimed": bool(row.get("claimed")),
        "meld": bool(row.get("meld")),
        "locked": bool(row.get("locked", True)),
    }


def build_hud_message(
    version: int,
    *,
    base_version: int | None = None,
    added: Sequence[Mapping[str, Any]] | None = None,
    claimed: Sequence[Mapping[str, Any]] | None = None,
    removed_ids: Sequence[int] | None = None,
    updated: Sequence[Mapping[str, Any]] | None = None,
    snapshot_rows: Sequence[Mapping[str, Any]] | None = None,
    stale: bool = False,
    meta: Mapping[str, Any] | None = None,
    allow_remove: bool = False,
) -> dict:
    """构造增量（delta=True）或全量快照（delta=False）HUD 消息。"""
    m = {"server_ms": round(time.time() * 1000.0, 2), **dict(meta or {})}
    if snapshot_rows is not None:
        return {
            "version": int(version),
            "base_version": None,
            "delta": False,
            "stale": bool(stale),
            "added": [],
            "claimed": [],
            "removed_ids": [],
            "updated": [],
            "rows": [normalize_row(r) for r in snapshot_rows],
            "meta": m,
        }
    a = [normalize_row(r) for r in (added or ())]
    c = [normalize_row(r) for r in (claimed or ())]
    rm = [int(x) for x in (removed_ids or ())]
    u = [normalize_row(r) for r in (updated or ())]
    bv = int(base_version) if base_version is not None else int(version) - 1
    msg: dict[str, Any] = {
        "version": int(version),
        "base_version": bv,
        "delta": True,
        "stale": bool(stale),
        "added": a,
        "claimed": c,
        "removed_ids": rm,
        "updated": u,
        "rows": None,
        "meta": m,
    }
    if allow_remove:
        msg["allow_remove"] = True
    if not a and not c and not rm and not u:
        # 无变化 noop：客户端只有在 base_version == local_version 时确认忽略
        msg["noop"] = True
        msg["base_version"] = int(version)
    return msg


def merge_deltas(msgs: Sequence[Mapping[str, Any]], snapshot_rows: Sequence[Mapping[str, Any]] | None = None) -> dict:
    """把一串连续增量合并为单条增量（base_version=首条.base_version，version=末条.version）。

    合并语义与顺序 apply 完全等价（就 HudMirror 的语义而言）：
      - added/claimed/updated 按 ledger_id 归并到最新出现的行（后到覆盖先到的非保护字段）；
      - 若同一 ledger_id 在一串增量里既出现过新增又出现过更新，统一放进 added（HudMirror 对本地已有
        ledger_id 的 added 也会做非 tile/非 seq 字段更新，语义等价）；
      - removed_ids 取并集，但剔除在本次增量链末尾仍存活的 ledger_id。
    """
    if not msgs:
        raise ValueError("merge_deltas requires at least one delta message")
    first, last = msgs[0], msgs[-1]
    version = int(last["version"])
    base_version = int(first["base_version"])
    merged_map: dict[int, dict] = {}
    order: list[int] = []
    removed_order: list[int] = []
    for m in msgs:
        for r in list(m.get("added") or ()) + list(m.get("claimed") or ()) + list(m.get("updated") or ()):
            nr = normalize_row(r)
            lid = nr["ledger_id"]
            if lid not in merged_map:
                order.append(lid)
            merged_map[lid] = nr
        for rid in m.get("removed_ids") or ():
            rid_i = int(rid)
            if rid_i not in removed_order:
                removed_order.append(rid_i)
    removed = [rid for rid in removed_order if rid not in merged_map]
    out_added = [merged_map[lid] for lid in sorted(order, key=lambda lid: (merged_map[lid]["seq"], lid))]
    allow_remove = any(bool(m.get("allow_remove")) for m in msgs)
    return build_hud_message(
        version,
        base_version=base_version,
        added=out_added,
        removed_ids=removed,
        stale=any(bool(m.get("stale")) for m in msgs),
        allow_remove=allow_remove,
        meta=dict(last.get("meta") or {}),
    )


class HudVersionLog:
    """服务端增量缓存：按 version 保存最近 max_history 条增量；断档/过旧时回退全量快照。"""

    def __init__(
        self,
        ledger: Any = None,
        *,
        max_history: int = 64,
        snapshot_fn: Callable[[], Sequence[Mapping[str, Any]]] | None = None,
    ) -> None:
        self.max_history = max(1, int(max_history))
        self._ledger = ledger
        self._snapshot_fn = snapshot_fn
        self._deltas: dict[int, dict] = {}
        self._versions: list[int] = []
        self.current_version = 0
        self._latest_meta: dict[str, Any] = {}

    def _snapshot_rows(self) -> list[dict]:
        if self._snapshot_fn is not None:
            return [normalize_row(r) for r in self._snapshot_fn()]
        if self._ledger is not None and hasattr(self._ledger, "snapshot"):
            return [normalize_row(r) for r in self._ledger.snapshot()]
        return []

    def record(self, msg: Mapping[str, Any]) -> None:
        v = int(msg["version"])
        prev_v = self.current_version
        self.current_version = max(self.current_version, v)
        self._latest_meta = dict(msg.get("meta") or self._latest_meta)
        if msg.get("delta") and not msg.get("noop") and v > prev_v:
            stored = dict(msg)
            # 压缩中间空增量（noop）造成的版本号空洞：空增量不改变客户端状态，
            # 因此本条非空增量的 base_version 直接对齐到上一个已记录的版本水位。
            stored["base_version"] = prev_v
            stored["version"] = v
            self._deltas[v] = stored
            self._versions.append(v)
            self._versions.sort()
            while len(self._versions) > self.max_history:
                old = self._versions.pop(0)
                self._deltas.pop(old, None)

    def full_snapshot(self, *, stale: bool = False) -> dict:
        rows = self._snapshot_rows()
        # 快照行里的最大 seq 不应被修改；version 固定为当前账本版本
        return build_hud_message(
            self.current_version,
            snapshot_rows=rows,
            stale=stale,
            meta={**self._latest_meta, "server_ms": round(time.time() * 1000.0, 2)},
        )

    def query(self, since_version: int) -> dict:
        sv = int(since_version)
        cur = self.current_version
        # sv<=0 视为显式请求全量快照（同时兼容首次拉取与断线恢复）
        if sv <= 0 or sv > cur:
            return self.full_snapshot()
        if sv == cur:
            return {
                "version": cur,
                "base_version": cur,
                "delta": True,
                "noop": True,
                "stale": False,
                "added": [],
                "claimed": [],
                "removed_ids": [],
                "updated": [],
                "rows": None,
                "meta": {**self._latest_meta, "server_ms": round(time.time() * 1000.0, 2)},
            }
        # 检查 sv 之后的所有已记录非空增量是否都在缓存里且 base_version 连续衔接（中间 noop 已压缩）
        chain: list[Mapping[str, Any]] = []
        expect_base = sv
        ok = True
        for v in self._versions:
            if v <= sv or v > cur:
                continue
            m = self._deltas.get(v)
            if m is None or int(m.get("base_version", -999)) != expect_base:
                ok = False
                break
            chain.append(m)
            expect_base = v
        if not ok or not chain or expect_base != cur:
            return self.full_snapshot()
        return merge_deltas(chain)
